"""Core components for heteroscedastic deep-ensemble regression."""

from __future__ import annotations

import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model_loader import ModelLoader


VARIANCE_EPSILON = 1e-6
GAUSSIAN_LOG_NORMALIZER = 0.5 * np.log(2.0 * np.pi)
SEED_STREAMS = (
    "python",
    "numpy",
    "torch_cpu",
    "torch_cuda",
    "dataloader",
    "bootstrap",
)


def _normalise_trunk_layers(layers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)) or not layers:
        raise ValueError("Architecture trunk must be a non-empty layer array")
    normalised = []
    previous_width = None
    linear_count = 0
    for raw in layers:
        if not isinstance(raw, Mapping):
            raise ValueError("Every architecture layer must be an object")
        layer = copy.deepcopy(dict(raw))
        layer_type = layer.get("type")
        if layer_type == "Linear":
            input_width = int(layer["in_features"])
            output_width = int(layer["out_features"])
            if input_width <= 0 or output_width <= 0:
                raise ValueError("Linear widths must be positive")
            if previous_width is not None and input_width != previous_width:
                raise ValueError("Architecture trunk has disconnected Linear widths")
            previous_width = output_width
            linear_count += 1
        elif layer_type == "LeakyReLU":
            layer["negative_slope"] = float(layer.get("negative_slope", 0.01))
        elif layer_type != "ReLU":
            raise ValueError(f"Unsupported architecture layer type: {layer_type!r}")
        normalised.append(layer)
    if not linear_count:
        raise ValueError("Architecture trunk has no Linear layer")
    return normalised


def architecture_spec(selected: Mapping[str, Any], *, mode: str | None = None,
                      input_features: int | None = None,
                      n_targets: int | None = None) -> dict[str, Any]:
    """Build a heteroscedastic specification from a selected trunk artifact."""
    if not isinstance(selected, Mapping):
        raise ValueError("An explicit selected architecture is required")
    if selected.get("format") == "selected-architecture-v1":
        source_mode = str(selected.get("mode", "")).strip().lower()
        source_inputs = int(selected.get("input_features", 0))
        source_targets = int(selected.get("output_features", 0))
        model_name = str(selected.get("model_name", ""))
        trunk_payload = selected.get("trunk", {}).get("layers")
    else:
        source_mode = str(selected.get("mode", "")).strip().lower()
        source_inputs = int(selected.get("input_features", 0))
        source_targets = int(selected.get("n_targets", 0))
        model_name = str(selected.get("model_name", ""))
        trunk_payload = selected.get("trunk")
    if not source_mode or not model_name or source_inputs <= 0 or source_targets <= 0:
        raise ValueError("Selected architecture identity is incomplete")
    if mode is not None and str(mode).strip().lower() != source_mode:
        raise ValueError("Selected architecture mode does not match the requested mode")
    if input_features is not None and int(input_features) != source_inputs:
        raise ValueError("Selected architecture input width does not match the dataset")
    if n_targets is not None and int(n_targets) != source_targets:
        raise ValueError("Selected architecture output width does not match the dataset")
    trunk = _normalise_trunk_layers(trunk_payload)
    first_linear = next(layer for layer in trunk if layer["type"] == "Linear")
    last_linear = next(layer for layer in reversed(trunk) if layer["type"] == "Linear")
    if int(first_linear["in_features"]) != source_inputs:
        raise ValueError("Selected trunk input width is inconsistent")
    head = {
        "type": "Linear",
        "in_features": int(last_linear["out_features"]),
        "out_features": 2 * source_targets,
        "outputs": ["mean_log_targets", "raw_scale_targets"],
    }
    return {
        "mode": source_mode,
        "model_name": model_name,
        "input_features": source_inputs,
        "n_targets": source_targets,
        "trunk": trunk,
        "head": head,
        "variance": {
            "transformation": "softplus(raw_scale) + epsilon",
            "epsilon": VARIANCE_EPSILON,
            "clamps": [],
        },
    }


def _catalog_point_trunk(details: Mapping[str, Any]) -> list[dict[str, Any]]:
    layers = copy.deepcopy(details.get("layers", []))
    linear_indices = [
        index for index, layer in enumerate(layers)
        if str(layer.get("type", "")).lower() == "linear"
    ]
    if not linear_indices:
        raise ValueError("Selected catalog architecture has no output layer")
    return _normalise_trunk_layers(layers[:linear_indices[-1]])


def load_selected_architecture(
    path: str | Path, *, mode: str | None = None,
    input_features: int | None = None,
    n_targets: int | None = None,
    models_file: str | Path | None = None,
) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        selected = json.load(handle)
    if selected.get("format") != "selected-architecture-v1":
        raise ValueError("Unsupported selected-architecture format")
    resolved = architecture_spec(
        selected, mode=mode, input_features=input_features, n_targets=n_targets,
    )
    if models_file is None:
        return resolved
    loader = ModelLoader()
    loader.load_models(
        models_file,
        input_features=resolved["input_features"],
        output_features=resolved["n_targets"],
    )
    try:
        catalog_entry = loader.architecture(resolved["model_name"])
    except KeyError as exc:
        raise ValueError(
            f"Selected architecture {resolved['model_name']!r} is absent from "
            f"the model catalog {Path(models_file)}"
        ) from exc
    catalog_trunk = _catalog_point_trunk(catalog_entry)
    if catalog_trunk != resolved["trunk"]:
        raise ValueError(
            "Selected architecture trunk differs from its model-catalog entry"
        )
    return resolved


def _validated_full_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    return architecture_spec(
        spec,
        mode=spec.get("mode"),
        input_features=spec.get("input_features"),
        n_targets=spec.get("n_targets"),
    )


def _module_from_spec(layer_spec: Mapping[str, Any]) -> nn.Module:
    """Construct one layer from the explicit mode architecture dictionary."""
    layer_type = layer_spec.get("type")
    if layer_type == "Linear":
        return nn.Linear(
            int(layer_spec["in_features"]), int(layer_spec["out_features"])
        )
    if layer_type == "ReLU":
        return nn.ReLU()
    if layer_type == "LeakyReLU":
        return nn.LeakyReLU(
            negative_slope=float(layer_spec.get("negative_slope", 0.01))
        )
    raise ValueError(f"Unsupported architecture layer type: {layer_type!r}")


class HeteroscedasticRegressor(nn.Module):
    """Mode-specific ANN with mean and positive variance outputs in log space."""

    def __init__(self, architecture: Mapping[str, Any],
                 variance_epsilon: float = VARIANCE_EPSILON):
        super().__init__()
        config = _validated_full_spec(architecture)
        self.architecture = config
        self.mode = config["mode"]
        self.model_name = config["model_name"]
        self.input_features = config["input_features"]
        self.n_targets = config["n_targets"]
        if not np.isfinite(variance_epsilon) or variance_epsilon <= 0:
            raise ValueError("variance_epsilon must be positive and finite")
        self.variance_epsilon = float(variance_epsilon)
        self.trunk = nn.Sequential(
            *[_module_from_spec(layer) for layer in config["trunk"]]
        )
        self.output_layer = _module_from_spec(config["head"])

    def describe(self) -> None:
        """Print the exact mode architecture that will be trained."""
        print(f"\nDeep-ensemble architecture ({self.mode} mode)")
        print("=" * 78)
        print(f"{'#':<4}{'Layer':<25}{'Input -> Output':<25}{'Parameters':>14}")
        print("-" * 78)
        layers = [*self.trunk, self.output_layer]
        for index, layer in enumerate(layers, start=1):
            if isinstance(layer, nn.Linear):
                layer_name = "Linear"
                dimensions = f"{layer.in_features} -> {layer.out_features}"
            elif isinstance(layer, nn.LeakyReLU):
                layer_name = f"LeakyReLU (slope={layer.negative_slope:g})"
                dimensions = ""
            else:
                layer_name = type(layer).__name__
                dimensions = ""
            parameter_count = sum(parameter.numel() for parameter in layer.parameters())
            print(
                f"{index:<4}{layer_name:<25}{dimensions:<25}"
                f"{parameter_count:>14,}"
            )
        print("-" * 78)
        total = sum(parameter.numel() for parameter in self.parameters())
        print(
            f"Targets: {self.n_targets}; head outputs: {2 * self.n_targets} "
            "(mean and raw scale per target)"
        )
        print(f"Total trainable parameters: {total:,}")
        print("=" * 78, flush=True)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.output_layer(self.trunk(features))
        mean = outputs[..., :self.n_targets]
        raw_scale = outputs[..., self.n_targets:]
        # PyTorch softplus uses a stable linear branch for large positive values.
        # No upper clamp is applied; epsilon is the sole lower numerical limit.
        variance = F.softplus(raw_scale) + self.variance_epsilon
        return mean, variance


def gaussian_nll(
    mean: torch.Tensor,
    target: torch.Tensor,
    variance: torch.Tensor,
    *,
    reduction: str = "mean",
) -> torch.Tensor:
    """Full Gaussian NLL in log-temperature space, with no extra variance clamp."""
    if mean.shape != target.shape or variance.shape != target.shape:
        raise ValueError("mean, target, and variance must have identical shapes")
    if reduction not in {"none", "sum", "mean"}:
        raise ValueError("reduction must be 'none', 'sum', or 'mean'")
    terms = 0.5 * (torch.log(variance) + (target - mean).square() / variance)
    terms = terms + GAUSSIAN_LOG_NORMALIZER
    if reduction == "sum":
        return terms.sum()
    if reduction == "mean":
        return terms.mean()
    return terms


def derive_member_seeds(base_seed: int, member_index: int) -> dict[str, int]:
    """Derive independent reproducible 32-bit seed streams for one member."""
    if member_index < 0:
        raise ValueError("member_index must be non-negative")
    sequence = np.random.SeedSequence([int(base_seed), int(member_index)])
    values = sequence.generate_state(len(SEED_STREAMS), dtype=np.uint32)
    return {name: int(value) for name, value in zip(SEED_STREAMS, values)}


def seed_everything(seeds: Mapping[str, int]) -> None:
    """Seed Python, NumPy, PyTorch CPU, and PyTorch CUDA independently."""
    missing = set(SEED_STREAMS).difference(seeds)
    if missing:
        raise ValueError(f"Missing seed streams: {sorted(missing)}")
    random.seed(int(seeds["python"]))
    np.random.seed(int(seeds["numpy"]))
    torch.manual_seed(int(seeds["torch_cpu"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seeds["torch_cuda"]))
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def make_dataloader_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def seed_dataloader_worker(worker_id: int) -> None:
    """Seed Python and NumPy inside a DataLoader worker from its torch seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def initialize_member(
    base_seed: int,
    member_index: int,
    *,
    architecture: Mapping[str, Any],
    device: str | torch.device = "cpu",
) -> tuple[HeteroscedasticRegressor, dict[str, int]]:
    """Create a new file-selected model; weights are never shared."""
    seeds = derive_member_seeds(base_seed, member_index)
    seed_everything(seeds)
    model = HeteroscedasticRegressor(architecture).to(device)
    return model, seeds


def sample_scenario_bootstrap(
    scenario_ids: Sequence[int],
    seed: int,
) -> tuple[list[int], dict[int, int]]:
    """Sample complete scenario IDs with replacement."""
    source = np.asarray([int(value) for value in scenario_ids], dtype=np.int64)
    if source.size == 0:
        raise ValueError("Cannot bootstrap an empty training split")
    sampled = np.random.default_rng(int(seed)).choice(
        source, size=len(source), replace=True
    )
    sampled_ids = [int(value) for value in sampled]
    return sampled_ids, dict(sorted(Counter(sampled_ids).items()))


def split_hash(split_details: Mapping[str, Any]) -> str:
    """Hash the scenario IDs and declared counts for one split."""
    payload = {
        "scenario_ids": [int(value) for value in split_details["scenario_ids"]],
        "n_scenarios": int(split_details["n_scenarios"]),
        "n_rows": int(split_details["n_rows"]),
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_model_checkpoint(
    path: str | Path,
    model: HeteroscedasticRegressor,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    checkpoint = {
        "format": "heteroscedastic-deep-ensemble-member-v1",
        "architecture": copy.deepcopy(model.architecture),
        "variance_epsilon": model.variance_epsilon,
        "model_state_dict": model.state_dict(),
        "metadata": dict(metadata or {}),
    }
    torch.save(checkpoint, Path(path))


def load_model_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[HeteroscedasticRegressor, dict[str, Any]]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if checkpoint.get("format") != "heteroscedastic-deep-ensemble-member-v1":
        raise ValueError("Unsupported deep-ensemble checkpoint format")
    try:
        architecture = _validated_full_spec(checkpoint.get("architecture", {}))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Checkpoint architecture is invalid") from exc
    model = HeteroscedasticRegressor(
        architecture, variance_epsilon=float(checkpoint["variance_epsilon"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    return model, dict(checkpoint.get("metadata", {}))


class DeepEnsemble:
    """Manifest-aware predictor for heteroscedastic ensemble checkpoints.

    Input batches must already be transformed by the shared training scaler.
    Every member remains in evaluation mode and population moments are used.
    """

    def __init__(self, manifest_path: str | Path, *,
                 device: str | torch.device = "cpu") -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.ensemble_dir = self.manifest_path.parent
        self.device = torch.device(device)
        with self.manifest_path.open(encoding="utf-8") as handle:
            self.manifest = json.load(handle)

        if self.manifest.get("format") != "heteroscedastic-deep-ensemble-manifest-v1":
            raise ValueError("Unsupported deep-ensemble manifest format")
        if self.manifest.get("status") != "complete":
            raise ValueError("Deep-ensemble manifest is not complete")
        try:
            architecture = _validated_full_spec(
                self.manifest.get("architecture", {})
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Ensemble manifest architecture is invalid") from exc
        self.input_features = architecture["input_features"]
        self.n_targets = architecture["n_targets"]
        self.mode = architecture["mode"]
        if self.manifest.get("architecture") != architecture:
            raise ValueError("Ensemble manifest architecture is not normalized")

        declared = int(self.manifest.get("training", {}).get("members", 0))
        entries = list(self.manifest.get("members", []))
        if declared <= 0 or len(entries) != declared:
            raise ValueError("Ensemble manifest has an incomplete member list")
        indices = [int(entry["member_index"]) for entry in entries]
        if indices != list(range(declared)):
            raise ValueError("Ensemble member indices must be contiguous and ordered")

        self.preprocessing_metadata = dict(self.manifest.get("scaler", {}))
        required = {"scaler_sha256", "feature_columns"}
        if not required.issubset(self.preprocessing_metadata):
            raise ValueError("Ensemble manifest lacks shared-scaler provenance")
        target_transformation = self.manifest.get("target_transformation")
        if not isinstance(target_transformation, Mapping) or not target_transformation:
            raise ValueError("Ensemble manifest lacks target-transformation provenance")

        self.models: list[HeteroscedasticRegressor] = []
        self.member_metadata: list[dict[str, Any]] = []
        recorded_seeds: list[dict[str, int]] = []
        for entry in entries:
            weights_path = self.ensemble_dir / entry["weights_path"]
            metadata_path = self.ensemble_dir / entry["metadata_path"]
            with metadata_path.open(encoding="utf-8") as handle:
                metadata_file = json.load(handle)
            model, checkpoint_metadata = load_model_checkpoint(
                weights_path, device=self.device
            )
            if checkpoint_metadata != metadata_file:
                raise ValueError(f"Checkpoint metadata differs from {metadata_path}")
            if metadata_file.get("architecture") != self.manifest["architecture"]:
                raise ValueError(f"Member architecture mismatch: {weights_path}")
            if metadata_file.get("preprocessing") != self.preprocessing_metadata:
                raise ValueError(f"Member scaler mismatch: {weights_path}")
            if metadata_file.get("target_transformation") != target_transformation:
                raise ValueError(f"Member target transformation mismatch: {weights_path}")
            if int(metadata_file.get("member_index", -1)) != int(entry["member_index"]):
                raise ValueError(f"Member identity mismatch: {weights_path}")
            seeds = metadata_file.get("seeds")
            if not isinstance(seeds, Mapping) or set(seeds) != set(SEED_STREAMS):
                raise ValueError(f"Member seed provenance is incomplete: {weights_path}")
            normalized_seeds = {name: int(seeds[name]) for name in SEED_STREAMS}
            if entry.get("seeds") != normalized_seeds:
                raise ValueError(f"Member seeds differ from the ensemble manifest: {weights_path}")
            recorded_seeds.append(normalized_seeds)
            model.eval()
            self.models.append(model)
            self.member_metadata.append(metadata_file)

        for stream in SEED_STREAMS:
            stream_values = [seeds[stream] for seeds in recorded_seeds]
            if len(stream_values) != len(set(stream_values)):
                raise ValueError(f"Ensemble members reuse the recorded {stream!r} seed")

    @property
    def n_members(self) -> int:
        return len(self.models)

    @torch.inference_mode()
    def predict_batch(
        self,
        features: torch.Tensor | np.ndarray,
        *,
        member_mean_callback=None,
    ) -> dict[str, torch.Tensor]:
        """Predict one batch and return all ensemble moments on CPU."""
        if not isinstance(features, torch.Tensor):
            features = torch.as_tensor(features)
        if features.ndim != 2 or features.shape[1] != self.input_features:
            raise ValueError(
                f"DeepEnsemble expects {self.input_features} features per row"
            )
        features = features.to(self.device, dtype=torch.float32, non_blocking=True)
        # Welford accumulation keeps memory proportional to one batch rather than
        # retaining and stacking every member's GPU output.
        ensemble_mean = None
        mean_square_deviation = None
        variance_sum = None
        for count, model in enumerate(self.models, start=1):
            member_mean, member_variance = model(features)
            if member_mean_callback is not None:
                member_mean_callback(count - 1, member_mean.detach().cpu())
            if ensemble_mean is None:
                ensemble_mean = member_mean.clone()
                mean_square_deviation = torch.zeros_like(member_mean)
                variance_sum = member_variance.clone()
                continue
            delta = member_mean - ensemble_mean
            ensemble_mean.add_(delta / count)
            mean_square_deviation.add_(delta * (member_mean - ensemble_mean))
            variance_sum.add_(member_variance)
        epistemic_variance = mean_square_deviation / self.n_members
        aleatoric_variance = variance_sum / self.n_members
        total_variance = epistemic_variance + aleatoric_variance
        return {
            "ensemble_mean": ensemble_mean.cpu(),
            "aleatoric_variance": aleatoric_variance.cpu(),
            "epistemic_variance": epistemic_variance.cpu(),
            "total_variance": total_variance.cpu(),
        }

    def iter_predictions(self, loader):
        """Stream predictions with targets, IDs, and optional raw features."""
        for batch in loader:
            if len(batch) not in {3, 4}:
                raise ValueError("Expected (features, targets, IDs[, raw_features])")
            features, targets, scenario_ids = batch[:3]
            result = {
                **self.predict_batch(features),
                "targets": targets.detach().cpu(),
                "scenario_ids": scenario_ids.detach().cpu(),
            }
            if len(batch) == 4:
                result["raw_features"] = batch[3].detach().cpu()
            yield result
