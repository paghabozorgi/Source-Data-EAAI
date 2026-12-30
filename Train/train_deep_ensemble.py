#!/usr/bin/env python3
"""Train a reproducible heteroscedastic deep ensemble on scenario splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Mapping

import h5py
import numpy as np
import pandas as pd
import sklearn
import torch

from src.DatasetH5 import DatasetH5
from src.data_schema import MODES
from src.deep_ensemble import (
    HeteroscedasticRegressor,
    load_selected_architecture,
    gaussian_nll,
    initialize_member,
    make_dataloader_generator,
    sample_scenario_bootstrap,
    save_model_checkpoint,
    seed_dataloader_worker,
    split_hash,
)


LOSS_DEFINITION = {
    "name": "full_gaussian_negative_log_likelihood",
    "space": "natural-log temperature",
    "formula": "0.5 * (log(2*pi) + log(variance) + (target-mean)^2/variance)",
    "reduction": "mean over rows",
    "variance_transformation": "softplus(raw_scale) + 1e-6",
    "numerical_limits": {
        "variance_epsilon": 1e-6,
        "additional_clamps": [],
        "non_finite_batch_behavior": "raise an error and stop",
    },
}
TARGET_TRANSFORMATION = {
    "source": "Temperature",
    "training_target": "natural logarithm",
    "forward": "log(Temperature)",
    "inverse": "exp(mean_log_temperature)",
}


def _target_transformation(dataset):
    if dataset.mode == "single":
        return TARGET_TRANSFORMATION
    targets = list(dataset.target_columns)
    return {
        "source": targets,
        "training_target": "elementwise natural logarithm",
        "forward": f"log({targets})",
        "inverse": "elementwise exp(mean_log_targets)",
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _write_history(path: Path, history: list[dict[str, Any]]) -> None:
    columns = [
        "epoch",
        "train_nll",
        "train_mse",
        "train_rmse",
        "validation_nll",
        "validation_mse",
        "validation_rmse",
        "epoch_seconds",
    ]
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary, path)


def _software_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "h5py": h5py.__version__,
        "scikit-learn": sklearn.__version__,
        "platform": platform.platform(),
    }
    try:
        versions["cuda_runtime"] = str(torch.version.cuda)
        versions["cudnn"] = str(torch.backends.cudnn.version())
    except (AttributeError, RuntimeError):
        pass
    return versions


def _git_provenance() -> dict[str, Any]:
    git_env = {**os.environ, "GOMAXPROCS": "1"}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True, env=git_env,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], check=True,
            capture_output=True, text=True, env=git_env,
        ).stdout.strip())
        return {"commit": commit, "working_tree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_dirty": None}


def _resolve_device(requested: str) -> torch.device:
    normalized = requested.strip().lower()
    if normalized == "auto":
        normalized = "cuda" if torch.cuda.is_available() else "cpu"
    elif normalized == "gpu":
        normalized = "cuda"
    device = torch.device(normalized)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA device {requested!r} requested but CUDA is unavailable")
    return device


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _non_negative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return result


def _positive_float(value: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return result


def _non_negative_float(value: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be non-negative and finite")
    return result


class _StreamingMetrics:
    """Accumulate epoch metrics without retaining predictions or graphs."""

    def __init__(self) -> None:
        self.rows = 0
        self.nll_sum = 0.0
        self.squared_error_sum = 0.0

    def update(
        self,
        target: torch.Tensor,
        mean: torch.Tensor,
        variance: torch.Tensor,
    ) -> None:
        target = target.detach()
        mean = mean.detach()
        variance = variance.detach()
        rows = target.numel()
        self.rows += rows
        self.nll_sum += gaussian_nll(
            mean, target, variance, reduction="sum"
        ).double().item()
        self.squared_error_sum += (target.double() - mean.double()).square().sum().item()

    def values(self) -> dict[str, float]:
        if self.rows == 0:
            raise ValueError("A selected split produced no training batches")
        nll = self.nll_sum / self.rows
        mse = self.squared_error_sum / self.rows
        return {"nll": nll, "mse": mse, "rmse": float(np.sqrt(mse))}


def _run_epoch(model, loader, device, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    metrics = _StreamingMetrics()
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for features, targets, _ in loader:
            features = features.to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            targets = targets.to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            mean, variance = model(features)
            loss = gaussian_nll(mean, targets, variance)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite Gaussian NLL encountered; no hidden clamp was applied"
                )
            if training:
                loss.backward()
                optimizer.step()
            metrics.update(targets, mean, variance)
    return metrics.values()


def _state_dict_on_cpu(model) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _save_resume_state(
    path: Path,
    *,
    member_index: int,
    seeds: Mapping[str, int],
    bootstrap_multiplicities: Mapping[int, int] | None,
    epoch: int,
    model,
    optimizer,
    best_state,
    best_epoch: int,
    best_validation_loss: float,
    patience_counter: int,
    history: list[dict[str, Any]],
) -> None:
    torch.save(
        {
            "format": "heteroscedastic-deep-ensemble-resume-v1",
            "member_index": member_index,
            "seeds": dict(seeds),
            "bootstrap_multiplicities": dict(bootstrap_multiplicities or {}),
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_model_state_dict": best_state,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "patience_counter": patience_counter,
            "history": history,
        },
        path,
    )


def _restore_resume_state(path, model, optimizer, member_index, seeds, multiplicities):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != "heteroscedastic-deep-ensemble-resume-v1":
        raise ValueError(f"Unsupported resume checkpoint: {path}")
    if int(state["member_index"]) != member_index or state["seeds"] != dict(seeds):
        raise ValueError(f"Resume checkpoint identity mismatch: {path}")
    saved_multiplicities = {
        int(key): int(value)
        for key, value in state.get("bootstrap_multiplicities", {}).items()
    }
    if saved_multiplicities != dict(multiplicities or {}):
        raise ValueError(f"Resume checkpoint bootstrap mismatch: {path}")
    model.load_state_dict(state["model_state_dict"], strict=True)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    return state


def _member_training(
    *,
    member_index: int,
    dataset: DatasetH5,
    args,
    device: torch.device,
) -> dict[str, Any]:
    member_name = f"member_{member_index:03d}"
    member_dir = Path(args.output_dir) / member_name
    weights_path = member_dir / "model_weights.pth"
    metadata_path = member_dir / "metadata.json"
    history_path = member_dir / "training_history.csv"
    resume_path = member_dir / "resume_checkpoint.pth"

    if weights_path.exists() and metadata_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"{member_name} is complete; use --resume to skip completed members"
            )
        with metadata_path.open(encoding="utf-8") as handle:
            return json.load(handle)
    if member_dir.exists() and any(member_dir.iterdir()) and not args.resume:
        raise FileExistsError(
            f"{member_dir} contains partial output; use --resume or a new output directory"
        )
    member_dir.mkdir(parents=True, exist_ok=True)

    # This always constructs a new Python model object. Resume may then restore only
    # this member's own state; no weights or optimizer states cross member boundaries.
    model, seeds = initialize_member(
        args.base_seed, member_index, device=device,
        architecture=args.architecture_spec,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    train_ids = dataset.manifest["splits"]["train"]["scenario_ids"]
    sampled_ids = None
    multiplicities = None
    if args.scenario_bootstrap:
        sampled_ids, multiplicities = sample_scenario_bootstrap(
            train_ids, seeds["bootstrap"]
        )

    start_epoch = 1
    best_epoch = 0
    best_validation_loss = float("inf")
    best_state = None
    patience_counter = 0
    history: list[dict[str, Any]] = []
    if args.resume and resume_path.exists():
        state = _restore_resume_state(
            resume_path, model, optimizer, member_index, seeds, multiplicities
        )
        start_epoch = int(state["epoch"]) + 1
        best_epoch = int(state["best_epoch"])
        best_validation_loss = float(state["best_validation_loss"])
        best_state = state["best_model_state_dict"]
        patience_counter = int(state["patience_counter"])
        history = list(state["history"])
        model.to(device)
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if isinstance(value, torch.Tensor):
                    optimizer_state[key] = value.to(device)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "device": device,
        "num_workers": args.num_workers,
        "worker_init_fn": seed_dataloader_worker,
    }
    train_loader = dataset.get_loader(
        None if multiplicities else "train",
        scenario_multiplicities=multiplicities,
        shuffle=True,
        random_state=seeds["dataloader"],
        generator=make_dataloader_generator(seeds["dataloader"]),
        **loader_kwargs,
    )
    validation_loader = dataset.get_loader(
        "validation",
        shuffle=False,
        random_state=seeds["dataloader"],
        generator=make_dataloader_generator(seeds["dataloader"] ^ 0x9E3779B9),
        **loader_kwargs,
    )
    if train_loader is None or validation_loader is None:
        raise ValueError("Both train and validation scenario splits must be non-empty")
    # Preserve the epoch-dependent streaming shuffle position on resume.
    train_loader.dataset._iteration = start_epoch - 1

    started = time.perf_counter()
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_metrics = _run_epoch(model, train_loader, device, optimizer)
        validation_metrics = _run_epoch(model, validation_loader, device)
        last_epoch = epoch
        row = {
            "epoch": epoch,
            "train_nll": train_metrics["nll"],
            "train_mse": train_metrics["mse"],
            "train_rmse": train_metrics["rmse"],
            "validation_nll": validation_metrics["nll"],
            "validation_mse": validation_metrics["mse"],
            "validation_rmse": validation_metrics["rmse"],
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row)

        if validation_metrics["nll"] < best_validation_loss:
            best_validation_loss = validation_metrics["nll"]
            best_epoch = epoch
            best_state = _state_dict_on_cpu(model)
            patience_counter = 0
        else:
            patience_counter += 1

        _write_history(history_path, history)
        _save_resume_state(
            resume_path,
            member_index=member_index,
            seeds=seeds,
            bootstrap_multiplicities=multiplicities,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_state=best_state,
            best_epoch=best_epoch,
            best_validation_loss=best_validation_loss,
            patience_counter=patience_counter,
            history=history,
        )
        print(
            f"[{member_name} epoch {epoch}/{args.epochs}] "
            f"train NLL={train_metrics['nll']:.6f}, "
            f"validation NLL={validation_metrics['nll']:.6f}, "
            f"best={best_validation_loss:.6f} @ {best_epoch}",
            flush=True,
        )
        if patience_counter >= args.patience:
            print(f"[{member_name}] early stopping at epoch {epoch}", flush=True)
            break

    if best_state is None:
        raise ValueError(
            f"{member_name} has no best state; increase --epochs when resuming"
        )
    model.load_state_dict(best_state, strict=True)
    model.to(device)

    bootstrap_metadata: dict[str, Any]
    if args.scenario_bootstrap:
        bootstrap_metadata = {
            "enabled": True,
            "sampling_unit": "complete scenario ID",
            "with_replacement": True,
            "sampled_scenario_ids": sampled_ids,
            "multiplicities": {
                str(key): value for key, value in sorted(multiplicities.items())
            },
        }
        diversity_source = (
            "independent initialization, training-order seeds, and scenario bootstrap"
        )
    else:
        bootstrap_metadata = {"enabled": False}
        diversity_source = "initialization and training-order seeds only"

    metadata = {
        "format": "heteroscedastic-deep-ensemble-member-metadata-v1",
        "member_index": member_index,
        "member_name": member_name,
        "seeds": seeds,
        "architecture": args.architecture_spec,
        "loss": LOSS_DEFINITION,
        "target_transformation": _target_transformation(dataset),
        "preprocessing": dataset.preprocessing_metadata,
        "split_hashes": {
            "train": split_hash(dataset.manifest["splits"]["train"]),
            "validation": split_hash(dataset.manifest["splits"]["validation"]),
        },
        "optimizer": {
            "name": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "scenario_bootstrap": bootstrap_metadata,
        "diversity_source": diversity_source,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "epochs_completed": last_epoch,
        "early_stopped": patience_counter >= args.patience,
        "training_seconds_this_invocation": time.perf_counter() - started,
        "device": str(device),
        "completed_utc": _utc_now(),
    }
    save_model_checkpoint(weights_path, model, metadata=metadata)
    _write_json(metadata_path, metadata)
    return metadata


def _manifest_signature(dataset: DatasetH5, args) -> dict[str, Any]:
    return {
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "split_manifest_sha256": dataset.manifest["manifest_sha256"],
        "scaler_sha256": dataset.preprocessing_metadata["scaler_sha256"],
        "mode": dataset.mode,
        "members": args.members,
        "base_seed": args.base_seed,
        "scenario_bootstrap": args.scenario_bootstrap,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "architecture_file": str(Path(args.architecture_file).resolve()),
        "architecture_file_sha256": args.architecture_file_sha256,
        "models_file": args.models_file_resolved,
        "models_file_sha256": args.models_file_sha256,
    }


def _resolve_selected_architecture(dataset: DatasetH5, args) -> dict[str, Any]:
    models_file = getattr(args, "models_file", None)
    resolved = load_selected_architecture(
        args.architecture_file,
        mode=dataset.mode,
        input_features=dataset.n_features,
        n_targets=dataset.n_targets,
        models_file=models_file,
    )
    with Path(args.architecture_file).open("rb") as handle:
        args.architecture_file_sha256 = hashlib.sha256(handle.read()).hexdigest()
    if models_file is None:
        args.models_file_resolved = None
        args.models_file_sha256 = None
    else:
        models_path = Path(models_file).resolve()
        args.models_file_resolved = str(models_path)
        with models_path.open("rb") as handle:
            args.models_file_sha256 = hashlib.sha256(handle.read()).hexdigest()
    return resolved


def train_ensemble(args) -> dict[str, Any]:
    device = _resolve_device(args.device)
    dataset = DatasetH5(
        args.dataset_path,
        manifest_path=args.split_manifest,
        scaler_path=args.scaler_path,
        mode=args.mode,
    )
    if dataset.manifest is None or dataset.preprocessing_metadata is None:
        raise ValueError(
            "Deep ensembles require a scenario manifest and shared scaler provenance"
        )
    for split_name in ("train", "validation"):
        details = dataset.manifest["splits"][split_name]
        if not details["scenario_ids"] or not int(details["n_rows"]):
            raise ValueError(f"{split_name} split must be non-empty")

    args.architecture_spec = _resolve_selected_architecture(dataset, args)
    architecture_preview = HeteroscedasticRegressor(args.architecture_spec)
    architecture_preview.describe()
    del architecture_preview

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "ensemble_manifest.json"
    signature = _manifest_signature(dataset, args)
    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"{manifest_path} already exists; use --resume or a new output directory"
            )
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("run_signature") != signature:
            raise ValueError("Resume arguments do not match the existing ensemble manifest")
        if manifest.get("architecture") != args.architecture_spec:
            raise ValueError(
                "Resume ensemble architecture does not match the selected "
                "architecture file; use a new output directory"
            )
    else:
        manifest = {
            "format": "heteroscedastic-deep-ensemble-manifest-v1",
            "status": "in_progress",
            "created_utc": _utc_now(),
            "architecture": args.architecture_spec,
            "selected_architecture": {
                "path": str(Path(args.architecture_file).resolve()),
                "sha256": args.architecture_file_sha256,
            },
            "loss": LOSS_DEFINITION,
            "target_transformation": _target_transformation(dataset),
            "dataset": {
                "path": str(Path(args.dataset_path).resolve()),
                "identity": dataset.manifest.get("dataset_identity", {}),
            },
            "split_manifest": {
                "path": str(Path(args.split_manifest).resolve()),
                "sha256": dataset.manifest["manifest_sha256"],
                "train_sha256": split_hash(dataset.manifest["splits"]["train"]),
                "validation_sha256": split_hash(
                    dataset.manifest["splits"]["validation"]
                ),
            },
            "scaler": dataset.preprocessing_metadata,
            "optimizer": {
                "name": "AdamW",
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
            },
            "training": {
                "members": args.members,
                "base_seed": args.base_seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "early_stopping_patience": args.patience,
                "scenario_bootstrap": args.scenario_bootstrap,
                "device_requested": args.device,
            },
            "software_versions": _software_versions(),
            "run_signature": signature,
            "git": _git_provenance(),
            "members": [],
        }
        if args.models_file_resolved is not None:
            manifest["selected_architecture"]["models_catalog"] = {
                "path": args.models_file_resolved,
                "sha256": args.models_file_sha256,
            }

        _write_json(manifest_path, manifest)

    existing = {
        int(member["member_index"]): member
        for member in manifest.get("members", [])
    }
    for member_index in range(args.members):
        metadata = _member_training(
            member_index=member_index,
            dataset=dataset,
            args=args,
            device=device,
        )
        existing[member_index] = {
            "member_index": member_index,
            "member_name": metadata["member_name"],
            "seeds": metadata["seeds"],
            "best_epoch": metadata["best_epoch"],
            "best_validation_loss": metadata["best_validation_loss"],
            "metadata_path": f"{metadata['member_name']}/metadata.json",
            "weights_path": f"{metadata['member_name']}/model_weights.pth",
        }
        manifest["members"] = [existing[index] for index in sorted(existing)]
        manifest["status"] = "in_progress"
        _write_json(manifest_path, manifest)

    manifest["status"] = "complete"
    manifest["completed_utc"] = _utc_now()
    manifest["training"]["epochs"] = args.epochs
    _write_json(manifest_path, manifest)
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a file-selected heteroscedastic ANN as a deep ensemble"
    )
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--architecture-file", required=True)
    parser.add_argument(
        "--models-file",
        help="Optional model catalog used to verify the selected model identity",
    )
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--scaler-path", required=True)
    parser.add_argument(
        "--members", "--num-members", dest="members",
        type=_positive_int, default=5,
    )
    parser.add_argument("--base-seed", type=_non_negative_int, default=42)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=_positive_int, default=5000)
    parser.add_argument("--batch-size", type=_positive_int, default=32768)
    parser.add_argument(
        "--patience", "--early-stopping-patience", dest="patience",
        type=_positive_int, default=20,
    )
    parser.add_argument(
        "--device", default="auto",
        help="auto, cpu, gpu, cuda, or a specific device such as cuda:0",
    )
    parser.add_argument("--learning-rate", type=_positive_float, default=1e-3)
    parser.add_argument("--weight-decay", type=_non_negative_float, default=1e-2)
    parser.add_argument("--scenario-bootstrap", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--chunk-size", type=_positive_int, default=1_000_000)
    parser.add_argument("--num-workers", type=_non_negative_int, default=0)
    return parser


if __name__ == "__main__":
    train_ensemble(_build_parser().parse_args())
