"""Validated architecture catalogs with on-demand model construction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from src.RegressionModel import RegressionModel


class ModelLoader:
    def __init__(self) -> None:
        self.catalog: dict[str, dict] = {}
        self.device = "cpu"
        self.input_features: int | None = None
        self.output_features: int | None = None

    def load_models(self, file_path, device="cpu", input_features=None,
                    output_features=None) -> None:
        """Parse and validate a catalog without constructing torch modules."""
        with Path(file_path).open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, list) or not payload:
            raise ValueError("Model catalog must be a non-empty JSON array")
        catalog = {}
        for raw in payload:
            if not isinstance(raw, dict) or not isinstance(raw.get("model_name"), str):
                raise ValueError("Every model catalog entry needs a model_name")
            item = copy.deepcopy(raw)
            name = item["model_name"]
            if name in catalog:
                raise ValueError(f"Duplicate model name in catalog: {name!r}")
            layers = item.get("layers")
            if not isinstance(layers, list) or not layers:
                raise ValueError(f"Model {name!r} has no layers")
            for layer in layers:
                layer_type = str(layer.get("type", "")).lower()
                if layer_type not in {"linear", "relu", "leakyrelu"}:
                    raise ValueError(
                        f"Model {name!r} has unsupported layer type {layer.get('type')!r}"
                    )
                if layer_type == "leakyrelu":
                    layer.setdefault("negative_slope", 0.01)
            if not any(str(layer.get("type", "")).lower() == "linear"
                       for layer in layers):
                raise ValueError(f"Model {name!r} has no linear layers")
            catalog[name] = item
        self.catalog = catalog
        self.device = device
        self.input_features = (
            None if input_features is None else int(input_features)
        )
        self.output_features = (
            None if output_features is None else int(output_features)
        )

    @property
    def model_names(self) -> list[str]:
        return list(self.catalog)

    def architecture(self, model_name: str, *, input_features=None,
                     output_features=None) -> dict:
        try:
            item = copy.deepcopy(self.catalog[model_name])
        except KeyError as exc:
            raise KeyError(f"Unknown model architecture: {model_name!r}") from exc
        linear_layers = [
            layer for layer in item["layers"]
            if str(layer["type"]).lower() == "linear"
        ]
        resolved_inputs = self.input_features if input_features is None else input_features
        resolved_outputs = self.output_features if output_features is None else output_features
        if resolved_inputs is not None:
            linear_layers[0]["in_features"] = int(resolved_inputs)
        if resolved_outputs is not None:
            linear_layers[-1]["out_features"] = int(resolved_outputs)
        return item

    def build(self, model_name: str, *, input_features=None,
              output_features=None, device=None) -> RegressionModel:
        details = self.architecture(
            model_name,
            input_features=input_features,
            output_features=output_features,
        )
        return RegressionModel(details).to(device or self.device)

    def get_models(self, model_names: list[str]) -> list[RegressionModel]:
        """Build only the explicitly requested models."""
        if not model_names:
            raise ValueError("Explicit model names are required for lazy loading")
        return [self.build(name) for name in model_names if name in self.catalog]
