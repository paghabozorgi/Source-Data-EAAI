"""Memory-conscious HDF5 loaders with scenario-level split selection."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
import pickle
import time
import warnings
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset, get_worker_info

from src.data_pipeline import (
    load_manifest,
    load_scaler_artifact,
    scaler_artifact_from_bytes,
    validate_scaler_artifact,
    validate_split_manifest,
)
from src.data_schema import (
    get_data_schema,
    infer_mode,
    load_feature_representation_config,
)


class _H5BatchedSplit(IterableDataset):
    def __init__(self, h5_path, scaler, scenario_ids, expected_rows, batch_size,
                 chunk_size, shuffle, random_state, scenario_multiplicities=None):
        super().__init__()
        self.h5_path = h5_path
        self.scaler = scaler
        self.scenario_ids = np.asarray(sorted(set(int(v) for v in scenario_ids)), dtype=np.int64)
        self.expected_rows = int(expected_rows)
        self.batch_size = int(batch_size)
        self.chunk_size = int(chunk_size)
        self.shuffle = bool(shuffle)
        self.random_state = int(random_state)
        self.scenario_multiplicities = {
            int(scenario_id): int(multiplicity)
            for scenario_id, multiplicity in (scenario_multiplicities or {}).items()
        }
        self._iteration = 0

    def __len__(self):
        return math.ceil(self.expected_rows / self.batch_size)

    @staticmethod
    def _checked_log(y):
        if not np.all(np.isfinite(y)):
            raise ValueError("Physical targets must be finite before log transformation")
        if np.any(y <= 0):
            raise ValueError("Physical targets must be strictly positive before log transformation")
        logged = np.log(y)
        if not np.all(np.isfinite(logged)):
            raise ValueError("Log-transformed targets must be finite")
        return logged

    def __iter__(self):
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        worker_count = worker.num_workers if worker else 1
        # Advance deterministically between epochs for a fixed loader seed and
        # worker count.
        iteration = self._iteration
        self._iteration += 1
        rng = np.random.default_rng(
            self.random_state + worker_id + iteration * worker_count
        )
        with h5py.File(self.h5_path, "r") as handle:
            starts = np.arange(0, len(handle["ID"]), self.chunk_size, dtype=np.int64)
            if self.shuffle:
                rng.shuffle(starts)
            starts = starts[worker_id::worker_count]
            x_remainder = y_remainder = id_remainder = None
            for start_value in starts:
                start = int(start_value)
                stop = min(start + self.chunk_size, len(handle["ID"]))
                ids_chunk = handle["ID"][start:stop]
                mask = np.isin(ids_chunk, self.scenario_ids)
                if not np.any(mask):
                    continue
                x = handle["X"][start:stop][mask]
                y_physical = handle["Y"][start:stop][mask]
                ids = ids_chunk[mask]
                if not np.all(np.isfinite(x)):
                    raise ValueError("Features contain NaN or infinite values")
                x = self.scaler.transform(x).astype(np.float32, copy=False)
                y = self._checked_log(y_physical).astype(np.float32, copy=False)
                if y.ndim == 1:
                    y = y.reshape(-1, 1)
                if self.scenario_multiplicities:
                    repetitions = np.fromiter(
                        (self.scenario_multiplicities[int(value)] for value in ids),
                        dtype=np.int64,
                        count=len(ids),
                    )
                    # Expansion is limited to this HDF5 chunk: no complete
                    # bootstrap copy is materialized in memory.
                    x = np.repeat(x, repetitions, axis=0)
                    y = np.repeat(y, repetitions, axis=0)
                    ids = np.repeat(ids, repetitions, axis=0)
                if self.shuffle and len(ids) > 1:
                    order = rng.permutation(len(ids))
                    x, y, ids = x[order], y[order], ids[order]
                if x_remainder is not None:
                    x = np.concatenate((x_remainder, x), axis=0)
                    y = np.concatenate((y_remainder, y), axis=0)
                    ids = np.concatenate((id_remainder, ids), axis=0)
                complete = len(ids) - (len(ids) % self.batch_size)
                for offset in range(0, complete, self.batch_size):
                    end = offset + self.batch_size
                    yield (
                        torch.from_numpy(x[offset:end]),
                        torch.from_numpy(y[offset:end]),
                        torch.from_numpy(ids[offset:end].astype(np.int64, copy=False)),
                    )
                x_remainder, y_remainder, id_remainder = x[complete:], y[complete:], ids[complete:]
            if x_remainder is not None and len(id_remainder):
                yield (
                    torch.from_numpy(x_remainder),
                    torch.from_numpy(y_remainder),
                    torch.from_numpy(id_remainder.astype(np.int64, copy=False)),
                )


class DatasetH5:
    def __init__(
            self, h5_path, manifest_path=None, scaler_path=None, mode=None,
            feature_representation=None, feature_config_path=None,
    ):
        if not os.path.exists(h5_path):
            raise FileNotFoundError(
                f"database not found in {h5_path}. Please create it using process_data_h5.py."
            )
        self.h5_path = os.path.abspath(h5_path)
        self.manifest = None
        self.scaler_metadata = None
        self.legacy_pipeline = False
        representation_config = (
            load_feature_representation_config(feature_config_path)
            if feature_config_path else None
        )
        with h5py.File(self.h5_path, "r") as handle:
            self.feature_columns = json.loads(handle.attrs["feature_cols"])
            if "target_cols" in handle.attrs:
                self.target_columns = json.loads(handle.attrs["target_cols"])
            else:
                self.target_columns = [str(handle.attrs["target_col"])]
            stored_representation = str(
                handle.attrs.get("feature_representation", "reparam")
            )
            self.feature_representation = stored_representation
            if (
                feature_representation is not None
                and str(feature_representation).strip().lower() != stored_representation
            ):
                raise ValueError(
                    "Requested feature representation does not match HDF5 representation"
                )
            if stored_representation == "raw" and representation_config is None:
                raise ValueError(
                    "A feature-representation config is required to load raw HDF5 data"
                )
            stored_config_sha256 = handle.attrs.get(
                "feature_representation_config_sha256"
            )
            if (
                representation_config is not None
                and stored_config_sha256 is not None
                and representation_config.file_sha256 != stored_config_sha256
            ):
                raise ValueError(
                    "Feature-representation config SHA-256 does not match HDF5"
                )
            self.feature_representation_config_sha256 = (
                str(stored_config_sha256)
                if stored_config_sha256 is not None else None
            )
            stored_mode = handle.attrs.get("mode")
            self.mode = (
                str(stored_mode) if stored_mode is not None
                else infer_mode(
                    self.feature_columns, self.target_columns,
                    feature_representation=stored_representation,
                    representation_config=representation_config,
                )
            )
            schema = get_data_schema(
                self.mode, stored_representation, representation_config,
            )
            if (
                list(schema.feature_columns) != self.feature_columns
                or list(schema.target_columns) != self.target_columns
            ):
                raise ValueError(
                    "HDF5 columns do not match its declared mode and representation"
                )
            if mode is not None and get_data_schema(
                mode, stored_representation, representation_config,
            ).mode != self.mode:
                raise ValueError(
                    f"Requested mode {mode!r} does not match HDF5 mode {self.mode!r}"
                )
            self.target_column = (
                self.target_columns[0] if len(self.target_columns) == 1 else None
            )
            self.n_targets = len(self.target_columns)
            self.total_rows = int(handle.attrs["total_rows"])
            self.n_features = int(handle.attrs["n_features"])
            self.data_is_shuffled = bool(handle.attrs.get("shuffled", False))
            self.h5_random_state = handle.attrs.get("random_state")
            if "split_manifest" in handle:
                self.manifest = json.loads(handle["split_manifest"][()].tobytes())
                validate_split_manifest(self.manifest)
            scaler_bytes = handle["scaler"][()].tobytes()
            decoded_scaler = pickle.loads(scaler_bytes)
            if isinstance(decoded_scaler, Mapping) and "scaler" in decoded_scaler:
                artifact = scaler_artifact_from_bytes(scaler_bytes)
                self.scaler = artifact["scaler"]
                self.scaler_metadata = artifact["metadata"]
                self.scaler_type = self.scaler_metadata["scaler_type"]
                accepted_fingerprints = {
                    self.scaler_metadata["scaler_sha256"],
                    self.scaler_metadata.get("legacy_pickle_sha256"),
                }
                if handle.attrs.get("scaler_sha256") not in accepted_fingerprints:
                    raise ValueError(
                        "HDF5 scaler fingerprint does not match its artifact"
                    )
            else:
                self.legacy_pipeline = True
                self.scaler = decoded_scaler
                self.scaler_type = handle.attrs.get(
                    "scaler_type", type(self.scaler).__name__
                )
                warnings.warn(
                    "Legacy HDF5 has no train-only scaler provenance. Its evaluation "
                    "results cannot establish leakage-free uncertainty estimates.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if manifest_path:
            supplied_manifest = load_manifest(manifest_path)
            if (
                self.manifest
                and supplied_manifest["manifest_sha256"]
                != self.manifest["manifest_sha256"]
            ):
                raise ValueError(
                    "Supplied split manifest differs from the manifest embedded in HDF5"
                )
            self.manifest = supplied_manifest
        if self.manifest:
            validate_split_manifest(self.manifest)
            identity = self.manifest.get("dataset_identity", {})
            with h5py.File(self.h5_path, "r") as handle:
                stored_hash = handle.attrs.get("dataset_sha256")
            if stored_hash and identity.get("sha256") != stored_hash:
                raise ValueError("Split manifest dataset identity does not match HDF5")
            manifest_schema = self.manifest.get("data_schema", {})
            manifest_representation = manifest_schema.get(
                "feature_representation", "reparam"
            )
            if manifest_representation != self.feature_representation:
                raise ValueError("Split manifest feature representation differs from HDF5")
        if scaler_path:
            supplied_artifact = load_scaler_artifact(scaler_path)
            if self.scaler_metadata is None:
                raise ValueError(
                    "Cannot prove a legacy embedded scaler matches the shared scaler"
                )
            supplied_metadata = supplied_artifact["metadata"]
            supplied_representation = supplied_metadata.get(
                "feature_representation", "reparam"
            )
            if supplied_representation != self.feature_representation:
                raise ValueError(
                    "Supplied scaler feature representation differs from HDF5"
                )
            if (
                supplied_metadata["scaler_sha256"]
                != self.scaler_metadata["scaler_sha256"]
            ):
                raise ValueError(
                    "Evaluation HDF5 does not use the requested shared scaler"
                )
        if self.scaler_metadata is not None:
            validate_scaler_artifact({
                "scaler": self.scaler, "metadata": self.scaler_metadata,
            })
            metadata_mode = self.scaler_metadata.get("mode")
            if metadata_mode is not None and metadata_mode != self.mode:
                raise ValueError("Embedded scaler mode differs from the HDF5 mode")
            metadata_targets = self.scaler_metadata.get("target_columns")
            if metadata_targets is not None and metadata_targets != self.target_columns:
                raise ValueError("Embedded scaler target columns differ from HDF5")
            metadata_representation = self.scaler_metadata.get(
                "feature_representation", "reparam"
            )
            if metadata_representation != self.feature_representation:
                raise ValueError(
                    "Embedded scaler feature representation differs from HDF5"
                )
            metadata_config_sha256 = self.scaler_metadata.get(
                "feature_representation_config_sha256"
            )
            if (
                metadata_config_sha256 is not None
                and metadata_config_sha256
                != self.feature_representation_config_sha256
            ):
                raise ValueError(
                    "Embedded scaler feature config differs from HDF5"
                )

    @property
    def preprocessing_metadata(self):
        if self.scaler_metadata is None:
            return None
        result = {
            "scaler_sha256": self.scaler_metadata["scaler_sha256"],
            "scaler_type": self.scaler_metadata["scaler_type"],
            "mode": self.mode,
            "feature_columns": list(self.feature_columns),
            "target_columns": list(self.target_columns),
            "scaler_source_manifest_sha256": self.scaler_metadata[
                "source_manifest_sha256"
            ],
        }
        for key in (
            "feature_representation", "feature_representation_config_sha256",
        ):
            if key in self.scaler_metadata:
                result[key] = self.scaler_metadata[key]
        return result

    def assert_model_compatible(self, model):
        model_metadata = getattr(model, "preprocessing_metadata", None)
        if model_metadata is None:
            warnings.warn(
                "Legacy model checkpoint has no scaler fingerprint; preprocessing "
                "compatibility cannot be proven.", RuntimeWarning, stacklevel=2,
            )
            return
        if self.preprocessing_metadata is None:
            raise ValueError("Cannot evaluate a provenance-aware model on a legacy HDF5 scaler")
        if model_metadata.get("scaler_sha256") != self.preprocessing_metadata["scaler_sha256"]:
            raise ValueError("Model and evaluation dataset do not use the same shared scaler")
        if model_metadata.get("feature_columns") != self.preprocessing_metadata["feature_columns"]:
            raise ValueError("Model and evaluation dataset feature columns differ")
        if (model_metadata.get("target_columns") is not None
                and model_metadata["target_columns"] != self.target_columns):
            raise ValueError("Model and evaluation dataset target columns differ")
        if model_metadata.get("mode") is not None and model_metadata["mode"] != self.mode:
            raise ValueError("Model and evaluation dataset modes differ")

    def _selection(self, split=None, scenario_ids=None, scenario_multiplicities=None):
        choices = sum(value is not None for value in (
            split, scenario_ids, scenario_multiplicities,
        ))
        if choices > 1:
            raise ValueError(
                "Choose one of a named split, explicit scenario_ids, or scenario_multiplicities"
            )
        if split is not None:
            if self.manifest is None:
                raise ValueError("Named split requested but no scenario manifest is available")
            if split not in self.manifest["splits"]:
                raise ValueError(f"Unknown or empty split {split!r}")
            details = self.manifest["splits"][split]
            return details["scenario_ids"], int(details["n_rows"])
        if scenario_ids is not None:
            selected = sorted(set(int(value) for value in scenario_ids))
            expected = 0
            selected_array = np.asarray(selected, dtype=np.int64)
            with h5py.File(self.h5_path, "r") as handle:
                for start in range(0, self.total_rows, 1_000_000):
                    ids = handle["ID"][start:min(start + 1_000_000, self.total_rows)]
                    expected += int(np.count_nonzero(np.isin(ids, selected_array)))
            return selected, expected
        if scenario_multiplicities is not None:
            multiplicities = {
                int(scenario_id): int(multiplicity)
                for scenario_id, multiplicity in scenario_multiplicities.items()
            }
            if not multiplicities:
                return [], 0
            if any(multiplicity <= 0 for multiplicity in multiplicities.values()):
                raise ValueError("Scenario bootstrap multiplicities must be positive")
            selected = sorted(multiplicities)
            selected_array = np.asarray(selected, dtype=np.int64)
            expected = 0
            with h5py.File(self.h5_path, "r") as handle:
                for start in range(0, self.total_rows, 1_000_000):
                    ids = handle["ID"][start:min(start + 1_000_000, self.total_rows)]
                    mask = np.isin(ids, selected_array)
                    values, counts = np.unique(ids[mask], return_counts=True)
                    expected += sum(
                        int(count) * multiplicities[int(value)]
                        for value, count in zip(values, counts)
                    )
            return selected, expected
        if self.manifest:
            selected = []
            for details in self.manifest["splits"].values():
                selected.extend(details["scenario_ids"])
            return sorted(selected), self.total_rows
        with h5py.File(self.h5_path, "r") as handle:
            return np.unique(handle["ID"][:]).tolist(), self.total_rows

    def get_loader(self, split=None, *, scenario_ids=None,
                   scenario_multiplicities=None, batch_size=32_768,
                   chunk_size=1_000_000, shuffle=False, random_state=42,
                   device="cpu", num_workers=0, generator=None,
                   worker_init_fn=None):
        selected_ids, expected_rows = self._selection(
            split, scenario_ids, scenario_multiplicities,
        )
        if not selected_ids or expected_rows == 0:
            return None
        dataset = _H5BatchedSplit(
            self.h5_path, self.scaler, selected_ids, expected_rows, batch_size,
            chunk_size, shuffle, random_state, scenario_multiplicities,
        )
        kwargs = {
            "batch_size": None,
            "num_workers": num_workers,
            "pin_memory": str(device).startswith("cuda"),
            "persistent_workers": num_workers > 0,
            "generator": generator,
            "worker_init_fn": worker_init_fn,
        }
        if num_workers > 0:
            kwargs["prefetch_factor"] = 2
        return DataLoader(dataset, **kwargs)

    def get_X(self):
        with h5py.File(self.h5_path, "r") as handle:
            return np.array(handle["X"][:])

    def get_Y(self):
        with h5py.File(self.h5_path, "r") as handle:
            return np.array(handle["Y"][:])

    def get_X_scaled(self):
        return self.scaler.transform(self.get_X())

    def get_Y_scaled(self):
        y = self.get_Y()
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            raise ValueError("Physical targets must be finite and strictly positive before log")
        result = np.log(y)
        if not np.all(np.isfinite(result)):
            raise ValueError("Log-transformed targets must be finite")
        return result

    def get_batch_loaders_chunked(self, batch_size, validation_size, device="cpu",
                                  dtype=torch.float32, random_state=42,
                                  chunk_size=20_000_000, num_workers=1,
                                  n_samples=None):
        warnings.warn(
            "get_batch_loaders_chunked(validation_size=...) is legacy. Row-level "
            "splitting leaks scenario IDs; use get_loader(split='train') and "
            "get_loader(split='validation').",
            RuntimeWarning,
            stacklevel=2,
        )
        if self.manifest:
            if validation_size == 1:
                return None, self.get_loader(
                    batch_size=batch_size, chunk_size=chunk_size, device=device,
                    num_workers=num_workers,
                )
            return (
                self.get_loader("train", batch_size=batch_size, chunk_size=chunk_size,
                                shuffle=True, random_state=random_state, device=device,
                                num_workers=num_workers),
                self.get_loader("validation", batch_size=batch_size, chunk_size=chunk_size,
                                device=device, num_workers=num_workers),
            )
        warnings.warn(
            "Executing legacy in-memory row-level split. The same ID can occur in "
            "both train and validation.", RuntimeWarning, stacklevel=2,
        )
        x = torch.from_numpy(self.get_X_scaled()).float()
        y = torch.from_numpy(self.get_Y_scaled()).float()
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        with h5py.File(self.h5_path, "r") as handle:
            ids = torch.from_numpy(handle["ID"][:]).long()
        n = len(x) if n_samples is None else min(len(x), n_samples)
        order = torch.randperm(n, generator=torch.Generator().manual_seed(random_state))
        x, y, ids = x[:n][order], y[:n][order], ids[:n][order]
        split_index = int(n * (1 - validation_size))
        train = TensorDataset(x[:split_index], y[:split_index], ids[:split_index])
        validation = TensorDataset(x[split_index:], y[split_index:], ids[split_index:])
        loader_kwargs = {"batch_size": batch_size, "num_workers": num_workers}
        return (
            DataLoader(train, shuffle=True, **loader_kwargs) if len(train) else None,
            DataLoader(validation, shuffle=False, **loader_kwargs) if len(validation) else None,
        )

    def inverse_y(self, y, dtype=torch.float32):
        return torch.exp(y) if isinstance(y, torch.Tensor) else np.exp(y)

    def inverse_x(self, x, dtype=torch.float32):
        x_np = x.cpu().detach().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        return torch.tensor(self.scaler.inverse_transform(x_np), dtype=dtype)
