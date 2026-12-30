"""Build raw HDF5 data with deterministic scenario splits and a shared scaler."""

# Usage:
# python process_data_h5.py --mode single --pattern '../CFAST-Data-Generator/cases/**/CFAST_Warehouse_ID_*_expanded_reparam.csv' --output fire_scenarios_single.h5 --manifest fire_scenario_splits_single.json --fit-scaler fire_train_scaler_single.pkl --scaler-type PowerTransformer --split-proportions train=.70,validation=.10,calibration=.10,test=.10 --random-seed 42 --workers 6

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import os
from queue import Full, Queue
from threading import Event, Lock
from typing import Callable, Iterable, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data_pipeline import (
    CORE_SPLITS,
    generate_split_manifest,
    load_manifest,
    load_scaler_artifact,
    make_scaler_artifact,
    manifest_digest,
    save_manifest,
    save_scaler_artifact,
    scaler_artifact_bytes,
    validate_scaler_artifact,
)
from src.data_schema import (
    FEATURE_REPRESENTATIONS,
    MODES,
    FeatureRepresentationConfig,
    get_data_schema,
    load_feature_representation_config,
    load_raw_parameter_table,
    reconstruct_raw_features,
    reparameterize_raw_features,
)
from src.utils import get_scaler


# Single-output defaults for the functions below.
_single_schema = get_data_schema("single")
feature_cols = list(_single_schema.feature_columns)
target_col = _single_schema.target_columns[0]
id_col = "ID"


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _numeric_chunk(
        frame: pd.DataFrame, feature_columns: Sequence[str],
        target_columns: Sequence[str],
        feature_transform: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        ids_float = pd.to_numeric(
            frame[id_col], errors="raise"
        ).to_numpy(dtype=np.float64)
        if feature_transform is None:
            x = frame[list(feature_columns)].apply(
                pd.to_numeric, errors="raise"
            ).to_numpy(dtype=np.float32)
        else:
            x = np.asarray(feature_transform(frame), dtype=np.float32)
        y = frame[list(target_columns)].apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=np.float32)
        if len(target_columns) == 1:
            y = y[:, 0]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Dataset contains non-numeric ID/features/target values: {exc}"
        ) from exc
    if not np.all(np.isfinite(ids_float)) or not np.all(
        ids_float == np.floor(ids_float)
    ):
        raise ValueError("ID values must be finite integers")
    if np.any(ids_float < np.iinfo(np.int64).min) or np.any(
        ids_float > np.iinfo(np.int64).max
    ):
        raise ValueError("ID values exceed int64 range")
    ids = ids_float.astype(np.int64)
    if x.shape != (len(frame), len(feature_columns)):
        raise ValueError("Feature transform produced an unexpected matrix shape")
    if not np.all(np.isfinite(x)):
        raise ValueError("Feature matrix contains NaN or infinite values")
    if not np.all(np.isfinite(y)):
        raise ValueError("Physical targets must be finite before log transformation")
    if np.any(y <= 0):
        preview = y[y <= 0][:5].tolist()
        raise ValueError(
            f"Physical targets must be strictly positive before log: {preview}"
        )
    if not np.all(np.isfinite(np.log(y.astype(np.float64)))):
        raise ValueError("Log-transformed targets are not finite")
    return x, y, ids


_CSV_END = object()


def _queue_put(output: Queue, item: object, stop: Event) -> bool:
    while not stop.is_set():
        try:
            output.put(item, timeout=0.1)
            return True
        except Full:
            pass
    return False


def _read_numeric_csv_chunks(
        path: str, chunk_rows: int, output: Queue, stop: Event,
        feature_columns: Sequence[str], target_columns: Sequence[str],
        source_feature_columns: Sequence[str],
        feature_transform: Callable[[pd.DataFrame], np.ndarray] | None,
) -> None:
    columns = [id_col, *source_feature_columns, *target_columns]
    try:
        for frame in pd.read_csv(path, usecols=columns, chunksize=chunk_rows):
            chunk = _numeric_chunk(
                frame, feature_columns, target_columns, feature_transform,
            )
            if not _queue_put(output, chunk, stop):
                return
    except BaseException as exc:
        _queue_put(output, exc, stop)
    finally:
        _queue_put(output, _CSV_END, stop)


def _numeric_csv_chunks(
        paths: Sequence[str], chunk_rows: int, workers: int,
        feature_columns: Sequence[str], target_columns: Sequence[str],
        on_path_complete: Callable[[], object] | None = None, *,
        source_feature_columns: Sequence[str] | None = None,
        feature_transform: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    source_columns = list(source_feature_columns or feature_columns)
    columns = [id_col, *source_columns, *target_columns]
    if workers == 1 or len(paths) <= 1:
        for path in paths:
            for frame in pd.read_csv(path, usecols=columns, chunksize=chunk_rows):
                yield _numeric_chunk(
                    frame, feature_columns, target_columns, feature_transform,
                )
            if on_path_complete is not None:
                on_path_complete()
        return

    stop = Event()
    executor = ThreadPoolExecutor(max_workers=min(workers, len(paths)))
    queues: list[Queue] = []
    futures = []
    try:
        for path in paths:
            output: Queue = Queue(maxsize=1)
            queues.append(output)
            futures.append(executor.submit(
                _read_numeric_csv_chunks, path, chunk_rows, output, stop,
                feature_columns, target_columns, source_columns, feature_transform,
            ))

        for path, output, future in zip(paths, queues, futures):
            while True:
                item = output.get()
                if item is _CSV_END:
                    break
                if isinstance(item, BaseException):
                    raise RuntimeError(f"Failed processing CSV file: {path}") from item
                yield item
            future.result()
            if on_path_complete is not None:
                on_path_complete()
    finally:
        stop.set()
        for future in futures:
            future.cancel()
        executor.shutdown(wait=True)


def scan_csv_dataset(
        paths: Sequence[str], chunk_rows: int, workers: int = 1, *,
        feature_columns: Sequence[str] = feature_cols,
        target_columns: Sequence[str] = (target_col,),
        source_feature_columns: Sequence[str] | None = None,
        feature_transform: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> tuple[dict[int, int], int]:
    row_counts: dict[int, int] = defaultdict(int)
    total_rows = 0
    with tqdm(paths, desc="Scanning scenario files", unit="file") as progress:
        for _, y, ids in _numeric_csv_chunks(
                paths, chunk_rows, workers, feature_columns, target_columns,
                progress.update, source_feature_columns=source_feature_columns,
                feature_transform=feature_transform):
            values, counts = np.unique(ids, return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist()):
                row_counts[int(value)] += int(count)
            total_rows += len(y)
            progress.set_postfix(rows=f"{total_rows:,}")
    if total_rows == 0:
        raise ValueError("Input CSV files contain no rows")
    return dict(row_counts), total_rows


def _write_raw_h5(
        paths: Sequence[str], output_path: str, total_rows: int,
        compression_rate: int, chunk_rows: int, workers: int = 1, *,
        mode: str = "single", feature_columns: Sequence[str] = feature_cols,
        target_columns: Sequence[str] = (target_col,),
        feature_representation: str = "reparam",
        source_feature_columns: Sequence[str] | None = None,
        feature_transform: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(
        [id_col, *feature_columns, *target_columns]
    ).encode("utf-8"))
    h5_chunk_rows = min(max(1, chunk_rows), total_rows)
    with h5py.File(output_path, "w") as handle:
        x_dataset = handle.create_dataset(
            "X", shape=(total_rows, len(feature_columns)), dtype=np.float32,
            chunks=(h5_chunk_rows, len(feature_columns)), compression="gzip",
            compression_opts=compression_rate,
        )
        y_shape = ((total_rows,) if len(target_columns) == 1
                   else (total_rows, len(target_columns)))
        y_chunks = ((h5_chunk_rows,) if len(target_columns) == 1
                    else (h5_chunk_rows, len(target_columns)))
        y_dataset = handle.create_dataset(
            "Y", shape=y_shape, dtype=np.float32, chunks=y_chunks,
            compression="gzip", compression_opts=compression_rate,
        )
        id_dataset = handle.create_dataset(
            "ID", shape=(total_rows,), dtype=np.int64, chunks=(h5_chunk_rows,),
            compression="gzip", compression_opts=compression_rate,
        )
        offset = 0
        with tqdm(total=total_rows, desc="Writing raw HDF5",
                  unit="row", unit_scale=True) as progress:
            for x, y, ids in _numeric_csv_chunks(
                    paths, chunk_rows, workers, feature_columns, target_columns,
                    source_feature_columns=source_feature_columns,
                    feature_transform=feature_transform):
                stop = offset + len(y)
                x_dataset[offset:stop] = x
                y_dataset[offset:stop] = y
                id_dataset[offset:stop] = ids
                digest.update(np.ascontiguousarray(ids).tobytes())
                digest.update(np.ascontiguousarray(x).tobytes())
                digest.update(np.ascontiguousarray(y).tobytes())
                offset = stop
                progress.update(len(y))
        if offset != total_rows:
            raise RuntimeError(
                f"Row count changed: scanned {total_rows}, wrote {offset}"
            )
        handle.attrs["feature_cols"] = json.dumps(list(feature_columns))
        handle.attrs["target_cols"] = json.dumps(list(target_columns))
        if len(target_columns) == 1:
            handle.attrs["target_col"] = target_columns[0]
        handle.attrs["id_col"] = id_col
        handle.attrs["mode"] = mode
        handle.attrs["feature_representation"] = feature_representation
        handle.attrs["total_rows"] = total_rows
        handle.attrs["n_features"] = len(feature_columns)
        handle.attrs["n_targets"] = len(target_columns)
        handle.attrs["shuffled"] = False
        handle.attrs["pipeline_version"] = 3
        handle.attrs["raw_values"] = True
    return digest.hexdigest()


def _iter_train_features(h5_path: str, train_ids: Sequence[int],
                         chunk_rows: int) -> Iterable[np.ndarray]:
    selected = np.asarray(train_ids, dtype=np.int64)
    with h5py.File(h5_path, "r") as handle:
        for start in range(0, len(handle["ID"]), chunk_rows):
            stop = min(start + chunk_rows, len(handle["ID"]))
            ids = handle["ID"][start:stop]
            mask = np.isin(ids, selected)
            if np.any(mask):
                x = handle["X"][start:stop][mask]
                if not np.all(np.isfinite(x)):
                    raise ValueError("Training features contain NaN or infinite values")
                yield x


def fit_train_scaler(
        h5_path: str, manifest: Mapping[str, object], scaler_type: str,
        chunk_rows: int, power_max_fit_rows: int, random_seed: int, *,
        mode: str = "single", feature_columns: Sequence[str] = feature_cols,
        target_columns: Sequence[str] = (target_col,),
        representation_metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    train_details = manifest["splits"]["train"]
    train_ids = train_details["scenario_ids"]
    if not train_ids:
        raise ValueError("The train split is empty; a scaler cannot be fitted")
    scaler = get_scaler(scaler_type)
    observed_rows = 0
    fit_rows = 0
    sampling = "all_train_rows"
    expected_train_rows = int(train_details["n_rows"])
    if hasattr(scaler, "partial_fit"):
        with tqdm(total=expected_train_rows, desc="Fitting train scaler",
                  unit="row", unit_scale=True) as progress:
            for x in _iter_train_features(h5_path, train_ids, chunk_rows):
                scaler.partial_fit(x)
                observed_rows += len(x)
                progress.update(len(x))
        fit_rows = observed_rows
    else:
        if power_max_fit_rows <= 0:
            raise ValueError("--power-max-fit-rows must be positive")
        rng = np.random.default_rng(int(random_seed))
        sample = priorities = None
        with tqdm(total=expected_train_rows, desc="Sampling train scaler fit",
                  unit="row", unit_scale=True) as progress:
            for x in _iter_train_features(h5_path, train_ids, chunk_rows):
                observed_rows += len(x)
                progress.update(len(x))
                new_priorities = rng.random(len(x))
                candidates = x if sample is None else np.concatenate((sample, x), axis=0)
                candidate_priorities = (new_priorities if priorities is None
                                        else np.concatenate((priorities, new_priorities), axis=0))
                if len(candidates) > power_max_fit_rows:
                    keep = np.argpartition(candidate_priorities, power_max_fit_rows - 1)[:power_max_fit_rows]
                    sample, priorities = candidates[keep], candidate_priorities[keep]
                else:
                    sample, priorities = candidates, candidate_priorities
        if sample is None or len(sample) == 0:
            raise ValueError("No training rows were found while fitting the scaler")
        scaler.fit(sample)
        fit_rows = len(sample)
        sampling = "uniform_priority_sample" if observed_rows > fit_rows else "all_train_rows"
    if observed_rows != int(train_details["n_rows"]):
        raise ValueError(f"Train row mismatch: manifest={train_details['n_rows']}, observed={observed_rows}")
    metadata = {
        "scaler_type": type(scaler).__name__,
        "mode": mode,
        "feature_columns": list(feature_columns),
        "target_columns": list(target_columns),
        "fitted_split": "train", "source_manifest_sha256": manifest["manifest_sha256"],
        "source_dataset_sha256": manifest["dataset_identity"]["sha256"],
        "fitted_scenario_ids": sorted(int(value) for value in train_ids),
        "n_training_rows_observed": observed_rows, "n_fit_rows": fit_rows,
        "fit_sampling": sampling, "fit_random_seed": int(random_seed),
    }
    metadata.update(dict(representation_metadata or {}))
    return make_scaler_artifact(scaler, metadata)


def parse_proportions(value: str) -> dict[str, float]:
    result = {name: 0.0 for name in CORE_SPLITS}
    try:
        for item in value.split(","):
            name, separator, proportion = item.strip().partition("=")
            if not separator or name not in result:
                raise ValueError
            result[name] = float(proportion)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use train=...,validation=...,calibration=...,test=..."
        ) from exc
    if not np.isclose(sum(result.values()), 1.0):
        raise argparse.ArgumentTypeError("Split proportions must sum to 1")
    return result


def _file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _RawFeatureTransformer:
    def __init__(
            self, mode: str, config: FeatureRepresentationConfig,
            parameter_table: pd.DataFrame,
    ) -> None:
        self.mode = mode
        self.config = config
        self.parameter_table = parameter_table
        self.source_columns = list(
            get_data_schema(mode, "reparam", config).feature_columns
        )
        self.output_columns = list(
            get_data_schema(mode, "raw", config).feature_columns
        )
        self.tolerance = float(config.payload["reconstruction_tolerance"])
        self._max_error = {column: 0.0 for column in self.source_columns}
        self._rows_checked = 0
        self._lock = Lock()

    def __call__(self, frame: pd.DataFrame) -> np.ndarray:
        raw = reconstruct_raw_features(
            frame, self.mode, self.config, self.parameter_table,
        )
        reconstructed = reparameterize_raw_features(raw, self.mode, self.config)
        source = frame[self.source_columns].apply(
            pd.to_numeric, errors="raise"
        ).to_numpy(dtype=np.float64)
        difference = np.abs(
            reconstructed[self.source_columns].to_numpy(dtype=np.float64) - source
        )
        maxima = np.max(difference, axis=0) if len(difference) else np.zeros(
            len(self.source_columns), dtype=np.float64
        )
        maximum = float(np.max(maxima)) if len(maxima) else 0.0
        if maximum > self.tolerance:
            column = self.source_columns[int(np.argmax(maxima))]
            raise ValueError(
                "Raw-to-reparameterized reconstruction exceeds the configured "
                f"tolerance for {column!r}: {maximum} > {self.tolerance}"
            )
        with self._lock:
            self._rows_checked += len(frame)
            for column, value in zip(self.source_columns, maxima.tolist()):
                self._max_error[column] = max(self._max_error[column], float(value))
        return raw[self.output_columns].to_numpy(dtype=np.float64)

    def audit(self, expected_rows: int) -> dict[str, object]:
        if self._rows_checked < expected_rows:
            raise ValueError("Raw reconstruction audit did not inspect every source row")
        return {
            "method": self.config.payload["provenance"]["reconstruction_method"],
            "rows_checked_per_pass": int(expected_rows),
            "passes": int(self._rows_checked // expected_rows),
            "tolerance": self.tolerance,
            "maximum_absolute_error": max(self._max_error.values(), default=0.0),
            "maximum_absolute_error_by_reparam_feature": dict(self._max_error),
        }


def _manifest_reusing_assignments(
        source_path: str, row_counts: Mapping[int, int], schema,
        config: FeatureRepresentationConfig,
) -> dict[str, object]:
    source = load_manifest(source_path)
    source_schema = source.get("data_schema", {})
    if source_schema.get("mode") != schema.mode:
        raise ValueError("Reused manifest mode differs from the requested raw mode")
    if source_schema.get("feature_representation", "reparam") != "reparam":
        raise ValueError("Raw split assignments must come from a reparam manifest")
    source_ids = {
        int(value)
        for details in source["splits"].values()
        for value in details["scenario_ids"]
    }
    observed_ids = set(int(value) for value in row_counts)
    if observed_ids != source_ids:
        missing = sorted(source_ids.difference(observed_ids))[:10]
        extra = sorted(observed_ids.difference(source_ids))[:10]
        raise ValueError(
            "Reused manifest scenario IDs differ from the source dataset: "
            f"missing={missing}, extra={extra}"
        )
    splits: dict[str, dict[str, object]] = {}
    for name in CORE_SPLITS:
        scenario_ids = [int(value) for value in source["splits"][name]["scenario_ids"]]
        n_rows = int(sum(int(row_counts[value]) for value in scenario_ids))
        if n_rows != int(source["splits"][name]["n_rows"]):
            raise ValueError(
                f"Reused manifest row count differs for split {name!r}: "
                f"source={source['splits'][name]['n_rows']}, observed={n_rows}"
            )
        splits[name] = {
            "scenario_ids": scenario_ids,
            "n_scenarios": len(scenario_ids),
            "n_rows": n_rows,
        }
    return {
        "format": config.payload["provenance"]["derived_manifest_format"],
        "random_seed": int(source["random_seed"]),
        "split_proportions": dict(source["split_proportions"]),
        "n_scenarios_total": len(source_ids),
        "n_rows_total": int(sum(int(value) for value in row_counts.values())),
        "splits": splits,
        "data_schema": {
            "mode": schema.mode,
            "feature_representation": schema.feature_representation,
            "feature_columns": list(schema.feature_columns),
            "target_columns": list(schema.target_columns),
        },
        "split_assignment_source": {
            "path": os.path.abspath(source_path),
            "file_sha256": _file_sha256(source_path),
            "manifest_sha256": source["manifest_sha256"],
        },
    }


def build_dataset(
        pattern: str, h5_path: str, manifest_path: str, *,
        mode: str = "single", feature_representation: str = "reparam",
        feature_config_path: str | None = None,
        raw_parameter_table_path: str | None = None,
        reuse_manifest_path: str | None = None,
        scaler_type: str = "PowerTransformer",
        fit_scaler_path: str | None = None,
        load_scaler_path: str | None = None,
        proportions: Mapping[str, float] | None = None,
        all_rows_split: str | None = None,
        compression_rate: int = 5, random_seed: int = 42,
        csv_chunk_rows: int = 250_000,
        scaler_chunk_rows: int = 1_000_000,
        power_max_fit_rows: int = 1_000_000,
        workers: int = 1,
):
    representation = str(feature_representation).strip().lower()
    config = (
        load_feature_representation_config(feature_config_path)
        if feature_config_path else None
    )
    schema = get_data_schema(mode, representation, config)
    feature_columns = list(schema.feature_columns)
    target_columns = list(schema.target_columns)
    if bool(fit_scaler_path) == bool(load_scaler_path):
        raise ValueError("Choose exactly one of fit_scaler_path or load_scaler_path")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if reuse_manifest_path and os.path.abspath(reuse_manifest_path) == os.path.abspath(
        manifest_path
    ):
        raise ValueError("The derived raw manifest must not overwrite its source manifest")
    if representation == "raw":
        missing_inputs = [
            name for name, value in (
                ("feature_config_path", feature_config_path),
                ("raw_parameter_table_path", raw_parameter_table_path),
                ("reuse_manifest_path", reuse_manifest_path),
            ) if not value
        ]
        if missing_inputs:
            raise ValueError(f"Raw representation requires {missing_inputs}")
        if all_rows_split is not None:
            raise ValueError("Raw representation must reuse the approved four-role split")
        source_schema = get_data_schema(mode, "reparam", config)
        parameter_table = load_raw_parameter_table(raw_parameter_table_path, config)
        transformer = _RawFeatureTransformer(mode, config, parameter_table)
        source_feature_columns = list(source_schema.feature_columns)
    else:
        if raw_parameter_table_path or reuse_manifest_path:
            raise ValueError("Raw-only inputs were supplied for reparam data")
        transformer = None
        source_feature_columns = feature_columns
        parameter_table = None

    paths = sorted(glob.glob(pattern, recursive=True))
    if not paths:
        raise FileNotFoundError(f"No files found matching pattern: {pattern}")
    for path in (h5_path, manifest_path, fit_scaler_path):
        if path and os.path.exists(path):
            raise FileExistsError(f"Output already exists: {path}")
    print(f"Found {len(paths)} input CSV files")
    row_counts, total_rows = scan_csv_dataset(
        paths, csv_chunk_rows, workers, feature_columns=feature_columns,
        target_columns=target_columns,
        source_feature_columns=source_feature_columns,
        feature_transform=transformer,
    )
    if parameter_table is not None and set(parameter_table.index) != set(row_counts):
        missing = sorted(set(row_counts).difference(parameter_table.index))[:10]
        extra = sorted(set(parameter_table.index).difference(row_counts))[:10]
        raise ValueError(
            "Raw parameter-table scenario IDs differ from the source rows: "
            f"missing={missing}, extra={extra}"
        )
    if reuse_manifest_path:
        manifest = _manifest_reusing_assignments(
            reuse_manifest_path, row_counts, schema, config,
        )
        if int(manifest["random_seed"]) != int(random_seed):
            raise ValueError("Requested random seed differs from the reused manifest")
    else:
        if all_rows_split:
            split_proportions = {
                name: float(name == all_rows_split) for name in CORE_SPLITS
            }
        else:
            split_proportions = dict(proportions or {
                "train": 0.7, "validation": 0.1,
                "calibration": 0.1, "test": 0.1,
            })
        manifest = generate_split_manifest(
            list(row_counts), row_counts, split_proportions, random_seed,
        )
        manifest["data_schema"] = {
            "mode": schema.mode,
            "feature_representation": schema.feature_representation,
            "feature_columns": feature_columns,
            "target_columns": target_columns,
        }
    temporary_h5 = f"{h5_path}.incomplete"
    if os.path.exists(temporary_h5):
        raise FileExistsError(f"Incomplete temporary output exists: {temporary_h5}")
    dataset_sha256 = _write_raw_h5(
        paths, temporary_h5, total_rows, compression_rate, csv_chunk_rows,
        workers, mode=schema.mode, feature_columns=feature_columns,
        target_columns=target_columns, feature_representation=representation,
        source_feature_columns=source_feature_columns,
        feature_transform=transformer,
    )
    manifest["dataset_identity"] = {
        "sha256": dataset_sha256,
        "basis": (
            config.payload["provenance"]["dataset_identity_basis"]
            if config is not None else
            "ordered parsed ID, feature, and physical-target values"
        ),
        "n_input_files": len(paths),
    }
    if transformer is not None:
        manifest["representation_reconstruction"] = transformer.audit(total_rows)
        manifest["representation_inputs"] = {
            "feature_config": {
                "path": str(config.path),
                "sha256": config.file_sha256,
            },
            "raw_parameter_table": {
                "path": os.path.abspath(raw_parameter_table_path),
                "sha256": _file_sha256(raw_parameter_table_path),
            },
        }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    representation_metadata = {
        "feature_representation": representation,
    }
    if config is not None:
        representation_metadata["feature_representation_config_sha256"] = (
            config.file_sha256
        )
    if transformer is not None:
        representation_metadata.update({
            "raw_parameter_table_sha256": _file_sha256(raw_parameter_table_path),
            "split_assignment_source_manifest_sha256": manifest[
                "split_assignment_source"
            ]["manifest_sha256"],
        })
    if fit_scaler_path:
        artifact = fit_train_scaler(
            temporary_h5, manifest, scaler_type, scaler_chunk_rows,
            power_max_fit_rows, random_seed, mode=schema.mode,
            feature_columns=feature_columns, target_columns=target_columns,
            representation_metadata=representation_metadata,
        )
        save_scaler_artifact(artifact, fit_scaler_path)
    else:
        artifact = load_scaler_artifact(load_scaler_path)
        validate_scaler_artifact(artifact)
        metadata = artifact["metadata"]
        if metadata.get("feature_columns") != feature_columns:
            raise ValueError("Loaded scaler feature columns do not match this dataset")
        artifact_mode = metadata.get("mode")
        if artifact_mode is not None and artifact_mode != schema.mode:
            raise ValueError("Loaded scaler mode does not match this dataset")
        artifact_representation = metadata.get("feature_representation", "reparam")
        if artifact_representation != representation:
            raise ValueError("Loaded scaler feature representation does not match")
        fitted_ids = set(int(value) for value in metadata.get("fitted_scenario_ids", []))
        overlap = fitted_ids.intersection(row_counts)
        if all_rows_split != "train" and overlap:
            raise ValueError(
                f"Evaluation dataset overlaps scaler-fitting train IDs: {sorted(overlap)[:10]}"
            )
    manifest_json = json.dumps(manifest, sort_keys=True).encode("utf-8")
    with h5py.File(temporary_h5, "r+") as handle:
        handle.create_dataset(
            "split_manifest", data=np.frombuffer(manifest_json, dtype=np.uint8)
        )
        handle.create_dataset(
            "scaler", data=np.frombuffer(scaler_artifact_bytes(artifact), dtype=np.uint8)
        )
        if config is not None:
            config_json = json.dumps(config.payload, sort_keys=True).encode("utf-8")
            handle.create_dataset(
                "feature_representation_config",
                data=np.frombuffer(config_json, dtype=np.uint8),
            )
            handle.attrs["feature_representation_config_sha256"] = config.file_sha256
        handle.attrs["scaler_type"] = artifact["metadata"]["scaler_type"]
        handle.attrs["scaler_sha256"] = artifact["metadata"]["scaler_sha256"]
        handle.attrs["scaler_fit_split"] = artifact["metadata"]["fitted_split"]
        handle.attrs["scaler_source_manifest_sha256"] = artifact["metadata"][
            "source_manifest_sha256"
        ]
        handle.attrs["dataset_sha256"] = dataset_sha256
        handle.attrs["split_manifest_sha256"] = manifest["manifest_sha256"]
        if reuse_manifest_path:
            handle.attrs["split_assignment_source_manifest_sha256"] = manifest[
                "split_assignment_source"
            ]["manifest_sha256"]
    save_manifest(manifest, manifest_path)
    os.replace(temporary_h5, h5_path)
    print(f"Saved {representation} HDF5 dataset: {h5_path}")
    print(f"Saved scenario split manifest: {manifest_path}")
    print(f"Shared scaler SHA-256: {artifact['metadata']['scaler_sha256']}")
    return manifest, artifact


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", "-p", required=True, help="Recursive CSV glob")
    parser.add_argument("--output", "-o", required=True, help="Output HDF5 path")
    parser.add_argument("--mode", choices=MODES, default="single",
                        help="Dataset schema (default: single)")
    parser.add_argument(
        "--feature-representation", choices=FEATURE_REPRESENTATIONS,
        default="reparam", help="Input feature representation (default: reparam)",
    )
    parser.add_argument(
        "--feature-config", help="Versioned raw/reparameterized mapping JSON",
    )
    parser.add_argument(
        "--raw-parameter-table",
        help="Scenario-level generator parameter CSV required for raw inputs",
    )
    parser.add_argument("--manifest", help="Output JSON (default: OUTPUT.splits.json)")
    parser.add_argument(
        "--reuse-manifest",
        help="Approved source manifest whose scenario assignments must be reused",
    )
    scaler_mode = parser.add_mutually_exclusive_group(required=True)
    scaler_mode.add_argument("--fit-scaler", metavar="OUTPUT.pkl",
                             help="Fit only on train scenarios and save")
    scaler_mode.add_argument("--load-scaler", metavar="INPUT.pkl",
                             help="Load an existing train-fitted scaler")
    parser.add_argument("--scaler-type", "-s",
                        choices=("StandardScaler", "MinMaxScaler", "PowerTransformer"),
                        default="PowerTransformer")
    split_mode = parser.add_mutually_exclusive_group()
    split_mode.add_argument("--split-proportions", type=parse_proportions,
                            default=parse_proportions("train=.7,validation=.1,calibration=.1,test=.1"))
    split_mode.add_argument("--all-rows-split", choices=CORE_SPLITS,
                            help="Assign all scenarios to one evaluation split")
    parser.add_argument("--compression-rate", "-c", type=int, default=5, choices=range(1, 10))
    parser.add_argument("--random-seed", "--random_state", "-r", type=int, default=42)
    parser.add_argument("--csv-chunk-rows", type=int, default=250_000)
    parser.add_argument("--scaler-chunk-rows", type=int, default=1_000_000)
    parser.add_argument("--power-max-fit-rows", type=int, default=1_000_000,
                        help="Train-only uniform fit sample cap for PowerTransformer")
    parser.add_argument("--workers", "-w", type=_positive_int, default=1,
                        help="Parallel CSV reader workers (default: 1)")
    return parser


if __name__ == "__main__":
    args = _parser().parse_args()
    output = os.path.abspath(args.output)
    build_dataset(
        args.pattern, output, os.path.abspath(args.manifest or f"{output}.splits.json"),
        mode=args.mode,
        feature_representation=args.feature_representation,
        feature_config_path=(
            os.path.abspath(args.feature_config) if args.feature_config else None
        ),
        raw_parameter_table_path=(
            os.path.abspath(args.raw_parameter_table)
            if args.raw_parameter_table else None
        ),
        reuse_manifest_path=(
            os.path.abspath(args.reuse_manifest) if args.reuse_manifest else None
        ),
        scaler_type=args.scaler_type,
        fit_scaler_path=os.path.abspath(args.fit_scaler) if args.fit_scaler else None,
        load_scaler_path=os.path.abspath(args.load_scaler) if args.load_scaler else None,
        proportions=args.split_proportions, all_rows_split=args.all_rows_split,
        compression_rate=args.compression_rate, random_seed=args.random_seed,
        csv_chunk_rows=args.csv_chunk_rows, scaler_chunk_rows=args.scaler_chunk_rows,
        power_max_fit_rows=args.power_max_fit_rows, workers=args.workers,
    )
