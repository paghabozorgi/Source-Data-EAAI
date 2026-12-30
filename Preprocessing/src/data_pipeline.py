"""Scenario splits and shared-scaler provenance for the HDF5 pipeline."""

from __future__ import annotations

import hashlib
import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


CORE_SPLITS = ("train", "validation", "calibration", "test")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Return a stable digest, excluding a previously stored digest field."""
    payload = dict(manifest)
    payload.pop("manifest_sha256", None)
    return hashlib.sha256(_json_bytes(payload)).hexdigest()


def validate_split_manifest(manifest: Mapping[str, Any]) -> None:
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping) or not splits:
        raise ValueError("Split manifest must contain a non-empty 'splits' mapping")
    if set(splits) != set(CORE_SPLITS):
        raise ValueError(
            f"Split manifest must contain exactly {list(CORE_SPLITS)}"
        )

    id_sets: dict[str, set[int]] = {}
    for name, details in splits.items():
        if not isinstance(details, Mapping) or "scenario_ids" not in details:
            raise ValueError(f"Split {name!r} is missing scenario_ids")
        ids = [int(value) for value in details["scenario_ids"]]
        if ids != sorted(ids):
            raise ValueError(f"Scenario IDs in split {name!r} must be sorted")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Split {name!r} contains duplicate scenario IDs")
        if int(details.get("n_scenarios", len(ids))) != len(ids):
            raise ValueError(f"Split {name!r} has an incorrect n_scenarios value")
        id_sets[name] = set(ids)

    names = list(id_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = id_sets[left].intersection(id_sets[right])
            if overlap:
                preview = sorted(overlap)[:10]
                raise ValueError(
                    f"Scenario leakage between {left!r} and {right!r}: {preview}"
                )

    expected_digest = manifest.get("manifest_sha256")
    if expected_digest and expected_digest != manifest_digest(manifest):
        raise ValueError("Split manifest SHA-256 does not match its contents")


def generate_split_manifest(
    scenario_ids: Sequence[int],
    row_counts: Mapping[int, int],
    proportions: Mapping[str, float],
    random_seed: int,
    *,
    dataset_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Allocate complete scenarios deterministically and report scenario/row counts."""
    unique_ids = sorted({int(value) for value in scenario_ids})
    if not unique_ids:
        raise ValueError("Cannot split a dataset with no scenario IDs")

    unknown = set(proportions).difference(CORE_SPLITS)
    if unknown:
        raise ValueError(f"Unknown split names: {sorted(unknown)}")
    complete_proportions = {name: float(proportions.get(name, 0.0)) for name in CORE_SPLITS}
    if any(value < 0 for value in complete_proportions.values()):
        raise ValueError("Split proportions cannot be negative")
    if not np.isclose(sum(complete_proportions.values()), 1.0):
        raise ValueError("Train/validation/calibration/test proportions must sum to 1")

    allocatable = np.asarray(unique_ids, dtype=np.int64)
    rng = np.random.default_rng(int(random_seed))
    allocated_order = rng.permutation(allocatable).tolist()

    raw_counts = {
        name: complete_proportions[name] * len(allocated_order) for name in CORE_SPLITS
    }
    counts = {name: int(np.floor(raw_counts[name])) for name in CORE_SPLITS}
    remainder = len(allocated_order) - sum(counts.values())
    remainder_order = sorted(
        CORE_SPLITS,
        key=lambda name: (-(raw_counts[name] - counts[name]), CORE_SPLITS.index(name)),
    )
    for name in remainder_order[:remainder]:
        counts[name] += 1

    split_ids: dict[str, list[int]] = {}
    start = 0
    for name in CORE_SPLITS:
        stop = start + counts[name]
        split_ids[name] = sorted(int(value) for value in allocated_order[start:stop])
        start = stop

    splits: dict[str, dict[str, Any]] = {}
    for name, ids in split_ids.items():
        splits[name] = {
            "scenario_ids": ids,
            "n_scenarios": len(ids),
            "n_rows": int(sum(int(row_counts[value]) for value in ids)),
        }

    manifest: dict[str, Any] = {
        "random_seed": int(random_seed),
        "split_proportions": complete_proportions,
        "dataset_identity": dict(dataset_identity or {}),
        "n_scenarios_total": len(unique_ids),
        "n_rows_total": int(sum(int(row_counts[value]) for value in unique_ids)),
        "splits": splits,
    }
    manifest["manifest_sha256"] = manifest_digest(manifest)
    validate_split_manifest(manifest)
    return manifest


def save_manifest(manifest: Mapping[str, Any], path: str | Path) -> None:
    validate_split_manifest(manifest)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    validate_split_manifest(manifest)
    return manifest


def _canonical_state(value: Any, active_ids: set[int] | None = None) -> Any:
    """Convert estimator state into deterministic, JSON-safe content."""
    if active_ids is None:
        active_ids = set()
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return {"float_hex": value.hex()}
    if isinstance(value, np.generic):
        return {
            "numpy_scalar": value.dtype.str,
            "value": _canonical_state(value.item(), active_ids),
        }
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        content = (
            _canonical_state(array.tolist(), active_ids)
            if array.dtype.hasobject
            else hashlib.sha256(array.tobytes(order="C")).hexdigest()
        )
        return {
            "ndarray": {
                "dtype": array.dtype.str,
                "shape": list(array.shape),
                "content": content,
            }
        }
    if isinstance(value, bytes):
        return {"bytes_sha256": hashlib.sha256(value).hexdigest(), "length": len(value)}

    object_id = id(value)
    if object_id in active_ids:
        raise ValueError("Scaler state contains a reference cycle and cannot be fingerprinted")
    active_ids.add(object_id)
    try:
        if isinstance(value, Mapping):
            entries = [
                (_canonical_state(key, active_ids), _canonical_state(item, active_ids))
                for key, item in value.items()
            ]
            entries.sort(
                key=lambda pair: json.dumps(
                    pair[0], sort_keys=True, separators=(",", ":")
                )
            )
            return {"mapping": entries}
        if isinstance(value, (list, tuple)):
            return {
                "sequence_type": type(value).__name__,
                "items": [_canonical_state(item, active_ids) for item in value],
            }
        if isinstance(value, (set, frozenset)):
            items = [_canonical_state(item, active_ids) for item in value]
            items.sort(
                key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))
            )
            return {"set_type": type(value).__name__, "items": items}
        if hasattr(value, "__dict__"):
            return {
                "class": f"{type(value).__module__}.{type(value).__qualname__}",
                "state": _canonical_state(vars(value), active_ids),
            }
    finally:
        active_ids.remove(object_id)
    raise TypeError(f"Unsupported scaler state value: {type(value)!r}")


def scaler_fingerprint(scaler: Any) -> str:
    return hashlib.sha256(_json_bytes(_canonical_state(scaler))).hexdigest()


def make_scaler_artifact(scaler: Any, metadata: Mapping[str, Any]) -> dict[str, Any]:
    result = {"scaler": scaler, "metadata": dict(metadata)}
    result["metadata"]["scaler_sha256"] = scaler_fingerprint(scaler)
    validate_scaler_artifact(result)
    return result


def validate_scaler_artifact(artifact: Mapping[str, Any]) -> None:
    if "scaler" not in artifact or "metadata" not in artifact:
        raise ValueError("Invalid shared scaler artifact")
    metadata = artifact["metadata"]
    if metadata.get("fitted_split") != "train":
        raise ValueError("Scaler provenance is invalid: scaler must be fitted on the train split")
    expected = metadata.get("scaler_sha256")
    actual = scaler_fingerprint(artifact["scaler"])
    if not expected or expected != actual:
        raise ValueError("Scaler SHA-256 does not match the fitted scaler state")


def _normalize_loaded_scaler_artifact(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Remove obsolete format markers while retaining old scaler provenance."""
    result = dict(artifact)
    metadata = dict(artifact.get("metadata", {}))
    old_version = result.pop("schema_version", None)
    old_algorithm = metadata.pop("scaler_fingerprint_algorithm", None)

    if old_version == 1 and old_algorithm is None:
        legacy_fingerprint = metadata.get("scaler_sha256")
        if not legacy_fingerprint:
            raise ValueError("Legacy scaler artifact has no SHA-256 fingerprint")
        metadata["legacy_pickle_sha256"] = legacy_fingerprint
        metadata["scaler_sha256"] = scaler_fingerprint(artifact["scaler"])
        warnings.warn(
            "The old scaler used an unstable pickle-byte fingerprint. It has been "
            "replaced in memory with a canonical fitted-state fingerprint; regenerating "
            "the HDF5 file is not required.",
            RuntimeWarning,
            stacklevel=2,
        )
    elif old_version == 2 and old_algorithm == "canonical-scaler-state-v1":
        pass
    elif old_version is not None or old_algorithm is not None:
        raise ValueError("Unsupported versioned scaler artifact")

    result["metadata"] = metadata
    validate_scaler_artifact(result)
    return result


def scaler_artifact_bytes(artifact: Mapping[str, Any]) -> bytes:
    validate_scaler_artifact(artifact)
    return pickle.dumps(dict(artifact), protocol=pickle.HIGHEST_PROTOCOL)


def scaler_artifact_from_bytes(data: bytes) -> dict[str, Any]:
    artifact = pickle.loads(data)
    if not isinstance(artifact, Mapping):
        raise ValueError("The scaler file is a legacy bare scaler, not a provenance artifact")
    return _normalize_loaded_scaler_artifact(artifact)


def save_scaler_artifact(artifact: Mapping[str, Any], path: str | Path) -> None:
    with Path(path).open("wb") as handle:
        handle.write(scaler_artifact_bytes(artifact))


def load_scaler_artifact(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return scaler_artifact_from_bytes(handle.read())
