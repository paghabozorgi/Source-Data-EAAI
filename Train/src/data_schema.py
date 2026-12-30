"""Canonical feature and target schemas and representation transformations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


MODES = ("single", "multi")
FEATURE_REPRESENTATIONS = ("reparam", "raw")

SINGLE_FEATURE_COLUMNS = (
    "Span", "Length/Span", "Height/Span", "rx", "ry", "FLD",
    "Opening factor", "Skylight factor", "ux1", "uy1", "ux2", "uy2",
    "uz", "Radiative fraction", "rsx", "rsy", "Time",
)
MULTI_FEATURE_COLUMNS = tuple(
    column for column in SINGLE_FEATURE_COLUMNS if column not in {"rsx", "rsy"}
)


@dataclass(frozen=True)
class DataSchema:
    mode: str
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    feature_representation: str = "reparam"


@dataclass(frozen=True)
class FeatureRepresentationConfig:
    path: Path
    file_sha256: str
    payload: Mapping[str, Any]


SCHEMAS = {
    "single": DataSchema("single", SINGLE_FEATURE_COLUMNS, ("Temperature",)),
    "multi": DataSchema("multi", MULTI_FEATURE_COLUMNS, ("LLT", "ULT", "HGT")),
}


def _decimal_correct_round(values: np.ndarray, decimals: int) -> np.ndarray:
    """Round like Python's builtin ``round()``, not ``numpy.round()``.

    ``numpy.round`` scales by ``10**decimals`` in float64 before rounding;
    that scaling step can itself introduce floating-point error that lands
    exactly on a new ``.5`` boundary the true value was not actually at,
    disagreeing with Python's correctly-rounded ``round()`` (which the
    original CFAST generator script uses). Scaling in ``longdouble``
    precision keeps that boundary error far below one part in 1e4-1e5,
    matching Python's semantics (verified against 200k random cases).
    """
    scale = np.longdouble(10) ** int(decimals)
    scaled = np.asarray(values, dtype=np.float64).astype(np.longdouble) * scale
    return (np.round(scaled).astype(np.float64) / float(scale))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_feature_representation_config(
        path: str | Path,
) -> FeatureRepresentationConfig:
    """Load and validate the file-driven raw/reparameterized feature mapping."""
    resolved = Path(path).resolve()
    with resolved.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError("Feature-representation config must be a JSON object")
    if payload.get("format") != "feature-representations-v1":
        raise ValueError("Unsupported feature-representation config format")
    if payload.get("default_representation") != "reparam":
        raise ValueError("The default feature representation must remain reparam")
    representations = payload.get("representations")
    if not isinstance(representations, Mapping) or set(representations) != set(
        FEATURE_REPRESENTATIONS
    ):
        raise ValueError("Feature config must define exactly reparam and raw")
    for representation in FEATURE_REPRESENTATIONS:
        mode_payload = representations[representation]
        if not isinstance(mode_payload, Mapping) or set(mode_payload) != set(MODES):
            raise ValueError(
                f"Representation {representation!r} must define exactly {list(MODES)}"
            )
        for mode in MODES:
            item = mode_payload[mode]
            features = item.get("feature_columns")
            targets = item.get("target_columns")
            if not isinstance(features, list) or not features or len(features) != len(set(features)):
                raise ValueError(
                    f"Feature columns for {representation}/{mode} must be unique"
                )
            if not isinstance(targets, list) or not targets or len(targets) != len(set(targets)):
                raise ValueError(
                    f"Target columns for {representation}/{mode} must be unique"
                )
            if tuple(targets) != SCHEMAS[mode].target_columns:
                raise ValueError(
                    f"Target columns for {representation}/{mode} differ from the canonical mode"
                )
            if representation == "reparam" and tuple(features) != SCHEMAS[mode].feature_columns:
                raise ValueError(
                    f"Configured reparam columns for {mode} differ from the canonical schema"
                )
            if representation == "raw" and len(features) != len(SCHEMAS[mode].feature_columns):
                raise ValueError(f"Raw and reparam input widths differ for {mode}")
    tolerance = float(payload.get("reconstruction_tolerance", float("nan")))
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Reconstruction tolerance must be finite and non-negative")
    raw_sources = payload.get("raw_from_sources")
    mappings = payload.get("raw_to_reparam")
    if not isinstance(raw_sources, Mapping) or not isinstance(mappings, list):
        raise ValueError("Feature config is missing raw mapping definitions")
    raw_union = {
        column
        for mode in MODES
        for column in representations["raw"][mode]["feature_columns"]
    }
    if set(raw_sources) != raw_union:
        raise ValueError("raw_from_sources does not exactly cover the raw schemas")
    for mode in MODES:
        mapped = [
            str(item.get("output"))
            for item in mappings
            if mode in item.get("modes", MODES)
        ]
        if mapped != representations["reparam"][mode]["feature_columns"]:
            raise ValueError(
                f"raw_to_reparam outputs do not match the {mode} reparam schema"
            )
    return FeatureRepresentationConfig(
        path=resolved,
        file_sha256=_sha256(resolved),
        payload=payload,
    )


def _coerce_config(
        config: FeatureRepresentationConfig | str | Path | None,
) -> FeatureRepresentationConfig | None:
    if config is None or isinstance(config, FeatureRepresentationConfig):
        return config
    return load_feature_representation_config(config)


def get_data_schema(
        mode: str = "single", feature_representation: str = "reparam",
        representation_config: FeatureRepresentationConfig | str | Path | None = None,
) -> DataSchema:
    """Return a validated mode and feature-representation schema."""
    normalized = str(mode).strip().lower()
    representation = str(feature_representation).strip().lower()
    if representation not in FEATURE_REPRESENTATIONS:
        raise ValueError(
            f"feature_representation must be one of {FEATURE_REPRESENTATIONS}, "
            f"found {feature_representation!r}"
        )
    config = _coerce_config(representation_config)
    if config is None:
        if representation != "reparam":
            raise ValueError("A feature-representation config is required for raw data")
        try:
            return SCHEMAS[normalized]
        except KeyError as exc:
            raise ValueError(f"mode must be one of {MODES}, found {mode!r}") from exc
    try:
        item = config.payload["representations"][representation][normalized]
    except KeyError as exc:
        raise ValueError(f"mode must be one of {MODES}, found {mode!r}") from exc
    return DataSchema(
        normalized,
        tuple(str(value) for value in item["feature_columns"]),
        tuple(str(value) for value in item["target_columns"]),
        representation,
    )


def infer_mode(
        feature_columns, target_columns, *, feature_representation: str = "reparam",
        representation_config: FeatureRepresentationConfig | str | Path | None = None,
) -> str:
    """Infer a mode from stored feature/target columns."""
    features = tuple(str(value) for value in feature_columns)
    targets = tuple(str(value) for value in target_columns)
    matches = [
        name for name in MODES
        for schema in [get_data_schema(
            name, feature_representation, representation_config,
        )]
        if features == schema.feature_columns and targets == schema.target_columns
    ]
    if len(matches) != 1:
        raise ValueError(
            "HDF5 feature/target columns do not match a supported single or multi schema"
        )
    return matches[0]


def load_raw_parameter_table(
        path: str | Path, config: FeatureRepresentationConfig,
) -> pd.DataFrame:
    """Load one finite, unique parameter record per scenario ID."""
    id_column = str(config.payload["parameter_id_column"])
    required = {
        str(spec["column"])
        for spec in config.payload["raw_from_sources"].values()
        if spec.get("source") == "parameter"
    }
    required.update(
        str(spec["parameter_column"])
        for spec in config.payload["raw_from_sources"].values()
        if spec.get("source") == "row_scaled_by_parameter"
    )
    columns = sorted(required)
    frame = pd.read_csv(path, usecols=[id_column, *columns])
    ids_float = pd.to_numeric(frame[id_column], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(ids_float)) or not np.all(ids_float == np.floor(ids_float)):
        raise ValueError("Raw parameter-table IDs must be finite integers")
    ids = ids_float.astype(np.int64)
    if len(ids) != len(set(ids.tolist())):
        raise ValueError("Raw parameter table contains duplicate scenario IDs")
    numeric = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.all(np.isfinite(numeric.to_numpy(dtype=np.float64))):
        raise ValueError("Raw parameter table contains non-finite values")
    numeric.index = ids
    numeric.index.name = id_column
    return numeric


def reconstruct_raw_features(
        frame: pd.DataFrame, mode: str, config: FeatureRepresentationConfig,
        parameter_table: pd.DataFrame,
) -> pd.DataFrame:
    """Reconstruct generator inputs from reparameterized rows and scenario data."""
    raw_schema = get_data_schema(mode, "raw", config)
    source_schema = get_data_schema(mode, "reparam", config)
    id_column = str(config.payload["parameter_id_column"])
    missing = set((id_column, *source_schema.feature_columns)).difference(frame.columns)
    if missing:
        raise ValueError(f"Reparameterized source rows are missing {sorted(missing)}")
    ids_float = pd.to_numeric(frame[id_column], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(ids_float)) or not np.all(ids_float == np.floor(ids_float)):
        raise ValueError("Source-row IDs must be finite integers")
    ids = ids_float.astype(np.int64)
    missing_ids = sorted(set(ids.tolist()).difference(parameter_table.index))
    if missing_ids:
        raise ValueError(f"Raw parameter table is missing scenario IDs {missing_ids[:10]}")
    parameters = parameter_table.loc[ids]
    output: dict[str, np.ndarray] = {}
    for column in raw_schema.feature_columns:
        specification = config.payload["raw_from_sources"][column]
        source = specification["source"]
        if source == "parameter":
            values = parameters[str(specification["column"])].to_numpy(dtype=np.float64)
        elif source == "row":
            values = pd.to_numeric(
                frame[str(specification["column"])], errors="raise"
            ).to_numpy(dtype=np.float64)
        elif source == "row_scaled_by_parameter":
            row_values = pd.to_numeric(
                frame[str(specification["row_column"])], errors="raise"
            ).to_numpy(dtype=np.float64)
            parameter_values = parameters[
                str(specification["parameter_column"])
            ].to_numpy(dtype=np.float64)
            values = row_values * parameter_values * float(specification["factor"])
        else:
            raise ValueError(f"Unsupported raw reconstruction source {source!r}")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Raw reconstruction produced non-finite {column!r}")
        output[column] = values
    return pd.DataFrame(output, index=frame.index)


def reparameterize_raw_features(
        raw_frame: pd.DataFrame, mode: str,
        config: FeatureRepresentationConfig,
) -> pd.DataFrame:
    """Apply the configured generator mapping to raw physical input features."""
    raw_schema = get_data_schema(mode, "raw", config)
    reparam_schema = get_data_schema(mode, "reparam", config)
    missing = set(raw_schema.feature_columns).difference(raw_frame.columns)
    if missing:
        raise ValueError(f"Raw feature rows are missing {sorted(missing)}")
    raw = {
        column: pd.to_numeric(raw_frame[column], errors="raise").to_numpy(dtype=np.float64)
        for column in raw_schema.feature_columns
    }
    output: dict[str, np.ndarray] = {}
    for specification in config.payload["raw_to_reparam"]:
        if mode not in specification.get("modes", MODES):
            continue
        operation = specification["operation"]
        if operation == "identity":
            values = raw[str(specification["input"])]
        elif operation == "ratio":
            values = raw[str(specification["numerator"])] / raw[
                str(specification["denominator"])
            ]
        elif operation == "ratio_scaled_denominator":
            denominator = (
                raw[str(specification["denominator"])]
                * float(specification["denominator_factor"])
            )
            values = raw[str(specification["numerator"])] / denominator
        elif operation == "ratio_affine_denominator":
            denominator = (
                raw[str(specification["denominator"])]
                * float(specification["denominator_factor"])
                + float(specification["denominator_offset"])
            )
            values = raw[str(specification["numerator"])] / denominator
        elif operation == "subtract_conditional":
            condition = raw[str(specification["condition_column"])]
            inside = (
                (condition >= float(specification["condition_minimum"]))
                & (condition <= float(specification["condition_maximum"]))
            )
            offsets = np.where(
                inside,
                float(specification["inside_offset"]),
                float(specification["outside_offset"]),
            )
            values = raw[str(specification["input"])] - offsets
        else:
            raise ValueError(f"Unsupported reparameterization operation {operation!r}")
        if "round_decimals" in specification:
            values = _decimal_correct_round(values, int(specification["round_decimals"]))
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Reparameterization produced non-finite {specification['output']!r}"
            )
        output[str(specification["output"])] = values
    result = pd.DataFrame(output, index=raw_frame.index)
    if tuple(result.columns) != reparam_schema.feature_columns:
        raise ValueError("Reparameterized output columns differ from the configured schema")
    return result
