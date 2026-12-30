#!/usr/bin/env python3
"""Predict with a trained five-member ensemble and return calibrated intervals.

Usage:
    python predict_with_intervals.py \
        --ensemble-manifest <ensemble folder>/ensemble_manifest.json \
        --scaler <fitted PowerTransformer>.pkl \
        --calibration <calibration>.json \
        --input inputs.csv --output predictions.csv

The single-output or multi-output model is selected by the ensemble manifest.
The input CSV holds the model features in physical units, one row per scenario
and time step (and per sensor location for the single-output model).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_pipeline import load_scaler_artifact
from src.deep_ensemble import DeepEnsemble
from src.prediction_intervals import ConformalCalibration


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _manifest_sha256(ensemble: DeepEnsemble) -> str:
    """Return the manifest hash that a calibration file of this ensemble refers to.

    The released manifests had their storage paths replaced by placeholders and
    record the hash of the original file. A manifest written by a new training
    run is hashed directly, with LF line endings.
    """
    recorded = ensemble.manifest.get("source_ensemble_manifest_sha256")
    if recorded:
        return str(recorded)
    content = ensemble.manifest_path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def load_model(
    ensemble_manifest: str | Path,
    scaler_path: str | Path,
    calibration_path: str | Path,
    *,
    device: str = "cpu",
):
    """Load the ensemble, its transformer and its calibration, and check they match."""
    ensemble = DeepEnsemble(ensemble_manifest, device=device)
    preprocessing = ensemble.preprocessing_metadata
    feature_columns = list(preprocessing["feature_columns"])

    scaler_artifact = load_scaler_artifact(scaler_path)
    scaler_metadata = scaler_artifact["metadata"]
    if scaler_metadata["scaler_sha256"] != preprocessing["scaler_sha256"]:
        raise ValueError("The transformer is not the one the ensemble was trained with")
    if list(scaler_metadata["feature_columns"]) != feature_columns:
        raise ValueError("Transformer feature order differs from the ensemble")

    calibration = ConformalCalibration.load(calibration_path)
    if calibration.mode != ensemble.mode:
        raise ValueError("Calibration and ensemble belong to different models")
    if calibration.ensemble_manifest_sha256 != _manifest_sha256(ensemble):
        raise ValueError("Calibration was not computed for this ensemble")
    target_columns = list(calibration.target_columns)
    if len(target_columns) != ensemble.n_targets:
        raise ValueError("Calibration target count differs from the ensemble")
    return ensemble, scaler_artifact["scaler"], calibration, feature_columns, target_columns


def predict_frame(
    frame: pd.DataFrame,
    ensemble: DeepEnsemble,
    scaler,
    calibration: ConformalCalibration,
    feature_columns: list[str],
    target_columns: list[str],
    *,
    batch_rows: int,
) -> pd.DataFrame:
    """Return the ensemble prediction and both interval types in physical units."""
    missing = [name for name in feature_columns if name not in frame.columns]
    if missing:
        raise ValueError(f"Input CSV lacks model features: {missing}")
    raw = frame.loc[:, feature_columns].to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Input CSV contains non-finite feature values")

    preserved = ["ID"] if "ID" in frame.columns else []
    result = frame.loc[:, preserved].reset_index(drop=True).copy()
    if not preserved:
        result["row_index"] = np.arange(len(frame), dtype=np.int64)

    output_chunks: dict[str, list[np.ndarray]] = {}
    for start in range(0, len(frame), batch_rows):
        stop = min(start + batch_rows, len(frame))
        transformed = scaler.transform(raw[start:stop])
        prediction = ensemble.predict_batch(
            torch.as_tensor(transformed, dtype=torch.float32)
        )
        mean_log = prediction["ensemble_mean"].numpy()
        total_variance = prediction["total_variance"].numpy()
        pointwise = calibration.intervals(
            mean_log, total_variance, interval_type="pointwise"
        )
        simultaneous = calibration.intervals(
            mean_log, total_variance, interval_type="simultaneous"
        )
        for target_index, target_name in enumerate(target_columns):
            values = {
                f"{target_name}_mean": pointwise["mean_c"][:, target_index],
                f"{target_name}_pointwise_lower": pointwise["lower_c"][:, target_index],
                f"{target_name}_pointwise_upper": pointwise["upper_c"][:, target_index],
                f"{target_name}_simultaneous_lower": simultaneous["lower_c"][:, target_index],
                f"{target_name}_simultaneous_upper": simultaneous["upper_c"][:, target_index],
            }
            for name, array in values.items():
                output_chunks.setdefault(name, []).append(
                    np.asarray(array, dtype=np.float64)
                )
    for name, chunks in output_chunks.items():
        result[name] = np.concatenate(chunks) if chunks else np.empty(0)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict with a trained ensemble and return calibrated intervals"
    )
    parser.add_argument("--ensemble-manifest", required=True,
                        help="ensemble_manifest.json of the trained ensemble")
    parser.add_argument("--scaler", required=True,
                        help="Fitted PowerTransformer file (.pkl) of the same model")
    parser.add_argument("--calibration", required=True,
                        help="Conformal calibration file (.json) of the same model")
    parser.add_argument("--input", required=True, help="CSV with the model features")
    parser.add_argument("--output", required=True, help="CSV to write")
    parser.add_argument("--batch-rows", type=_positive_int, default=8192)
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device")
    return parser


def main() -> None:
    args = _parser().parse_args()
    ensemble, scaler, calibration, feature_columns, target_columns = load_model(
        args.ensemble_manifest, args.scaler, args.calibration, device=args.device
    )
    frame = pd.read_csv(args.input)
    output = predict_frame(
        frame, ensemble, scaler, calibration, feature_columns, target_columns,
        batch_rows=args.batch_rows,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
