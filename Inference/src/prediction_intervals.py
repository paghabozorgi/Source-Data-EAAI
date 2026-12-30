"""Scenario-aware split-conformal prediction intervals."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


CALIBRATION_FORMAT = "deep-ensemble-conformal-calibration-v1"


def finite_sample_level(alpha: float, n_exchangeable_units: int) -> float:
    """Return ceil((n + 1) * (1 - alpha)) / n, capped at one."""
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    if n_exchangeable_units <= 0:
        raise ValueError("At least one exchangeable unit is required")
    rank = math.ceil((n_exchangeable_units + 1) * (1.0 - alpha))
    return min(1.0, rank / n_exchangeable_units)


def _higher_quantile(values: np.ndarray, level: float) -> float:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Conformity scores must be non-empty and finite")
    return float(np.quantile(values, level, method="higher"))


def _scenario_balanced_higher_quantile(
    scores_by_scenario: Mapping[int, np.ndarray], level: float
) -> float:
    """Higher quantile giving every scenario the same total mass.

    This retains a pointwise (individual prediction) target while preventing
    scenarios with more rows from dominating calibration.
    """
    if not scores_by_scenario:
        raise ValueError("No calibration scenarios were supplied")
    values = []
    weights = []
    scenario_weight = 1.0 / len(scores_by_scenario)
    for scenario_id in sorted(scores_by_scenario):
        scenario_scores = np.asarray(
            scores_by_scenario[scenario_id], dtype=np.float64
        ).reshape(-1)
        if scenario_scores.size == 0 or not np.all(np.isfinite(scenario_scores)):
            raise ValueError(f"Invalid scores for scenario {scenario_id}")
        values.append(scenario_scores)
        weights.append(
            np.full(scenario_scores.size, scenario_weight / scenario_scores.size)
        )
    all_values = np.concatenate(values)
    all_weights = np.concatenate(weights)
    order = np.argsort(all_values, kind="mergesort")
    cumulative = np.cumsum(all_weights[order])
    index = min(int(np.searchsorted(cumulative, level, side="left")), len(order) - 1)
    return float(all_values[order[index]])


def scenario_ids_hash(scenario_ids: Iterable[int]) -> str:
    encoded = json.dumps(
        sorted({int(value) for value in scenario_ids}), separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ConformalCalibration:
    """Saved pointwise and complete-scenario conformal multipliers."""

    alpha: float
    pointwise_quantile: float
    simultaneous_quantile: float
    scale_floor: float
    calibration_scenario_count: int
    calibration_split_hash: str
    calibration_scenario_ids_hash: str
    mode: str | None = None
    target_columns: list[str] | None = None
    source_manifest_sha256: str | None = None
    ensemble_manifest_sha256: str | None = None
    provenance: dict[str, object] | None = None
    quantile_rule: str = "finite-sample higher"
    format: str = CALIBRATION_FORMAT

    def __post_init__(self) -> None:
        if self.format != CALIBRATION_FORMAT:
            raise ValueError("Unsupported calibration format")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be strictly between zero and one")
        if self.calibration_scenario_count <= 0:
            raise ValueError("calibration_scenario_count must be positive")
        for name in ("pointwise_quantile", "simultaneous_quantile", "scale_floor"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be non-negative and finite")
        if self.scale_floor == 0.0:
            raise ValueError("scale_floor must be positive")
        if self.simultaneous_quantile < self.pointwise_quantile:
            raise ValueError("simultaneous bands cannot be narrower than pointwise intervals")
        if self.mode is not None and self.mode not in {"single", "multi"}:
            raise ValueError("Unsupported calibration mode")
        if self.target_columns is not None and not self.target_columns:
            raise ValueError("target_columns cannot be empty")
        if (self.ensemble_manifest_sha256 is not None
                and not self.ensemble_manifest_sha256):
            raise ValueError("ensemble_manifest_sha256 cannot be empty")
        if self.provenance is not None and not isinstance(self.provenance, Mapping):
            raise ValueError("provenance must be an object")
        if not self.calibration_split_hash:
            raise ValueError("calibration_split_hash is required")

    def quantile(self, interval_type: str) -> float:
        if interval_type == "pointwise":
            return self.pointwise_quantile
        if interval_type in {"simultaneous", "scenario_simultaneous"}:
            return self.simultaneous_quantile
        raise ValueError("interval_type must be pointwise or simultaneous")

    def intervals(
        self,
        mean_log: np.ndarray,
        total_variance: np.ndarray,
        *,
        interval_type: str,
    ) -> dict[str, np.ndarray]:
        mean_log = np.asarray(mean_log, dtype=np.float64)
        total_variance = np.asarray(total_variance, dtype=np.float64)
        if mean_log.shape != total_variance.shape:
            raise ValueError("mean and total variance shapes differ")
        if not np.all(np.isfinite(mean_log)):
            raise ValueError("mean predictions must be finite")
        if not np.all(np.isfinite(total_variance)) or np.any(total_variance < 0):
            raise ValueError("total variance must be finite and non-negative")
        scale = np.maximum(np.sqrt(total_variance), self.scale_floor)
        half_width = self.quantile(interval_type) * scale
        lower_log = mean_log - half_width
        upper_log = mean_log + half_width
        # Transform bounds and center; variance is deliberately never exponentiated.
        return {
            "mean_log": mean_log,
            "lower_log": lower_log,
            "upper_log": upper_log,
            "mean_c": np.exp(mean_log),
            "lower_c": np.exp(lower_log),
            "upper_c": np.exp(upper_log),
        }

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["quantiles"] = {
            "pointwise": self.pointwise_quantile,
            "scenario_simultaneous": self.simultaneous_quantile,
        }
        payload["coverage_target"] = {
            "pointwise": "marginal individual sensor/time prediction",
            "scenario_simultaneous": "complete scenario history",
        }
        return payload

    def save(self, path: str | Path) -> None:
        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "ConformalCalibration":
        with Path(path).open(encoding="utf-8") as handle:
            payload = json.load(handle)
        payload.pop("quantiles", None)
        payload.pop("coverage_target", None)
        return cls(**payload)


class ScenarioConformalCalibrator:
    """Accumulate standardized residuals without retaining model predictions."""

    def __init__(self, *, alpha: float = 0.05, scale_floor: float = 1e-3):
        finite_sample_level(alpha, 1)
        if not np.isfinite(scale_floor) or scale_floor <= 0:
            raise ValueError("scale_floor must be positive and finite")
        self.alpha = float(alpha)
        self.scale_floor = float(scale_floor)
        self._scores: dict[int, list[np.ndarray]] = {}

    def update(
        self,
        scenario_ids: np.ndarray,
        targets_log: np.ndarray,
        mean_log: np.ndarray,
        total_variance: np.ndarray,
    ) -> None:
        ids = np.asarray(scenario_ids).reshape(-1)
        target = np.asarray(targets_log, dtype=np.float64).reshape(-1)
        mean = np.asarray(mean_log, dtype=np.float64).reshape(-1)
        variance = np.asarray(total_variance, dtype=np.float64).reshape(-1)
        if not (len(ids) == len(target) == len(mean) == len(variance)):
            raise ValueError("Calibration arrays have different lengths")
        if np.any(variance < 0) or not np.all(np.isfinite(variance)):
            raise ValueError("Total variance must be finite and non-negative")
        scores = np.abs(target - mean) / np.maximum(
            np.sqrt(variance), self.scale_floor
        )
        if not np.all(np.isfinite(scores)):
            raise ValueError("Conformity scores must be finite")
        for scenario_id in np.unique(ids):
            mask = ids == scenario_id
            self._scores.setdefault(int(scenario_id), []).append(scores[mask])

    def finalize(
        self, *, calibration_split_hash: str, mode: str | None = None,
        target_columns: list[str] | None = None,
        source_manifest_sha256: str | None = None,
        ensemble_manifest_sha256: str | None = None,
        provenance: dict[str, object] | None = None,
    ) -> ConformalCalibration:
        scores_by_scenario = {
            scenario_id: np.concatenate(chunks)
            for scenario_id, chunks in self._scores.items()
        }
        n_scenarios = len(scores_by_scenario)
        level = finite_sample_level(self.alpha, n_scenarios)
        pointwise = _scenario_balanced_higher_quantile(
            scores_by_scenario, level
        )
        maxima = np.asarray(
            [np.max(scores_by_scenario[key]) for key in sorted(scores_by_scenario)]
        )
        simultaneous = _higher_quantile(maxima, level)
        return ConformalCalibration(
            alpha=self.alpha,
            ensemble_manifest_sha256=ensemble_manifest_sha256,
            provenance=provenance,
            pointwise_quantile=pointwise,
            simultaneous_quantile=simultaneous,
            scale_floor=self.scale_floor,
            calibration_scenario_count=n_scenarios,
            calibration_split_hash=calibration_split_hash,
            calibration_scenario_ids_hash=scenario_ids_hash(scores_by_scenario),
            mode=mode,
            target_columns=target_columns,
            source_manifest_sha256=source_manifest_sha256,
        )


def assert_disjoint_scenario_ids(
    calibration_ids: Iterable[int], test_ids: Iterable[int]
) -> None:
    overlap = set(int(value) for value in calibration_ids).intersection(
        int(value) for value in test_ids
    )
    if overlap:
        raise ValueError(
            f"Calibration and test scenarios overlap: {sorted(overlap)[:10]}"
        )

