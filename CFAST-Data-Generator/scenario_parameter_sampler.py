"""CFAST parameter generation with optional RNG-neutral rejection diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


DEFAULT_CONFIG_PATH = Path(__file__).with_name("scenario_sampling_config.json")
EXPECTED_CONFIG_FORMAT = "sampling-diagnostics-config-v1"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_sampling_config(path=DEFAULT_CONFIG_PATH):
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("format") != EXPECTED_CONFIG_FORMAT:
        raise ValueError(
            f"Expected {EXPECTED_CONFIG_FORMAT!r}, found {config.get('format')!r}"
        )
    raw_columns = config.get("raw_columns")
    variables = config.get("primary_variables")
    if not isinstance(raw_columns, list) or not raw_columns:
        raise ValueError("sampling config raw_columns must be a non-empty list")
    if not isinstance(variables, list) or not variables:
        raise ValueError("sampling config primary_variables must be a non-empty list")
    configured = {entry.get("name") for entry in variables}
    id_column = config["dataset"]["id_column"]
    if configured != set(raw_columns) - {id_column}:
        raise ValueError("primary_variables must map every non-ID raw column exactly")
    return config


_DEFAULT_CONFIG = load_sampling_config()
columns = list(_DEFAULT_CONFIG["raw_columns"])


def _variable(config, name):
    for entry in config["primary_variables"]:
        if entry["name"] == name:
            return entry
    raise KeyError(f"No primary-variable specification for {name!r}")


def generate_random_value(min_val, max_val, precision, side=None, pose=None):
    """Draw uniformly from the inclusive decimal lattice used by the study."""
    del side, pose
    scale = 10**precision
    low = int(round(min_val * scale))
    high = int(round(max_val * scale))
    return np.random.randint(low, high + 1) / scale


def _draw(config, name):
    spec = _variable(config, name)
    return generate_random_value(
        spec["minimum"], spec["maximum"], spec["precision_decimal_places"]
    )


def compute_opening_width_and_area(
    span, length, height, opening_factor, opening_height
):
    """Compute both opening width and opening area."""
    total_area = 2 * ((span * length) + (length * height) + (span * height))
    opening_area = opening_factor * total_area / np.sqrt(opening_height)
    opening_width = opening_area / (2 * opening_height)
    return opening_width, opening_area


def is_valid_aspect_ratio(x1, x2, minimum, maximum):
    """Return whether x1/x2 lies within the inclusive configured bounds."""
    aspect_ratio = np.asarray(x1) / np.asarray(x2)
    result = (aspect_ratio >= minimum) & (aspect_ratio <= maximum)
    return bool(result) if result.ndim == 0 else result


def opening_width_is_achievable(span, opening_width, maximum_fraction):
    result = np.asarray(opening_width) <= np.asarray(span) * maximum_fraction
    return bool(result) if result.ndim == 0 else result


def fire_location_clearance_satisfied(
    span, length, fire_x, fire_y, clearance, tolerance
):
    return (
        abs(fire_x) <= span / 2 - clearance + tolerance
        and abs(fire_y) <= length / 2 - clearance + tolerance
    )


def opening_placement_is_feasible(
    code, length, span, opening_width, opening_x, opening_y, tolerance
):
    """Audit the wall code and along-wall bounds used by sample_opening_xy."""
    side = code[0]
    position = code[1:] if len(code) > 1 else ""
    offset = opening_width * 0.5
    if side in ("L", "R"):
        fixed_x = -span / 2 if side == "L" else span / 2
        if position == "1":
            lower, upper = -length / 2 + offset, -offset
        elif position == "2":
            lower, upper = offset, length / 2 - offset
        else:
            return False
        return (
            abs(opening_x - fixed_x) <= tolerance
            and lower - tolerance <= opening_y <= upper + tolerance
        )
    if side in ("F", "B") and not position:
        fixed_y = -length / 2 if side == "F" else length / 2
        lower, upper = -span / 2 + offset, span / 2 - offset
        return (
            abs(opening_y - fixed_y) <= tolerance
            and lower - tolerance <= opening_x <= upper + tolerance
        )
    return False


def sample_opening_xy(code, length, span, opening_width):
    if len(code) == 1:
        side, pos = code[0], None
    else:
        side, pos = code[0], code[1]
    a = b = None
    offset = opening_width * 0.5
    if pos == "1":
        a, b = -length / 2 + offset, -offset
    elif pos == "2":
        a, b = offset, length / 2 - offset
    if side in ("L", "R"):
        xo = -span / 2 if side == "L" else span / 2
        yo = generate_random_value(a, b, 2)
    else:
        yo = -length / 2 if side == "F" else length / 2
        a, b = -span / 2 + offset, span / 2 - offset
        xo = generate_random_value(a, b, 2)
    return xo, yo


def build_opening_location_schedule(num_rows, config, rng=None):
    """Build the historical shuffled schedule; rng=None preserves behaviour."""
    generator = config["generator"]
    combinations = list(
        itertools.combinations(
            generator["opening_wall_position_codes"],
            int(generator["openings_per_scenario"]),
        )
    )
    schedule = combinations * int(num_rows)
    (np.random.default_rng() if rng is None else rng).shuffle(schedule)
    return schedule


def _histogram_index(value, edges):
    array = np.asarray(edges, dtype=float)
    index = int(np.searchsorted(array, value, side="right") - 1)
    if value == array[-1]:
        index = len(array) - 2
    if index < 0 or index >= len(array) - 1:
        return None
    return index


class SamplingDiagnostics:
    """Online, RNG-neutral counters for one generator replay."""

    def __init__(self, config, *, seed, requested_rows):
        self.config = config
        self.seed = int(seed)
        self.requested_rows = int(requested_rows)
        self.proposals = 0
        self.accepted = 0
        self.exclusive_rejections = Counter()
        self.predicate_failures = Counter()
        self.audit_checks = Counter()
        self.audit_failures = Counter()
        conditional = config["diagnostics"]["conditional_acceptance_bins"]
        self.conditional = {
            name: {
                "edges": list(edges),
                "proposed": [0] * (len(edges) - 1),
                "accepted": [0] * (len(edges) - 1),
            }
            for name, edges in conditional.items()
        }
        distributions = config["diagnostics"]["replay_distribution_bins"]
        self.distributions = {
            name: {
                "edges": list(edges),
                "proposed": [0] * (len(edges) - 1),
                "accepted": [0] * (len(edges) - 1),
                "proposal_stage": (
                    "all_proposals"
                    if name == "Opening factor"
                    else "after_opening_width_feasibility"
                ),
            }
            for name, edges in distributions.items()
        }

    def record_proposal(self, values):
        self.proposals += 1
        for name, record in self.conditional.items():
            index = _histogram_index(float(values[name]), record["edges"])
            if index is not None:
                record["proposed"][index] += 1
        self.record_distribution("proposed", "Opening factor", values["Opening factor"])

    def record_distribution(self, scope, name, value):
        record = self.distributions[name]
        index = _histogram_index(float(value), record["edges"])
        if index is not None:
            record[scope][index] += 1

    def record_predicates(self, failures):
        self.predicate_failures.update(failures)

    def audit(self, name, passed):
        self.audit_checks[name] += 1
        if not passed:
            self.audit_failures[name] += 1

    def reject(self, reason):
        self.exclusive_rejections[reason] += 1

    def accept(self, values):
        self.accepted += 1
        for name, record in self.conditional.items():
            index = _histogram_index(float(values[name]), record["edges"])
            if index is not None:
                record["accepted"][index] += 1
        for name in self.distributions:
            self.record_distribution("accepted", name, values[name])

    def as_dict(self, *, adjusted_rows, config_path):
        rejected = self.proposals - self.accepted
        exclusive_total = int(sum(self.exclusive_rejections.values()))
        if rejected != exclusive_total:
            raise RuntimeError(
                "Exclusive rejection counters do not sum to proposals minus accepted: "
                f"{exclusive_total} != {rejected}"
            )
        conditional_rows = []
        for variable, record in self.conditional.items():
            for index, (lower, upper) in enumerate(
                zip(record["edges"][:-1], record["edges"][1:])
            ):
                proposed = int(record["proposed"][index])
                accepted = int(record["accepted"][index])
                conditional_rows.append(
                    {
                        "variable": variable,
                        "bin_index": index,
                        "bin_lower": lower,
                        "bin_upper": upper,
                        "interval_closure": (
                            "[lower, upper]"
                            if index == len(record["proposed"]) - 1
                            else "[lower, upper)"
                        ),
                        "proposals": proposed,
                        "accepted": accepted,
                        "rejected": proposed - accepted,
                        "acceptance_rate": (
                            accepted / proposed if proposed else None
                        ),
                    }
                )
        constraint_names = sorted(
            set(self.exclusive_rejections) | set(self.predicate_failures)
        )
        constraints = [
            {
                "name": name,
                "exclusive_rejections": int(self.exclusive_rejections[name]),
                "predicate_failures": int(self.predicate_failures[name]),
            }
            for name in constraint_names
        ]
        audits = [
            {
                "name": name,
                "checks": int(self.audit_checks[name]),
                "failures": int(self.audit_failures[name]),
                "enforcement": "conditional_sampling_not_rejection",
            }
            for name in sorted(self.audit_checks)
        ]
        return {
            "format": "sampling-rejection-diagnostics-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "replay_interpretation": "representative_not_exact_historical_stream",
            "replay_limitation": self.config["generator"]["study_replay"]["limitation"],
            "seed": self.seed,
            "requested_rows": self.requested_rows,
            "adjusted_rows": int(adjusted_rows),
            "total_proposals": self.proposals,
            "total_accepted": self.accepted,
            "total_rejected": rejected,
            "overall_acceptance_rate": self.accepted / self.proposals,
            "constraints": constraints,
            "conditional_acceptance": conditional_rows,
            "conditional_rules": audits,
            "distribution_histograms": self.distributions,
            "sampling_ranges_and_precisions": self.config["primary_variables"],
            "rng": {
                "proposal_random_seed": self.seed,
                "proposal_generator": "numpy.random.RandomState global stream",
                "opening_schedule_generator": (
                    "numpy.random.default_rng without a historical seed"
                ),
            },
            "provenance": {
                "inputs": {
                    str(Path(config_path).resolve()): _sha256(config_path),
                    str(Path(__file__).resolve()): _sha256(__file__),
                },
                "git": _git_provenance(Path(__file__).resolve().parent),
                "software_versions": _software_versions(),
            },
        }


def _row_key(row, data_columns):
    return tuple(row[name] for name in data_columns)


def generate_unique_rows(
    df,
    num_rows,
    *,
    config=None,
    diagnostics=None,
    opening_possible_locations=None,
    show_progress=True,
):
    """Generate unique rows while preserving the historical random-draw order."""
    config = _DEFAULT_CONFIG if config is None else config
    generator = config["generator"]
    id_column = config["dataset"]["id_column"]
    data_columns = [name for name in config["raw_columns"] if name != id_column]
    multiple = int(generator["accepted_rows_multiple"])
    adjusted_rows = int(num_rows) // multiple * multiple
    max_attempts = adjusted_rows * int(
        generator["maximum_attempts_per_requested_row"]
    )
    schedule = (
        build_opening_location_schedule(adjusted_rows, config)
        if opening_possible_locations is None
        else list(opening_possible_locations)
    )
    existing_ids = (
        set(df[id_column].astype(int).tolist()) if not df.empty else set()
    )
    required_ids = set(range(1, adjusted_rows + 1)) - existing_ids
    existing_records = df.to_dict("records") if not df.empty else []
    existing_keys = {_row_key(row, data_columns) for row in existing_records}
    new_records = []
    attempts_since_success = 0
    tolerance = float(generator["numeric_tolerance"])
    length_bounds = generator["length_to_span_bounds"]
    height_bounds = generator["height_to_span_bounds"]

    while required_ids:
        scenario_id = required_ids.pop()
        span = _draw(config, "Span")
        length = _draw(config, "Length")
        height = _draw(config, "Height")
        clearance = float(generator["fire_location_clearance_m"])
        fire_y_spec = _variable(config, "Fire location (yo)")
        fire_x_spec = _variable(config, "Fire location (xo)")
        fire_location_y = generate_random_value(
            -length / 2 + clearance,
            length / 2 - clearance,
            fire_y_spec["precision_decimal_places"],
        )
        fire_location_x = generate_random_value(
            -span / 2 + clearance,
            span / 2 - clearance,
            fire_x_spec["precision_decimal_places"],
        )
        fire_size = _draw(config, "Fire size (FLD)")
        opening_factor = _draw(config, "Opening factor")
        skylight = _draw(config, "Skylight")

        low_height = height <= float(generator["low_height_threshold_m"])
        vertical_bounds = (
            generator["low_height_opening_base_bounds_m"]
            if low_height
            else generator["high_height_opening_base_bounds_m"]
        )
        vertical_precision = _variable(config, "Opening location (zo1)")[
            "precision_decimal_places"
        ]
        opening_location_zo1 = opening_location_zo2 = generate_random_value(
            vertical_bounds[0], vertical_bounds[1], vertical_precision
        )
        opening_height = opening_location_zo1 * float(
            generator["opening_height_multiplier"]
        )
        opening_width, _ = compute_opening_width_and_area(
            span, length, height, opening_factor, opening_height
        )
        length_valid = is_valid_aspect_ratio(
            length, span, length_bounds[0], length_bounds[1]
        )
        height_valid = is_valid_aspect_ratio(
            height, span, height_bounds[0], height_bounds[1]
        )
        width_valid = opening_width_is_achievable(
            span,
            opening_width,
            float(generator["maximum_opening_width_span_fraction"]),
        )
        proposal_values = {
            "Span": span,
            "Opening factor": opening_factor,
            "Height/Span": height / span,
        }
        if diagnostics is not None:
            diagnostics.record_proposal(proposal_values)
            failures = []
            if not width_valid:
                failures.append("derived_opening_factor_achievability")
            if not length_valid:
                failures.append("geometry_length_to_span")
            if not height_valid:
                failures.append("geometry_height_to_span")
            diagnostics.record_predicates(failures)
            diagnostics.audit(
                "fire_location_clearance",
                fire_location_clearance_satisfied(
                    span,
                    length,
                    fire_location_x,
                    fire_location_y,
                    clearance,
                    tolerance,
                ),
            )
        if not width_valid:
            required_ids.add(scenario_id)
            if diagnostics is not None:
                diagnostics.reject("derived_opening_factor_achievability")
            continue

        code_1, code_2 = schedule[scenario_id]
        opening_location_xo1, opening_location_yo1 = sample_opening_xy(
            code_1, length, span, opening_width
        )
        opening_location_xo2, opening_location_yo2 = sample_opening_xy(
            code_2, length, span, opening_width
        )
        radiative_fraction = _draw(config, "Radiative fraction")
        ux1 = opening_location_xo1 / (0.5 * span)
        uy1 = opening_location_yo1 / (0.5 * length)
        ux2 = opening_location_xo2 / (0.5 * span)
        uy2 = opening_location_yo2 / (0.5 * length)
        if diagnostics is not None:
            for name, value in (
                ("ux1", ux1),
                ("uy1", uy1),
                ("ux2", ux2),
                ("uy2", uy2),
            ):
                diagnostics.record_distribution("proposed", name, value)
            diagnostics.audit(
                "opening_placement_feasibility",
                opening_placement_is_feasible(
                    code_1,
                    length,
                    span,
                    opening_width,
                    opening_location_xo1,
                    opening_location_yo1,
                    float(generator["opening_placement_tolerance_m"]),
                )
                and opening_placement_is_feasible(
                    code_2,
                    length,
                    span,
                    opening_width,
                    opening_location_xo2,
                    opening_location_yo2,
                    float(generator["opening_placement_tolerance_m"]),
                ),
            )
            diagnostics.audit("distinct_opening_wall_codes", code_1 != code_2)

        attempts_since_success += 1
        if attempts_since_success > max_attempts:
            if diagnostics is not None:
                diagnostics.reject("attempt_limit_reached")
            break
        if not length_valid:
            required_ids.add(scenario_id)
            if diagnostics is not None:
                diagnostics.reject("geometry_length_to_span")
            continue
        if not height_valid:
            required_ids.add(scenario_id)
            if diagnostics is not None:
                diagnostics.reject("geometry_height_to_span")
            continue
        attempts_since_success = 0

        row = {
            "Span": span,
            "Length": length,
            "Height": height,
            "Fire location (xo)": fire_location_x,
            "Fire location (yo)": fire_location_y,
            "Fire size (FLD)": fire_size,
            "Opening factor": opening_factor,
            "Skylight": skylight,
            "Opening location (xo1)": opening_location_xo1,
            "Opening location (yo1)": opening_location_yo1,
            "Opening location (zo1)": opening_location_zo1,
            "Opening location (xo2)": opening_location_xo2,
            "Opening location (yo2)": opening_location_yo2,
            "Opening location (zo2)": opening_location_zo2,
            "Radiative fraction": radiative_fraction,
        }
        key = _row_key(row, data_columns)
        if key in existing_keys:
            required_ids.add(scenario_id)
            if diagnostics is not None:
                diagnostics.record_predicates(["duplicate_parameter_row"])
                diagnostics.reject("duplicate_parameter_row")
            continue
        row[id_column] = scenario_id
        existing_keys.add(key)
        new_records.append(row)
        if diagnostics is not None:
            diagnostics.accept(
                {
                    **proposal_values,
                    "ux1": ux1,
                    "uy1": uy1,
                    "ux2": ux2,
                    "uy2": uy2,
                }
            )
        if show_progress:
            print(
                f"Generated {len(existing_records) + len(new_records)} / "
                f"{adjusted_rows} rows",
                end="\r",
            )

    return pd.DataFrame(
        existing_records + new_records, columns=config["raw_columns"]
    )


def _git_provenance(repository):
    def run(*args):
        completed = subprocess.run(
            ["git", "-C", str(repository), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _software_versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


def generate_csv(
    output_csv,
    new_rows,
    *,
    config,
    dry_run=False,
    diagnostics=None,
    opening_possible_locations=None,
    show_progress=True,
):
    """Generate parameters; a dry run never reads or writes the output CSV."""
    if dry_run:
        df = pd.DataFrame(columns=config["raw_columns"])
    elif os.path.exists(output_csv):
        df = pd.read_csv(output_csv)
    else:
        df = pd.DataFrame(columns=config["raw_columns"])
    result = generate_unique_rows(
        df,
        new_rows,
        config=config,
        diagnostics=diagnostics,
        opening_possible_locations=opening_possible_locations,
        show_progress=show_progress,
    )
    result.sort_values(by=config["dataset"]["id_column"], inplace=True)
    if not dry_run:
        result.to_csv(output_csv, index=False)
        print(f"Successfully generated {len(result)} rows and saved to {output_csv}")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate random CFAST input parameters"
    )
    parser.add_argument("--output", "-o", help="Output CSV file path")
    parser.add_argument("--seed", "-s", type=int, required=True)
    parser.add_argument("--rows", "-r", type=int, required=True)
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="File-driven sampling and diagnostics protocol",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate in memory without reading or writing a parameter CSV",
    )
    parser.add_argument(
        "--diagnostics-output",
        help="Write proposal and rejection diagnostics JSON",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.dry_run and not args.output:
        raise SystemExit("--output is required unless --dry-run is set")
    if args.rows < 1:
        raise SystemExit("--rows must be positive")
    config_path = Path(args.config).resolve()
    config = load_sampling_config(config_path)
    np.random.seed(args.seed)
    diagnostics = (
        SamplingDiagnostics(config, seed=args.seed, requested_rows=args.rows)
        if args.diagnostics_output
        else None
    )
    generate_csv(
        args.output,
        args.rows,
        config=config,
        dry_run=args.dry_run,
        diagnostics=diagnostics,
        show_progress=diagnostics is None,
    )
    if diagnostics is not None:
        multiple = int(config["generator"]["accepted_rows_multiple"])
        adjusted_rows = args.rows // multiple * multiple
        payload = diagnostics.as_dict(
            adjusted_rows=adjusted_rows, config_path=config_path
        )
        destination = Path(args.diagnostics_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"Saved sampling diagnostics to {destination}")
