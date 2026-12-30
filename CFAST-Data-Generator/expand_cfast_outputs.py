"""Expand CFAST time-temperature data for each simulation case.

Example:
    python expand_cfast_outputs.py --input_csv Input_parameter.csv -o cases/ --mode single --workers 6
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


####################
# Configuration
####################
BASE = Path(__file__).parent.resolve()
TIME_COL = "Time"
# Sensor columns selected from SENSGAST_1 to SENSGAST_66
TEMP_COL = [
    f"SENSGAST_{x + 13 * k}"
    for k in range(5)
    for x in (5, 8, 11, 12, 13)
] + ["SENSGAST_66"]

TIME_STEP = 30 * 1  # seconds for the deterministic selection
# Random sampling config (use one or the other; both None = no random extras)
RANDOM_SAMPLE_FRACTION = None  # e.g., 0.5 (50% of leftovers). Set to None to disable.
RANDOM_SEED = 42  # for reproducibility; set to None for truly random

SINGLE_OUTPUT_COLUMNS = [
    "ID",
    "Span",
    "Length/Span",
    "Height/Span",
    "rx",
    "ry",
    "FLD",
    "Opening factor",
    "Skylight factor",
    "ux1",
    "uy1",
    "ux2",
    "uy2",
    "uz",
    "Radiative fraction",
    "rsx",
    "rsy",
    "Time",
    "Temperature",
]

MULTI_OUTPUT_COLUMNS = [
    "ID",
    "Span",
    "Length/Span",
    "Height/Span",
    "rx",
    "ry",
    "FLD",
    "Opening factor",
    "Skylight factor",
    "ux1",
    "uy1",
    "ux2",
    "uy2",
    "uz",
    "Radiative fraction",
    "Time",
    "LLT",
    "ULT",
    "HGT",
]


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("worker count must be at least 1")
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Expand CFAST time-temperature data into a CSV file."
    )
    parser.add_argument(
        "--input_csv",
        "-i",
        type=str,
        required=True,
        help="Input CSV file with simulation parameters",
    )
    parser.add_argument(
        "--output_dir",
        "-o",
        type=str,
        required=True,
        help="Output directory for CFAST cases",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=positive_int,
        default=1,
        help="Number of cases to process in parallel (default: 1)",
    )
    parser.add_argument(
        "--mode",
        choices=("single", "multi"),
        default="single",
        help=(
            "Expansion mode: 'single' writes selected sensor temperatures; "
            "'multi' writes compartment LLT, ULT, and HGT values (default: single)"
        ),
    )
    return parser.parse_args()


def extract_device_ids_with_location(in_file, span, length):
    devices = {}
    pattern = (
        r"&DEVC\s+ID\s*=\s*'([^']+)'.*?"
        r"LOCATION\s*=\s*([+-]?\d*\.?\d+)\s*,\s*"
        r"([+-]?\d*\.?\d+)\s*,\s*"
        r"([+-]?\d*\.?\d+)"
    )

    with open(in_file, "r") as file:
        for line in file:
            match = re.search(pattern, line)
            if match:
                device_id = match.group(1)
                x, y, z = map(float, match.groups()[1:])
                x, y, z = (
                    round(x - span / 2, 2),
                    round(y - length / 2, 2),
                    round(z, 2),
                )
                devices[device_id] = (x, y, z)

    return devices


def process_case(case_index, row_data, output_dir, mode):
    """Expand one case and return an optional status message."""
    row = pd.Series(row_data)
    id_value = str(row["ID"]).strip()
    folder_name = f"{int(float(id_value))}"
    span_i = float(row["Span"])
    length_i = float(row["Length"])
    height_i = float(row["Height"])

    if 6 <= height_i <= 8:
        uz = float(row["Opening location (zo1)"]) - 1.5
    else:
        uz = float(row["Opening location (zo1)"]) - 2

    reparametrized_row = [
        row["ID"],
        row["Span"],
        round(length_i / span_i, 4),
        round(height_i / span_i, 4),
        round(float(row["Fire location (xo)"]) / (0.5 * span_i - 3), 4),
        round(float(row["Fire location (yo)"]) / (0.5 * length_i - 3), 4),
        row["Fire size (FLD)"],
        row["Opening factor"],
        row["Skylight"],
        round(float(row["Opening location (xo1)"] / (0.5 * span_i)), 4),
        round(float(row["Opening location (yo1)"] / (0.5 * length_i)), 4),
        round(float(row["Opening location (xo2)"] / (0.5 * span_i)), 4),
        round(float(row["Opening location (yo2)"] / (0.5 * length_i)), 4),
        round(uz, 2),
        row["Radiative fraction"],
    ]

    id_folder = BASE / output_dir / folder_name

    if mode == "multi":
        compartment_path = (
            id_folder / f"CFAST_Warehouse_ID_{folder_name}_compartments.csv"
        )
        output_csv_id = (
            id_folder / f"CFAST_Warehouse_ID_{folder_name}_expanded_for_columns.csv"
        )

        if not compartment_path.exists():
            raise FileNotFoundError(
                f"Compartment file not found: {compartment_path}. "
                f"Skipping ID={folder_name}."
            )

        comp_df = pd.read_csv(compartment_path)
        time_data = comp_df[TIME_COL].values[3:].astype(float)

        rewrite_message = None
        if output_csv_id.exists():
            df = pd.read_csv(output_csv_id)
            if not df.empty and df.values[-1, -4] == time_data[-1]:
                return (
                    f"Output file {output_csv_id.name} already exists. "
                    f"Skipping ID={folder_name}."
                )

            output_csv_id.unlink()
            rewrite_message = (
                f"Output file {output_csv_id.name} was incomplete and was "
                f"rewritten for ID={folder_name}."
            )

        rows_data = []
        leftover_data = []
        llt_data = comp_df["LLT_1"].values[3:].astype(float)
        ult_data = comp_df["ULT_1"].values[3:].astype(float)
        hgt_data = comp_df["HGT_1"].values[3:].astype(float)

        for time_value, llt_value, ult_value, hgt_value in zip(
            time_data, llt_data, ult_data, hgt_data
        ):
            values = (time_value, llt_value, ult_value, hgt_value)
            if time_value % TIME_STEP == 0 or time_value == time_data[-1]:
                rows_data.append(reparametrized_row + list(values))
            else:
                leftover_data.append(values)

        if RANDOM_SAMPLE_FRACTION is not None and leftover_data:
            n_leftover = len(leftover_data)
            n_samples = min(int(n_leftover * RANDOM_SAMPLE_FRACTION), n_leftover)
            if n_samples > 0:
                seed = None if RANDOM_SEED is None else [RANDOM_SEED, case_index]
                rng = np.random.default_rng(seed)
                sampled_indices = rng.choice(
                    n_leftover, size=n_samples, replace=False
                )
                for index in sampled_indices:
                    rows_data.append(
                        reparametrized_row + list(leftover_data[index])
                    )

        if rows_data:
            output_df = pd.DataFrame(rows_data, columns=MULTI_OUTPUT_COLUMNS)
            output_df.to_csv(output_csv_id, index=False)

        return rewrite_message

    devices_path = id_folder / f"CFAST_Warehouse_ID_{folder_name}_devices.csv"
    in_path = id_folder / f"CFAST_Warehouse_ID_{folder_name}.in"
    output_csv_id = (
        id_folder / f"CFAST_Warehouse_ID_{folder_name}_expanded_reparam.csv"
    )

    if not devices_path.exists():
        raise FileNotFoundError(
            f"Devices file not found: {devices_path}. Skipping ID={folder_name}."
        )

    if not in_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {in_path}. Skipping ID={folder_name}."
        )

    dev_df = pd.read_csv(devices_path)
    devices_locations = extract_device_ids_with_location(in_path, span_i, length_i)
    time_data = dev_df[TIME_COL].values[3:].astype(float)

    rewrite_message = None
    if output_csv_id.exists():
        df = pd.read_csv(output_csv_id)
        if not df.empty:
            time_check = df.values[-1, -2] == time_data[-1]
            sensor_x, sensor_y, _ = devices_locations[dev_df[TEMP_COL[-1]][1]]
            x_repar_check = round(sensor_x / (0.5 * span_i), 4)
            y_repar_check = round(sensor_y / (0.5 * length_i), 4)
            sensor_check = (
                df.values[-1, -4] == x_repar_check
                and df.values[-1, -3] == y_repar_check
            )
            if time_check and sensor_check:
                return (
                    f"Output file {output_csv_id.name} already exists. "
                    f"Skipping ID={folder_name}."
                )

        output_csv_id.unlink()
        rewrite_message = (
            f"Output file {output_csv_id.name} was incomplete and was rewritten "
            f"for ID={folder_name}."
        )

    rows_data = []
    leftover_data = []

    for col in TEMP_COL:
        temp_data = dev_df[col].values[3:].astype(float)
        temp_device_id = dev_df[col].values[1]

        if temp_device_id not in devices_locations:
            raise ValueError(
                f"Sensor ID {temp_device_id} location not found in input file. "
                f"Skipping ID={folder_name}."
            )

        x, y, _ = devices_locations[temp_device_id]
        x_repar = round(x / (0.5 * span_i), 4)
        y_repar = round(y / (0.5 * length_i), 4)

        for time_index in range(len(time_data)):
            time_value = time_data[time_index]
            temperature = temp_data[time_index]
            if time_value % TIME_STEP == 0 or time_value == time_data[-1]:
                rows_data.append(
                    reparametrized_row
                    + [x_repar, y_repar, time_value, temperature]
                )
            else:
                leftover_data.append(
                    (time_value, temperature, x_repar, y_repar)
                )

    if RANDOM_SAMPLE_FRACTION is not None and leftover_data:
        n_leftover = len(leftover_data)
        n_samples = min(int(n_leftover * RANDOM_SAMPLE_FRACTION), n_leftover)
        if n_samples > 0:
            seed = None if RANDOM_SEED is None else [RANDOM_SEED, case_index]
            rng = np.random.default_rng(seed)
            sampled_indices = rng.choice(n_leftover, size=n_samples, replace=False)
            for index in sampled_indices:
                time_value, temperature, x_repar, y_repar = leftover_data[index]
                rows_data.append(
                    reparametrized_row
                    + [x_repar, y_repar, time_value, temperature]
                )

    if rows_data:
        output_df = pd.DataFrame(rows_data, columns=SINGLE_OUTPUT_COLUMNS)
        output_df.to_csv(output_csv_id, index=False)

    return rewrite_message


def run_cases(params_df, output_dir, workers, mode):
    cases = [
        (case_index, row.to_dict(), output_dir, mode)
        for case_index, (_, row) in enumerate(params_df.iterrows())
    ]

    if workers == 1:
        for case in tqdm(cases, total=len(cases)):
            message = process_case(*case)
            if message:
                tqdm.write(message)
        return

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_case, *case): str(case[1]["ID"]).strip()
            for case in cases
        }
        for future in tqdm(as_completed(futures), total=len(futures)):
            case_id = futures[future]
            try:
                message = future.result()
            except Exception as exc:
                for pending_future in futures:
                    pending_future.cancel()
                raise RuntimeError(f"Failed processing ID={case_id}") from exc
            if message:
                tqdm.write(message)


def main():
    args = parse_args()
    input_params = BASE / args.input_csv
    params_df = pd.read_csv(input_params)
    run_cases(params_df, args.output_dir, args.workers, args.mode)
    print("Processing completed successfully")


if __name__ == "__main__":
    main()
