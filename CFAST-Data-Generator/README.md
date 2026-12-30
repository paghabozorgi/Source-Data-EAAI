# CFAST data generator

These scripts produce the fire-scenario data used to train the surrogate models.
They run in three steps:

1. Sample a table of scenario parameters (one row per warehouse fire scenario).
2. Write a CFAST input file for each scenario and run CFAST on it.
3. Turn the CFAST outputs into one training CSV per scenario.

| File | Step | Purpose |
|---|---|---|
| `generate_scenario_parameters.py` | 1 | Command-line entry point for the sampler |
| `scenario_parameter_sampler.py` | 1 | Sampling logic, imported by the entry point |
| `scenario_sampling_config.json` | 1 | Parameter ranges, precisions and geometric constraints |
| `run_cfast_simulations.py` | 2 | Writes the CFAST input files and runs CFAST |
| `expand_cfast_outputs.py` | 3 | Converts CFAST outputs into training CSVs |

## Requirements

- Python 3 with `numpy`, `pandas`, `tqdm`, `matplotlib`, `psutil`, `openpyxl` and `py7zr`:

  ```bash
  pip install numpy pandas tqdm matplotlib psutil openpyxl py7zr
  ```

- CFAST 7.7.0, needed for step 2 only. It is not distributed here. Download it
  from NIST: <https://pages.nist.gov/cfast/downloads.html> (older releases are at
  <https://github.com/firemodels/cfast/releases>).

Run every command from inside this folder. Step 2 resolves paths against the
current directory and step 3 resolves them against the folder that holds the
script, so the two only agree when you run from here. Absolute paths also work.

## Step 1: sample the scenario parameters

```bash
python generate_scenario_parameters.py --output Input_parameter.csv --rows 16500 --seed 42
```

| Option | Meaning |
|---|---|
| `--output`, `-o` | CSV file to write. Required unless `--dry-run` is set. |
| `--rows`, `-r` | Total number of scenarios in the table. Rounded down to a multiple of 15. |
| `--seed`, `-s` | Seed for the random draws. |
| `--config` | Sampling configuration. Defaults to `scenario_sampling_config.json`. |
| `--dry-run` | Sample in memory without reading or writing the CSV. |
| `--diagnostics-output` | Also write a JSON report of proposals and rejections. |

The output has an `ID` column (1 to N) followed by 15 parameters:

| Column | Range | Unit |
|---|---|---|
| `Span` | 20 to 60 | m |
| `Length` | 40 to 300 | m |
| `Height` | 6 to 18 | m |
| `Fire location (xo)`, `Fire location (yo)` | at least 3 m from every wall | m |
| `Fire size (FLD)` | 1755 to 7020 | MJ/m² |
| `Opening factor` | 0.01 to 0.04 | m^(1/2) |
| `Skylight` | 0 to 0.04 | dimensionless |
| `Opening location (xo1)`, `(yo1)`, `(xo2)`, `(yo2)` | on two different wall positions | m |
| `Opening location (zo1)`, `(zo2)` | 1.5 to 3.0, equal to each other | m |
| `Radiative fraction` | 0.25 to 0.40 | dimensionless |

Coordinates are measured from the centre of the floor plan. A draw is rejected
and redrawn when Length/Span falls outside 2 to 6, when Height/Span falls outside
0.15 to 0.30, or when the opening width implied by the opening factor exceeds 20%
of the span. All of these limits are set in `scenario_sampling_config.json`.

Two things to know:

- **Existing files are extended, not overwritten.** If the output CSV already
  exists, its rows are kept and only the missing IDs up to `--rows` are added.
- **The same seed does not reproduce the same table.** The assignment of openings
  to walls is shuffled with an unseeded random generator. A new run gives a table
  drawn from the same distribution, not the same rows. To reproduce the published
  dataset, use the released 16,500-scenario parameter table instead of sampling a
  new one.

## Step 2: write the CFAST input files and run CFAST

Before the first run, set the path to your CFAST executable. It is written in
`run_cfast_simulations.py` inside the function `run_single_simulation`:

```python
['C:/Program Files/firemodels/cfast7/cfast', input_path, '-f', '-n'],
```

The default is the standard Windows install location. The `CFAST_EXECUTABLE`
constant near the top of the file is not used by the run, so changing it alone
has no effect.

```bash
python run_cfast_simulations.py --input_csv Input_parameter.csv --output_dir cases
```

| Option | Meaning |
|---|---|
| `--input_csv`, `-i` | Scenario parameter table from step 1 |
| `--output_dir`, `-o` | Folder that receives one subfolder per scenario |

For each scenario the script creates `cases/<n>/` containing:

- `CFAST_Warehouse_ID_<n>.in`: the CFAST input file
- `CFAST_Warehouse_ID_<n>_compartments.csv`: lower-layer temperature, upper-layer
  temperature and layer height over time
- `CFAST_Warehouse_ID_<n>_devices.csv`: gas temperature at each sensor over time
- `CFAST_Warehouse_ID_<n>.log` and the other standard CFAST output files
- `MAIN_RESULTS_CFAST_Warehouse_ID_<n>.png` and `.txt`: a summary plot and table
- `CFAST_Warehouse_ID_<n>.7z`: the CFAST slice files, compressed

Things to know:

- **Scenarios are numbered by row position.** The script ignores the `ID` column
  and names the n-th data row `<n>`. Keep the table sorted by `ID` with IDs running
  from 1 without gaps, as step 1 writes it.
- **Simulations run one at a time.** The original study took roughly 20 to 30
  seconds per scenario.
- **A scenario is skipped when its `.in` file already exists.** This lets you stop
  and resume. It also means a scenario that failed or was interrupted is not
  retried: delete its folder to run it again.
- **A row whose two opening heights differ is skipped** with an error message.

## Step 3: convert CFAST outputs into training CSVs

Run the script once per model type:

```bash
python expand_cfast_outputs.py --input_csv Input_parameter.csv --output_dir cases --mode single --workers 6
python expand_cfast_outputs.py --input_csv Input_parameter.csv --output_dir cases --mode multi --workers 6
```

| Option | Meaning |
|---|---|
| `--input_csv`, `-i` | The same parameter table used in step 2 |
| `--output_dir`, `-o` | The folder of scenario subfolders written in step 2 |
| `--mode` | `single` (default) or `multi`, see below |
| `--workers`, `-w` | Number of scenarios processed in parallel. Defaults to 1. |

| Mode | Reads | Writes into `cases/<ID>/` | Targets |
|---|---|---|---|
| `single` | `_devices.csv` and `.in` | `CFAST_Warehouse_ID_<ID>_expanded_reparam.csv` | `Temperature` (°C) at one sensor |
| `multi` | `_compartments.csv` | `CFAST_Warehouse_ID_<ID>_expanded_for_columns.csv` | `LLT`, `ULT` (°C) and `HGT` (m) |

Each output row is one scenario at one time. In `single` mode it is also one
sensor location: 26 per scenario, a 5 × 5 grid at roof level plus one above the
fire. Rows are kept every 30 seconds, plus the final time step.

Both modes replace the raw geometry with these input features:

| Feature | Definition |
|---|---|
| `Span` | Span |
| `Length/Span`, `Height/Span` | Length and height divided by span |
| `rx`, `ry` | Fire location divided by (half the span or length, minus 3 m) |
| `FLD` | Fire size (FLD) |
| `Opening factor`, `Skylight factor` | Opening factor and skylight, unchanged |
| `ux1`, `uy1`, `ux2`, `uy2` | Opening locations divided by half the span or length |
| `uz` | Opening height `zo1` minus 1.5 m when the height is 6 to 8 m, minus 2 m otherwise |
| `Radiative fraction` | Radiative fraction, unchanged |
| `rsx`, `rsy` (`single` only) | Sensor location divided by half the span or length |
| `Time` | Time since ignition, in seconds |

Things to know:

- **Finished scenarios are skipped.** An output file that is already complete is
  left alone; an incomplete one is rewritten.
- **A missing CFAST output stops the run.** Every scenario in the table must have
  its step 2 outputs in place.

## Result

After the three steps, `cases/` holds one folder per scenario with the CFAST
input file, the raw CFAST outputs and the two expanded CSVs. The expanded CSVs
are the input to the dataset-building step of the model code, which assembles
them into HDF5 files, assigns each scenario to the training, validation,
calibration or test subset, and fits the preprocessing transformers. That step
is not part of this folder.

## License and citation

These scripts are licensed under CC BY-NC 4.0. Commercial use requires prior
written permission from the authors. The terms and the reference to cite are in
the [LICENSE](../LICENSE) file at the root of this repository.
