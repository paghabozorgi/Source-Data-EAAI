# Explainable neural network surrogates for simulated gas temperatures and smoke-layer height in single-compartment fires: source code, data and trained models

**Authors:** Pegah Aghabozorgi<sup>a,*</sup>, Carlos Couto<sup>b</sup>, Luís Laím<sup>a</sup>, Aldina Santiago<sup>a</sup>

<sup>a</sup> University of Coimbra, ISISE, ARISE, Department of Civil Engineering, Coimbra, Portugal
<sup>b</sup> CERIS, Department of Civil Engineering, University of Aveiro, Campus Universitário de Santiago, Aveiro, Portugal
<sup>*</sup> Corresponding author: pa@uc.pt

**Article:** Aghabozorgi, P., Couto, C., Laím, L., Santiago, A., 2026. Explainable neural network surrogates for simulated gas temperatures and smoke-layer height in single-compartment fires. Engineering Applications of Artificial Intelligence, 117085 (in press). DOI: [10.1016/j.engappai.2026.117085](https://doi.org/10.1016/j.engappai.2026.117085)

## What this repository is for

This repository supports the article above. It holds everything needed to check
and reuse the surrogate models that replace CFAST zone-model simulations of
warehouse compartment fires: the scripts that generated the 16,500 fire
scenarios, the table of scenario parameters with the subset each scenario was
assigned to, the two trained models, the fitted preprocessing and calibration
files, an inference script, and the raw CFAST data of 50 held-out test
scenarios.
The single-output model predicts gas temperature over time at 26 roof-level
sensor locations. The multi-output model predicts lower-layer temperature,
upper-layer temperature and layer height over time. Each model is an ensemble of
five neural networks and returns a prediction together with calibrated 95%
prediction intervals.

## Contents

| Folder | Contents |
|---|---|
| `CFAST-Data-Generator/` | Scripts that sample the scenarios, write and run the CFAST input files, and convert the CFAST outputs into training CSVs. It has its own README with full usage. |
| `Preprocessing/` | `process_data_h5.py`, which assembles the training CSVs into one HDF5 dataset per model, assigns each scenario to a subset and fits the PowerTransformer. |
| `Train/` | `train_deep_ensemble.py`, which trains the ensemble members of a model, and the selected network architecture of each model (`selected_architecture_single.json`, `selected_architecture_multi.json`). |
| `Scenario-Parameters/` | `scenario_parameters.csv`: one row per scenario (16,500 rows) with the scenario ID, the 15 input parameters and the subset the scenario belongs to. |
| `Trained-Models/` | `single/` and `multi/`, each with the five ensemble members (`member_000` to `member_004`, each with `model_weights.pth` and `metadata.json`) and `ensemble_manifest.json`, which describes the ensemble. |
| `Inference/` | `predict_with_intervals.py`, which loads a trained ensemble, its transformer and its calibration file and returns predictions with intervals. Also the fitted PowerTransformer (`fire_train_scaler_single.pkl`, `fire_train_scaler_multi.pkl`) and the conformal calibration file (`calibration_single.json`, `calibration_multi.json`) of each model. |
| `Sample-Data/` | `cfast_raw_sample_50_test_scenarios.zip`: the CFAST input file and the raw CFAST device and compartment outputs of 50 held-out test scenarios (56 MB when extracted). `sample_scenario_parameters.csv`: the rows of the parameter table for those 50 scenarios. |
| `LICENSE` | Licence terms and how to cite. |

The ensemble manifests and calibration files record where their inputs were
stored during the study. Those storage paths were replaced by the placeholder
`<EAAI_ROOT>`; nothing else in the files was changed.

## Requirements

- **Python.** The study used Python 3.14.2.
- **To run the models:** `numpy`, `pandas`, `torch` and `scikit-learn`. A
  CPU-only build of PyTorch is enough. The study used NumPy 2.5.1, pandas 3.0.5,
  PyTorch 2.13.0 and scikit-learn 1.9.0. The transformers are scikit-learn
  pickle files fitted with version 1.9.0; other versions print a version
  warning when loading them.
- **For the Quick start:** additionally `tqdm`.
- **To run the CFAST data generator:** `numpy`, `pandas`, `tqdm`, `matplotlib`,
  `psutil`, `openpyxl` and `py7zr`.
- **To build the HDF5 datasets and train:** additionally `h5py` and
  `scikit-learn`. The study used h5py 3.16.0 and scikit-learn 1.9.0.
- **CFAST 7.7.0**, needed only to run new simulations; the Quick start does not
  need it. It is not distributed here. Download it from NIST:
  <https://pages.nist.gov/cfast/downloads.html>. Older releases are at
  <https://github.com/firemodels/cfast/releases>. Other CFAST releases give
  slightly different outputs: in a check with CFAST 7.7.5 on five scenarios, the
  layer temperatures differed from those of the study by up to 9 °C at
  individual time steps, and the final time step was not written.

```bash
pip install numpy pandas torch scikit-learn h5py tqdm matplotlib psutil openpyxl py7zr
```

## Quick start

The quick start runs the models on the 50-scenario sample. It does not need
CFAST.

1. **Extract the sample and convert it into model inputs,** from inside
   `CFAST-Data-Generator/`:

   ```bash
   python -m zipfile -e ../Sample-Data/cfast_raw_sample_50_test_scenarios.zip .
   python expand_cfast_outputs.py --input_csv ../Sample-Data/sample_scenario_parameters.csv --output_dir cases --mode single
   python expand_cfast_outputs.py --input_csv ../Sample-Data/sample_scenario_parameters.csv --output_dir cases --mode multi
   ```

   The first command creates `cases/<ID>/` for each of the 50 scenarios, holding
   its CFAST input file (`.in`) and its raw outputs (`_devices.csv` and
   `_compartments.csv`). The other two add one model-ready file per scenario
   for each model: `CFAST_Warehouse_ID_<ID>_expanded_reparam.csv` for the
   single-output model (334,126 rows over the 50 scenarios) and
   `CFAST_Warehouse_ID_<ID>_expanded_for_columns.csv` for the multi-output
   model (12,851 rows). These are the rows the study used for the same
   scenarios. The folder takes about 100 MB afterwards.

2. **Run the models on a scenario,** from the root of the repository:

   ```bash
   python Inference/predict_with_intervals.py --ensemble-manifest Trained-Models/single/ensemble_manifest.json --scaler Inference/fire_train_scaler_single.pkl --calibration Inference/calibration_single.json --input CFAST-Data-Generator/cases/990/CFAST_Warehouse_ID_990_expanded_reparam.csv --output predictions_single.csv

   python Inference/predict_with_intervals.py --ensemble-manifest Trained-Models/multi/ensemble_manifest.json --scaler Inference/fire_train_scaler_multi.pkl --calibration Inference/calibration_multi.json --input CFAST-Data-Generator/cases/990/CFAST_Warehouse_ID_990_expanded_for_columns.csv --output predictions_multi.csv
   ```

   Scenario 990 is the first of the sample. Change the ID in `--input` to
   predict another one.

Each command writes one CSV with one row per input row:

| Output | Rows for scenario 990 | Columns |
|---|---|---|
| `predictions_single.csv` | 6,708 (one per time step and sensor location) | `ID`, then five columns for `Temperature` |
| `predictions_multi.csv` | 258 (one per time step) | `ID`, then five columns each for `LLT`, `ULT` and `HGT` |

The five columns for each quantity are:

| Column | Meaning |
|---|---|
| `<name>_mean` | Ensemble prediction |
| `<name>_pointwise_lower`, `<name>_pointwise_upper` | 95% interval for a single prediction |
| `<name>_simultaneous_lower`, `<name>_simultaneous_upper` | 95% interval that holds over the complete time history of a scenario |

`Temperature`, `LLT` (lower-layer temperature) and `ULT` (upper-layer
temperature) are in °C. `HGT` (layer height) is in m.

An input file has one row per scenario and time step and, for the single-output
model, per sensor location. Its columns are the model features described in
`CFAST-Data-Generator/README.md`, followed by the CFAST values of the predicted
quantities (`Temperature`, or `LLT`, `ULT` and `HGT`). The rows of a prediction
file are in the same order, so each `<name>_mean` can be compared directly with
the CFAST value in the input file. For these held-out scenarios the two should
agree closely. The models read only the feature columns, so a file without the
CFAST values works as well.

### Simulating scenarios yourself

With CFAST installed, any scenarios of the parameter table can be simulated
instead of using the sample. From inside `CFAST-Data-Generator/`, this takes the
first five test scenarios of the table (IDs 3, 8, 28, 34 and 36), runs CFAST on
them and converts the outputs:

```bash
python -c "import pandas as pd; t = pd.read_csv('../Scenario-Parameters/scenario_parameters.csv'); s = t[t['Subset'] == 'test'].head(5); s.assign(**{'Original ID': s['ID'], 'ID': range(1, len(s) + 1)}).to_csv('my_parameters.csv', index=False)"
python run_cfast_simulations.py --input_csv my_parameters.csv --output_dir my_cases
python expand_cfast_outputs.py --input_csv my_parameters.csv --output_dir my_cases --mode single
python expand_cfast_outputs.py --input_csv my_parameters.csv --output_dir my_cases --mode multi
```

Change `5` to take more scenarios. The scenarios are renumbered from 1, because
the simulation script names each scenario by its row position; the
`Original ID` column keeps the ID from the full table. Allow 15 to 30 seconds of
CFAST time per scenario. The model-ready files are then in `my_cases/<n>/` and
are passed to the models as in step 2 above.

## Regenerating the full datasets

Steps 1 to 3 rebuild every training CSV from the parameter table. Run them from
inside `CFAST-Data-Generator/`; its README explains each option. Step 4 turns
the CSVs into the datasets the models were trained on.

1. **Take the scenario parameters from the released table.** Copy
   `Scenario-Parameters/scenario_parameters.csv` into the folder as
   `Input_parameter.csv`.
2. **Run CFAST on every scenario.**

   ```bash
   python run_cfast_simulations.py --input_csv Input_parameter.csv --output_dir cases
   ```

3. **Convert the CFAST outputs into training CSVs,** once for each model.

   ```bash
   python expand_cfast_outputs.py --input_csv Input_parameter.csv --output_dir cases --mode single --workers 6
   python expand_cfast_outputs.py --input_csv Input_parameter.csv --output_dir cases --mode multi --workers 6
   ```

4. **Build the HDF5 datasets,** once for each model, from inside
   `Preprocessing/`. This also assigns the scenarios to subsets and fits the
   PowerTransformer on the training subset.

   ```bash
   python process_data_h5.py --mode single --pattern '../CFAST-Data-Generator/cases/**/CFAST_Warehouse_ID_*_expanded_reparam.csv' --output fire_scenarios_single.h5 --manifest fire_scenario_splits_single.json --fit-scaler fire_train_scaler_single.pkl --scaler-type PowerTransformer --split-proportions train=.70,validation=.10,calibration=.10,test=.10 --random-seed 42 --workers 6

   python process_data_h5.py --mode multi --pattern '../CFAST-Data-Generator/cases/**/CFAST_Warehouse_ID_*_expanded_for_columns.csv' --output fire_scenarios_multi.h5 --manifest fire_scenario_splits_multi.json --fit-scaler fire_train_scaler_multi.pkl --scaler-type PowerTransformer --split-proportions train=.70,validation=.10,calibration=.10,test=.10 --random-seed 42 --workers 6
   ```

   Compare the subset assignment in the resulting split files with the `Subset`
   column of the released table before using the regenerated datasets.

The complete run gives 110,711,016 rows for the single-output model and
4,258,116 rows for the multi-output model. The original study took roughly 20 to
30 seconds of CFAST time per scenario, which is about 90 to 140 hours for all
16,500 scenarios run one after another. The device and compartment outputs and
the training CSVs take about 33 GB together, and CFAST writes further files for
each scenario, so allow more disk space than that.

## Training the models

Run from inside `Train/`, once for each model, with the files built in step 4
above. A GPU is recommended.

```bash
python train_deep_ensemble.py --mode single --dataset-path ../Preprocessing/fire_scenarios_single.h5 --split-manifest ../Preprocessing/fire_scenario_splits_single.json --scaler-path ../Preprocessing/fire_train_scaler_single.pkl --architecture-file selected_architecture_single.json --members 5 --base-seed 42 --output-dir deep_ensemble_single --epochs 5000 --batch-size 32768 --chunk-size 1000000 --patience 20 --learning-rate 0.001 --weight-decay 0.01 --num-workers 0 --device cuda

python train_deep_ensemble.py --mode multi --dataset-path ../Preprocessing/fire_scenarios_multi.h5 --split-manifest ../Preprocessing/fire_scenario_splits_multi.json --scaler-path ../Preprocessing/fire_train_scaler_multi.pkl --architecture-file selected_architecture_multi.json --members 5 --base-seed 42 --output-dir deep_ensemble_multi --epochs 5000 --batch-size 32768 --chunk-size 1000000 --patience 20 --learning-rate 0.001 --weight-decay 0.01 --num-workers 0 --device cuda
```

Each run writes `ensemble_manifest.json` and one folder per member with the
weights, the training history and the member's settings. Training uses only the
training and validation subsets.

## Random seeds

Random seeds and what they control:

| Stage | Seed | Notes |
|---|---|---|
| Sampling the scenario parameters | 42 | `python generate_scenario_parameters.py --output Input_parameter.csv --rows 16500 --seed 42` draws a new table from the same distribution. It does not reproduce the released table, because the assignment of openings to walls was shuffled without a seed. Use the released table to reproduce the study. |
| CFAST simulations and conversion to CSV | none | Both steps are deterministic. |
| Assignment of scenarios to subsets (step 4) | 42 | Whole scenarios were assigned in proportions 70% training, 10% validation, 10% calibration and 10% test. The result is recorded in the `Subset` column of the released table. |
| Fitting the PowerTransformers (step 4) | 42 | Fitted on a uniform sample of 1,000,000 training rows drawn with the same seed. The fitted transformers are released in `Inference/`. |
| Training the ensemble members | 42 | Base seed. The seeds of each member are derived from it and recorded in `ensemble_manifest.json` in `Trained-Models/`. |

## Column dictionary for the parameter table

Horizontal coordinates are measured from the centre of the floor plan, with x
along the span and y along the length.

| Column | Meaning | Unit |
|---|---|---|
| `ID` | Scenario identifier, 1 to 16,500 | none |
| `Span` | Width of the compartment (x direction), 20 to 60 | m |
| `Length` | Length of the compartment (y direction), 40 to 300 | m |
| `Height` | Height of the compartment, 6 to 18 | m |
| `Fire location (xo)` | x coordinate of the centre of the fire, at least 3 m from the walls | m |
| `Fire location (yo)` | y coordinate of the centre of the fire, at least 3 m from the walls | m |
| `Fire size (FLD)` | Fire load density over the 36 m² fire area, 1755 to 7020 | MJ/m² |
| `Opening factor` | Total area of the two wall openings times the square root of their height, divided by the total surface area of the enclosure, 0.01 to 0.04 | m^(1/2) |
| `Skylight` | Total roof vent area as a fraction of the floor area, 0 to 0.04 | dimensionless |
| `Opening location (xo1)` | x coordinate of the centre of wall opening 1 | m |
| `Opening location (yo1)` | y coordinate of the centre of wall opening 1 | m |
| `Opening location (zo1)` | Height of the centre of wall opening 1 above the floor, 1.5 to 3.0. The opening runs from the floor to twice this height. | m |
| `Opening location (xo2)` | x coordinate of the centre of wall opening 2 | m |
| `Opening location (yo2)` | y coordinate of the centre of wall opening 2 | m |
| `Opening location (zo2)` | Height of the centre of wall opening 2 above the floor, always equal to `zo1` | m |
| `Radiative fraction` | Fraction of the heat release rate emitted as radiation, 0.25 to 0.40 | dimensionless |
| `Subset` | `train`, `validation`, `calibration` or `test` | none |

Each opening lies on a wall, so one of its two horizontal coordinates equals
plus or minus half the span or half the length. The two openings have the same
size and are placed on different wall positions.

## What is not included

- **The fully expanded datasets.** The training CSVs for all 16,500 scenarios
  take about 14 GB, and the raw CFAST outputs they are built from take about
  19 GB more. They are too large to host here and can be regenerated from the
  parameter table and the scripts, as described above. The 50-scenario sample
  in `Sample-Data/` shows the format of the raw outputs, and the Quick start
  builds the training CSVs of those scenarios from it.
- **CFAST itself.** It is NIST software and is available from the link above.

## Licence, citation and contact

This repository is licensed under the Creative Commons
Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0). Commercial
use requires prior written permission from the authors. The full terms are in
[LICENSE](LICENSE).

If you use this code, data or models, please cite:

> Aghabozorgi, P., Couto, C., Laím, L., Santiago, A., 2026. Explainable neural network surrogates for simulated gas temperatures and smoke-layer height in single-compartment fires. Engineering Applications of Artificial Intelligence, 117085.
> Article DOI: [10.1016/j.engappai.2026.117085](https://doi.org/10.1016/j.engappai.2026.117085)
> Repository: <https://github.com/paghabozorgi/Source-Data-EAAI>
> Repository DOI: [10.5281/zenodo.25798096](https://doi.org/10.5281/zenodo.25798096)

Contact: Pegah Aghabozorgi, pa@uc.pt
