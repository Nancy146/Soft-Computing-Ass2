# Soft Computing Project — Neuro-Fuzzy WDBC

## Contents
- `nn/`: feedforward neural network implemented from scratch.
- `hybrid/`: fuzzy membership functions, rule inference and NN-to-fuzzy integration.
- `data/`: WDBC raw and cleaned datasets.
- `data_processing/`: loading, cleaning and EDA.
- `experiments/`: baseline and hybrid evaluation scripts.
- `tests/`: automated tests.
- `report/report.md`: project report.

## Setup and run
Use Python 3.10+ (the project uses type annotations supported by modern Python).

```bash
python -m pip install -r requirements.txt
python -m pytest
python -m experiments.baseline_wdbc
python -m experiments.hybrid_wdbc
```

Run commands from this directory. The baseline experiment writes the NN and scaler JSON files under `results/`. The hybrid experiment writes `results/hybrid_results.json`.

To regenerate EDA images:

```bash
python -m data_processing.explore_data
```

## Important scope note
This is an educational implementation and not a medical device. The reported hybrid matched the baseline metrics and did not change test classifications. The example transcript in `results/demo_output.txt` includes a false-negative example. Do not use the output for clinical decisions.
