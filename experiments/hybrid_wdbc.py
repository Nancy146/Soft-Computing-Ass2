"""Baseline NN vs hybrid (NN -> fuzzy) on the same 5 test splits as experiments/baseline_wdbc.py.

Run from the project root:   python -m experiments.hybrid_wdbc

Same data, same splits, same epochs rule, same network for both systems. The hybrid only adds the fuzzy stage,
whose sets are built from each split's training data. The test data is used once, for the final numbers.
"""
import json
import os
import time

import numpy as np

from data_processing.data_loader import load_wdbc_clean
from experiments.baseline_wdbc import (DATA_PATH, EPOCH_OPTIONS, HIDDEN_UNITS, RESULTS_DIR, SPLIT_SEEDS, TEST_SIZE,
                                       choose_epochs, mean_std, run_epochs_validation, run_test_split)
from hybrid.hybrid_model import HybridModel
from nn.metrics import confusion_matrix
from nn.preprocessing import train_test_split

# "suspicious" review bands, fixed in advance (before looking at any test result)
NN_BAND = (0.4, 0.6)       # network score
RISK_BAND = (40.0, 60.0)   # hybrid risk


def scores_for(y, pred_labels):
    matrix = confusion_matrix(y, pred_labels.reshape(-1, 1))
    return {"accuracy": float(np.trace(matrix) / matrix.sum()),
            "malignant_recall": float(matrix[1, 1] / matrix[1].sum()),
            "confusion": matrix.tolist()}


def run_split(x, y, names, seed, epochs):
    run = run_test_split(x, y, seed, epochs)                       # same NN + scaler as the baseline
    x_train, _, y_train, _ = train_test_split(x, y, test_size=TEST_SIZE, seed=seed)
    hybrid = HybridModel.build(run["net"], run["scaler"], x_train, y_train, names)
    x_test, y_test = run["x_test"], run["y_test"]

    scores = hybrid.nn_scores(x_test)
    risk = hybrid.risk(x_test)
    base_pred, hyb_pred = (scores >= 0.5), (risk >= hybrid.threshold)
    truth = y_test[:, 0] == 1
    in_nn_band = (scores >= NN_BAND[0]) & (scores < NN_BAND[1])
    in_risk_band = (risk >= RISK_BAND[0]) & (risk < RISK_BAND[1])
    return {
        "seed": seed,
        "baseline": scores_for(y_test, base_pred.astype(int)),
        "hybrid": scores_for(y_test, hyb_pred.astype(int)),
        "decisions_changed": int((base_pred != hyb_pred).sum()),
        "nn_band": {"patients": int(in_nn_band.sum()), "errors_inside": int((in_nn_band & (base_pred != truth)).sum())},
        "risk_band": {"patients": int(in_risk_band.sum()), "errors_inside": int((in_risk_band & (hyb_pred != truth)).sum())},
    }


def main():
    start = time.perf_counter()
    x, y, names = load_wdbc_clean(DATA_PATH)
    epochs = choose_epochs(run_epochs_validation(x, y, HIDDEN_UNITS, EPOCH_OPTIONS))   # same rule as the baseline
    print(f"Epochs chosen with the baseline's validation rule: {epochs}")
    rows = [run_split(x, y, names, seed, epochs) for seed in SPLIT_SEEDS]

    print(f"\n=== Test results over {len(rows)} splits (mean ± std) ===")
    for label, key in [("accuracy", "accuracy"), ("malignant recall", "malignant_recall")]:
        print(f"{label:17s} baseline {mean_std([r['baseline'][key] for r in rows])} | "
              f"hybrid {mean_std([r['hybrid'][key] for r in rows])}")
    for r in rows:
        print(f"seed {r['seed']}: baseline acc {r['baseline']['accuracy']:.4f}, hybrid acc {r['hybrid']['accuracy']:.4f}, "
              f"decisions changed {r['decisions_changed']}, "
              f"review band: NN {r['nn_band']['patients']} patients/{r['nn_band']['errors_inside']} errors, "
              f"hybrid {r['risk_band']['patients']} patients/{r['risk_band']['errors_inside']} errors")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "hybrid_results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"epochs": epochs, "hidden_units": HIDDEN_UNITS, "splits": rows}, f, indent=2)
    print(f"\nSaved {path}\nTotal runtime: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
