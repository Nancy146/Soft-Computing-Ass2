"""Step-by-step explanation of the hybrid's decision for 5 test patients (split seed 1).

Run from the project root:   python -m experiments.explain_patients
Writes results/hybrid_explanations.txt (handy for the report's screenshots).

The 5 patients are chosen by fixed rules, not by hand, so the examples are not cherry-picked:
  1. clear benign      : the benign patient with the lowest network score
  2. clear malignant   : the malignant patient with the highest network score
  3. uncertain         : the patient whose network score is closest to 0.5
  4. missed malignant  : the first truly malignant patient the hybrid calls benign
  5. false alarm       : the first truly benign patient the hybrid calls malignant
(If a group is empty in this split, it is skipped and the output says so.)
"""
import json
import os

import numpy as np

from data_processing.data_loader import load_wdbc_clean
from experiments.baseline_wdbc import DATA_PATH, RESULTS_DIR, TEST_SIZE, choose_epochs, run_epochs_validation, \
    run_test_split, EPOCH_OPTIONS, HIDDEN_UNITS
from hybrid.hybrid_model import HybridModel
from hybrid.wdbc_fuzzy import FEATURES
from nn.preprocessing import train_test_split

SEED = 1


def pick_patients(scores, risk, truth, threshold=50.0):
    """Return [(test row index or None, why chosen)] following the 5 fixed rules above."""
    predicted = risk >= threshold
    benign, malignant = np.where(~truth)[0], np.where(truth)[0]
    missed = np.where(truth & ~predicted)[0]
    false_alarm = np.where(~truth & predicted)[0]
    first = lambda a: int(a[0]) if len(a) else None
    return [
        (int(benign[np.argmin(scores[benign])]), "clear benign (lowest network score among benign patients)"),
        (int(malignant[np.argmax(scores[malignant])]), "clear malignant (highest network score among malignant patients)"),
        (int(np.argmin(np.abs(scores - 0.5))), "uncertain (network score closest to 0.5)"),
        (first(missed), "missed malignant (first truly malignant patient called benign)"),
        (first(false_alarm), "false alarm (first truly benign patient called malignant)"),
    ]


def degrees_text(degrees):
    shown = [f"{label} {d:.2f}" for label, d in degrees.items() if d > 0]
    return ", ".join(shown) if shown else "none"


def format_patient(number, why, row_index, row, truth_is_malignant, info, names):
    values = {short: row[names.index(column)] for short, column in FEATURES.items()}
    lines = [f"Patient {number}: test row {row_index}  [{why}]",
             f"  true diagnosis      : {'malignant' if truth_is_malignant else 'benign'}",
             f"  step 1  network     : score = {info['nn_score']:.3f}",
             f"  step 2  fuzzification (only the sets with degree > 0)",
             f"            nn  = {info['nn_score']:.3f}  -> {degrees_text(info['fuzzified']['nn'])}"]
    for short, column in FEATURES.items():
        lines.append(f"            {short}  = {values[short]:.4f}  -> {degrees_text(info['fuzzified'][short])}   ({column})")
    lines.append("  step 3  rules that fired (strength: rule)")
    lines += [f"            {strength:.2f}: {text}" for text, strength in info["fired_rules"]]
    lines.append("  step 4  aggregation (each risk set keeps the strongest rule pointing at it)")
    lines.append("            " + ", ".join(f"{label} {s:.2f}" for label, s in info["output_strengths"].items() if s > 0))
    correct = (info["decision"] == "malignant") == truth_is_malignant
    lines.append(f"  step 5  defuzzification (centroid of the combined shape): risk = {info['risk']:.1f}")
    lines.append(f"  decision: risk {'>=' if info['risk'] >= 50 else '<'} 50 -> {info['decision']}  "
                 f"({'correct' if correct else 'WRONG'})")
    return "\n".join(lines)


def main():
    x, y, names = load_wdbc_clean(DATA_PATH)
    saved = os.path.join(RESULTS_DIR, "hybrid_results.json")
    if os.path.exists(saved):                         # same epochs the comparison experiment used
        epochs = json.load(open(saved))["epochs"]
    else:
        epochs = choose_epochs(run_epochs_validation(x, y, HIDDEN_UNITS, EPOCH_OPTIONS))
    run = run_test_split(x, y, SEED, epochs)
    x_train, _, y_train, _ = train_test_split(x, y, test_size=TEST_SIZE, seed=SEED)
    hybrid = HybridModel.build(run["net"], run["scaler"], x_train, y_train, names)

    x_test, truth = run["x_test"], run["y_test"][:, 0] == 1
    chosen = pick_patients(hybrid.nn_scores(x_test), hybrid.risk(x_test), truth, hybrid.threshold)

    blocks = [f"Hybrid (NN -> fuzzy) explanations, split seed {SEED}, {epochs} epochs. "
              "Risk is 0..100; risk >= 50 means malignant.\n"]
    for number, (index, why) in enumerate(chosen, start=1):
        if index is None:
            blocks.append(f"Patient {number}: [{why}]\n  none in this split\n")
            continue
        info = hybrid.explain(x_test[index])
        blocks.append(format_patient(number, why, index, x_test[index], bool(truth[index]), info, names) + "\n")
    text = "\n".join(blocks)
    print(text)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "hybrid_explanations.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
