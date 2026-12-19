"""Demo: explain the hybrid (NN -> fuzzy) decision for one patient.

Run from the project root:
    python demo.py                      # test patient 0 of split seed 1
    python demo.py --patient 7          # another test patient
    python demo.py --patient 7 --seed 2 # another train/test split
    python demo.py --list-errors        # show test patients the NN gets wrong

It trains the Part 1 network on the split's training data (about 1 second),
builds the fuzzy system from the same training data, and prints every stage.
"""
import argparse

import numpy as np

from data_processing.data_loader import load_wdbc_clean
from experiments.baseline_wdbc import DATA_PATH, TEST_SIZE, run_test_split
from hybrid.hybrid_model import HybridModel
from hybrid.wdbc_fuzzy import FEATURES
from nn.preprocessing import train_test_split

EPOCHS = 10   # chosen on validation data by experiments/baseline_wdbc.py


def label_name(value):
    return "malignant" if value >= 0.5 else "benign"


def show_patient(hybrid, x_row, true_label):
    info = hybrid.explain(x_row)

    print("\n[1] Raw measurements used by the fuzzy stage")
    for short, column in FEATURES.items():
        print(f"    {column:22s} = {x_row[hybrid.columns[short]]:.4f}")

    print("\n[2] Neural network (30 features -> score in 0..1)")
    print(f"    malignancy score = {info['nn_score']:.4f}  ->  NN alone says: {label_name(info['nn_score'])}")

    print("\n[3] Fuzzification (degree of membership in each fuzzy set)")
    for variable, degrees in info["fuzzified"].items():
        shown = ", ".join(f"{label}={mu:.2f}" for label, mu in degrees.items())
        print(f"    {variable:3s}: {shown}")

    print("\n[4] Rules that fired (strength > 0)")
    for rule, strength in info["fired_rules"]:
        print(f"    {strength:.2f}  {rule}")

    print("\n[5] Aggregated output strength per risk level")
    for label, strength in info["output_strengths"].items():
        if strength > 0:
            print(f"    {label:9s} {strength:.2f}")

    print("\n[6] Defuzzification (centroid of the aggregated output)")
    print(f"    risk = {info['risk']:.1f} / 100   (malignant if >= {hybrid.threshold:.0f})")
    print(f"\nHYBRID DECISION: {info['decision'].upper()}   |   true diagnosis: {label_name(true_label)}"
          f"   ->   {'correct' if info['decision'] == label_name(true_label) else 'WRONG'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patient", type=int, default=0, help="index in the test set (default 0)")
    parser.add_argument("--seed", type=int, default=1, help="split seed 1-5 (default 1)")
    parser.add_argument("--list-errors", action="store_true", help="list test patients the network misclassifies")
    args = parser.parse_args()

    x, y, names = load_wdbc_clean(DATA_PATH)
    run = run_test_split(x, y, args.seed, EPOCHS)
    x_train, _, y_train, _ = train_test_split(x, y, test_size=TEST_SIZE, seed=args.seed)
    hybrid = HybridModel.build(run["net"], run["scaler"], x_train, y_train, names)
    x_test, y_test = run["x_test"], run["y_test"]

    print(f"Split seed {args.seed}: {len(x_train)} training patients, {len(x_test)} test patients")
    print(f"Network test accuracy on this split: {run['results']['accuracy']:.4f}")

    if args.list_errors:
        scores = hybrid.nn_scores(x_test)
        wrong = np.where((scores >= 0.5) != (y_test[:, 0] == 1))[0]
        print("Test patients the NN gets wrong (index, score, true label):")
        for i in wrong:
            print(f"    {i:3d}  score {scores[i]:.4f}  true {label_name(y_test[i, 0])}")
        return

    if not 0 <= args.patient < len(x_test):
        parser.error(f"--patient must be between 0 and {len(x_test) - 1}")
    print(f"Test patient #{args.patient}")
    show_patient(hybrid, x_test[args.patient], y_test[args.patient, 0])


if __name__ == "__main__":
    main()
