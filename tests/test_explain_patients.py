import numpy as np

from data_processing.data_loader import load_wdbc_clean
from experiments.baseline_wdbc import DATA_PATH, run_test_split
from experiments.explain_patients import format_patient, pick_patients
from hybrid.hybrid_model import HybridModel
from nn.preprocessing import train_test_split


def make_hybrid(seed=1, epochs=3):
    x, y, names = load_wdbc_clean(DATA_PATH)
    run = run_test_split(x, y, seed, epochs)
    x_train, _, y_train, _ = train_test_split(x, y, test_size=0.2, seed=seed)
    return HybridModel.build(run["net"], run["scaler"], x_train, y_train, names), run


def test_pick_patients_follows_the_five_fixed_rules():
    #                 0     1     2     3     4     5     6
    scores = np.array([0.30, 0.01, 0.95, 0.52, 0.10, 0.99, 0.70])
    risk = np.array([30.0, 10.0, 90.0, 52.0, 20.0, 95.0, 70.0])
    truth = np.array([False, False, True, False, True, True, False])
    chosen = dict((why.split(" (")[0], index) for index, why in pick_patients(scores, risk, truth))
    assert chosen["clear benign"] == 1            # benign with the lowest score
    assert chosen["clear malignant"] == 5         # malignant with the highest score
    assert chosen["uncertain"] == 3               # score closest to 0.5
    assert chosen["missed malignant"] == 4        # first malignant called benign
    assert chosen["false alarm"] == 3             # first benign called malignant


def test_pick_patients_reports_missing_groups_as_none():
    scores, risk = np.array([0.1, 0.9]), np.array([10.0, 90.0])
    truth = np.array([False, True])               # no mistakes at all
    chosen = dict((why.split(" (")[0], index) for index, why in pick_patients(scores, risk, truth))
    assert chosen["missed malignant"] is None and chosen["false alarm"] is None


def test_format_patient_shows_every_step_and_the_right_verdict():
    _, _, names = load_wdbc_clean(DATA_PATH)
    hybrid, run = make_hybrid()
    row = run["x_test"][0]
    info = hybrid.explain(row)
    truth_is_malignant = bool(run["y_test"][0, 0] == 1)
    text = format_patient(1, "demo", 0, row, truth_is_malignant, info, names)
    for step in ("step 1", "step 2", "step 3", "step 4", "step 5", "decision:"):
        assert step in text
    assert f"risk = {info['risk']:.1f}" in text
    verdict_correct = (info["decision"] == "malignant") == truth_is_malignant
    assert ("(correct)" in text) == verdict_correct
