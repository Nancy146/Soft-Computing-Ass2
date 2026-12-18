"""Tests for hybrid/wdbc_fuzzy.py on small synthetic data (no dataset file needed)."""
import numpy as np
import pytest

from hybrid.wdbc_fuzzy import FEATURES, build_fuzzy_system, feature_variable

NAMES = ["mean concave points", "worst concave points", "worst perimeter"]


def make_training_data():
    rng = np.random.default_rng(0)
    benign = np.column_stack([rng.normal(0.025, 0.01, 200), rng.normal(0.075, 0.03, 200), rng.normal(87, 12, 200)])
    malignant = np.column_stack([rng.normal(0.088, 0.02, 120), rng.normal(0.18, 0.04, 120), rng.normal(135, 25, 120)])
    x = np.vstack([benign, malignant])
    y = np.array([[0.0]] * 200 + [[1.0]] * 120)
    return x, y


def system(conflict="medium"):
    x, y = make_training_data()
    return build_fuzzy_system(x, y, NAMES, conflict), x, y


def medians(x, y, label):
    return {k: float(np.median(x[y[:, 0] == label, i])) for i, k in enumerate(FEATURES)}


def test_feature_sets_add_up_to_one():
    v = feature_variable("wp", np.array([80.0, 87, 95]), np.array([120.0, 135, 160]), hi=500)
    for x in [0, 50, 87, 100, 111, 125, 135, 300, 500]:
        assert sum(v.fuzzify(x).values()) == pytest.approx(1.0)


def test_typical_benign_patient_gets_low_risk():
    fs, x, y = system()
    risk = fs.predict({"nn": 0.02, **medians(x, y, 0)})
    assert risk < 25


def test_typical_malignant_patient_gets_high_risk():
    fs, x, y = system()
    risk = fs.predict({"nn": 0.97, **medians(x, y, 1)})
    assert risk > 75


def test_conflict_rule_raises_risk_when_features_disagree_with_the_nn():
    fs, x, y = system()
    agree = fs.predict({"nn": 0.02, **medians(x, y, 0)})
    conflict = fs.predict({"nn": 0.02, **medians(x, y, 1)})
    assert conflict > agree


def test_conflict_output_is_a_design_choice():
    (fs_med, x, y), (fs_high, _, _) = system("medium"), system("high")
    case = {"nn": 0.02, **medians(x, y, 1)}
    assert fs_high.predict(case) > fs_med.predict(case)


def test_the_system_always_gives_an_answer():
    """No gap in the rule base: random inputs, including values beyond the training range."""
    fs, x, y = system()
    rng = np.random.default_rng(1)
    for _ in range(3000):
        case = {"nn": rng.uniform(0, 1), "mc": rng.uniform(0, 0.4), "wc": rng.uniform(0, 0.6),
                "wp": rng.uniform(0, 400)}
        assert fs.predict(case) is not None
