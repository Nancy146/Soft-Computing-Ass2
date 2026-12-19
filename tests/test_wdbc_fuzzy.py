"""Tests for hybrid/wdbc_fuzzy.py on small synthetic data (no dataset file needed)."""
import numpy as np
import pytest
import skfuzzy as fuzz

from hybrid.wdbc_fuzzy import FEATURES, build_fuzzy_system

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
    fs, _, _ = system()
    for name in FEATURES:
        v = fs.inputs[name]
        for x in np.linspace(v.universe[0], v.universe[-1], 40):
            total = sum(float(fuzz.interp_membership(v.universe, v[t].mf, x)) for t in v.terms)
            assert total == pytest.approx(1.0, abs=1e-6)


def test_typical_benign_patient_gets_low_risk():
    fs, x, y = system()
    assert fs.predict({"nn": 0.02, **medians(x, y, 0)}) < 25


def test_typical_malignant_patient_gets_high_risk():
    fs, x, y = system()
    assert fs.predict({"nn": 0.97, **medians(x, y, 1)}) > 75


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
    for _ in range(300):
        case = {"nn": rng.uniform(0, 1), "mc": rng.uniform(0, 0.4), "wc": rng.uniform(0, 0.6),
                "wp": rng.uniform(0, 400)}
        assert 0 <= fs.predict(case) <= 100


def test_explain_lists_the_rules_that_fired():
    fs, x, y = system()
    info = fs.explain({"nn": 0.97, **medians(x, y, 1)})
    texts = [t for t, _ in info["fired_rules"]]
    assert "IF nn is high THEN risk is high" in texts
    assert all(0 < strength <= 1 for _, strength in info["fired_rules"])



def test_one_malignant_looking_feature_is_enough_to_cancel_the_no_feature_agrees_rule():
    """Rule 9 ("NN says malignant but NO feature is high -> medium") must use 'any feature high' = OR."""
    fs, x, y = system()
    benign, malignant = medians(x, y, 0), medians(x, y, 1)
    no_feature_agrees = fs.predict({"nn": 0.97, **benign})
    one_feature_agrees = fs.predict({"nn": 0.97, **benign, "wc": malignant["wc"]})
    assert one_feature_agrees > no_feature_agrees + 5


def _centroid_by_hand(output_strengths):
    """Independent of the library: clip each risk triangle at its strength, combine with max, take the centre of gravity."""
    z = np.linspace(0, 100, 100001)
    corners = {"very low": (0, 0, 25), "low": (0, 25, 50), "medium": (25, 50, 75), "high": (50, 75, 100),
               "very high": (75, 100, 100)}

    def triangle(a, b, c):
        y = np.zeros_like(z)
        rising, falling = (z > a) & (z < b), (z > b) & (z < c)
        y[rising] = (z[rising] - a) / (b - a)
        y[falling] = (c - z[falling]) / (c - b)
        y[z == b] = 1.0
        if a == b:
            y[z <= b] = 1.0
        if b == c:
            y[z >= b] = 1.0
        return y

    shape = np.max([np.minimum(triangle(*corners[k]), s) for k, s in output_strengths.items()], axis=0)
    return float((shape * z).sum() / shape.sum())


def test_risk_is_the_centroid_of_the_output_strengths_shown_in_explain():
    fs, x, y = system()
    rng = np.random.default_rng(5)
    for _ in range(15):
        case = {"nn": rng.uniform(0, 1), "mc": rng.uniform(0, 0.2), "wc": rng.uniform(0, 0.3), "wp": rng.uniform(50, 250)}
        info = fs.explain(case)
        assert info["risk"] == pytest.approx(_centroid_by_hand(info["output_strengths"]), abs=0.05)


def test_output_strength_keeps_the_strongest_rule_pointing_at_that_set():
    fs, x, y = system()
    info = fs.explain({"nn": 0.97, **medians(x, y, 1)})
    by_rule = {text: s for text, s in info["fired_rules"]}
    # rules 3 and 6-style: 'high' can be reached by "nn is high"; 'very high' only by the strong-evidence rule
    assert info["output_strengths"]["high"] == pytest.approx(by_rule["IF nn is high THEN risk is high"])
    assert info["output_strengths"]["very high"] == pytest.approx(
        by_rule["IF nn is high AND all three features are high THEN risk is very high"])
    assert info["output_strengths"]["very low"] == 0.0
