import numpy as np

from data_processing.data_loader import load_wdbc_clean
from experiments.baseline_wdbc import DATA_PATH, run_test_split
from hybrid.hybrid_model import HybridModel
from nn.preprocessing import train_test_split


def make_hybrid(seed=1, epochs=3):
    x, y, names = load_wdbc_clean(DATA_PATH)
    run = run_test_split(x, y, seed, epochs)
    x_train, _, y_train, _ = train_test_split(x, y, test_size=0.2, seed=seed)
    return HybridModel.build(run["net"], run["scaler"], x_train, y_train, names), run


def test_predict_takes_raw_rows_and_returns_labels():
    hybrid, run = make_hybrid()
    pred = hybrid.predict(run["x_test"])
    assert pred.shape == run["y_test"].shape
    assert set(np.unique(pred)) <= {0.0, 1.0}


def test_risk_is_between_0_and_100_for_every_patient():
    hybrid, run = make_hybrid()
    risk = hybrid.risk(run["x_test"])
    assert len(risk) == len(run["x_test"]) and np.all((risk >= 0) & (risk <= 100))


def test_decision_follows_the_threshold():
    hybrid, run = make_hybrid()
    risk, pred = hybrid.risk(run["x_test"]), hybrid.predict(run["x_test"])[:, 0]
    assert np.array_equal(pred == 1.0, risk >= hybrid.threshold)


def test_explain_reports_every_step_for_one_patient():
    hybrid, run = make_hybrid()
    info = hybrid.explain(run["x_test"][0])
    assert 0.0 <= info["nn_score"] <= 1.0
    assert set(info["fuzzified"]) == {"nn", "mc", "wc", "wp"}
    assert len(info["fired_rules"]) >= 1                       # the NN-score rules always fire
    assert set(info["output_strengths"]) == {"very low", "low", "medium", "high", "very high"}
    assert info["decision"] in ("malignant", "benign")
    assert info["risk"] == hybrid.risk(run["x_test"][:1])[0]   # explain and risk agree


def test_nn_score_uses_the_scaler():
    hybrid, run = make_hybrid()
    expected = run["net"].predict(run["scaler"].transform(run["x_test"]))[:, 0]
    assert np.allclose(hybrid.nn_scores(run["x_test"]), expected)


def test_fuzzy_inputs_come_from_the_right_columns():
    _, _, names = load_wdbc_clean(DATA_PATH)
    hybrid, run = make_hybrid()
    row = run["x_test"][0]
    inputs = hybrid._fuzzy_inputs(row, 0.3)
    assert inputs["nn"] == 0.3
    assert inputs["mc"] == row[names.index("mean concave points")]
    assert inputs["wc"] == row[names.index("worst concave points")]
    assert inputs["wp"] == row[names.index("worst perimeter")]
