import os
import numpy as np
import pytest

from data_processing.data_loader import WDBC_FEATURE_NAMES, load_csv, load_wdbc, load_wdbc_clean, save_csv
from nn.activations import Sigmoid
from nn.layers import Dense
from nn.losses import MSE
from nn.network import NeuralNetwork
from nn.preprocessing import StandardScaler, train_test_split

WDBC_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "wdbc.data")
CLEAN_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "wdbc_clean.csv")


def test_load_wdbc_shapes_and_counts():
    x, y, _ = load_wdbc(WDBC_PATH)
    assert x.shape == (569, 30)
    assert y.shape == (569, 1)
    assert x.dtype == np.float64 and y.dtype == np.float64
    assert int(np.sum(y == 1)) == 212
    assert int(np.sum(y == 0)) == 357
    assert not np.isnan(x).any()


def test_load_wdbc_feature_names():
    _, _, feature_names = load_wdbc(WDBC_PATH)
    assert len(feature_names) == 30
    assert feature_names[0] == "mean radius"
    assert feature_names[10] == "radius SE"
    assert feature_names[20] == "worst radius"
    assert feature_names[29] == "worst fractal dimension"


def test_load_wdbc_drops_id_and_keeps_column_order():
    x, y, _ = load_wdbc(WDBC_PATH)
    assert y[0, 0] == 1.0
    assert x[0, 0] == 17.99
    assert x[0, 10] == 1.095
    assert x[0, 20] == 25.38


def test_load_wdbc_rejects_unknown_diagnosis(tmp_path):
    path = tmp_path / "bad.data"
    path.write_text("1,X," + ",".join(["1.0"] * 30) + "\n")
    with pytest.raises(ValueError, match="label"):
        load_wdbc(str(path))


def test_load_wdbc_rejects_wrong_field_count(tmp_path):
    path = tmp_path / "bad.data"
    path.write_text("1,M," + ",".join(["1.0"] * 29) + "\n")
    with pytest.raises(ValueError, match="32 fields"):
        load_wdbc(str(path))


def test_load_wdbc_rejects_non_finite_values(tmp_path):
    for bad_value in ["nan", "inf"]:
        path = tmp_path / f"{bad_value}.data"
        path.write_text("1,M," + ",".join([bad_value] + ["1.0"] * 29) + "\n")
        with pytest.raises(ValueError, match="finite"):
            load_wdbc(str(path))


def test_load_csv_works_with_other_layouts(tmp_path):
    path = tmp_path / "other.csv"
    path.write_text("1.5,2.5,yes\n3.0,4.0,no\n")
    x, y = load_csv(str(path), n_fields=3, label_column=2, label_map={"yes": 1.0, "no": 0.0}, drop_columns=[])
    assert np.array_equal(x, [[1.5, 2.5], [3.0, 4.0]])
    assert np.array_equal(y, [[1.0], [0.0]])


def test_loader_output_works_with_existing_nn():
    x, y, _ = load_wdbc(WDBC_PATH)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, seed=1)
    scaler = StandardScaler().fit(x_train)
    net = NeuralNetwork(layers=[Dense(30, 8, init="random"), Sigmoid(), Dense(8, 1, init="random"), Sigmoid()],
                        loss=MSE(), learning_rate=0.1, batch_size=1, epochs=5, seed=1)
    history = net.fit(scaler.transform(x_train), y_train)
    preds = net.predict(scaler.transform(x_test))
    assert preds.shape == y_test.shape
    assert history["loss"][-1] < history["loss"][0]


def test_save_csv_and_load_back_gives_same_arrays(tmp_path):
    path = tmp_path / "small.csv"
    x = np.array([[1.5, 2.25], [0.001189, 4254.0]])
    y = np.array([[1.0], [0.0]])
    save_csv(str(path), x, y, ["a", "b"], "label")
    assert path.read_text(encoding="utf-8").splitlines()[0] == "a,b,label"
    x_back, y_back = load_csv(str(path), n_fields=3, label_column=2, label_map={"1": 1.0, "0": 0.0},
                              drop_columns=[], skip_header=True)
    assert np.array_equal(x_back, x)
    assert np.array_equal(y_back, y)


def test_clean_csv_matches_raw_data():
    with open(CLEAN_PATH, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0].split(",") == WDBC_FEATURE_NAMES + ["diagnosis"]
    assert len(lines) == 570
    x_raw, y_raw, _ = load_wdbc(WDBC_PATH)
    x_clean, y_clean, _ = load_wdbc_clean(CLEAN_PATH)
    assert np.array_equal(x_clean, x_raw)
    assert np.array_equal(y_clean, y_raw)
