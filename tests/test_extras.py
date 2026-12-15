"""Unit tests for Role 2: optimizers, metrics, evaluate, predict,
save/load, early stopping and preprocessing.

Run from the project folder with either:
    python -m pytest tests
    python -m tests.test_extras
"""
import os
import tempfile
import numpy as np

from nn.activations import Sigmoid, Tanh
from nn.layers import Dense
from nn.losses import MSE, BinaryCrossEntropy
from nn.network import NeuralNetwork
from nn.optimizers import SGD, Adam
from nn.early_stopping import EarlyStopping
from nn.metrics import (accuracy, confusion_matrix, precision, recall, f1_score,
                        mean_squared_error, mean_absolute_error)
from nn.preprocessing import StandardScaler, MinMaxScaler, Scaler, train_test_split

XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_Y = np.array([[0.0], [1.0], [1.0], [0.0]])


def make_xor_net(optimizer, learning_rate, epochs, patience=None, acceptable_error=None):
    return NeuralNetwork(
        layers=[Dense(2, 8, init="xavier"), Tanh(), Dense(8, 1, init="xavier"), Sigmoid()],
        loss=BinaryCrossEntropy(),
        learning_rate=learning_rate,
        batch_size=4,
        epochs=epochs,
        shuffle=False,
        optimizer=optimizer,
        patience=patience,
        acceptable_error=acceptable_error,
    )


# ---------------- Optimizers ----------------

def test_sgd_matches_lab5_example():
    """Lab 5 XNOR example: one backprop step on x1=0, x2=1, y=0.

    Lab 5 uses E = 1/2 (a - y)^2 and eta = 0.3.
    Our MSE is mean((a - y)^2), whose gradient is 2 * (a - y), twice the lab's.
    So the lab's eta = 0.3 is the same as learning_rate = 0.15 here.
    In Dense, W[i][j] = weight from input i to neuron j, and b = the lab's x0 = 1 weights.
    """
    hidden = Dense(2, 2)
    hidden.params["W"] = np.array([[-0.9, 1.0],    # from x1
                                   [1.0, 1.0]])    # from x2
    hidden.params["b"] = np.array([[0.3, -1.2]])   # lab's w10, w20
    output = Dense(2, 1)
    output.params["W"] = np.array([[1.0], [0.8]])
    output.params["b"] = np.array([[0.0]])         # the lab has no output bias

    net = NeuralNetwork(layers=[hidden, Sigmoid(), output, Sigmoid()], loss=MSE(),
                        learning_rate=0.15, batch_size=1, epochs=1, shuffle=False,
                        optimizer=SGD())
    net.fit(np.array([[0.0, 1.0]]), np.array([[0.0]]))

    # Values from Lab 5 (rounded in the lab, so compare with a small tolerance)
    assert np.allclose(output.params["W"].ravel(), [0.967, 0.78], atol=0.005)
    assert np.allclose(hidden.params["b"].ravel(), [0.29, -1.2], atol=0.01)       # w10, w20
    assert np.allclose(hidden.params["W"][0], [-0.9, 1.0], atol=1e-12)           # w11, w21 (x1 = 0)
    assert np.allclose(hidden.params["W"][1], [0.99, 0.99], atol=0.01)           # w12, w22


def test_adam_first_step_size():
    """In its first step Adam moves each weight by about learning_rate, against the gradient."""
    layer = Dense(1, 1)
    layer.params["W"] = np.array([[1.0]])
    layer.params["b"] = np.array([[1.0]])
    layer.grads["W"] = np.array([[5.0]])     # positive gradient -> weight goes down
    layer.grads["b"] = np.array([[-0.2]])    # negative gradient -> bias goes up

    Adam().step([layer], learning_rate=0.1)

    assert np.isclose(layer.params["W"][0, 0], 0.9)
    assert np.isclose(layer.params["b"][0, 0], 1.1)


def test_adam_learns_xor():
    net = make_xor_net(Adam(), learning_rate=0.05, epochs=500)
    history = net.fit(XOR_X, XOR_Y)
    assert history["loss"][-1] < history["loss"][0]
    assert np.array_equal(net.predict_classes(XOR_X), XOR_Y.ravel())


# ---------------- Metrics ----------------

def test_binary_metrics():
    y_true = np.array([[0], [1], [1], [0], [1]])
    y_pred = np.array([[0.2], [0.8], [0.4], [0.6], [0.9]])   # labels: 0 1 0 1 1

    assert np.array_equal(confusion_matrix(y_true, y_pred), [[1, 1], [1, 2]])
    assert np.isclose(accuracy(y_true, y_pred), 3 / 5)
    # class 0: P = 1/2, R = 1/2 | class 1: P = 2/3, R = 2/3
    assert np.isclose(precision(y_true, y_pred), (1 / 2 + 2 / 3) / 2)
    assert np.isclose(recall(y_true, y_pred), (1 / 2 + 2 / 3) / 2)
    assert np.isclose(f1_score(y_true, y_pred), (1 / 2 + 2 / 3) / 2)


def test_multiclass_metrics():
    y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])     # classes 0 1 2 2
    y_pred = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6],
                       [0.2, 0.2, 0.6], [0.1, 0.1, 0.8]])               # classes 0 2 2 2

    assert np.array_equal(confusion_matrix(y_true, y_pred), [[1, 0, 0], [0, 0, 1], [0, 0, 2]])
    assert np.isclose(accuracy(y_true, y_pred), 0.75)
    assert np.isclose(precision(y_true, y_pred), (1 + 0 + 2 / 3) / 3)
    assert np.isclose(recall(y_true, y_pred), (1 + 0 + 1) / 3)
    assert np.isclose(f1_score(y_true, y_pred), (1 + 0 + 0.8) / 3)


def test_regression_metrics():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    assert np.isclose(mean_squared_error(y_true, y_pred), 4 / 3)
    assert np.isclose(mean_absolute_error(y_true, y_pred), 2 / 3)


# ---------------- Evaluate and predict ----------------

def test_evaluate_and_predict():
    net = make_xor_net(Adam(), learning_rate=0.05, epochs=50)
    net.fit(XOR_X, XOR_Y)

    preds = net.predict(XOR_X)
    results = net.evaluate(XOR_X, XOR_Y, metrics=[accuracy, f1_score])

    assert preds.shape == (4, 1)
    assert set(results.keys()) == {"loss", "accuracy", "f1_score"}
    assert np.isclose(results["loss"], net.loss.forward(preds, XOR_Y))
    assert np.isclose(results["accuracy"], accuracy(XOR_Y, preds))
    assert np.array_equal(net.predict_classes(XOR_X), (preds[:, 0] >= 0.5).astype(int))


# ---------------- Save and load ----------------

def test_save_and_load_gives_identical_predictions():
    net = make_xor_net(Adam(beta1=0.8), learning_rate=0.05, epochs=100, patience=5,
                       acceptable_error=0.01)
    net.fit(XOR_X, XOR_Y)

    path = os.path.join(tempfile.mkdtemp(), "model.json")
    net.save(path)
    loaded = NeuralNetwork.load(path)

    assert np.array_equal(net.predict(XOR_X), loaded.predict(XOR_X))   # exactly the same
    assert isinstance(loaded.optimizer, Adam)
    assert loaded.optimizer.beta1 == 0.8
    assert loaded.learning_rate == 0.05
    assert loaded.patience == 5
    assert loaded.acceptable_error == 0.01
    assert isinstance(loaded.loss, BinaryCrossEntropy)


# ---------------- Early stopping ----------------

def test_early_stopping_class():
    layer = Dense(1, 1)
    stopper = EarlyStopping(patience=2)

    layer.params["W"] = np.array([[1.0]])
    assert stopper.check(1.0, [layer]) is False   # best so far
    layer.params["W"] = np.array([[2.0]])
    assert stopper.check(0.5, [layer]) is False   # new best (W = 2)
    layer.params["W"] = np.array([[3.0]])
    assert stopper.check(0.6, [layer]) is False   # 1 epoch without improvement
    layer.params["W"] = np.array([[4.0]])
    assert stopper.check(0.7, [layer]) is True    # 2 epochs without improvement -> stop

    stopper.restore([layer])
    assert layer.params["W"][0, 0] == 2.0         # best weights are back


def test_fit_stops_early_and_keeps_best_weights():
    # Validation labels are the opposite of XOR, so the validation loss gets
    # worse while the network learns XOR. Training must stop early.
    y_val = 1.0 - XOR_Y
    net = make_xor_net(Adam(), learning_rate=0.05, epochs=500, patience=10)
    history = net.fit(XOR_X, XOR_Y, x_val=XOR_X, y_val=y_val)

    assert len(history["loss"]) < 500
    assert len(history["val_loss"]) == len(history["loss"])
    best_val_loss = min(history["val_loss"])
    assert np.isclose(net.evaluate(XOR_X, y_val)["loss"], best_val_loss)


def test_stops_when_error_is_acceptable():
    # Lab 5: "Loop for a number of epochs or until an acceptable error is reached"
    net = make_xor_net(Adam(), learning_rate=0.05, epochs=2000, acceptable_error=0.1)
    history = net.fit(XOR_X, XOR_Y)

    assert len(history["loss"]) < 2000              # stopped before the last epoch
    assert history["loss"][-1] <= 0.1               # last epoch reached the acceptable error
    assert all(loss > 0.1 for loss in history["loss"][:-1])   # earlier epochs had not


def test_no_early_stopping_without_validation_data():
    net = make_xor_net(SGD(), learning_rate=0.5, epochs=30, patience=2)
    history = net.fit(XOR_X, XOR_Y)
    assert len(history["loss"]) == 30


# ---------------- Preprocessing ----------------

def test_standard_scaler():
    x = np.array([[1.0, 10.0, 5.0], [2.0, 20.0, 5.0], [3.0, 30.0, 5.0]])   # last column constant
    scaled = StandardScaler().fit_transform(x)
    assert np.allclose(scaled.mean(axis=0), 0.0)
    assert np.allclose(scaled.std(axis=0)[:2], 1.0)
    assert np.allclose(scaled[:, 2], 0.0)   # constant column: no division by zero


def test_min_max_scaler():
    x_train = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    scaler = MinMaxScaler().fit(x_train)
    assert np.allclose(scaler.transform(x_train), [[0, 0], [0.5, 0.5], [1, 1]])
    # New data uses the training min and max
    assert np.allclose(scaler.transform(np.array([[20.0, 10.0]])), [[2.0, 0.0]])


def test_scaler_save_and_load():
    x = np.random.default_rng(0).normal(size=(20, 3))
    folder = tempfile.mkdtemp()
    for scaler in [StandardScaler().fit(x), MinMaxScaler().fit(x)]:
        path = os.path.join(folder, "scaler.json")
        scaler.save(path)
        loaded = Scaler.load(path)
        assert type(loaded) is type(scaler)
        assert np.array_equal(scaler.transform(x), loaded.transform(x))


def test_train_test_split():
    x = np.arange(20).reshape(10, 2)   # row i = [2i, 2i + 1]
    y = np.arange(10)                  # label i belongs to row i

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, seed=1)

    assert len(x_train) == 7 and len(x_test) == 3
    assert sorted(np.concatenate([y_train, y_test]).tolist()) == list(range(10))   # no overlap, nothing lost
    assert np.array_equal(x_train[:, 0], 2 * y_train)                              # rows stay with labels
    again = train_test_split(x, y, test_size=0.3, seed=1)
    assert np.array_equal(again[3], y_test)                                        # same seed -> same split


if __name__ == "__main__":
    # Simple runner for when pytest is not installed
    tests = [(name, f) for name, f in list(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, f in tests:
        try:
            f()
            print("PASS", name)
        except AssertionError as e:
            failed += 1
            print("FAIL", name, e)
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
