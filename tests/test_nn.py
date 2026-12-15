import numpy as np
from nn.activations import ReLU, Sigmoid, Tanh
from nn.layers import Dense
from nn.losses import BinaryCrossEntropy, MSE
from nn.network import NeuralNetwork


def numerical_gradient_check(net: NeuralNetwork, x: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    """Returns max relative error between analytical backprop and finite differences."""
    y_pred = net.forward(x)
    _ = net.loss.forward(y_pred, y)
    net.backward(net.loss.backward(y_pred, y))

    max_rel_error = 0.0
    for layer in net.layers:
        for name, param in layer.params.items():
            analytical = layer.grads[name].copy()
            numerical = np.zeros_like(param)

            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = param[idx]

                param[idx] = orig + eps
                loss_plus = net.loss.forward(net.forward(x), y)

                param[idx] = orig - eps
                loss_minus = net.loss.forward(net.forward(x), y)

                param[idx] = orig
                numerical[idx] = (loss_plus - loss_minus) / (2.0 * eps)
                it.iternext()

            denom = np.maximum(np.abs(analytical) + np.abs(numerical), 1e-8)
            rel_err = np.max(np.abs(analytical - numerical) / denom)
            max_rel_error = max(max_rel_error, float(rel_err))

    return max_rel_error


def test_gradient_check():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(5, 4))
    y = rng.normal(size=(5, 2))
    net = NeuralNetwork(
        layers=[Dense(4, 6, init="xavier"), Tanh(), Dense(6, 2, init="xavier")],
        loss=MSE(),
    )
    err = numerical_gradient_check(net, x, y)
    assert err < 1e-6, f"Gradient check failed: {err}"


def test_xor():
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])

    net = NeuralNetwork(
        layers=[
            Dense(2, 8, init="xavier"),
            Tanh(),
            Dense(8, 1, init="xavier"),
            Sigmoid(),
        ],
        loss=BinaryCrossEntropy(),
        learning_rate=0.5,
        batch_size=4,
        epochs=2000,
        shuffle=False,
        seed=42,
    )
    net.fit(x, y)
    preds = net.predict(x)
    binary_preds = (preds >= 0.5).astype(float)
    assert np.array_equal(binary_preds, y), f"XOR failed, got {preds}"


def test_save_and_load(tmp_path):
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    net = NeuralNetwork(
        layers=[Dense(2, 4, init="he"), ReLU(), Dense(4, 1, init="xavier")],
        loss=MSE(),
        learning_rate=0.05,
        batch_size=2,
        epochs=10,
        seed=7,
    )
    before = net.predict(x)
    path = tmp_path / "model.json"
    net.save(str(path))
    loaded = NeuralNetwork.load(str(path))
    after = loaded.predict(x)
    assert np.allclose(before, after, atol=1e-12)