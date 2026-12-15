import numpy as np


class Layer:
    """Base class for all network layers."""

    def __init__(self):
        self.params = {}
        self.grads = {}
        self.cache = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"type": self.__class__.__name__}

    @classmethod
    def from_dict(cls, data: dict) -> "Layer":
        raise NotImplementedError


class Dense(Layer):
    """Fully connected layer: Y = X @ W + b."""

    def __init__(self, in_features: int, out_features: int, init: str = "he"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.init = init

        if init == "he":
            scale = np.sqrt(2.0 / in_features)
        elif init == "xavier":
            scale = np.sqrt(1.0 / in_features)
        else:
            scale = 0.01

        rng = np.random.default_rng(42)
        self.params["W"] = rng.normal(0.0, scale, size=(in_features, out_features))
        self.params["b"] = np.zeros((1, out_features), dtype=np.float64)
        self.grads["W"] = np.zeros_like(self.params["W"])
        self.grads["b"] = np.zeros_like(self.params["b"])

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.cache["x"] = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x = self.cache["x"]
        self.grads["W"] = x.T @ grad_output
        self.grads["b"] = np.sum(grad_output, axis=0, keepdims=True)
        return grad_output @ self.params["W"].T

    def to_dict(self) -> dict:
        return {
            "type": "Dense",
            "in_features": self.in_features,
            "out_features": self.out_features,
            "init": self.init,
            "W": self.params["W"].tolist(),
            "b": self.params["b"].tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Dense":
        layer = cls(
            in_features=data["in_features"],
            out_features=data["out_features"],
            init=data.get("init", "he"),
        )
        layer.params["W"] = np.array(data["W"], dtype=np.float64)
        layer.params["b"] = np.array(data["b"], dtype=np.float64)
        return layer