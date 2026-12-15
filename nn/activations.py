import numpy as np
from nn.layers import Layer

class Activation(Layer):
    """Base class for elementwise activation functions."""

    @classmethod
    def from_dict(cls, data: dict) -> "Activation":
        return cls()


class ReLU(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.cache["mask"] = x > 0
        return np.maximum(0.0, x)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self.cache["mask"]


class Sigmoid(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        # Numerically stable sigmoid
        pos_mask = x >= 0
        neg_mask = ~pos_mask
        out = np.empty_like(x, dtype=np.float64)
        out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
        exp_x = np.exp(x[neg_mask])
        out[neg_mask] = exp_x / (1.0 + exp_x)
        self.cache["out"] = out
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        s = self.cache["out"]
        return grad_output * s * (1.0 - s)


class Tanh(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        out = np.tanh(x)
        self.cache["out"] = out
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        t = self.cache["out"]
        return grad_output * (1.0 - t ** 2)


class Linear(Activation):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output


ACTIVATION_REGISTRY = {
    "ReLU": ReLU,
    "Sigmoid": Sigmoid,
    "Tanh": Tanh,
    "Linear": Linear,
}