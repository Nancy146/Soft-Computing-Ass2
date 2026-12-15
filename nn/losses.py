import numpy as np

class Loss:
    """Base class for loss functions."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        raise NotImplementedError

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"type": self.__class__.__name__}

    @classmethod
    def from_dict(cls, data: dict) -> "Loss":
        return cls()


class MSE(Loss):
    """Mean Squared Error loss."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return float(np.mean((y_pred - y_true) ** 2))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        n = y_pred.size
        return (2.0 / n) * (y_pred - y_true)


class BinaryCrossEntropy(Loss):
    """Binary Cross-Entropy loss for probabilities in [0, 1]."""

    def __init__(self, eps: float = 1e-12):
        self.eps = eps

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        p = np.clip(y_pred, self.eps, 1.0 - self.eps)
        loss = -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
        return float(np.mean(loss))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        n = y_pred.size
        unclipped_grad = -(y_true / np.maximum(y_pred, self.eps) - (1.0 - y_true) / np.maximum(1.0 - y_pred, self.eps)) / n
        in_bounds = (y_pred > self.eps) & (y_pred < 1.0 - self.eps)
        return np.where(in_bounds, unclipped_grad, 0.0)


LOSS_REGISTRY = {
    "MSE": MSE,
    "BinaryCrossEntropy": BinaryCrossEntropy,
}