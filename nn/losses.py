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
        return float(0.5 * np.mean((y_pred - y_true) ** 2))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        n = y_pred.size
        return (y_pred - y_true) / n      # dE/da = (a - y)


LOSS_REGISTRY = {
    "MSE": MSE,
}