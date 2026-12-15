import json
import numpy as np


class Scaler:
    """Base class for feature scalers.

    fit() learns the numbers from the TRAINING data only.
    transform() applies the same numbers to any data (train, test, new data).
    The scaler can be saved and loaded, so new data is scaled exactly like
    the training data was.
    """

    def fit(self, x: np.ndarray) -> "Scaler":
        raise NotImplementedError

    def transform(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: dict) -> "Scaler":
        raise NotImplementedError

    def save(self, filepath: str) -> None:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def load(filepath: str) -> "Scaler":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return SCALER_REGISTRY[data["type"]].from_dict(data)


class StandardScaler(Scaler):
    """Each feature becomes: (x - mean) / std  -> mean 0, std 1."""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean = np.mean(x, axis=0)
        self.std = np.std(x, axis=0)
        self.std[self.std == 0] = 1.0   # constant feature: avoid dividing by zero
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"type": "StandardScaler", "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "StandardScaler":
        scaler = cls()
        scaler.mean = np.array(data["mean"], dtype=np.float64)
        scaler.std = np.array(data["std"], dtype=np.float64)
        return scaler


class MinMaxScaler(Scaler):
    """Each feature becomes: (x - min) / (max - min)  -> range [0, 1]."""

    def __init__(self):
        self.min = None
        self.max = None

    def fit(self, x: np.ndarray) -> "MinMaxScaler":
        self.min = np.min(x, axis=0)
        self.max = np.max(x, axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        value_range = self.max - self.min
        value_range = np.where(value_range == 0, 1.0, value_range)   # constant feature
        return (x - self.min) / value_range

    def to_dict(self) -> dict:
        return {"type": "MinMaxScaler", "min": self.min.tolist(), "max": self.max.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "MinMaxScaler":
        scaler = cls()
        scaler.min = np.array(data["min"], dtype=np.float64)
        scaler.max = np.array(data["max"], dtype=np.float64)
        return scaler


SCALER_REGISTRY = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
}


def train_test_split(x: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int | None = None):
    """Shuffles the examples, then splits them into a training part and a testing part.

    Returns: x_train, x_test, y_train, y_test

    To also get a validation set (Lab 5), call it twice:
        x_train, x_test, y_train, y_test = train_test_split(x, y, 0.2, seed)
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, 0.2, seed)
    """
    n_samples = x.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    n_test = int(round(n_samples * test_size))
    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]
