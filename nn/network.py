import json
import numpy as np
from nn.activations import ACTIVATION_REGISTRY, Activation
from nn.layers import Dense, Layer
from nn.losses import LOSS_REGISTRY, Loss, MSE
from nn.optimizers import OPTIMIZER_REGISTRY, Optimizer, SGD
from nn.early_stopping import EarlyStopping
from nn.metrics import to_labels


class NeuralNetwork:
    """Sequential neural network supporting training, evaluation, prediction, and save/load."""

    def __init__(
        self,
        layers: list[Layer] | None = None,
        loss: Loss | None = None,
        learning_rate: float = 0.01,
        batch_size: int = 32,
        epochs: int = 100,
        shuffle: bool = True,
        seed: int | None = 42,
        optimizer: Optimizer | None = None,
        patience: int | None = None,
        acceptable_error: float | None = None,
    ):
        self.layers: list[Layer] = layers if layers is not None else []
        self.loss: Loss = loss if loss is not None else MSE()
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.shuffle = shuffle
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.history: dict[str, list[float]] = {"loss": []}
        
        self.optimizer: Optimizer = optimizer if optimizer is not None else SGD()
        self.patience = patience
        self.acceptable_error = acceptable_error

    def add(self, layer: Layer) -> "NeuralNetwork":
        self.layers.append(layer)
        return self

    def set_hyperparameters(
        self,
        learning_rate: float | None = None,
        batch_size: int | None = None,
        epochs: int | None = None,
        shuffle: bool | None = None,
        optimizer: Optimizer | None = None,
        patience: int | None = None,
        acceptable_error: float | None = None,
    ) -> None:
        if learning_rate is not None:
            self.learning_rate = learning_rate
        if batch_size is not None:
            self.batch_size = batch_size
        if epochs is not None:
            self.epochs = epochs
        if shuffle is not None:
            self.shuffle = shuffle
        if optimizer is not None:
            self.optimizer = optimizer
        if patience is not None:
            self.patience = patience
        if acceptable_error is not None:
            self.acceptable_error = acceptable_error

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def step(self) -> None:
        # The optimizer (SGD or Adam) updates the weights using layer.grads
        self.optimizer.step(self.layers, self.learning_rate)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        verbose: bool = False,
    ) -> dict[str, list[float]]:
        self.history = {"loss": [], "val_loss": []}
        n_samples = x.shape[0]

        # Early stopping is used only if patience is set and validation data is given
        early_stopping = None
        if self.patience is not None and x_val is not None:
            early_stopping = EarlyStopping(self.patience)

        for epoch in range(self.epochs):
            if self.shuffle:
                indices = self.rng.permutation(n_samples)
                x_shuf, y_shuf = x[indices], y[indices]
            else:
                x_shuf, y_shuf = x, y

            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                xb = x_shuf[start:end]
                yb = y_shuf[start:end]

                y_pred = self.forward(xb)
                _ = self.loss.forward(y_pred, yb)
                grad_loss = self.loss.backward(y_pred, yb)
                self.backward(grad_loss)
                self.step()

            full_pred = self.forward(x)
            epoch_loss = self.loss.forward(full_pred, y)
            self.history["loss"].append(epoch_loss)

            if x_val is not None:
                val_loss = self.loss.forward(self.forward(x_val), y_val)
                self.history["val_loss"].append(val_loss)

            if verbose and (epoch == 0 or (epoch + 1) % max(1, self.epochs // 10) == 0):
                print(f"Epoch {epoch + 1}/{self.epochs} - loss: {epoch_loss:.6f}")

            if early_stopping is not None and early_stopping.check(val_loss, self.layers):
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

            # Lab 5 / Lec13: stop when the training error is acceptable
            if self.acceptable_error is not None and epoch_loss <= self.acceptable_error:
                if verbose:
                    print(f"Acceptable error reached at epoch {epoch + 1}")
                break

        # Keep the weights of the epoch with the best validation loss
        if early_stopping is not None:
            early_stopping.restore(self.layers)

        return self.history

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Raw output of the network (forward propagation only)."""
        return self.forward(x)

    def predict_classes(self, x: np.ndarray) -> np.ndarray:
        """Class labels: threshold 0.5 for one output, biggest output otherwise."""
        return to_labels(self.predict(x))

    def evaluate(self, x: np.ndarray, y: np.ndarray, metrics: list | None = None) -> dict[str, float]:
        """Returns the loss and each metric, e.g. metrics=[accuracy, f1_score]."""
        preds = self.predict(x)
        results = {"loss": self.loss.forward(preds, y)}
        if metrics is not None:
            for metric in metrics:
                results[metric.__name__] = metric(y, preds)
        return results

    def save(self, filepath: str) -> None:
        payload = {
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "shuffle": self.shuffle,
                "seed": self.seed,
                "patience": self.patience,
                "acceptable_error": self.acceptable_error,
            },
            "loss": self.loss.to_dict(),
            "optimizer": self.optimizer.to_dict(),
            "layers": [layer.to_dict() for layer in self.layers],
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "NeuralNetwork":
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)

        hp = payload["hyperparameters"]
        loss_cls = LOSS_REGISTRY[payload["loss"]["type"]]
        loss = loss_cls.from_dict(payload["loss"])

        optimizer_cls = OPTIMIZER_REGISTRY[payload["optimizer"]["type"]]
        optimizer = optimizer_cls.from_dict(payload["optimizer"])

        layers: list[Layer] = []
        for l_data in payload["layers"]:
            l_type = l_data["type"]
            if l_type == "Dense":
                layers.append(Dense.from_dict(l_data))
            elif l_type in ACTIVATION_REGISTRY:
                layers.append(ACTIVATION_REGISTRY[l_type].from_dict(l_data))
            else:
                raise ValueError(f"Unknown layer type: {l_type}")

        net = cls(
            layers=layers,
            loss=loss,
            learning_rate=hp["learning_rate"],
            batch_size=hp["batch_size"],
            epochs=hp["epochs"],
            shuffle=hp["shuffle"],
            seed=hp.get("seed"),
            optimizer=optimizer,
            patience=hp.get("patience"),
            acceptable_error=hp.get("acceptable_error"),
        )
        return net