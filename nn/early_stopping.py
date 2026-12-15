class EarlyStopping:
    """Stops training when the validation loss stops improving.

    After every epoch the network gives the validation loss to check():
      - If it is the best loss so far, the current weights are remembered.
      - If it did not improve for `patience` epochs in a row, check()
        returns True and training stops.
    At the end of training, restore() puts back the best weights.
    """

    def __init__(self, patience: int = 10):
        self.patience = patience
        self.best_loss = None
        self.best_weights = None
        self.epochs_without_improvement = 0

    def check(self, val_loss: float, layers: list) -> bool:
        """Returns True when training should stop."""
        if self.best_loss is None or val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_weights = [
                {name: value.copy() for name, value in layer.params.items()}
                for layer in layers
            ]
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        return self.epochs_without_improvement >= self.patience

    def restore(self, layers: list) -> None:
        """Puts the best weights back into the layers."""
        if self.best_weights is None:
            return
        for layer, saved in zip(layers, self.best_weights):
            for name in layer.params:
                layer.params[name] = saved[name].copy()
