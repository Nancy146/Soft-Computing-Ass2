class Optimizer:
    def step(self, layers: list, learning_rate: float) -> None:
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"type": self.__class__.__name__}

    @classmethod
    def from_dict(cls, data: dict) -> "Optimizer":
        return cls()


class SGD(Optimizer):
    """Gradient descent: w = w - eta * dJ/dw """

    def step(self, layers: list, learning_rate: float) -> None:
        for layer in layers:
            for name in layer.params:
                layer.params[name] -= learning_rate * layer.grads[name]


OPTIMIZER_REGISTRY = {
    "SGD": SGD,
}
