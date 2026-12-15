import numpy as np


class Optimizer:

    def step(self, layers: list, learning_rate: float) -> None:
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"type": self.__class__.__name__}

    @classmethod
    def from_dict(cls, data: dict) -> "Optimizer":
        return cls()


class SGD(Optimizer):

    def step(self, layers: list, learning_rate: float) -> None:
        for layer in layers:
            for name in layer.params:
                layer.params[name] -= learning_rate * layer.grads[name]


class Adam(Optimizer):

    def __init__(self, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0    # number of update steps done so far
        self.m = {}   # first moment for each weight array, key = (layer index, param name)
        self.v = {}   # second moment for each weight array

    def step(self, layers: list, learning_rate: float) -> None:
        self.t += 1
        for i, layer in enumerate(layers):
            for name in layer.params:
                key = (i, name)
                grad = layer.grads[name]

                if key not in self.m:
                    self.m[key] = np.zeros_like(grad)
                    self.v[key] = np.zeros_like(grad)

                self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
                self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grad ** 2

                m_hat = self.m[key] / (1 - self.beta1 ** self.t)
                v_hat = self.v[key] / (1 - self.beta2 ** self.t)

                layer.params[name] -= learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)

    def to_dict(self) -> dict:
        return {"type": "Adam", "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps}

    @classmethod
    def from_dict(cls, data: dict) -> "Adam":
        return cls(beta1=data["beta1"], beta2=data["beta2"], eps=data["eps"])


OPTIMIZER_REGISTRY = {
    "SGD": SGD,
    "Adam": Adam,
}
