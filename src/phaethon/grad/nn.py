"""Neural network layers and losses built on ``Tensor``."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from numpy.typing import DTypeLike

from phaethon.grad.tensor import Array, Tensor


class Module:
    """Base class. Parameters are the Tensor attributes, found recursively in
    sub-module attributes and in lists/tuples of sub-modules, in definition order."""

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        for name, value in vars(self).items():
            items = enumerate(value) if isinstance(value, list | tuple) else [(None, value)]
            for index, item in items:
                full = f"{prefix}{name}" if index is None else f"{prefix}{name}.{index}"
                if isinstance(item, Tensor):
                    yield full, item
                elif isinstance(item, Module):
                    yield from item.named_parameters(f"{full}.")

    def parameters(self) -> list[Tensor]:
        return [p for _, p in self.named_parameters()]

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None

    def state_dict(self) -> dict[str, Array]:
        """Copies of all parameter arrays, keyed by dotted name."""
        return {name: p.data.copy() for name, p in self.named_parameters()}

    def load_state_dict(self, state: Mapping[str, Array]) -> None:
        """Copy arrays into the parameters in place. Keys and shapes must match exactly."""
        params = dict(self.named_parameters())
        if params.keys() != state.keys():
            missing, extra = params.keys() - state.keys(), state.keys() - params.keys()
            raise KeyError(f"state_dict mismatch: missing {sorted(missing)}, extra {sorted(extra)}")
        for name, p in params.items():
            value = np.asarray(state[name])
            if value.shape != p.shape:
                raise ValueError(f"{name}: shape {value.shape} != {p.shape}")
            p.data[...] = value


class Linear(Module):
    """y = x @ weight + bias.

    x: (N, in_features) -> y: (N, out_features). weight: (in_features, out_features).
    Init: U(-1/sqrt(in_features), 1/sqrt(in_features)) for weight and bias, as in torch.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rng: np.random.Generator | None = None,
        dtype: DTypeLike = np.float32,
    ) -> None:
        rng = rng if rng is not None else np.random.default_rng()
        bound = 1.0 / np.sqrt(in_features)

        def uniform(*shape: int) -> Tensor:
            data = rng.uniform(-bound, bound, shape).astype(dtype)
            return Tensor(data, requires_grad=True)

        self.weight = uniform(in_features, out_features)
        self.bias = uniform(out_features) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight
        return y + self.bias if self.bias is not None else y


class Sequential(Module):
    """Applies layers in order."""

    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


def mse_loss(pred: Tensor, target: Tensor | Any) -> Tensor:
    """Mean squared error over all elements. pred, target: same (or broadcastable) shape."""
    return ((pred - target) ** 2).mean()


def huber_loss(pred: Tensor, target: Tensor | Any, delta: float = 1.0) -> Tensor:
    """Mean Huber loss: 0.5 d^2 for |d| <= delta, else delta (|d| - 0.5 delta)."""
    d = pred - target
    q = d.clip(-delta, delta)
    # q (d - q/2) equals both branches and has gradient d inside, +-delta outside.
    return (q * (d - 0.5 * q)).mean()
