"""Every op: forward matches NumPy and backward passes gradcheck (float64)."""

from collections.abc import Callable

import numpy as np
import pytest

from phaethon.grad import Tensor
from phaethon.grad.gradcheck import gradcheck

RNG = np.random.default_rng(42)


def normal(*shape: int) -> np.ndarray:
    return RNG.standard_normal(shape)


def positive(*shape: int) -> np.ndarray:
    return RNG.uniform(0.5, 2.0, shape)


def away_from_zero(*shape: int) -> np.ndarray:
    """Keeps kinked ops (relu, clip, max) away from their non-differentiable points."""
    return RNG.choice([-1.0, 1.0], shape) * RNG.uniform(0.2, 2.0, shape)


# (name, fn on Tensors, matching fn on ndarrays, inputs)
Case = tuple[str, Callable[..., Tensor], Callable[..., np.ndarray], list[np.ndarray]]

CASES: list[Case] = [
    ("add", lambda a, b: a + b, np.add, [normal(3, 4), normal(4)]),
    ("sub", lambda a, b: a - b, np.subtract, [normal(3, 1), normal(1, 4)]),
    ("mul", lambda a, b: a * b, np.multiply, [normal(2, 3, 4), normal(3, 1)]),
    ("div", lambda a, b: a / b, np.divide, [normal(3, 4), positive(4)]),
    ("neg", lambda a: -a, np.negative, [normal(5)]),
    ("pow", lambda a: a**2.5, lambda a: a**2.5, [positive(3, 2)]),
    ("exp", lambda a: a.exp(), np.exp, [normal(3, 4)]),
    ("log", lambda a: a.log(), np.log, [positive(3, 4)]),
    ("sqrt", lambda a: a.sqrt(), np.sqrt, [positive(3, 4)]),
    ("tanh", lambda a: a.tanh(), np.tanh, [normal(3, 4)]),
    ("relu", lambda a: a.relu(), lambda a: np.maximum(a, 0.0), [away_from_zero(3, 4)]),
    ("sigmoid", lambda a: a.sigmoid(), lambda a: 1 / (1 + np.exp(-a)), [normal(3, 4)]),
    ("softplus", lambda a: a.softplus(), lambda a: np.log1p(np.exp(a)), [normal(3, 4)]),
    (
        "clip",
        lambda a: a.clip(-0.5, 0.5),
        lambda a: np.clip(a, -0.5, 0.5),
        [np.array([-1.5, -0.3, 0.1, 0.4, 0.9, 2.0])],
    ),
]


@pytest.mark.parametrize(("fn", "ref", "arrays"), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_forward(
    fn: Callable[..., Tensor], ref: Callable[..., np.ndarray], arrays: list[np.ndarray]
) -> None:
    np.testing.assert_allclose(fn(*map(Tensor, arrays)).data, ref(*arrays), rtol=1e-12)


@pytest.mark.parametrize(("fn", "arrays"), [(c[1], c[3]) for c in CASES], ids=[c[0] for c in CASES])
def test_gradcheck(fn: Callable[..., Tensor], arrays: list[np.ndarray]) -> None:
    gradcheck(fn, *(Tensor(a.copy(), requires_grad=True) for a in arrays))


def test_sigmoid_softplus_stable_for_large_inputs() -> None:
    x = Tensor(np.array([-1000.0, 0.0, 1000.0]), requires_grad=True)
    np.testing.assert_allclose(x.sigmoid().data, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(x.softplus().data, [0.0, np.log(2.0), 1000.0])
    x.softplus().backward(np.ones(3))
    assert x.grad is not None and np.all(np.isfinite(x.grad))
