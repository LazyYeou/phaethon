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
    ("sum_all", lambda a: a.sum(), np.sum, [normal(3, 4)]),
    ("sum_axis", lambda a: a.sum(axis=1), lambda a: a.sum(axis=1), [normal(2, 3, 4)]),
    (
        "sum_axes_keepdims",
        lambda a: a.sum(axis=(0, -1), keepdims=True),
        lambda a: a.sum(axis=(0, -1), keepdims=True),
        [normal(2, 3, 4)],
    ),
    ("mean_all", lambda a: a.mean(), np.mean, [normal(3, 4)]),
    ("mean_axis", lambda a: a.mean(axis=0), lambda a: a.mean(axis=0), [normal(3, 4)]),
    ("max_all", lambda a: a.max(), np.max, [normal(3, 4)]),
    (
        "max_axis_keepdims",
        lambda a: a.max(axis=-1, keepdims=True),
        lambda a: a.max(axis=-1, keepdims=True),
        [normal(3, 4)],
    ),
    ("matmul", lambda a, b: a @ b, np.matmul, [normal(5, 3), normal(3, 4)]),
    ("matmul_batched", lambda a, b: a @ b, np.matmul, [normal(2, 5, 3), normal(3, 4)]),
    ("reshape", lambda a: a.reshape(4, 3), lambda a: a.reshape(4, 3), [normal(2, 6)]),
    ("reshape_infer", lambda a: a.reshape(-1), lambda a: a.reshape(-1), [normal(2, 3)]),
    ("transpose", lambda a: a.T, lambda a: a.T, [normal(3, 4)]),
    (
        "transpose_axes",
        lambda a: a.transpose(1, 2, 0),
        lambda a: a.transpose(1, 2, 0),
        [normal(2, 3, 4)],
    ),
    (
        "mlp_layer",
        lambda x, w, b: (x @ w + b).tanh().mean(),
        lambda x, w, b: np.tanh(x @ w + b).mean(),
        [normal(8, 3), normal(3, 5), normal(5)],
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


def test_max_splits_grad_between_ties() -> None:
    x = Tensor(np.array([[1.0, 3.0, 3.0], [2.0, 0.0, 1.0]]), requires_grad=True)
    x.max(axis=1).backward(np.ones(2))
    np.testing.assert_array_equal(x.grad, [[0.0, 0.5, 0.5], [1.0, 0.0, 0.0]])


def test_reductions_keep_float32() -> None:
    x = Tensor(np.ones((2, 3), dtype=np.float32), requires_grad=True)
    y = x.max(axis=0).mean() + x.sum()
    assert y.dtype == np.float32
    y.backward()
    assert x.grad is not None and x.grad.dtype == np.float32


def test_matmul_rejects_vectors() -> None:
    with pytest.raises(ValueError):
        _ = Tensor(np.ones(3)) @ Tensor(np.ones((3, 2)))


def test_matmul_with_ndarray_left_operand() -> None:
    w = Tensor(np.ones((3, 2)), requires_grad=True)
    (np.ones((4, 3)) @ w).backward(np.ones((4, 2)))
    np.testing.assert_array_equal(w.grad, np.full((3, 2), 4.0))


def test_sigmoid_softplus_stable_for_large_inputs() -> None:
    x = Tensor(np.array([-1000.0, 0.0, 1000.0]), requires_grad=True)
    np.testing.assert_allclose(x.sigmoid().data, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(x.softplus().data, [0.0, np.log(2.0), 1000.0])
    x.softplus().backward(np.ones(3))
    assert x.grad is not None and np.all(np.isfinite(x.grad))
