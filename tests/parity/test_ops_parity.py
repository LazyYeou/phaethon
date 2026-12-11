"""Forward values and gradients of every op match PyTorch on random float64 inputs."""

from collections.abc import Callable
from typing import Any

import hypothesis.extra.numpy as hnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from phaethon.grad import Tensor, concat, stack

torch = pytest.importorskip("torch")

TOL = 1e-9  # PRD stretch target for max gradient difference in float64
SHAPES = hnp.array_shapes(min_dims=0, max_dims=3, min_side=1, max_side=5)
NONEMPTY = hnp.array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=5)


def arrays(shape: Any, lo: float, hi: float) -> st.SearchStrategy[np.ndarray]:
    elements = st.floats(lo, hi, allow_nan=False, allow_subnormal=False)
    return hnp.arrays(np.float64, shape, elements=elements)


def assert_parity(
    ours: Callable[..., Tensor], theirs: Callable[..., Any], *inputs: np.ndarray
) -> None:
    xs = [Tensor(a.copy(), requires_grad=True) for a in inputs]
    out = ours(*xs)
    v = np.random.default_rng(0).standard_normal(out.shape)
    out.backward(v)

    ts = [torch.tensor(a, requires_grad=True) for a in inputs]
    t_out = theirs(*ts)
    t_out.backward(torch.tensor(v))

    np.testing.assert_allclose(out.data, t_out.detach().numpy(), rtol=TOL, atol=TOL)
    for x, t in zip(xs, ts, strict=True):
        np.testing.assert_allclose(x.grad, t.grad.numpy(), rtol=TOL, atol=TOL)


UNARY = {
    "neg": (lambda a: -a, lambda a: -a, -5.0, 5.0),
    "pow": (lambda a: a**2.5, lambda a: a**2.5, 0.1, 5.0),
    "exp": (Tensor.exp, torch.exp, -5.0, 5.0),
    "log": (Tensor.log, torch.log, 0.1, 5.0),
    "sqrt": (Tensor.sqrt, torch.sqrt, 0.1, 5.0),
    "tanh": (Tensor.tanh, torch.tanh, -5.0, 5.0),
    "relu": (Tensor.relu, torch.relu, -2.0, 2.0),
    "sigmoid": (Tensor.sigmoid, torch.sigmoid, -10.0, 10.0),
    "softplus": (Tensor.softplus, torch.nn.functional.softplus, -10.0, 10.0),
    "clip": (lambda a: a.clip(-0.5, 0.5), lambda a: a.clamp(-0.5, 0.5), -1.0, 1.0),
}


@pytest.mark.parametrize("name", UNARY)
@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_unary(name: str, data: st.DataObject) -> None:
    ours, theirs, lo, hi = UNARY[name]
    x = data.draw(arrays(SHAPES, lo, hi))
    assert_parity(ours, theirs, x)


BINARY = {
    "add": (lambda a, b: a + b, 0.5),
    "sub": (lambda a, b: a - b, 0.5),
    "mul": (lambda a, b: a * b, 0.5),
    "div": (lambda a, b: a / b, 0.5),
}


@pytest.mark.parametrize("name", BINARY)
@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_binary_broadcast(name: str, data: st.DataObject) -> None:
    op, b_lo = BINARY[name]
    shapes = data.draw(hnp.mutually_broadcastable_shapes(num_shapes=2, max_dims=3, max_side=4))
    a = data.draw(arrays(shapes.input_shapes[0], -3.0, 3.0))
    b = data.draw(arrays(shapes.input_shapes[1], b_lo, 3.0))  # positive: keeps div finite
    assert_parity(op, op, a, b)


@pytest.mark.parametrize("op", ["sum", "mean", "max"])
@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_reductions(op: str, data: st.DataObject) -> None:
    # Coarse values make ties common, so max's tie-splitting is exercised too.
    x = data.draw(
        hnp.arrays(np.float64, NONEMPTY, elements=st.sampled_from([-1.0, 0.0, 0.5, 1.0, 2.0]))
    )
    axis = data.draw(st.none() | st.integers(-x.ndim, x.ndim - 1))
    keepdims = data.draw(st.booleans())
    dim = tuple(range(x.ndim)) if axis is None else axis
    torch_op = {"sum": torch.sum, "mean": torch.mean, "max": torch.amax}[op]
    assert_parity(
        lambda a: getattr(a, op)(axis=axis, keepdims=keepdims),
        lambda a: torch_op(a, dim=dim, keepdim=keepdims),
        x,
    )


@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_matmul(data: st.DataObject) -> None:
    n, k, m = (data.draw(st.integers(1, 5)) for _ in range(3))
    batch = data.draw(st.sampled_from([(), (2,), (3, 1)]))
    a = data.draw(arrays((*batch, n, k), -3.0, 3.0))
    b = data.draw(arrays((k, m), -3.0, 3.0))
    assert_parity(lambda x, y: x @ y, lambda x, y: x @ y, a, b)


@settings(max_examples=25, deadline=None)
@given(x=arrays(NONEMPTY, -3.0, 3.0))
def test_reshape_and_transpose(x: np.ndarray) -> None:
    assert_parity(
        lambda a: a.T.reshape(-1) * 2.0,
        lambda a: a.permute(*reversed(range(a.ndim))).reshape(-1) * 2.0,
        x,
    )


@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_mlp_composite(data: st.DataObject) -> None:
    x = data.draw(arrays((6, 4), -2.0, 2.0))
    w1 = data.draw(arrays((4, 8), -1.0, 1.0))
    w2 = data.draw(arrays((8, 2), -1.0, 1.0))

    def net(x: Any, w1: Any, w2: Any) -> Any:
        return ((x @ w1).tanh() @ w2 - 0.3) ** 2

    assert_parity(lambda *t: net(*t).mean(), lambda *t: net(*t).mean(), x, w1, w2)


@settings(max_examples=25, deadline=None)
@given(data=st.data())
def test_gather(data: st.DataObject) -> None:
    x = data.draw(arrays((4, 5), -3.0, 3.0))
    rows = np.array(data.draw(st.lists(st.integers(0, 3), min_size=1, max_size=8)))
    cols = np.array(data.draw(st.lists(st.integers(0, 4), min_size=len(rows), max_size=len(rows))))
    assert_parity(
        lambda a: a[rows, cols] + a[1:, ::2].sum(),
        lambda a: a[torch.tensor(rows), torch.tensor(cols)] + a[1:, ::2].sum(),
        x,
    )


@settings(max_examples=25, deadline=None)
@given(data=st.data(), axis=st.integers(-2, 1))
def test_concat_and_stack(data: st.DataObject, axis: int) -> None:
    a, b = data.draw(arrays((2, 3), -3.0, 3.0)), data.draw(arrays((2, 3), -3.0, 3.0))
    assert_parity(
        lambda x, y: concat([x, y * x], axis), lambda x, y: torch.cat([x, y * x], axis), a, b
    )
    assert_parity(
        lambda x, y: stack([x, y * x], axis), lambda x, y: torch.stack([x, y * x], axis), a, b
    )
