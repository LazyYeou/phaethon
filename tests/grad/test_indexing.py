import numpy as np
import pytest

from phaethon.grad import Tensor, concat, no_grad, stack
from phaethon.grad.gradcheck import gradcheck


def rand(*shape: int, seed: int = 0) -> Tensor:
    return Tensor(np.random.default_rng(seed).standard_normal(shape), requires_grad=True)


@pytest.mark.parametrize(
    "index",
    [
        1,
        (slice(None), 2),
        (slice(1, None), slice(None, None, 2)),
        (np.array([0, 2, 2, 1]), np.array([3, 0, 0, 1])),  # gather with repeats
        np.array([True, False, True]),
        (Ellipsis, None, 1),
    ],
    ids=["int", "column", "strided", "gather_repeats", "bool_mask", "ellipsis_newaxis"],
)
def test_getitem(index: object) -> None:
    x = rand(3, 4)
    np.testing.assert_array_equal(x[index].data, x.data[index])
    gradcheck(lambda a: a[index], x)


def test_gather_accumulates_repeats() -> None:
    x = Tensor(np.zeros(3), requires_grad=True)
    x[np.array([0, 0, 2])].sum().backward()
    np.testing.assert_array_equal(x.grad, [2.0, 0.0, 1.0])


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_concat(axis: int) -> None:
    a, b, c = rand(2, 3, seed=1), rand(2, 3, seed=2), rand(2, 3, seed=3)
    out = concat([a, b, c], axis=axis)
    np.testing.assert_array_equal(out.data, np.concatenate([a.data, b.data, c.data], axis))
    gradcheck(lambda *t: concat(list(t), axis=axis), a, b, c)


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_stack(axis: int) -> None:
    a, b = rand(2, 3, seed=1), rand(2, 3, seed=2)
    np.testing.assert_array_equal(stack([a, b], axis).data, np.stack([a.data, b.data], axis))
    gradcheck(lambda *t: stack(list(t), axis=axis), a, b)


def test_concat_uneven_sizes_and_constants() -> None:
    a, const = rand(2, 1), Tensor(np.ones((2, 3)))
    concat([a, const], axis=1).sum().backward()
    np.testing.assert_array_equal(a.grad, np.ones((2, 1)))
    assert const.grad is None


def test_no_grad() -> None:
    x = rand(3)
    with no_grad():
        y = x * 2.0
        assert not y.requires_grad
    assert (x * 2.0).requires_grad


def test_no_grad_restores_on_error() -> None:
    x = rand(3)
    with pytest.raises(RuntimeError), no_grad():
        raise RuntimeError
    assert (x * 2.0).requires_grad


def test_detach() -> None:
    x = rand(3)
    d = x.detach()
    assert not d.requires_grad
    assert np.shares_memory(d.data, x.data)
    (x * d).sum().backward()
    np.testing.assert_allclose(x.grad, x.data)  # d is treated as a constant
