import numpy as np
import pytest

from phaethon.grad import Tensor
from phaethon.grad.tensor import unbroadcast


@pytest.mark.parametrize(
    ("grad_shape", "target_shape"),
    [
        ((3, 4), (3, 4)),
        ((3, 4), (4,)),
        ((3, 4), (1, 4)),
        ((3, 4), (3, 1)),
        ((2, 3, 4), (3, 1)),
        ((2, 3), ()),
    ],
)
def test_unbroadcast_matches_broadcast_sum(
    grad_shape: tuple[int, ...], target_shape: tuple[int, ...]
) -> None:
    grad = np.random.default_rng(0).standard_normal(grad_shape)
    out = unbroadcast(grad, target_shape)
    assert out.shape == target_shape
    np.testing.assert_allclose(out.sum(), grad.sum())


def test_add_broadcast_grads() -> None:
    a = Tensor(np.ones((3, 4)), requires_grad=True)
    b = Tensor(np.ones(4), requires_grad=True)
    (a + b).backward(np.ones((3, 4)))
    np.testing.assert_array_equal(a.grad, np.ones((3, 4)))
    np.testing.assert_array_equal(b.grad, np.full(4, 3.0))


def test_shared_node_accumulates() -> None:
    x = Tensor([2.0, -3.0], requires_grad=True)
    (x * x).backward(np.ones(2))
    np.testing.assert_array_equal(x.grad, [4.0, -6.0])


def test_leaf_grad_accumulates_across_backward_calls() -> None:
    x = Tensor(3.0, requires_grad=True)
    (x * 2.0).backward()
    (x * 2.0).backward()
    assert x.grad == pytest.approx(4.0)


def test_arithmetic_grads() -> None:
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(4.0, requires_grad=True)
    y = (a - b) / b + a**3 - (-a)
    y.backward()
    # dy/da = 1/b + 3a^2 + 1, dy/db = -a/b^2
    assert a.grad == pytest.approx(0.25 + 12.0 + 1.0)
    assert b.grad == pytest.approx(-2.0 / 16.0)


def test_reflected_ops_with_ndarray_and_scalar() -> None:
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = np.array([10.0, 10.0]) - x
    z = 1.0 / x
    np.testing.assert_array_equal(y.data, [9.0, 8.0])
    (y + z).backward(np.ones(2))
    np.testing.assert_allclose(x.grad, [-1.0 - 1.0, -1.0 - 0.25])


def test_no_grad_for_constants() -> None:
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(5.0)
    (a * b).backward()
    assert b.grad is None
    assert not (b * 2.0).requires_grad


def test_leaf_grad_is_a_copy_of_upstream() -> None:
    x = Tensor(np.zeros(2), requires_grad=True)
    upstream = np.ones(2)
    (x + 0.0).backward(upstream)
    assert x.grad is not None
    x.grad *= 5.0
    np.testing.assert_array_equal(upstream, np.ones(2))


def test_dtypes() -> None:
    assert Tensor([1, 2]).dtype == np.float32
    x = Tensor(np.ones(2, dtype=np.float32), requires_grad=True)
    y = x * 2.0 + 1.0
    assert y.dtype == np.float32
    y.backward(np.ones(2, dtype=np.float32))
    assert x.grad is not None and x.grad.dtype == np.float32


def test_backward_errors() -> None:
    with pytest.raises(RuntimeError):
        (Tensor([1.0, 2.0], requires_grad=True) * 2.0).backward()
    with pytest.raises(RuntimeError):
        Tensor(1.0).backward()
    with pytest.raises(ValueError):
        (Tensor([1.0, 2.0], requires_grad=True) * 2.0).backward(np.ones(3))
    with pytest.raises(TypeError):
        _ = Tensor(2.0) ** Tensor(2.0)  # type: ignore[operator]
