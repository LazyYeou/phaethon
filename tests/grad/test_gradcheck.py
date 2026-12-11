import numpy as np
import pytest

from phaethon.grad import Tensor
from phaethon.grad.gradcheck import GradcheckError, gradcheck


def _rand(*shape: int, seed: int = 0) -> Tensor:
    return Tensor(np.random.default_rng(seed).standard_normal(shape), requires_grad=True)


def test_passes_on_correct_backward() -> None:
    gradcheck(lambda a, b: a * b / (b * b + 1.0) - a**2, _rand(3, 4), _rand(4, seed=1))


def test_scalar_input() -> None:
    gradcheck(lambda a: a * a * a, Tensor(np.float64(0.7), requires_grad=True))


def test_detects_wrong_backward() -> None:
    def wrong_double(x: Tensor) -> Tensor:
        return x._result(x.data * 2.0, (x,), lambda g: (g * 3.0,))

    with pytest.raises(GradcheckError, match="input 0"):
        gradcheck(wrong_double, _rand(5))


def test_skips_inputs_without_grad() -> None:
    const = Tensor(np.ones(3))
    gradcheck(lambda a, c: a * c, _rand(3), const)
    assert const.grad is None


def test_rejects_float32() -> None:
    x = Tensor(np.ones(3, dtype=np.float32), requires_grad=True)
    with pytest.raises(ValueError, match="float64"):
        gradcheck(lambda a: a * 2.0, x)


def test_restores_inputs() -> None:
    x = _rand(2, 3)
    before = x.data.copy()
    gradcheck(lambda a: a * a, x)
    np.testing.assert_array_equal(x.data, before)
