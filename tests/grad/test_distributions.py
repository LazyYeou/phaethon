import numpy as np
import pytest

from phaethon.grad import Tensor
from phaethon.grad.distributions import DiagNormal, TanhNormal
from phaethon.grad.gradcheck import gradcheck


def params(seed: int = 0) -> tuple[Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    mean = Tensor(rng.standard_normal((5, 2)), requires_grad=True)
    log_std = Tensor(rng.uniform(-1.0, 0.5, 2), requires_grad=True)
    return mean, log_std


def test_diag_normal_shapes_and_sampling_moments() -> None:
    mean, log_std = params()
    dist = DiagNormal(mean, log_std.exp())
    assert dist.log_prob(dist.sample(np.random.default_rng(0))).shape == (5,)
    assert dist.entropy().shape == (5,)
    big = DiagNormal(Tensor(np.full((200_000, 1), 2.0)), Tensor(np.array([0.5])))
    draws = big.sample(np.random.default_rng(1))
    assert draws.mean() == pytest.approx(2.0, abs=0.01)
    assert draws.std() == pytest.approx(0.5, abs=0.01)


def test_diag_normal_gradcheck() -> None:
    mean, log_std = params()
    x = np.random.default_rng(3).standard_normal((5, 2))
    gradcheck(lambda m, s: DiagNormal(m, s.exp()).log_prob(x), mean, log_std)
    gradcheck(lambda m, s: DiagNormal(m, s.exp()).entropy(), mean, log_std)
    gradcheck(lambda m, s: DiagNormal(m, s.exp()).rsample(np.random.default_rng(4)), mean, log_std)


def test_tanh_normal() -> None:
    mean, log_std = params()
    dist = TanhNormal(mean * 10.0, log_std.exp())  # large |u| must stay finite
    action, log_prob = dist.rsample(np.random.default_rng(0))
    assert action.shape == (5, 2) and log_prob.shape == (5,)
    assert np.all(np.abs(action.data) <= 1.0) and np.all(np.isfinite(log_prob.data))
    np.testing.assert_array_equal(dist.mode(), np.tanh(mean.data * 10.0))
    gradcheck(
        lambda m, s: _summed(TanhNormal(m, s.exp()).rsample(np.random.default_rng(5))),
        mean,
        log_std,
    )


def _summed(sample: tuple[Tensor, Tensor]) -> Tensor:
    action, log_prob = sample
    return action.sum() + log_prob.sum()
