"""Distribution log-probs, entropies and their gradients match torch.distributions."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from phaethon.grad import Tensor
from phaethon.grad.distributions import DiagNormal, TanhNormal

torch = pytest.importorskip("torch")
D = torch.distributions
TOL = 1e-9


def setup(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((4, 3)) * 2, rng.uniform(-1.5, 1.0, 3), rng.standard_normal((4, 3))


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**31))
def test_diag_normal(seed: int) -> None:
    mean, log_std, x = setup(seed)
    m, s = Tensor(mean, requires_grad=True), Tensor(log_std, requires_grad=True)
    dist = DiagNormal(m, s.exp())
    out = dist.log_prob(x) + dist.entropy()
    out.backward(np.ones(4))

    tm, ts = torch.tensor(mean, requires_grad=True), torch.tensor(log_std, requires_grad=True)
    t_dist = D.Normal(tm, ts.exp())
    t_out = t_dist.log_prob(torch.tensor(x)).sum(-1) + t_dist.entropy().sum(-1)
    t_out.sum().backward()

    np.testing.assert_allclose(out.data, t_out.detach().numpy(), rtol=TOL, atol=TOL)
    np.testing.assert_allclose(m.grad, tm.grad.numpy(), rtol=TOL, atol=TOL)
    np.testing.assert_allclose(s.grad, ts.grad.numpy(), rtol=TOL, atol=TOL)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**31))
def test_tanh_normal_rsample(seed: int) -> None:
    mean, log_std, _ = setup(seed)
    m, s = Tensor(mean, requires_grad=True), Tensor(log_std, requires_grad=True)
    action, log_prob = TanhNormal(m, s.exp()).rsample(np.random.default_rng(seed))
    (action.sum() + log_prob.sum()).backward()

    eps = np.random.default_rng(seed).standard_normal(mean.shape)  # same noise as ours
    tm, ts = torch.tensor(mean, requires_grad=True), torch.tensor(log_std, requires_grad=True)
    u = tm + ts.exp() * torch.tensor(eps)
    t_dist = D.TransformedDistribution(
        D.Normal(tm, ts.exp()), [D.transforms.TanhTransform(cache_size=1)]
    )
    t_action = t_dist.transforms[0](u)
    t_log_prob = t_dist.log_prob(t_action).sum(-1)
    (t_action.sum() + t_log_prob.sum()).backward()

    np.testing.assert_allclose(action.data, t_action.detach().numpy(), rtol=TOL, atol=TOL)
    np.testing.assert_allclose(log_prob.data, t_log_prob.detach().numpy(), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(m.grad, tm.grad.numpy(), rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(s.grad, ts.grad.numpy(), rtol=1e-7, atol=1e-7)
