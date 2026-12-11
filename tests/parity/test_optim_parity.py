"""Optimizer trajectories, gradient clipping and LinearLR match torch on float64."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from phaethon.grad import Tensor, optim

torch = pytest.importorskip("torch")
TOL = 1e-9

CONFIGS = {
    "sgd": (optim.SGD, torch.optim.SGD, {"lr": 0.05}),
    "sgd_momentum_wd": (
        optim.SGD,
        torch.optim.SGD,
        {"lr": 0.05, "momentum": 0.9, "weight_decay": 0.01},
    ),
    "adam": (optim.Adam, torch.optim.Adam, {"lr": 0.01}),
    "adam_wd": (optim.Adam, torch.optim.Adam, {"lr": 0.01, "weight_decay": 0.1}),
    "adamw": (optim.AdamW, torch.optim.AdamW, {"lr": 0.01, "weight_decay": 0.1}),
}


@pytest.mark.parametrize("name", CONFIGS)
@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 2**31))
def test_optimizer_trajectory(name: str, seed: int) -> None:
    ours_cls, torch_cls, kwargs = CONFIGS[name]
    rng = np.random.default_rng(seed)
    init = [rng.standard_normal((3, 4)), rng.standard_normal(4)]
    ours = [Tensor(a.copy(), requires_grad=True) for a in init]
    theirs = [torch.tensor(a, requires_grad=True) for a in init]
    opt, t_opt = ours_cls(ours, **kwargs), torch_cls(theirs, **kwargs)

    for _ in range(10):
        grads = [rng.standard_normal(a.shape) for a in init]
        for p, t, g in zip(ours, theirs, grads, strict=True):
            p.grad, t.grad = g.copy(), torch.tensor(g)
        opt.step()
        t_opt.step()

    for p, t in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(p.data, t.detach().numpy(), rtol=TOL, atol=TOL)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**31), max_norm=st.floats(0.1, 10.0))
def test_clip_grad_norm(seed: int, max_norm: float) -> None:
    rng = np.random.default_rng(seed)
    grads = [rng.standard_normal((2, 3)), rng.standard_normal(5)]
    ours = [Tensor(np.zeros_like(g), requires_grad=True) for g in grads]
    theirs = [torch.zeros(g.shape, dtype=torch.float64, requires_grad=True) for g in grads]
    for p, t, g in zip(ours, theirs, grads, strict=True):
        p.grad, t.grad = g.copy(), torch.tensor(g)

    norm = optim.clip_grad_norm_(ours, max_norm)
    t_norm = torch.nn.utils.clip_grad_norm_(theirs, max_norm)

    assert norm == pytest.approx(t_norm.item(), rel=TOL)
    for p, t in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(p.grad, t.grad.numpy(), rtol=TOL, atol=TOL)


def test_linear_lr() -> None:
    p = Tensor(np.zeros(1), requires_grad=True)
    t = torch.zeros(1, requires_grad=True)
    opt = optim.SGD([p], lr=3e-4)
    t_opt = torch.optim.SGD([t], lr=3e-4)
    sched = optim.LinearLR(opt, total_iters=7, start_factor=0.5, end_factor=0.1)
    t_sched = torch.optim.lr_scheduler.LinearLR(
        t_opt, start_factor=0.5, end_factor=0.1, total_iters=7
    )
    for _ in range(10):
        assert opt.lr == pytest.approx(t_opt.param_groups[0]["lr"], rel=1e-12)
        t_opt.step()
        sched.step()
        t_sched.step()
