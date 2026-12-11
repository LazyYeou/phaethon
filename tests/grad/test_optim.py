import numpy as np
import pytest

from phaethon.grad import Tensor, optim


def param(*values: float) -> Tensor:
    return Tensor(np.array(values), requires_grad=True)


def test_sgd_step_and_momentum() -> None:
    p = param(1.0, 2.0)
    opt = optim.SGD([p], lr=0.1, momentum=0.9)
    for _ in range(2):
        p.grad = np.array([1.0, -1.0])
        opt.step()
    # buf: 1 then 1.9 -> total move 0.1 * 2.9
    np.testing.assert_allclose(p.data, [1.0 - 0.29, 2.0 + 0.29])


def test_skips_params_without_grad() -> None:
    p = param(1.0)
    for opt in (optim.SGD([p], lr=0.1), optim.Adam([p]), optim.AdamW([p])):
        opt.step()
    np.testing.assert_array_equal(p.data, [1.0])


def test_zero_grad() -> None:
    p = param(1.0)
    p.grad = np.ones(1)
    optim.SGD([p], lr=0.1).zero_grad()
    assert p.grad is None


def test_adam_first_step_moves_by_lr() -> None:
    p = param(0.0, 0.0)
    p.grad = np.array([5.0, -0.01])
    optim.Adam([p], lr=0.01).step()
    np.testing.assert_allclose(p.data, [-0.01, 0.01], rtol=1e-5)


def test_adam_minimizes_quadratic() -> None:
    p = param(3.0, -4.0)
    opt = optim.Adam([p], lr=0.1)
    for _ in range(300):
        opt.zero_grad()
        (p * p).sum().backward()
        opt.step()
    np.testing.assert_allclose(p.data, [0.0, 0.0], atol=1e-2)


def test_keeps_float32() -> None:
    p = Tensor(np.ones(3, dtype=np.float32), requires_grad=True)
    p.grad = np.ones(3, dtype=np.float32)
    optim.AdamW([p], weight_decay=0.1).step()
    assert p.data.dtype == np.float32


def test_clip_grad_norm() -> None:
    a, b = param(0.0), param(0.0, 0.0)
    a.grad, b.grad = np.array([3.0]), np.array([0.0, 4.0])
    norm = optim.clip_grad_norm_([a, b], max_norm=1.0)
    assert norm == pytest.approx(5.0)
    np.testing.assert_allclose(np.concatenate([a.grad, b.grad]), [0.6, 0.0, 0.8], rtol=1e-5)
    # under the limit: untouched
    assert optim.clip_grad_norm_([a, b], max_norm=10.0) == pytest.approx(1.0, rel=1e-5)
    np.testing.assert_allclose(a.grad, [0.6], rtol=1e-5)


def test_linear_lr() -> None:
    opt = optim.SGD([param(0.0)], lr=1.0)
    sched = optim.LinearLR(opt, total_iters=4)
    lrs = [opt.lr]
    for _ in range(6):
        sched.step()
        lrs.append(opt.lr)
    np.testing.assert_allclose(lrs, [1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0])
