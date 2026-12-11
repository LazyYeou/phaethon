"""nn layers and losses match torch.nn on random float64 inputs."""

import hypothesis.extra.numpy as hnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from phaethon.grad import Tensor, nn

torch = pytest.importorskip("torch")
F = torch.nn.functional
TOL = 1e-9


def floats(lo: float = -3.0, hi: float = 3.0) -> st.SearchStrategy[float]:
    return st.floats(lo, hi, allow_nan=False, allow_subnormal=False)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**31), batch=st.integers(1, 6))
def test_mlp_matches_torch(seed: int, batch: int) -> None:
    rng = np.random.default_rng(seed)
    ours = nn.Sequential(
        nn.Linear(4, 6, rng=rng, dtype=np.float64),
        nn.Tanh(),
        nn.Linear(6, 5, rng=rng, dtype=np.float64),
        nn.ReLU(),
        nn.Linear(5, 2, rng=rng, dtype=np.float64),
    )
    theirs = torch.nn.Sequential(
        torch.nn.Linear(4, 6),
        torch.nn.Tanh(),
        torch.nn.Linear(6, 5),
        torch.nn.ReLU(),
        torch.nn.Linear(5, 2),
    ).double()
    our_linears = [m for m in ours.layers if isinstance(m, nn.Linear)]
    their_linears = [m for m in theirs if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for o, t in zip(our_linears, their_linears, strict=True):
            t.weight.copy_(torch.tensor(o.weight.data.T))  # torch stores (out, in)
            t.bias.copy_(torch.tensor(o.bias.data))

    x = rng.standard_normal((batch, 4))
    target = rng.standard_normal((batch, 2))
    loss = nn.mse_loss(ours(Tensor(x)), Tensor(target))
    loss.backward()
    t_loss = F.mse_loss(theirs(torch.tensor(x)), torch.tensor(target))
    t_loss.backward()

    assert loss.item() == pytest.approx(t_loss.item(), rel=TOL, abs=TOL)
    for o, t in zip(our_linears, their_linears, strict=True):
        np.testing.assert_allclose(o.weight.grad, t.weight.grad.numpy().T, rtol=TOL, atol=TOL)
        np.testing.assert_allclose(o.bias.grad, t.bias.grad.numpy(), rtol=TOL, atol=TOL)


@pytest.mark.parametrize("loss", ["mse", "huber"])
@settings(max_examples=30, deadline=None)
@given(
    data=st.data(),
    shape=hnp.array_shapes(min_dims=1, max_dims=2, max_side=6),
    delta=st.sampled_from([0.5, 1.0, 2.0]),
)
def test_losses_match_torch(
    loss: str, data: st.DataObject, shape: tuple[int, ...], delta: float
) -> None:
    pred = data.draw(hnp.arrays(np.float64, shape, elements=floats()))
    target = data.draw(hnp.arrays(np.float64, shape, elements=floats()))
    p = Tensor(pred.copy(), requires_grad=True)
    tp = torch.tensor(pred, requires_grad=True)
    if loss == "mse":
        out, t_out = nn.mse_loss(p, Tensor(target)), F.mse_loss(tp, torch.tensor(target))
    else:
        out = nn.huber_loss(p, Tensor(target), delta=delta)
        t_out = F.huber_loss(tp, torch.tensor(target), delta=delta)
    out.backward()
    t_out.backward()
    assert out.item() == pytest.approx(t_out.item(), rel=TOL, abs=TOL)
    np.testing.assert_allclose(p.grad, tp.grad.numpy(), rtol=TOL, atol=TOL)
