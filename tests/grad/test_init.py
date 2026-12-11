from pathlib import Path

import numpy as np
import pytest

from phaethon.grad import Tensor, init, nn


@pytest.mark.parametrize("shape", [(8, 3), (3, 8), (5, 5)])
def test_orthogonal(shape: tuple[int, int]) -> None:
    w = Tensor(np.zeros(shape, dtype=np.float32), requires_grad=True)
    init.orthogonal_(w, gain=np.sqrt(2), rng=np.random.default_rng(0))
    assert w.dtype == np.float32 and w.requires_grad
    small = w.data.T @ w.data if shape[0] >= shape[1] else w.data @ w.data.T
    np.testing.assert_allclose(small, 2.0 * np.eye(min(shape)), atol=1e-5)


def test_orthogonal_is_seeded() -> None:
    a, b = Tensor(np.zeros((4, 4))), Tensor(np.zeros((4, 4)))
    init.orthogonal_(a, rng=np.random.default_rng(3))
    init.orthogonal_(b, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(a.data, b.data)


def test_xavier_uniform_bounds_and_variance() -> None:
    w = Tensor(np.zeros((400, 600)))
    init.xavier_uniform_(w, rng=np.random.default_rng(0))
    bound = np.sqrt(6.0 / 1000)
    assert np.abs(w.data).max() <= bound
    assert w.data.var() == pytest.approx(2.0 / 1000, rel=0.02)


def test_npz_round_trip(tmp_path: Path) -> None:
    model = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2, dtype=np.float64))
    path = tmp_path / "model.npz"
    init.save(model.state_dict(), path)
    state = init.load(path)
    assert state.keys() == model.state_dict().keys()
    for k, v in model.state_dict().items():
        np.testing.assert_array_equal(state[k], v)
        assert state[k].dtype == v.dtype
    other = nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 2, dtype=np.float64))
    other.load_state_dict(state)
    np.testing.assert_array_equal(other.parameters()[0].data, model.parameters()[0].data)
