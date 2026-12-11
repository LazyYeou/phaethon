import numpy as np
import pytest

from phaethon.grad import Tensor, nn
from phaethon.grad.gradcheck import gradcheck


def mlp(seed: int = 0) -> nn.Sequential:
    rng = np.random.default_rng(seed)
    return nn.Sequential(nn.Linear(3, 8, rng=rng), nn.Tanh(), nn.Linear(8, 2, rng=rng))


def test_linear_shapes_and_default_init() -> None:
    layer = nn.Linear(4, 5, rng=np.random.default_rng(0))
    assert layer.weight.shape == (4, 5)
    assert layer.bias is not None and layer.bias.shape == (5,)
    assert layer.weight.dtype == np.float32
    assert np.abs(layer.weight.data).max() <= 1 / np.sqrt(4)
    assert layer(Tensor(np.ones((7, 4), dtype=np.float32))).shape == (7, 5)
    assert nn.Linear(4, 5, bias=False).bias is None


def test_parameters_are_found_recursively_in_order() -> None:
    names = [name for name, _ in mlp().named_parameters()]
    assert names == ["layers.0.weight", "layers.0.bias", "layers.2.weight", "layers.2.bias"]
    assert all(p.requires_grad for p in mlp().parameters())


def test_state_dict_round_trip() -> None:
    src, dst = mlp(seed=0), mlp(seed=1)
    dst.load_state_dict(src.state_dict())
    x = Tensor(np.random.default_rng(2).standard_normal((4, 3)).astype(np.float32))
    np.testing.assert_array_equal(src(x).data, dst(x).data)


def test_state_dict_is_a_copy() -> None:
    model = mlp()
    state = model.state_dict()
    state["layers.0.bias"][:] = 123.0
    assert not np.any(model.parameters()[1].data == 123.0)


def test_load_state_dict_rejects_mismatch() -> None:
    model, state = mlp(), mlp().state_dict()
    with pytest.raises(KeyError):
        model.load_state_dict({k: v for k, v in state.items() if k != "layers.2.bias"})
    state["layers.0.weight"] = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        model.load_state_dict(state)


def test_zero_grad() -> None:
    model = mlp()
    model(Tensor(np.ones((2, 3), dtype=np.float32))).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.zero_grad()
    assert all(p.grad is None for p in model.parameters())


def test_mlp_gradcheck() -> None:
    model = nn.Sequential(
        nn.Linear(3, 4, dtype=np.float64), nn.ReLU(), nn.Linear(4, 1, dtype=np.float64)
    )
    x = Tensor(np.random.default_rng(0).standard_normal((5, 3)))
    gradcheck(lambda *_: model(x).mean(), *model.parameters())


def test_losses() -> None:
    pred = Tensor(np.array([0.0, 0.5, 3.0, -2.0]), requires_grad=True)
    target = Tensor(np.zeros(4))
    assert nn.mse_loss(pred, target).item() == pytest.approx((0.25 + 9 + 4) / 4)
    # huber(delta=1): 0.5 d^2 inside, |d| - 0.5 outside
    assert nn.huber_loss(pred, target).item() == pytest.approx((0.125 + 2.5 + 1.5) / 4)
    gradcheck(lambda p: nn.huber_loss(p, target, delta=1.0), pred)
