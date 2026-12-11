import numpy as np
import pytest

from phaethon.rl.buffers import RolloutBuffer, compute_gae
from phaethon.rl.normalizer import RewardScaler, RunningMeanStd


def gae_reference(
    rewards: np.ndarray,
    values: np.ndarray,
    ends: np.ndarray,
    last_value: float,
    g: float,
    lam: float,
) -> np.ndarray:
    """Direct definition: A_t = sum_k (g lam)^k delta_{t+k}, stopping at episode ends."""
    T = len(rewards)
    next_values = np.append(values[1:], last_value)
    deltas = rewards + g * next_values * (1 - ends) - values
    adv = np.zeros(T)
    for t in range(T):
        weight = 1.0
        for k in range(t, T):
            adv[t] += weight * deltas[k]
            if ends[k]:
                break
            weight *= g * lam
    return adv


@pytest.mark.parametrize("lam", [0.0, 0.95, 1.0])
def test_gae_matches_reference(lam: float) -> None:
    rng = np.random.default_rng(0)
    T, N = 12, 3
    rewards, values = rng.standard_normal((T, N)), rng.standard_normal((T, N))
    ends = (rng.random((T, N)) < 0.2).astype(np.float64)
    last = rng.standard_normal(N)
    adv = compute_gae(rewards, values, ends, last, gamma=0.9, lam=lam)
    for n in range(N):
        ref = gae_reference(rewards[:, n], values[:, n], ends[:, n], last[n], 0.9, lam)
        np.testing.assert_allclose(adv[:, n], ref)


def test_gae_lambda_one_is_discounted_return_minus_value() -> None:
    rewards = np.ones((4, 1))
    values = np.zeros((4, 1))
    adv = compute_gae(rewards, values, np.zeros((4, 1)), np.array([10.0]), gamma=0.5, lam=1.0)
    np.testing.assert_allclose(adv[0, 0], 1 + 0.5 + 0.25 + 0.125 + 0.0625 * 10)


def test_rollout_buffer_flatten_and_minibatches() -> None:
    buf = RolloutBuffer(num_steps=4, num_envs=2, obs_dim=3, act_dim=1)
    for t in range(4):
        buf.add(
            t,
            np.full((2, 3), t),
            np.full((2, 1), t),
            np.zeros(2),
            np.ones(2),
            np.zeros(2),
            np.zeros(2),
        )
    buf.finish(last_value=np.zeros(2), gamma=1.0, lam=1.0)
    np.testing.assert_allclose(buf.returns[:, 0], [4, 3, 2, 1])
    batches = list(buf.minibatches(num_minibatches=4, rng=np.random.default_rng(0)))
    assert len(batches) == 4 and all(len(b["obs"]) == 2 for b in batches)
    seen = np.sort(np.concatenate([b["obs"][:, 0] for b in batches]))
    np.testing.assert_array_equal(seen, [0, 0, 1, 1, 2, 2, 3, 3])


def test_running_mean_std_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(3.0, 2.0, (1000, 4))
    rms = RunningMeanStd(shape=(4,))
    for chunk in np.array_split(data, 7):
        rms.update(chunk)
    np.testing.assert_allclose(rms.mean, data.mean(0), rtol=1e-3)
    np.testing.assert_allclose(rms.var, data.var(0), rtol=1e-3)
    z = rms.normalize(data)
    assert np.abs(z.mean()) < 0.01 and z.std() == pytest.approx(1.0, rel=0.01)
    assert np.abs(rms.normalize(np.full((1, 4), 1e6))).max() <= 10.0


def test_running_mean_std_state_round_trip() -> None:
    a, b = RunningMeanStd((2,)), RunningMeanStd((2,))
    a.update(np.random.default_rng(0).standard_normal((50, 2)))
    b.load_state_dict(a.state_dict())
    np.testing.assert_array_equal(a.normalize(np.ones((1, 2))), b.normalize(np.ones((1, 2))))


def test_reward_scaler_resets_return_at_episode_end() -> None:
    scaler = RewardScaler(num_envs=2, gamma=0.5)
    scaler(np.array([1.0, 1.0]), ends=np.array([True, False]))
    np.testing.assert_allclose(scaler.returns, [0.0, 1.0])
    out = scaler(np.array([2.0, 2.0]), ends=np.array([False, False]))
    assert out.shape == (2,) and np.all(np.isfinite(out))
