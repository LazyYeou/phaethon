from pathlib import Path

import gymnasium as gym
import numpy as np

from phaethon.rl.sac import ReplayBuffer, SACConfig, evaluate, train

TINY = SACConfig(total_steps=300, learning_starts=100, batch_size=32, hidden=16, seed=1)


def make_env() -> gym.Env:
    return gym.make("Pendulum-v1")


def test_replay_buffer_wraps() -> None:
    buf = ReplayBuffer(capacity=3, obs_dim=1, act_dim=1)
    for i in range(5):
        buf.add(np.array([i]), np.array([0.0]), float(i), np.array([i + 1]), i == 4)
    assert buf.size == 3
    np.testing.assert_array_equal(np.sort(buf.rewards), [2.0, 3.0, 4.0])
    batch = buf.sample(10, np.random.default_rng(0))
    assert batch["obs"].shape == (10, 1)
    np.testing.assert_array_equal(batch["next_obs"], batch["obs"] + 1)


def test_training_is_deterministic_and_actions_in_bounds(tmp_path: Path) -> None:
    a, b = train(make_env, TINY), train(make_env, TINY)
    for x, y in zip(a.actor.state_dict().values(), b.actor.state_dict().values(), strict=True):
        np.testing.assert_array_equal(x, y)
    actions = a.act(np.random.default_rng(0).standard_normal((50, 3)) * 10)
    assert np.all(np.abs(actions) <= 2.0)
    a.save(tmp_path / "actor.npz")
    b.load(tmp_path / "actor.npz")
    assert len(evaluate(b, make_env, episodes=1, seed=0)) == 1
