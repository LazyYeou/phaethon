from pathlib import Path

import gymnasium as gym
import numpy as np

from phaethon.rl.ppo import PPOConfig, evaluate, train

TINY = PPOConfig(total_steps=512, num_envs=4, num_steps=32, epochs=2, num_minibatches=4, seed=3)


def make_env() -> gym.Env:
    return gym.make("Pendulum-v1")


def test_training_is_deterministic() -> None:
    a, b = train(make_env, TINY), train(make_env, TINY)
    for (name, x), y in zip(
        a.model.state_dict().items(), b.model.state_dict().values(), strict=True
    ):
        np.testing.assert_array_equal(x, y, err_msg=name)


def test_save_load_and_evaluate(tmp_path: Path) -> None:
    agent = train(make_env, TINY)
    path = tmp_path / "agent.npz"
    agent.save(path)
    other = train(make_env, PPOConfig(**{**TINY.__dict__, "total_steps": 128, "seed": 9}))
    other.load(path)
    obs = np.random.default_rng(0).standard_normal((5, 3))
    np.testing.assert_array_equal(agent.act(obs), other.act(obs))
    returns = evaluate(other, make_env, episodes=2, seed=0)
    assert len(returns) == 2 and all(np.isfinite(returns))
