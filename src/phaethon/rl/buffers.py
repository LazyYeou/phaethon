"""On-policy rollout storage and generalized advantage estimation."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]


def compute_gae(
    rewards: Array, values: Array, ends: Array, last_value: Array, gamma: float, lam: float
) -> Array:
    """Generalized advantage estimation (Schulman et al. 2015).

    rewards, values, ends: (T, N). ``ends[t]`` is 1 if the episode ended after step t
    (terminated or truncated; for truncation the caller adds gamma * V(final_obs) to
    the reward). last_value: (N,) value of the observation after the last step.
    Returns: advantages (T, N).
    """
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    gae = np.zeros_like(last_value)
    for t in reversed(range(T)):
        next_value = values[t + 1] if t + 1 < T else last_value
        nonterminal = 1.0 - ends[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    return adv


class RolloutBuffer:
    """Fixed-size rollout of ``num_steps`` steps from ``num_envs`` parallel envs."""

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int, act_dim: int) -> None:
        shape = (num_steps, num_envs)
        self.obs = np.zeros((*shape, obs_dim), dtype=np.float32)
        self.actions = np.zeros((*shape, act_dim), dtype=np.float32)
        self.log_probs = np.zeros(shape, dtype=np.float32)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.ends = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.advantages = np.zeros(shape, dtype=np.float32)
        self.returns = np.zeros(shape, dtype=np.float32)

    def add(
        self,
        t: int,
        obs: Array,
        action: Array,
        log_prob: Array,
        reward: Array,
        end: Array,
        value: Array,
    ) -> None:
        """Store step t. obs: (N, obs_dim), action: (N, act_dim), the rest: (N,)."""
        self.obs[t] = obs
        self.actions[t] = action
        self.log_probs[t] = log_prob
        self.rewards[t] = reward
        self.ends[t] = end
        self.values[t] = value

    def finish(self, last_value: Array, gamma: float, lam: float) -> None:
        """Compute advantages and value targets (returns = advantages + values)."""
        self.advantages[:] = compute_gae(
            self.rewards, self.values, self.ends, last_value, gamma, lam
        )
        self.returns[:] = self.advantages + self.values

    def minibatches(
        self, num_minibatches: int, rng: np.random.Generator
    ) -> Iterator[dict[str, Array]]:
        """Shuffle all T*N transitions and yield ``num_minibatches`` equal slices."""
        flat = {
            "obs": self.obs.reshape(-1, self.obs.shape[-1]),
            "actions": self.actions.reshape(-1, self.actions.shape[-1]),
            "log_probs": self.log_probs.reshape(-1),
            "advantages": self.advantages.reshape(-1),
            "returns": self.returns.reshape(-1),
            "values": self.values.reshape(-1),
        }
        order = rng.permutation(len(flat["log_probs"]))
        for idx in np.array_split(order, num_minibatches):
            yield {k: v[idx] for k, v in flat.items()}
