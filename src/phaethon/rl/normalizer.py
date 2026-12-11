"""Running statistics for observation and reward normalization."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]


class RunningMeanStd:
    """Mean and variance over all batches seen, merged with Chan et al.'s parallel update."""

    def __init__(self, shape: tuple[int, ...] = (), clip: float = 10.0, eps: float = 1e-8) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4
        self.clip = clip
        self.eps = eps

    def update(self, batch: Array) -> None:
        """batch: (B, *shape)."""
        b_mean, b_var, b_count = batch.mean(axis=0), batch.var(axis=0), batch.shape[0]
        delta = b_mean - self.mean
        total = self.count + b_count
        self.mean = self.mean + delta * b_count / total
        m2 = self.var * self.count + b_var * b_count + delta**2 * self.count * b_count / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x: Array) -> NDArray[np.float32]:
        """(x - mean) / std, clipped to [-clip, clip]."""
        z = (x - self.mean) / np.sqrt(self.var + self.eps)
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Array]:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": np.array(self.count)}

    def load_state_dict(self, state: dict[str, Array]) -> None:
        self.mean = np.array(state["mean"], dtype=np.float64)
        self.var = np.array(state["var"], dtype=np.float64)
        self.count = float(state["count"])


class RewardScaler:
    """Divide rewards by the running std of the discounted return (no mean shift),
    as in the PPO implementation details of Huang et al. 2022."""

    def __init__(self, num_envs: int, gamma: float) -> None:
        self.gamma = gamma
        self.returns = np.zeros(num_envs)
        self.rms = RunningMeanStd(shape=())

    def __call__(self, rewards: Array, ends: NDArray[np.bool_]) -> NDArray[np.float32]:
        """rewards, ends: (N,). Returns scaled rewards (N,)."""
        self.returns = self.returns * self.gamma + rewards
        self.rms.update(self.returns)
        self.returns[ends] = 0.0
        scaled = rewards / np.sqrt(self.rms.var + self.rms.eps)
        return np.clip(scaled, -self.rms.clip, self.rms.clip).astype(np.float32)
