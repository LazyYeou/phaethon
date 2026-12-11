"""Action distributions for policy-gradient (PPO) and reparameterized (SAC) agents."""

from __future__ import annotations

import numpy as np

from phaethon.grad.tensor import Array, Tensor, no_grad

LOG_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))
LOG_2 = float(np.log(2.0))


class DiagNormal:
    """Normal distribution with diagonal covariance over the last axis.

    mean: (..., A). std: broadcastable to mean, e.g. (A,) for a state-independent log-std.
    log_prob and entropy sum over the action axis and return (...,).
    """

    def __init__(self, mean: Tensor, std: Tensor) -> None:
        self.mean = mean
        # Multiplying by ones broadcasts std to mean's shape; grads unbroadcast back.
        self.std = std * np.ones(mean.shape, dtype=mean.dtype)

    def _noise(self, rng: np.random.Generator) -> Array:
        return rng.standard_normal(self.mean.shape).astype(self.mean.dtype)

    def sample(self, rng: np.random.Generator) -> Array:
        """Draw a sample without recording a graph. Returns (..., A)."""
        return np.asarray(self.mean.data + self.std.data * self._noise(rng))

    def rsample(self, rng: np.random.Generator) -> Tensor:
        """Reparameterized sample mean + std * eps, differentiable in mean and std."""
        return self.mean + self.std * self._noise(rng)

    def log_prob(self, x: Tensor | Array) -> Tensor:
        z = (x - self.mean) / self.std
        return (-0.5 * z * z - self.std.log() - LOG_SQRT_2PI).sum(axis=-1)

    def entropy(self) -> Tensor:
        return (self.std.log() + (0.5 + LOG_SQRT_2PI)).sum(axis=-1)


class TanhNormal:
    """tanh(u) with u ~ DiagNormal(mean, std): actions squashed into (-1, 1) (SAC)."""

    def __init__(self, mean: Tensor, std: Tensor) -> None:
        self.base = DiagNormal(mean, std)

    def rsample(self, rng: np.random.Generator) -> tuple[Tensor, Tensor]:
        """Reparameterized action and its log-probability.

        Returns: action (..., A) in (-1, 1) and log_prob (...,), including the tanh
        log-det-Jacobian correction log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u)),
        written this way to stay finite when |u| is large.
        """
        u = self.base.rsample(rng)
        log_det = (2.0 * (LOG_2 - u - (-2.0 * u).softplus())).sum(axis=-1)
        return u.tanh(), self.base.log_prob(u) - log_det

    def sample(self, rng: np.random.Generator) -> Array:
        with no_grad():
            return self.rsample(rng)[0].data

    def mode(self) -> Array:
        """Deterministic action tanh(mean), for evaluation. Returns (..., A)."""
        return np.tanh(self.base.mean.data)
