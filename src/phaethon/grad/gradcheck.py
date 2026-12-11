"""Numerical gradient check by central differences."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from phaethon.grad.tensor import Array, Tensor


class GradcheckError(AssertionError):
    """Analytical and numerical gradients disagree."""


def gradcheck(
    fn: Callable[..., Tensor],
    *inputs: Tensor,
    eps: float = 1e-6,
    atol: float = 1e-6,
    rtol: float = 1e-4,
    seed: int = 0,
) -> None:
    """Check ``fn``'s backward against central differences.

    Compares the gradient of ``sum(fn(*inputs) * v)`` for a random upstream ``v``,
    which tests the full vector-Jacobian product of ``fn``. Inputs must be float64;
    those with ``requires_grad=False`` are skipped. Each input's ``.grad`` is reset.

    Raises: GradcheckError naming the first input whose gradient is off.
    """
    for t in inputs:
        if t.dtype != np.float64:
            raise ValueError(f"gradcheck needs float64 inputs, got {t.dtype}")

    out = fn(*inputs)
    v = np.random.default_rng(seed).standard_normal(out.shape)

    def loss() -> float:
        return float(np.sum(fn(*inputs).data * v))

    for t in inputs:
        t.grad = None
    out.backward(v)

    for i, t in enumerate(inputs):
        if not t.requires_grad:
            continue
        analytic: Array = t.grad if t.grad is not None else np.zeros_like(t.data)
        numeric = np.zeros_like(t.data)
        for idx in np.ndindex(t.shape):
            orig = t.data[idx]
            t.data[idx] = orig + eps
            plus = loss()
            t.data[idx] = orig - eps
            minus = loss()
            t.data[idx] = orig
            numeric[idx] = (plus - minus) / (2 * eps)

        err = np.abs(analytic - numeric)
        if np.any(err > atol + rtol * np.abs(numeric)):
            raise GradcheckError(
                f"input {i}: max abs error {err.max():.3e}\n"
                f"analytic:\n{analytic}\nnumeric:\n{numeric}"
            )
