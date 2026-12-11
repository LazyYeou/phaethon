"""In-place weight initializers and ``.npz`` (de)serialization of state dicts."""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike

import numpy as np

from phaethon.grad.tensor import Array, Tensor


def _rng(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def orthogonal_(
    tensor: Tensor, gain: float = 1.0, rng: np.random.Generator | None = None
) -> Tensor:
    """Fill a 2-D tensor with a (semi-)orthogonal matrix times ``gain`` (Saxe et al. 2014).

    tensor: (rows, cols). The smaller dimension gets orthonormal vectors.
    """
    rows, cols = tensor.shape
    flat = _rng(rng).standard_normal((max(rows, cols), min(rows, cols)))
    q, r = np.linalg.qr(flat)
    q *= np.sign(np.diag(r))  # makes the decomposition unique, so q is uniformly distributed
    if rows < cols:
        q = q.T
    tensor.data[...] = gain * q
    return tensor


def xavier_uniform_(
    tensor: Tensor, gain: float = 1.0, rng: np.random.Generator | None = None
) -> Tensor:
    """Fill a 2-D (fan_in, fan_out) tensor from U(-a, a), a = gain*sqrt(6/(fan_in+fan_out))."""
    fan_in, fan_out = tensor.shape
    bound = gain * np.sqrt(6.0 / (fan_in + fan_out))
    tensor.data[...] = _rng(rng).uniform(-bound, bound, tensor.shape)
    return tensor


def save(state: Mapping[str, Array], path: str | PathLike[str]) -> None:
    """Write a state dict (name -> array) to an uncompressed ``.npz`` file."""
    np.savez(path, allow_pickle=False, **state)


def load(path: str | PathLike[str]) -> dict[str, Array]:
    """Read a state dict written by ``save``. Pickled objects are refused."""
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
