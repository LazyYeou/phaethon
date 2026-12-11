"""Vectorized distance-to-boundary rays ("lidar") against a local window of the track edges."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from phaethon.track.spline import Track

F64 = NDArray[np.float64]
RAY_ANGLES = np.deg2rad(np.linspace(-90.0, 90.0, 11))  # relative to car heading


def raycast(
    track: Track,
    x: F64,
    y: F64,
    yaw: F64,
    idx: NDArray[np.int64],
    angles: F64 = RAY_ANGLES,
    max_dist: float = 100.0,
    back: int = 30,
    ahead: int = 130,
) -> F64:
    """Distance along each ray to the nearest boundary segment, capped at ``max_dist``.

    x, y, yaw, idx: (N,) car poses and their centerline index. Only boundary segments with
    index in idx-back .. idx+ahead are tested, so distant parts of the circuit (e.g. the
    other side of a crossover) are invisible. Returns (N, R) metres.
    """
    k = (idx[:, None] + np.arange(-back, ahead)) % track.num_points  # (N, K)
    k1 = (k + 1) % track.num_points
    a = np.concatenate([track.left[k], track.right[k]], axis=1)  # (N, S, 2)
    e = np.concatenate([track.left[k1], track.right[k1]], axis=1) - a

    heading = yaw[:, None] + angles  # (N, R)
    d = np.stack([np.cos(heading), np.sin(heading)], axis=-1)[:, :, None, :]  # (N, R, 1, 2)
    ap = (a - np.stack([x, y], axis=-1)[:, None, :])[:, None, :, :]  # (N, 1, S, 2)
    e = e[:, None, :, :]

    def cross(u: F64, v: F64) -> F64:
        return np.asarray(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])

    denom = cross(d, e)  # (N, R, S)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(ap, e) / denom  # distance along the ray
        u = cross(ap, d) / denom  # position along the segment
    hit = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    dist = np.where(hit, t, np.inf).min(axis=-1)
    return np.asarray(np.minimum(dist, max_dist))
