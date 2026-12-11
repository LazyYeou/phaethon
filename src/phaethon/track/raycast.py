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
    back: int = 10,
    ahead: int = 120,
) -> F64:
    """Distance along each ray to the nearest boundary segment, capped at ``max_dist``.

    x, y, yaw, idx: (N,) car poses and their centerline index. Only boundary segments with
    index in idx-back .. idx+ahead are tested, so distant parts of the circuit (e.g. the
    other side of a crossover) are invisible. Returns (N, R) metres.
    """
    k = (idx[:, None] + np.arange(-back, ahead)) % track.num_points  # (N, K)
    k1 = (k + 1) % track.num_points
    a = np.concatenate([track.left[k], track.right[k]], axis=1).astype(np.float32)  # (N, S, 2)
    e = np.concatenate([track.left[k1], track.right[k1]], axis=1).astype(np.float32) - a
    a -= np.stack([x, y], axis=-1).astype(np.float32)[:, None, :]  # relative to the car
    ax, ay, ex, ey = a[..., 0], a[..., 1], e[..., 0], e[..., 1]  # (N, S) each

    heading = (yaw[:, None] + angles).astype(np.float32)  # (N, R)
    dx, dy = np.cos(heading)[:, :, None], np.sin(heading)[:, :, None]  # (N, R, 1)

    # ray p + t d meets segment a + u e: t = (a x e) / (d x e), u = (a x d) / (d x e).
    # a x e does not depend on the ray, so it is computed once per segment.
    denom = dx * ey[:, None, :] - dy * ex[:, None, :]  # (N, R, S)
    t_num = (ax * ey - ay * ex)[:, None, :]
    u_num = ax[:, None, :] * dy - ay[:, None, :] * dx
    with np.errstate(divide="ignore", invalid="ignore"):
        t = t_num / denom
        u = u_num / denom
    hit = (t >= 0.0) & (u >= 0.0) & (u <= 1.0)  # parallel segments give inf/nan: no hit
    dist = np.where(hit, t, np.inf).min(axis=-1)
    return np.asarray(np.minimum(dist, max_dist), dtype=np.float64)
