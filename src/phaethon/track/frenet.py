"""Local Frenet projection: world pose -> (arc length s, lateral offset d, heading error).

The nearest centerline point is searched only in a window around the previous index, so
the cost is O(1) per car and a car can never "jump" to a different part of the circuit
(for example across the Suzuka crossover).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from phaethon.track.spline import Track

F64 = NDArray[np.float64]


class Frenet(NamedTuple):
    s: F64  # (N,) arc length in [0, length), m
    d: F64  # (N,) signed lateral offset, positive to the left of travel, m
    heading_err: F64  # (N,) car yaw minus centerline heading, wrapped to (-pi, pi], rad
    idx: NDArray[np.int64]  # (N,) nearest centerline index, the hint for the next call


def wrap_angle(a: F64) -> F64:
    return np.asarray((a + np.pi) % (2 * np.pi) - np.pi)


def project(
    track: Track,
    x: F64,
    y: F64,
    yaw: F64,
    hint_idx: NDArray[np.int64],
    back: int = 10,
    ahead: int = 40,
) -> Frenet:
    """Project N poses. x, y, yaw, hint_idx: (N,). Searches indices hint-back .. hint+ahead."""
    offsets = np.arange(-back, ahead + 1)
    cand = (hint_idx[:, None] + offsets) % track.num_points  # (N, K)
    d2 = (x[:, None] - track.x[cand]) ** 2 + (y[:, None] - track.y[cand]) ** 2
    idx = cand[np.arange(len(x)), np.argmin(d2, axis=1)]

    px, py = x - track.x[idx], y - track.y[idx]
    psi = track.psi[idx]
    along = px * np.cos(psi) + py * np.sin(psi)
    lateral = px * track.normal[idx, 0] + py * track.normal[idx, 1]
    s = (track.s[idx] + along) % track.length
    return Frenet(s, lateral, wrap_angle(yaw - psi), idx)


def progress(s_new: F64, s_old: F64, length: float) -> F64:
    """Signed arc-length travelled, correct across the start/finish line. (N,) metres."""
    return np.asarray((s_new - s_old + length / 2) % length - length / 2)


def nearest_index(track: Track, x: float, y: float) -> int:
    """Global nearest centerline index; only for initialization (O(M))."""
    return int(np.argmin((track.x - x) ** 2 + (track.y - y) ** 2))
