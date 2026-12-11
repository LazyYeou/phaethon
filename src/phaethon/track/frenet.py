"""Local Frenet projection: world pose -> (arc length s, lateral offset d, heading error).

The nearest centerline point is searched only in a window around the previous index, so
the cost is O(1) per car and a car can never "jump" to a different part of the circuit
(for example across the Suzuka crossover).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from phaethon.track.spline import Track, build_track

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


def clamp_to_track(track: Track, line: Track, margin: float, smooth_m: float = 15.0) -> Track:
    """Pull a closed path back inside the track so it stays ``margin`` metres from both edges.

    Reference racing lines can graze or slightly cross the resampled edges in hairpins; a
    car centred on such a line would be judged off track. Corrections are spread over
    +-``smooth_m`` so the path stays smooth (no curvature spikes).
    """
    m = line.num_points
    idx = np.array([nearest_index(track, line.x[0], line.y[0])])
    corr = np.zeros(m)  # signed lateral shift needed at each point
    nearest = np.zeros(m, dtype=np.int64)
    for i in range(m):
        f = project(track, line.x[[i]], line.y[[i]], line.psi[[i]], idx)
        idx = f.idx
        j = nearest[i] = int(idx[0])
        corr[i] = np.clip(f.d[0], -(track.w_right[j] - margin), track.w_left[j] - margin) - f.d[0]
    if not np.any(corr):
        return line
    half = max(1, round(smooth_m / line.ds))
    offsets = np.arange(-half, half + 1)
    window = (np.arange(m)[:, None] + offsets) % m
    # dilate (largest |shift| nearby, sign kept) so smoothing does not shrink the peak
    dilated = corr[window][np.arange(m), np.argmax(np.abs(corr[window]), axis=1)]
    kernel = np.hanning(2 * half + 3)[1:-1]
    shift = dilated[window] @ (kernel / kernel.sum())
    x = line.x + shift * track.normal[nearest, 0]
    y = line.y + shift * track.normal[nearest, 1]
    ones = np.ones(m)
    return build_track(line.name, x, y, ones, ones, line.ds)
