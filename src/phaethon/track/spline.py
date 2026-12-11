"""Closed-circuit geometry: periodic cubic-spline centerline resampled at uniform arc length."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Track:
    """Centerline sampled every ``ds`` metres in the driving direction. All arrays are (M,)
    except ``left`` and ``right`` (M, 2). ``normal`` points to the left of travel."""

    name: str
    s: F64  # arc length from the start line, m
    x: F64
    y: F64
    psi: F64  # heading of the centerline, rad
    kappa: F64  # curvature, 1/m, positive turning left
    normal: NDArray[np.float64]  # (M, 2) unit left normal
    w_left: F64  # distance from centerline to the left edge, m
    w_right: F64
    left: NDArray[np.float64]  # (M, 2) left boundary polyline
    right: NDArray[np.float64]
    length: float
    ds: float

    @property
    def num_points(self) -> int:
        return len(self.s)


def _periodic(values: F64) -> F64:
    return np.append(values, values[0])


def build_track(
    name: str,
    x: F64,
    y: F64,
    w_right: F64,
    w_left: F64,
    ds: float = 1.0,
) -> Track:
    """Fit a periodic cubic spline through a closed centerline (first point not repeated)
    and resample it at uniform arc length close to ``ds`` metres."""
    if len(x) < 4:
        raise ValueError("need at least 4 centerline points")
    # chord-length parameterization, then exact arc length from a dense evaluation
    chord = np.hypot(np.diff(_periodic(x)), np.diff(_periodic(y)))
    u = np.concatenate([[0.0], np.cumsum(chord)])
    spline = CubicSpline(u, np.stack([_periodic(x), _periodic(y)], axis=1), bc_type="periodic")

    dense_u = np.linspace(0.0, u[-1], 20 * int(np.ceil(u[-1] / ds)) + 1)
    dense_xy = spline(dense_u)
    dense_s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(dense_xy, axis=0).T))])
    length = float(dense_s[-1])

    num = max(round(length / ds), 4)
    s = np.linspace(0.0, length, num, endpoint=False)
    u_s = np.interp(s, dense_s, dense_u)
    xy, d1, d2 = spline(u_s), spline(u_s, 1), spline(u_s, 2)
    psi = np.arctan2(d1[:, 1], d1[:, 0])
    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(d1[:, 0], d1[:, 1]) ** 3
    normal = np.stack([-np.sin(psi), np.cos(psi)], axis=1)

    wl = np.interp(u_s, u, _periodic(w_left))
    wr = np.interp(u_s, u, _periodic(w_right))
    return Track(
        name=name,
        s=s,
        x=xy[:, 0],
        y=xy[:, 1],
        psi=psi,
        kappa=kappa,
        normal=normal,
        w_left=wl,
        w_right=wr,
        left=xy + wl[:, None] * normal,
        right=xy - wr[:, None] * normal,
        length=length,
        ds=length / num,
    )
