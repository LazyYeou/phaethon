"""Pure Pursuit steering and proportional speed control, vectorized over N cars."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from phaethon.sim.params import GRAVITY, VehicleParams
from phaethon.sim.state import CarState
from phaethon.track.spline import Track

F64 = NDArray[np.float64]


def pure_pursuit_steer(
    path_x: F64,
    path_y: F64,
    state: CarState,
    idx: NDArray[np.int64],
    params: VehicleParams,
    ds: float,
    lookahead_time: float = 0.5,
    min_lookahead: float = 8.0,
) -> F64:
    """Steering command in [-1, 1] toward the path point ``lookahead`` metres ahead of idx.

    path_x, path_y: (M,) closed path sampled every ``ds`` m. idx: (N,) nearest path index.
    """
    lookahead = np.maximum(lookahead_time * state.speed, min_lookahead)
    target = (idx + np.round(lookahead / ds).astype(np.int64)) % len(path_x)
    dx, dy = path_x[target] - state.x, path_y[target] - state.y
    # target in the car frame
    lx = np.cos(state.psi) * dx + np.sin(state.psi) * dy
    ly = -np.sin(state.psi) * dx + np.cos(state.psi) * dy
    alpha = np.arctan2(ly, lx)
    delta = np.arctan(2.0 * params.wheelbase * np.sin(alpha) / np.hypot(lx, ly))
    return np.asarray(np.clip(delta / params.max_steer, -1.0, 1.0))


def curvature_speed_limit(
    track: Track,
    idx: NDArray[np.int64],
    params: VehicleParams,
    preview_m: float = 250.0,
    lat_fraction: float = 0.8,
) -> F64:
    """Highest speed from which each car can still slow down for every corner in the
    next ``preview_m`` metres: min_i sqrt(v_corner_i^2 + 2 a_brake dist_i). (N,) m/s.

    Uses grip without downforce, so it is conservative; the optimal baseline (week 9)
    replaces this with a proper velocity profile.
    """
    a = lat_fraction * params.mu * GRAVITY
    steps = np.arange(0, round(preview_m / track.ds))
    ahead = (idx[:, None] + steps) % track.num_points
    v_corner = np.sqrt(a / np.maximum(np.abs(track.kappa[ahead]), 1e-4))
    return np.asarray(np.min(np.sqrt(v_corner**2 + 2.0 * a * steps * track.ds), axis=1))


def speed_pedal(speed: F64, target: F64, gain: float = 0.5) -> F64:
    """Proportional pedal in [-1, 1] toward the target speed."""
    return np.asarray(np.clip(gain * (target - speed), -1.0, 1.0))
