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


def velocity_profile(
    path: Track, params: VehicleParams, lat_fraction: float = 0.9, v_cap: float = 120.0
) -> F64:
    """Fastest speed along a closed path that respects grip (with downforce), braking,
    power, traction and drag: corner limits, then a backward braking pass and a forward
    acceleration pass, swept twice so the start/finish wrap is consistent. (M,) m/s."""
    p = params
    aero = 0.5 * p.rho * p.cl_a / p.mass  # downforce per v^2, in g-equivalent m^-1
    drag = 0.5 * p.rho * p.cd_a / p.mass
    mu = lat_fraction * p.mu
    k = np.abs(path.kappa)
    # mu (g + aero v^2) = k v^2  ->  v^2 = mu g / (k - mu aero)
    denom = k - mu * aero
    v = np.where(denom > 1e-9, np.sqrt(mu * GRAVITY / np.maximum(denom, 1e-9)), v_cap)
    v = np.minimum(v, v_cap)
    m, ds = len(v), path.ds
    for _ in range(2):
        for i in range(m - 1, -1, -1):  # braking: grip-limited deceleration plus drag
            vn = v[(i + 1) % m]
            decel = mu * (GRAVITY + aero * vn**2) + drag * vn**2
            v[i] = min(v[i], np.sqrt(vn**2 + 2.0 * decel * ds))
        for i in range(m):  # acceleration: power and traction limited, minus drag
            vi = v[i]
            accel = min(p.max_power / (p.mass * max(vi, 1.0)), p.max_drive_accel) - drag * vi**2
            j = (i + 1) % m
            v[j] = min(v[j], np.sqrt(max(vi**2 + 2.0 * accel * ds, 0.0)))
    return np.asarray(v)


class PathFollower:
    """Pure Pursuit on a reference path with a precomputed speed profile, for one car."""

    def __init__(
        self,
        path: Track,
        profile: F64,
        brake_preview_s: float = 0.25,
        lookahead_time: float = 0.25,
    ) -> None:
        self.path = path
        self.profile = profile
        self.lookahead_time = lookahead_time
        self.brake_preview_s = brake_preview_s
        self.idx: NDArray[np.int64] | None = None

    def __call__(self, state: CarState, params: VehicleParams) -> NDArray[np.float64]:
        from phaethon.track.frenet import nearest_index, project

        path = self.path
        if self.idx is None:
            self.idx = np.array([nearest_index(path, state.x[0], state.y[0])])
        self.idx = project(path, state.x, state.y, state.psi, self.idx).idx
        steer = pure_pursuit_steer(
            path.x, path.y, state, self.idx, params, path.ds, self.lookahead_time, min_lookahead=5.0
        )
        # look slightly ahead so the proportional pedal starts braking in time
        ahead = np.round(state.speed * self.brake_preview_s / path.ds).astype(np.int64)
        target = self.profile[(self.idx + ahead) % path.num_points]
        return np.stack([steer, speed_pedal(state.speed, target)], axis=1)
