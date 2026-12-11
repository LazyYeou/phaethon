"""Kinematic bicycle model with a grip-limited steering angle and longitudinal forces.

Used for the MVP and as the first curriculum stage before the dynamic tyre model.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from phaethon.sim.params import GRAVITY, VehicleParams
from phaethon.sim.state import CarState

F64 = NDArray[np.float64]


def steer_toward(delta: F64, steer_cmd: F64, p: VehicleParams, dt: float) -> F64:
    """Move the steering angle toward ``steer_cmd * max_steer`` at most max_steer_rate."""
    target = np.clip(steer_cmd, -1.0, 1.0) * p.max_steer
    step = p.max_steer_rate * dt
    return np.asarray(delta + np.clip(target - delta, -step, step))


def longitudinal_accel(v: F64, pedal: F64, p: VehicleParams) -> F64:
    """Drive (power and traction limited), braking (grip limited) and aero drag. (N,) m/s^2."""
    pedal = np.clip(pedal, -1.0, 1.0)
    grip = p.mu * (GRAVITY + 0.5 * p.rho * p.cl_a * v**2 / p.mass)
    drive = np.minimum(p.max_power / (p.mass * np.maximum(v, 1.0)), p.max_drive_accel)
    command = np.where(pedal >= 0.0, pedal * drive, pedal * grip)
    drag = 0.5 * p.rho * p.cd_a * v**2 / p.mass
    return np.asarray(command - drag)


def kinematic_step(
    s: CarState, p: VehicleParams, steer_cmd: F64, pedal: F64, dt: float
) -> CarState:
    """Advance N cars by dt seconds (semi-implicit Euler). steer_cmd, pedal: (N,) in [-1, 1]."""
    v = s.speed
    delta = steer_toward(s.delta, steer_cmd, p, dt)
    v_new = np.maximum(v + longitudinal_accel(v, pedal, p) * dt, 0.0)

    # slip angle at the CoG; capped so that lateral accel v^2 sin(beta) / lr <= grip
    beta = np.arctan(p.lr / p.wheelbase * np.tan(delta))
    a_lat_max = p.mu * (GRAVITY + 0.5 * p.rho * p.cl_a * v_new**2 / p.mass)
    with np.errstate(divide="ignore"):
        sin_cap = np.minimum(1.0, a_lat_max * p.lr / v_new**2)
    beta = np.sign(beta) * np.minimum(np.abs(beta), np.arcsin(sin_cap))

    r = v_new * np.sin(beta) / p.lr
    psi = s.psi + r * dt
    heading = psi + beta
    return CarState(
        x=s.x + v_new * np.cos(heading) * dt,
        y=s.y + v_new * np.sin(heading) * dt,
        psi=psi,
        vx=v_new * np.cos(beta),
        vy=v_new * np.sin(beta),
        r=r,
        delta=delta,
    )
