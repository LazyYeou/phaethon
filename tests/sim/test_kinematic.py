import numpy as np
import pytest

from phaethon.sim.kinematic import kinematic_step
from phaethon.sim.params import VehicleParams, load_vehicle
from phaethon.sim.state import CarState

DT = 0.01
P = load_vehicle("open_wheel")


def run(state: CarState, steer: float, pedal: float, seconds: float) -> list[CarState]:
    n = state.x.shape[0]
    out = []
    for _ in range(round(seconds / DT)):
        state = kinematic_step(state, P, np.full(n, steer), np.full(n, pedal), DT)
        out.append(state)
    return out


def test_params_loaded_from_yaml() -> None:
    assert isinstance(P, VehicleParams)
    assert P.mass == 800.0 and P.wheelbase == pytest.approx(3.6)


def test_straight_acceleration_is_monotonic_and_limited_by_drag() -> None:
    states = run(CarState.zeros(1), 0.0, 1.0, 60.0)
    v = np.array([s.vx[0] for s in states])
    assert np.all(np.diff(v) >= -1e-9)
    # top speed where power / v balances drag: P = 0.5 rho CdA v^3
    v_max = (P.max_power / (0.5 * P.rho * P.cd_a)) ** (1 / 3)
    assert v[-1] == pytest.approx(v_max, rel=0.02)
    assert abs(states[-1].y[0]) < 1e-9  # straight line
    assert v[round(1 / DT) - 1] <= P.max_drive_accel * 1.0 + 1e-6  # traction-limited launch


def test_braking_stops_without_reversing() -> None:
    start = CarState.zeros(1)
    start.vx[:] = 50.0
    states = run(start, 0.0, -1.0, 10.0)
    assert states[-1].vx[0] == 0.0
    assert min(s.vx[0] for s in states) >= 0.0


def test_steering_rate_limit() -> None:
    states = run(CarState.zeros(1), 1.0, 0.0, 0.1)
    assert states[-1].delta[0] == pytest.approx(P.max_steer_rate * 0.1, rel=1e-6)


def test_low_speed_turn_radius_matches_bicycle_geometry() -> None:
    start = CarState.zeros(1)
    start.vx[:] = 5.0
    start.delta[:] = P.max_steer
    states = run(start, 1.0, 0.0, 20.0)
    beta = np.arctan(P.lr / P.wheelbase * np.tan(P.max_steer))
    radius = P.lr / np.sin(beta)
    xy = np.array([[s.x[0], s.y[0]] for s in states])
    # the CoG circles at R = lr / sin(beta) around a centre perpendicular to its velocity,
    # which points along psi + beta (psi = 0 at the start)
    centre = radius * np.array([-np.sin(beta), np.cos(beta)])
    np.testing.assert_allclose(np.linalg.norm(xy - centre, axis=1), radius, rtol=0.02)


def test_lateral_acceleration_respects_grip_limit() -> None:
    start = CarState.zeros(1)
    start.vx[:] = 70.0
    start.delta[:] = P.max_steer
    s = run(start, 1.0, 0.0, 1.0)[-1]
    v = np.hypot(s.vx[0], s.vy[0])
    a_lat = v * s.r[0]
    limit = P.mu * (9.81 + 0.5 * P.rho * P.cl_a * v**2 / P.mass)
    assert a_lat <= limit * 1.001
    assert a_lat > 0.9 * limit  # full lock at speed saturates the tyres


def test_vectorized_matches_individual_and_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    n = 16
    start = CarState.zeros(n)
    start.vx[:] = rng.uniform(0, 80, n)
    steer, pedal = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    batch = start
    for _ in range(200):
        batch = kinematic_step(batch, P, steer, pedal, DT)
    for i in range(0, n, 5):
        single = start.select(np.array([i]))
        for _ in range(200):
            single = kinematic_step(single, P, steer[[i]], pedal[[i]], DT)
        for field in CarState.FIELDS:
            np.testing.assert_array_equal(getattr(single, field), getattr(batch, field)[[i]])
