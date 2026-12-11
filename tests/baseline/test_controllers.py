import numpy as np
import pytest

from phaethon.baseline.controllers import PathFollower, velocity_profile
from phaethon.env import EnvConfig, PhaethonVecEnv
from phaethon.eval.telemetry import record_lap
from phaethon.sim.params import GRAVITY, load_vehicle
from phaethon.track.spline import Track, build_track

P = load_vehicle("open_wheel")


def stadium(radius: float = 60.0, straight: float = 400.0) -> Track:
    theta = np.linspace(0, np.pi, 200, endpoint=False)
    bottom = np.stack([np.linspace(0, straight, 400, endpoint=False), np.zeros(400)], 1)
    right = np.stack([straight + radius * np.sin(theta), radius - radius * np.cos(theta)], 1)
    top = np.stack([np.linspace(straight, 0, 400, endpoint=False), np.full(400, 2 * radius)], 1)
    left = np.stack([-radius * np.sin(theta), radius + radius * np.cos(theta)], 1)
    pts = np.concatenate([bottom, right, top, left])
    w = np.full(len(pts), 7.0)
    return build_track("stadium", pts[:, 0], pts[:, 1], w, w)


def test_constant_radius_profile_matches_grip_limit() -> None:
    theta = np.linspace(0, 2 * np.pi, 800, endpoint=False)
    w = np.ones(800)
    circle = build_track("c", 120 * np.cos(theta), 120 * np.sin(theta), w, w)
    v = velocity_profile(circle, P, lat_fraction=1.0)
    aero = 0.5 * P.rho * P.cl_a / P.mass
    expected = np.sqrt(P.mu * GRAVITY / (1 / 120 - P.mu * aero))
    np.testing.assert_allclose(v, expected, rtol=0.01)


def test_profile_brakes_before_corners_within_grip() -> None:
    track = stadium()
    v = velocity_profile(track, P, lat_fraction=0.9)
    corner = v[np.abs(track.kappa) > 1 / 70].max()
    assert v.max() > 2 * corner  # fast on the straights, slow in the turns
    # deceleration between samples never exceeds grip with downforce plus drag
    dv2 = (v[:-1] ** 2 - v[1:] ** 2) / (2 * track.ds)
    limit = (
        P.mu * (GRAVITY + 0.5 * P.rho * P.cl_a * v[1:] ** 2 / P.mass)
        + 0.5 * P.rho * P.cd_a * v[1:] ** 2 / P.mass
    )
    assert np.all(dv2 <= limit * 1.001)


def test_path_follower_completes_lap_near_theoretical_time() -> None:
    track = stadium()
    v = velocity_profile(track, P, lat_fraction=0.9)
    env = PhaethonVecEnv(1, [track], EnvConfig(random_start=False), autoreset=False)
    follower = PathFollower(track, v)
    lap = record_lap(env, lambda e, _: follower(e.state, e.params))
    assert lap["completed"]
    theory = float(np.sum(track.ds / v))
    assert lap["lap_time"] == pytest.approx(theory, rel=0.15)
