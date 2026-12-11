import numpy as np
import pytest

from phaethon.track.frenet import clamp_to_track, nearest_index, progress, project, wrap_angle
from phaethon.track.loader import load_track
from phaethon.track.spline import Track, build_track

from .conftest import RADIUS, needs_data


def test_circle_projection(circle: Track) -> None:
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 50)
    r = RADIUS + rng.uniform(-5, 5, 50)
    yaw = theta + np.pi / 2 + rng.uniform(-0.5, 0.5, 50)
    hint = np.array([nearest_index(circle, RADIUS * np.cos(t), RADIUS * np.sin(t)) for t in theta])
    f = project(circle, r * np.cos(theta), r * np.sin(theta), yaw, hint + 3)

    # s along the circle is R * theta; small error from the straight-segment approximation
    np.testing.assert_allclose(np.cos((f.s - RADIUS * theta) / RADIUS), 1.0, atol=1e-5)
    np.testing.assert_allclose(f.d, RADIUS - r, atol=0.02)  # left = towards the centre
    np.testing.assert_allclose(f.heading_err, yaw - theta - np.pi / 2, atol=0.01)


def test_window_wraps_around_start_line(circle: Track) -> None:
    last = circle.num_points - 2
    f = project(
        circle, np.array([RADIUS]), np.array([0.5]), np.array([np.pi / 2]), np.array([last])
    )
    assert f.idx[0] in (0, 1)
    assert f.s[0] == pytest.approx(0.5, abs=0.01)


def test_search_stays_local(circle: Track) -> None:
    # point on the far side of the circle: a local search must not jump there
    f = project(circle, np.array([-RADIUS]), np.array([0.0]), np.zeros(1), np.array([0]))
    assert f.idx[0] in (circle.num_points - 10, 40)  # clamps to the window edge


def test_progress_and_wrap() -> None:
    np.testing.assert_allclose(
        progress(np.array([2.0, 98.0]), np.array([99.0, 2.0]), 100.0), [3.0, -4.0]
    )
    np.testing.assert_allclose(wrap_angle(np.array([3 * np.pi, -np.pi / 2])), [-np.pi, -np.pi / 2])


@needs_data
def test_suzuka_crossover_does_not_jump() -> None:
    t = load_track("Suzuka")
    # drive along the centerline: the index must advance monotonically (mod M)
    idx = np.array([0])
    for i in range(0, t.num_points, 3):
        f = project(t, t.x[[i]], t.y[[i]], t.psi[[i]], idx)
        assert f.idx[0] == i
        idx = f.idx


def test_clamp_to_track_pulls_path_inside(circle: Track) -> None:
    # a circle 1 m beyond the outer edge must come back to 1.5 m inside it
    theta = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    r = RADIUS + 7.0
    ones = np.ones(600)
    outside = build_track("out", r * np.cos(theta), r * np.sin(theta), ones, ones)
    inside = clamp_to_track(circle, outside, margin=1.5)
    np.testing.assert_allclose(np.hypot(inside.x, inside.y), RADIUS + 6.0 - 1.5, atol=0.05)
