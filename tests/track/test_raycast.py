import numpy as np

from phaethon.track.frenet import nearest_index
from phaethon.track.loader import load_track
from phaethon.track.raycast import RAY_ANGLES, raycast
from phaethon.track.spline import Track

from .conftest import RADIUS, WIDTH, needs_data


def ray_to_circle(px: float, py: float, angle: float, r: float) -> float:
    """Distance from (px, py) along ``angle`` to a centred circle of radius r (inf if missed)."""
    dx, dy = np.cos(angle), np.sin(angle)
    b = px * dx + py * dy
    c = px**2 + py**2 - r**2
    disc = b * b - c
    if disc < 0:
        return np.inf
    roots = [t for t in (-b - np.sqrt(disc), -b + np.sqrt(disc)) if t >= 0]
    return min(roots, default=np.inf)


def test_circle_matches_analytic(circle: Track) -> None:
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 20)
    r = RADIUS + rng.uniform(-4, 4, 20)
    yaw = theta + np.pi / 2 + rng.uniform(-0.3, 0.3, 20)
    x, y = r * np.cos(theta), r * np.sin(theta)
    idx = np.array([nearest_index(circle, xi, yi) for xi, yi in zip(x, y, strict=True)])
    dist = raycast(circle, x, y, yaw, idx)
    assert dist.shape == (20, 11)
    for n in range(20):
        for j, ang in enumerate(RAY_ANGLES):
            inner = ray_to_circle(x[n], y[n], yaw[n] + ang, RADIUS - WIDTH)
            outer = ray_to_circle(x[n], y[n], yaw[n] + ang, RADIUS + WIDTH)
            expected = min(inner, outer, 100.0)
            # boundaries are 1 m polylines inscribed in the circles: small chord error
            assert abs(dist[n, j] - expected) < 0.1, (n, j, dist[n, j], expected)


def test_side_rays_on_centerline(circle: Track) -> None:
    dist = raycast(
        circle, np.array([RADIUS]), np.array([0.0]), np.array([np.pi / 2]), np.array([0])
    )
    np.testing.assert_allclose(dist[0, [0, -1]], [WIDTH, WIDTH], atol=1e-3)
    assert abs(dist[0, 5] - np.sqrt((RADIUS + WIDTH) ** 2 - RADIUS**2)) < 0.1


@needs_data
def test_real_track_rays_are_bounded() -> None:
    t = load_track("Monza")
    idx = np.arange(0, t.num_points, 50)
    dist = raycast(t, t.x[idx], t.y[idx], t.psi[idx], idx)
    assert np.all(dist > 0) and np.all(dist <= 100.0)
    # on the centerline, the side rays see the edges at the track half-widths
    np.testing.assert_allclose(dist[:, -1], t.w_left[idx], rtol=0.05, atol=0.1)
    np.testing.assert_allclose(dist[:, 0], t.w_right[idx], rtol=0.05, atol=0.1)
