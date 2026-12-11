import numpy as np
import pytest

from phaethon.track.osm import (
    build_scenery,
    classify,
    densify,
    fit_rigid,
    stitch_rings,
    to_latlon,
    to_local,
)


def test_projection_round_trip() -> None:
    ll = np.array([[45.62, 9.28], [45.60, 9.29]])
    xy = to_local(ll[:, 0], ll[:, 1], 45.61, 9.285)
    np.testing.assert_allclose(to_latlon(xy, 45.61, 9.285), ll, atol=1e-9)
    # 0.01 deg of latitude is about 1.11 km
    assert xy[0, 1] - xy[1, 1] == pytest.approx(2223.9, rel=1e-3)


@pytest.mark.parametrize(
    ("tags", "cls"),
    [
        ({"building": "yes"}, "building"),
        ({"building": "grandstand"}, "grandstand"),
        ({"highway": "raceway"}, "raceway"),
        ({"natural": "water"}, "water"),
        ({"landuse": "forest"}, "forest"),
        ({"leisure": "park"}, "grass"),
        ({"highway": "service"}, "minor_road"),
        ({"shop": "bakery"}, None),
    ],
)
def test_classify(tags: dict[str, str], cls: str | None) -> None:
    assert classify(tags) == cls


def test_stitch_rings_joins_reversed_segments() -> None:
    a = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
    b = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]  # runs the other way round
    (ring,) = stitch_rings([a, b])
    assert ring[0] == ring[-1] and len(ring) == 5
    assert set(ring) == {(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)}


def _figure(seed: int = 0) -> np.ndarray:
    """Irregular closed curve so the fit has a unique answer."""
    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    r = 500 + 120 * np.sin(3 * t) + 60 * np.cos(5 * t + seed)
    return np.stack([r * np.cos(t), 0.7 * r * np.sin(t)], 1)


@pytest.mark.parametrize("mirror", [1, -1])
def test_fit_rigid_recovers_transform(mirror: int) -> None:
    track = _figure()
    a = np.deg2rad(137.0)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    osm_line = (track * [1, mirror]) @ rot.T + [1200.0, -800.0]
    # the OSM raceway also has an unrelated pit-lane-like spur
    spur = np.stack([np.linspace(0, 300, 50), np.full(50, 40.0)], 1) @ rot.T + osm_line[0]
    fit = fit_rigid(track[::3], np.concatenate([densify([osm_line]), spur]))
    assert fit.mirror == mirror
    assert fit.residual < 1.0
    np.testing.assert_allclose(fit.to_osm(track), osm_line, atol=2.5)
    np.testing.assert_allclose(fit.to_track(osm_line), track, atol=2.5)


def test_build_scenery_converts_and_filters() -> None:
    fit = fit_rigid(_figure()[::3], densify([_figure()]))  # identity-like transform
    lat0, lon0 = 45.0, 9.0

    def way(points: np.ndarray, tags: dict[str, str]) -> dict:
        ll = to_latlon(fit.to_osm(points), lat0, lon0)
        return {"type": "way", "tags": tags, "geometry": [{"lat": a, "lon": b} for a, b in ll]}

    lake = np.array([[0, 0], [50, 0], [50, 50], [0, 50], [0, 0]], dtype=float)
    far = lake + 10_000
    road = np.array([[0, -20], [100, -20]], dtype=float)
    els = [
        way(lake, {"natural": "water"}),
        way(far, {"natural": "water"}),
        way(road, {"highway": "primary"}),
    ]
    out = build_scenery(els, fit, lat0, lon0, np.array([-1000.0, -1000.0, 1000.0, 1000.0]))
    (water,) = out["polygons"]["water"]
    np.testing.assert_allclose(np.reshape(water[0], (-1, 2)), lake, atol=0.15)
    assert len(out["lines"]["major_road"]) == 1
