from pathlib import Path

import numpy as np
import pytest

from phaethon.track.loader import available_tracks, load_raceline, load_track, read_centerline
from phaethon.track.spline import Track

from .conftest import RADIUS, WIDTH, needs_data


def test_circle_geometry(circle: Track) -> None:
    assert circle.length == pytest.approx(2 * np.pi * RADIUS, rel=1e-6)
    assert circle.ds == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose(np.hypot(circle.x, circle.y), RADIUS, atol=1e-6)
    np.testing.assert_allclose(circle.kappa, 1 / RADIUS, rtol=1e-4)
    np.testing.assert_allclose(np.diff(circle.s), circle.ds)
    # heading is tangent (counter-clockwise), left normal points to the centre
    theta = np.arctan2(circle.y, circle.x)
    np.testing.assert_allclose(np.cos(circle.psi - theta - np.pi / 2), 1.0, atol=1e-8)
    np.testing.assert_allclose(np.hypot(*circle.left.T), RADIUS - WIDTH, atol=1e-6)
    np.testing.assert_allclose(np.hypot(*circle.right.T), RADIUS + WIDTH, atol=1e-6)


def test_read_centerline_rejects_bad_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("# x_m,y_m,w_tr_right_m,w_tr_left_m\n" + "0,0,1,0\n" * 5)
    with pytest.raises(ValueError, match="positive"):
        read_centerline(bad)
    bad.write_text("0,0\n" * 5)
    with pytest.raises(ValueError, match="columns"):
        read_centerline(bad)


@needs_data
def test_all_downloaded_tracks_load() -> None:
    names = available_tracks()
    assert len(names) == 25
    for name in names:
        t = load_track(name)
        assert 2000 < t.length < 8000, name
        assert abs(t.ds - 1.0) < 0.01
        assert np.all(t.w_left > 0) and np.all(t.w_right > 0)
        # closed loop: net heading change is +-2 pi, or 0 for figure-eight Suzuka
        turn = np.sum(np.angle(np.exp(1j * np.diff(np.append(t.psi, t.psi[0])))))
        expected = 0.0 if name == "Suzuka" else 2 * np.pi
        assert abs(abs(turn) - expected) < 1e-6, name


@needs_data
def test_monza_matches_known_length() -> None:
    assert load_track("Monza").length == pytest.approx(5793, rel=0.01)


@needs_data
def test_raceline_is_a_closed_path_shorter_than_centerline() -> None:
    center, line = load_track("Monza"), load_raceline("Monza")
    assert 0.95 * center.length < line.length < center.length
