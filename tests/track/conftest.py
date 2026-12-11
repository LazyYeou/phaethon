import numpy as np
import pytest

from phaethon.track.loader import available_tracks
from phaethon.track.spline import Track, build_track

RADIUS = 100.0
WIDTH = 6.0


@pytest.fixture(scope="session")
def circle() -> Track:
    """Counter-clockwise circle of radius 100 m, 6 m to each side, 0.5 m polygon steps."""
    theta = np.linspace(0, 2 * np.pi, 1257, endpoint=False)
    w = np.full_like(theta, WIDTH)
    return build_track("circle", RADIUS * np.cos(theta), RADIUS * np.sin(theta), w, w)


needs_data = pytest.mark.skipif(
    "Monza" not in available_tracks(), reason="run scripts/download_tracks.py"
)
