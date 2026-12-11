"""Load TUMFTM centerline CSVs (x_m, y_m, w_tr_right_m, w_tr_left_m) as ``Track``s."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

from phaethon.track.spline import Track, build_track

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "tracks"


def available_tracks(data_dir: Path = DATA_DIR) -> list[str]:
    return sorted(p.stem for p in (data_dir / "tracks").glob("*.csv"))


def read_centerline(path: Path) -> np.ndarray:
    """Return (M, 4) [x, y, w_right, w_left]; validates shape and positive widths."""
    data = np.loadtxt(path, delimiter=",", comments="#", dtype=np.float64, ndmin=2)
    if data.shape[1] != 4 or len(data) < 4:
        raise ValueError(f"{path.name}: expected (M>=4, 4) columns, got {data.shape}")
    if np.any(data[:, 2:] <= 0):
        raise ValueError(f"{path.name}: track widths must be positive")
    return data


@cache
def load_track(name: str, ds: float = 1.0, data_dir: Path = DATA_DIR) -> Track:
    """Load and resample a circuit. Run scripts/download_tracks.py first."""
    path = data_dir / "tracks" / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `uv run python scripts/download_tracks.py`")
    d = read_centerline(path)
    return build_track(name, d[:, 0], d[:, 1], d[:, 2], d[:, 3], ds)


@cache
def load_raceline(name: str, ds: float = 1.0, data_dir: Path = DATA_DIR) -> Track:
    """Reference minimum-curvature racing line as a closed path (widths are placeholders)."""
    path = data_dir / "racelines" / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `uv run python scripts/download_tracks.py`")
    d = np.loadtxt(path, delimiter=",", comments="#", dtype=np.float64, ndmin=2)
    if d.shape[1] != 2 or len(d) < 4:
        raise ValueError(f"{path.name}: expected (M>=4, 2) columns, got {d.shape}")
    ones = np.ones(len(d))
    return build_track(f"{name}-raceline", d[:, 0], d[:, 1], ones, ones, ds)
