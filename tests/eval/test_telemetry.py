import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from phaethon.baseline.controllers import pure_pursuit_steer, speed_pedal
from phaethon.env import EnvConfig, PhaethonVecEnv
from phaethon.eval.telemetry import CHANNELS, export_lap, export_track, record_lap, write_index
from phaethon.track.spline import Track, build_track


@pytest.fixture(scope="module")
def ring() -> Track:
    theta = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    w = np.full(400, 8.0)
    return build_track("ring", 150 * np.cos(theta), 150 * np.sin(theta), w, w)


def circle_policy(env: PhaethonVecEnv, obs: np.ndarray) -> np.ndarray:
    t = env.tracks[0]
    steer = pure_pursuit_steer(t.x, t.y, env.state, env.idx, env.params, t.ds)
    return np.stack([steer, speed_pedal(env.state.speed, np.full(1, 25.0))], axis=1)


def test_record_and_export_round_trip(ring: Track, tmp_path: Path) -> None:
    env = PhaethonVecEnv(1, [ring], EnvConfig(random_start=False), seed=0, autoreset=False)
    lap = record_lap(env, circle_policy)
    assert lap["completed"] and lap["lap_time"] == pytest.approx(ring.length / 25.0, rel=0.2)
    n = len(lap["t"])
    assert all(len(lap[k]) == n for k in CHANNELS)
    assert np.all(np.diff(lap["t"]) > 0)
    # steady cornering: lateral accel ~ v^2 / R, longitudinal ~ 0
    mid = slice(n // 3, 2 * n // 3)
    np.testing.assert_allclose(np.median(lap["ay"][mid]), 25.0**2 / 150, rtol=0.1)
    assert abs(np.median(lap["ax"][mid])) < 0.3

    export_track(ring, tmp_path)
    path = export_lap(lap, "demo", "ring", tmp_path)
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert data["completed"] and len(data["x"]) == n
    assert write_index(tmp_path) == {"tracks": ["ring"], "runs": {"demo": ["ring"]}}


def test_record_lap_rejects_autoreset(ring: Track) -> None:
    with pytest.raises(ValueError):
        record_lap(PhaethonVecEnv(1, [ring]), circle_policy)
