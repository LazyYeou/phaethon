"""Record laps at the control rate and export them as gzipped JSON for the web viewer.

Layout of the export directory (read by viewer/, which imports no Python):
    index.json                    {"tracks": [...], "runs": {run: [track, ...]}}
    tracks/<track>.json.gz        centerline and edges
    <run>/<track>.json.gz         one lap: t, x, y, psi, v, ax, ay, steer, pedal, s
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from phaethon.env import PhaethonVecEnv
from phaethon.track.spline import Track

Policy = Callable[[PhaethonVecEnv, NDArray[np.float32]], NDArray[np.floating]]
CHANNELS = ("t", "x", "y", "psi", "v", "ax", "ay", "steer", "pedal", "s")


def record_lap(env: PhaethonVecEnv, policy: Policy) -> dict[str, Any]:
    """Drive one episode of a single-car, non-autoresetting env and return its channels."""
    if env.num_envs != 1 or env.autoreset:
        raise ValueError("record_lap needs PhaethonVecEnv(1, ..., autoreset=False)")
    obs, _ = env.reset()
    rows: list[list[float]] = []
    lap_time, terminated = float("nan"), False

    def snapshot(action: NDArray[np.floating]) -> list[float]:
        st = env.state
        return [
            float(env.time[0]), float(st.x[0]), float(st.y[0]), float(st.psi[0]),
            float(st.vx[0]), float(st.vy[0]), float(action[0, 0]), float(action[0, 1]),
            float(env.distance[0]),
        ]  # fmt: skip

    while True:
        action = np.clip(np.asarray(policy(env, obs), dtype=np.float64).reshape(1, 2), -1, 1)
        rows.append(snapshot(action))
        obs, _, term, trunc, info = env.step(action)
        if term[0] or trunc[0]:
            rows.append(snapshot(action))
            terminated = bool(term[0])
            lap_time = float(info["lap_time"][0])
            break

    t, x, y, psi, vx, vy, steer, pedal, s = np.array(rows).T
    # body-frame acceleration from the world-frame velocity, so it works for any vehicle model
    vel = np.stack([vx * np.cos(psi) - vy * np.sin(psi), vx * np.sin(psi) + vy * np.cos(psi)])
    acc = np.gradient(vel, t, axis=1)
    ax = np.cos(psi) * acc[0] + np.sin(psi) * acc[1]
    ay = -np.sin(psi) * acc[0] + np.cos(psi) * acc[1]
    channels = {"t": t, "x": x, "y": y, "psi": psi, "v": np.hypot(vx, vy), "ax": ax, "ay": ay,
                "steer": steer, "pedal": pedal, "s": s}  # fmt: skip
    return {
        "completed": not terminated and bool(np.isfinite(lap_time)),
        "lap_time": lap_time if np.isfinite(lap_time) else None,
        **channels,
    }


def _rounded(a: NDArray[np.floating], decimals: int) -> list[float]:
    return [float(v) for v in np.round(a, decimals)]


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(data, mtime=0))


def export_track(track: Track, out_dir: Path, raceline: Track | None = None) -> Path:
    """Centerline and edges, plus the reference racing line when given."""
    path = out_dir / "tracks" / f"{track.name}.json.gz"
    line = (
        {}
        if raceline is None
        else {"line_x": _rounded(raceline.x, 2), "line_y": _rounded(raceline.y, 2)}
    )
    _write(
        path,
        line | {
            "name": track.name,
            "length": round(track.length, 2),
            "x": _rounded(track.x, 2), "y": _rounded(track.y, 2),
            "left_x": _rounded(track.left[:, 0], 2), "left_y": _rounded(track.left[:, 1], 2),
            "right_x": _rounded(track.right[:, 0], 2), "right_y": _rounded(track.right[:, 1], 2),
        },
    )  # fmt: skip
    return path


def export_lap(lap: dict[str, Any], run: str, track: str, out_dir: Path) -> Path:
    path = out_dir / run / f"{track}.json.gz"
    decimals = {"t": 3, "x": 2, "y": 2, "psi": 4, "v": 2, "ax": 2, "ay": 2, "steer": 3,
                "pedal": 3, "s": 2}  # fmt: skip
    payload = {"run": run, "track": track, "completed": lap["completed"],
               "lap_time": lap["lap_time"]}  # fmt: skip
    payload.update({k: _rounded(lap[k], decimals[k]) for k in CHANNELS})
    _write(path, payload)
    return path


def write_index(out_dir: Path) -> dict[str, Any]:
    """Rebuild index.json from the files on disk, so exports can be incremental."""
    tracks = sorted(p.name.removesuffix(".json.gz") for p in (out_dir / "tracks").glob("*.json.gz"))
    runs = {
        d.name: sorted(p.name.removesuffix(".json.gz") for p in d.glob("*.json.gz"))
        for d in sorted(out_dir.iterdir())
        if d.is_dir() and d.name not in {"tracks", "scenery"}
    }
    index = {"tracks": tracks, "runs": runs}
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n", newline="\n")
    return index
