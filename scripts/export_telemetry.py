"""Export scripted-controller laps as viewer telemetry.

Usage: uv run python scripts/export_telemetry.py [--tracks Monza Spa ...] [--out telemetry]
Each run is a Pure Pursuit controller on the centerline with a different cornering margin.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path

import numpy as np

from phaethon.baseline.controllers import curvature_speed_limit, pure_pursuit_steer, speed_pedal
from phaethon.env import EnvConfig, PhaethonVecEnv
from phaethon.eval.telemetry import Policy, export_lap, export_track, record_lap, write_index
from phaethon.track.loader import available_tracks, load_track

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"pursuit-cautious": 0.7, "pursuit-fast": 0.95}  # fraction of no-downforce grip


def pursuit(lat_fraction: float) -> Policy:
    def policy(env: PhaethonVecEnv, obs: np.ndarray) -> np.ndarray:
        t = env.tracks[0]
        steer = pure_pursuit_steer(t.x, t.y, env.state, env.idx, env.params, t.ds)
        limit = curvature_speed_limit(t, env.idx, env.params, lat_fraction=lat_fraction)
        return np.stack([steer, speed_pedal(env.state.speed, limit)], axis=1)

    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "telemetry")
    args = parser.parse_args()
    for name in args.tracks or available_tracks():
        track = load_track(name)
        export_track(track, args.out)
        for run, frac in RUNS.items():
            env = PhaethonVecEnv(1, [track], EnvConfig(random_start=False), autoreset=False)
            lap = record_lap(env, pursuit(frac))
            export_lap(lap, run, name, args.out)
            status = f"{lap['lap_time']:.2f} s" if lap["completed"] else "did not finish"
            print(f"{name:16s} {run:18s} {status}", flush=True)
    write_index(args.out)


if __name__ == "__main__":
    main()
