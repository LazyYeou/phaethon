"""Export scripted-controller laps as viewer telemetry.

Usage: uv run python scripts/export_telemetry.py [--tracks Monza Spa ...] [--out telemetry]
Runs: "raceline" follows the reference racing line at its velocity profile; "centerline"
is Pure Pursuit on the centerline with a conservative corner speed limit.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from pathlib import Path

import numpy as np

from phaethon.baseline.controllers import (
    PathFollower,
    curvature_speed_limit,
    pure_pursuit_steer,
    speed_pedal,
    velocity_profile,
)
from phaethon.env import EnvConfig, PhaethonVecEnv
from phaethon.eval.telemetry import Policy, export_lap, export_track, record_lap, write_index
from phaethon.sim.params import load_vehicle
from phaethon.track.frenet import clamp_to_track
from phaethon.track.loader import available_tracks, load_raceline, load_track
from phaethon.track.spline import Track

ROOT = Path(__file__).resolve().parents[1]


def centerline(lat_fraction: float = 0.95) -> Policy:
    def policy(env: PhaethonVecEnv, obs: np.ndarray) -> np.ndarray:
        t = env.tracks[0]
        steer = pure_pursuit_steer(t.x, t.y, env.state, env.idx, env.params, t.ds)
        limit = curvature_speed_limit(t, env.idx, env.params, lat_fraction=lat_fraction)
        return np.stack([steer, speed_pedal(env.state.speed, limit)], axis=1)

    return policy


def driven_raceline(name: str) -> Track:
    """Reference racing line kept 1.2 m (about half a car width) inside the edges."""
    return clamp_to_track(load_track(name), load_raceline(name), margin=1.2)


def raceline(line: Track) -> Policy:
    follower = PathFollower(line, velocity_profile(line, load_vehicle("open_wheel"), 0.9))
    return lambda env, obs: follower(env.state, env.params)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "telemetry")
    args = parser.parse_args()
    for name in args.tracks or available_tracks():
        track = load_track(name)
        line = driven_raceline(name)
        export_track(track, args.out, line)
        for run, policy in (("raceline", raceline(line)), ("centerline", centerline())):
            env = PhaethonVecEnv(1, [track], EnvConfig(random_start=False), autoreset=False)
            lap = record_lap(env, policy)
            export_lap(lap, run, name, args.out)
            status = f"{lap['lap_time']:.2f} s" if lap["completed"] else "did not finish"
            print(f"{name:16s} {run:18s} {status}", flush=True)
    write_index(args.out)


if __name__ == "__main__":
    main()
