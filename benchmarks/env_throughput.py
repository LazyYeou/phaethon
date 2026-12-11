"""Env throughput: control steps per second summed over all cars (random actions).

Usage: uv run python benchmarks/env_throughput.py
Writes results/env-throughput/metrics.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import platform
import time
from pathlib import Path

import numpy as np

from phaethon.env import PhaethonVecEnv

ROOT = Path(__file__).resolve().parents[1]
TRACKS = ["Monza", "Spa", "Silverstone", "Suzuka", "Catalunya"]


def measure(num_envs: int, tracks: list[str], steps: int = 300) -> float:
    env = PhaethonVecEnv(num_envs, tracks, seed=0)
    env.reset()
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, (steps, num_envs, 2)) * [0.3, 1.0]
    for a in actions[:20]:
        env.step(a)
    start = time.perf_counter()
    for a in actions:
        env.step(a)
    return num_envs * steps / (time.perf_counter() - start)


def main() -> None:
    rows = []
    for tracks in (["Monza"], TRACKS):
        for n in (16, 64, 256):
            sps = measure(n, tracks)
            rows.append({"num_envs": n, "num_tracks": len(tracks), "env_steps_per_s": round(sps)})
            print(f"{n:4d} envs, {len(tracks)} tracks: {sps:9.0f} env steps/s")
    out = ROOT / "results" / "env-throughput"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"model": "kinematic", "action_repeat": 5, "cpu": platform.processor()}
    with open(out / "metrics.json", "w", newline="\n") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
