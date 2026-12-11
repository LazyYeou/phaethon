"""Env sanity check: a Pure Pursuit controller on the centerline drives one lap per circuit.

Usage: uv run python scripts/scripted_lap.py Monza Spa Silverstone
Writes results/scripted-lap/{metrics.json, <track>.png}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from phaethon.baseline.controllers import curvature_speed_limit, pure_pursuit_steer, speed_pedal
from phaethon.env import EnvConfig, PhaethonVecEnv

ROOT = Path(__file__).resolve().parents[1]


def drive_lap(name: str) -> dict[str, object]:
    cfg = EnvConfig(random_start=False)
    env = PhaethonVecEnv(1, [name], cfg, seed=0)
    env.reset()
    track = env.tracks[0]
    xs, ys, vs = [], [], []
    lap_time, off_track = float("nan"), False
    for _ in range(round(cfg.max_time / (cfg.dt * cfg.action_repeat))):
        steer = pure_pursuit_steer(track.x, track.y, env.state, env.idx, env.params, track.ds)
        pedal = speed_pedal(env.state.speed, curvature_speed_limit(track, env.idx, env.params))
        xs.append(env.state.x[0])
        ys.append(env.state.y[0])
        vs.append(env.state.speed[0])
        _, _, term, trunc, info = env.step(np.stack([steer, pedal], axis=1))
        if term[0]:
            off_track = True
            break
        if trunc[0]:
            lap_time = float(info["lap_time"][0])
            break

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(*track.left.T, color="0.3", lw=0.8)
    ax.plot(*track.right.T, color="0.3", lw=0.8)
    pts = np.stack([xs, ys], axis=1)
    segs = LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), cmap="viridis", linewidths=2)
    segs.set_array(np.array(vs[:-1]) * 3.6)
    ax.add_collection(segs)
    fig.colorbar(segs, ax=ax, shrink=0.7, label="speed (km/h)")
    ax.set_aspect("equal")
    ax.set_title(f"{name}: scripted lap {lap_time:.1f} s")
    ax.axis("off")
    out = ROOT / "results" / "scripted-lap"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return {
        "lap_time_s": round(lap_time, 2),
        "completed": bool(not off_track and np.isfinite(lap_time)),
        "length_m": round(track.length, 1),
        "max_speed_kmh": round(float(max(vs)) * 3.6, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tracks", nargs="+")
    args = parser.parse_args()
    metrics = {name: drive_lap(name) for name in args.tracks}
    out = ROOT / "results" / "scripted-lap" / "metrics.json"
    with open(out, "w", newline="\n") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
