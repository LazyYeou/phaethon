"""Plot a metric from JSONL logs: mean +- std across seeds, one line per run group.

Usage:
  uv run python scripts/plot_curves.py runs/ppo-pendulum/seed-*/log.jsonl \
      --metric episode_return --out results/ppo-pendulum/curve.png

Logs whose parent folders share a name (minus the trailing "seed-N") form one group.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phaethon.rl.logger import read_jsonl


def group_name(path: Path) -> str:
    parent = path.parent
    return parent.parent.name if parent.name.startswith("seed-") else parent.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--metric", default="episode_return")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, default=200, help="interpolation grid size")
    args = parser.parse_args()

    groups: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for path in args.logs:
        rows = [r for r in read_jsonl(path) if args.metric in r]
        if rows:
            steps = np.array([r["step"] for r in rows], dtype=float)
            groups[group_name(path)].append((steps, np.array([r[args.metric] for r in rows])))

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, runs in sorted(groups.items()):
        end = min(steps[-1] for steps, _ in runs)
        grid = np.linspace(0, end, args.points)
        curves = np.stack([np.interp(grid, steps, values) for steps, values in runs])
        mean, std = curves.mean(0), curves.std(0)
        ax.plot(grid, mean, label=f"{name} ({len(runs)} seeds)")
        ax.fill_between(grid, mean - std, mean + std, alpha=0.2)
    ax.set_xlabel("env steps")
    ax.set_ylabel(args.metric)
    ax.grid(alpha=0.3)
    ax.legend()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
