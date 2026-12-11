"""Compare phaethon PPO/SAC against the SB3 reference runs (mean over seeds).

Usage: uv run python scripts/compare_reference.py
Reads results/<algo>-<task>/seed-*/metrics.json and results/sb3-<algo>-<task>/...,
prints a markdown table and writes results/reference-comparison.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TOLERANCE = 0.10  # acceptance: within 10% of SB3


def seed_returns(run: str) -> list[float]:
    files = sorted((RESULTS / run).glob("seed-*/metrics.json"))
    return [json.loads(f.read_text())["eval_mean_return"] for f in files]


def main() -> None:
    rows = []
    for algo in ("ppo", "sac"):
        for task in ("pendulum", "lunarlander"):
            ours, ref = seed_returns(f"{algo}-{task}"), seed_returns(f"sb3-{algo}-{task}")
            if not ours or not ref:
                continue
            m_ours, m_ref = float(np.mean(ours)), float(np.mean(ref))
            # relative gap on |reference| so it also works for negative returns
            gap = (m_ours - m_ref) / abs(m_ref)
            rows.append(
                {
                    "algo": algo,
                    "task": task,
                    "phaethon": round(m_ours, 1),
                    "phaethon_std": round(float(np.std(ours)), 1),
                    "sb3": round(m_ref, 1),
                    "sb3_std": round(float(np.std(ref)), 1),
                    "seeds": [len(ours), len(ref)],
                    "relative_gap": round(gap, 3),
                    "within_10pct": gap >= -TOLERANCE,
                }
            )

    print("| algo | task | phaethon | SB3 | gap | within 10% |")
    print("| --- | --- | ---: | ---: | ---: | :---: |")
    for r in rows:
        print(
            f"| {r['algo'].upper()} | {r['task']} | {r['phaethon']} ± {r['phaethon_std']} | "
            f"{r['sb3']} ± {r['sb3_std']} | {r['relative_gap']:+.1%} | "
            f"{'yes' if r['within_10pct'] else 'no'} |"
        )
    with open(RESULTS / "reference-comparison.json", "w", newline="\n") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
