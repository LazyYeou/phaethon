"""Validate PPO or SAC on a standard Gymnasium task before using it for racing.

Usage: uv run python scripts/train_gym.py configs/<algo>/<name>.yaml --seed 0
The algorithm is the config's folder name (ppo or sac).
Writes results/<algo>-<name>/seed-<n>/{config.yaml, log.jsonl, metrics.json, agent.npz}.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # tiny matmuls; threads only add overhead

import argparse
import json
import subprocess
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from phaethon.rl import ppo, sac
from phaethon.rl.logger import JSONLLogger

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()

    raw = yaml.safe_load(args.config.read_text())
    env_id = raw.pop("env")
    algo = args.config.parent.name
    module = {"ppo": ppo, "sac": sac}[algo]
    cfg = (ppo.PPOConfig if algo == "ppo" else sac.SACConfig)(**raw, seed=args.seed)
    make_env = partial(gym.make, env_id)

    out = ROOT / "results" / f"{algo}-{args.config.stem}" / f"seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.jsonl").unlink(missing_ok=True)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    with open(out / "config.yaml", "w", newline="\n") as f:
        yaml.safe_dump({"env": env_id, **cfg.__dict__, "commit": commit}, f, sort_keys=False)

    start = time.perf_counter()
    with JSONLLogger(out / "log.jsonl", echo=True) as logger:
        agent = module.train(make_env, cfg, logger)  # type: ignore[arg-type]
    agent.save(out / "agent.npz")
    returns = module.evaluate(
        agent,
        make_env,  # type: ignore[arg-type]
        args.eval_episodes,
        seed=1_000_000 + args.seed,
    )
    metrics = {
        "eval_mean_return": float(np.mean(returns)),
        "eval_std_return": float(np.std(returns)),
        "eval_episodes": args.eval_episodes,
        "train_seconds": round(time.perf_counter() - start, 1),
    }
    with open(out / "metrics.json", "w", newline="\n") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
