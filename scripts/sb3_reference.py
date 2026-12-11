"""Stable-Baselines3 reference run with the same config, budget and evaluation as
scripts/train_gym.py, so phaethon's PPO/SAC can be compared like for like.

Usage: uv run python scripts/sb3_reference.py configs/<algo>/<name>.yaml --seed 0
Writes results/sb3-<algo>-<name>/seed-<n>/{config.yaml, metrics.json}.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from phaethon.rl.ppo import PPOConfig
from phaethon.rl.sac import SACConfig

ROOT = Path(__file__).resolve().parents[1]


def build_ppo(env_id: str, cfg: PPOConfig) -> tuple[PPO, VecNormalize]:
    venv = VecNormalize(
        make_vec_env(env_id, n_envs=cfg.num_envs, seed=cfg.seed),
        norm_obs=cfg.norm_obs,
        norm_reward=cfg.norm_reward,
        gamma=cfg.gamma,
    )
    lr = cfg.lr
    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=(lambda f: f * lr) if cfg.anneal_lr else lr,
        n_steps=cfg.num_steps,
        batch_size=cfg.num_envs * cfg.num_steps // cfg.num_minibatches,
        n_epochs=cfg.epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        policy_kwargs={
            "net_arch": {"pi": [cfg.hidden] * 2, "vf": [cfg.hidden] * 2},
            "activation_fn": torch.nn.Tanh,
            "log_std_init": cfg.init_log_std,
        },
        seed=cfg.seed,
        device="cpu",
    )
    return model, venv


def build_sac(env_id: str, cfg: SACConfig) -> SAC:
    if cfg.actor_lr != cfg.critic_lr:
        raise ValueError("SB3 SAC uses one learning rate for actor and critic")
    return SAC(
        "MlpPolicy",
        make_vec_env(env_id, n_envs=1, seed=cfg.seed),
        learning_rate=cfg.actor_lr,
        buffer_size=cfg.buffer_size,
        learning_starts=cfg.learning_starts,
        batch_size=cfg.batch_size,
        tau=cfg.tau,
        gamma=cfg.gamma,
        train_freq=1,
        gradient_steps=1,
        ent_coef=f"auto_{cfg.init_alpha}",
        policy_kwargs={"net_arch": [cfg.hidden] * 2},
        seed=cfg.seed,
        device="cpu",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(1)

    raw = yaml.safe_load(args.config.read_text())
    env_id = raw.pop("env")
    algo = args.config.parent.name
    start = time.perf_counter()
    normalizer: VecNormalize | None = None
    if algo == "ppo":
        cfg: PPOConfig | SACConfig = PPOConfig(**raw, seed=args.seed)
        model, normalizer = build_ppo(env_id, cfg)
    else:
        cfg = SACConfig(**raw, seed=args.seed)
        model = build_sac(env_id, cfg)
    model.learn(total_timesteps=cfg.total_steps)
    train_seconds = time.perf_counter() - start

    env = gym.make(env_id)
    returns = []
    for i in range(args.eval_episodes):
        obs, _ = env.reset(seed=1_000_000 + args.seed + i)  # same episodes as train_gym.py
        total, done = 0.0, False
        while not done:
            o = normalizer.normalize_obs(obs) if normalizer is not None else obs
            action, _ = model.predict(o, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)

    out = ROOT / "results" / f"sb3-{algo}-{args.config.stem}" / f"seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", newline="\n") as f:
        yaml.safe_dump(
            {
                "env": env_id,
                **cfg.__dict__,
                "sb3_version": __import__("stable_baselines3").__version__,
            },
            f,
            sort_keys=False,
        )
    metrics = {
        "eval_mean_return": float(np.mean(returns)),
        "eval_std_return": float(np.std(returns)),
        "eval_episodes": args.eval_episodes,
        "train_seconds": round(train_seconds, 1),
    }
    with open(out / "metrics.json", "w", newline="\n") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
