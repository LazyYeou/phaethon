"""RL smoke test for phaethon.grad: REINFORCE on CartPole-v1.

Usage: uv run python scripts/reinforce_cartpole.py [--seed 0]
Trains, keeps the best policy by greedy evaluation, then reports the mean greedy return
over 100 fresh episodes. Writes results/reinforce-cartpole/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from phaethon.grad import Tensor, nn, no_grad, optim

ROOT = Path(__file__).resolve().parents[1]


def log_softmax(logits: Tensor) -> Tensor:
    """logits: (N, C) -> log-probabilities (N, C)."""
    z = logits - logits.max(axis=1, keepdims=True)
    return z - z.exp().sum(axis=1, keepdims=True).log()


def returns_to_go(rewards: list[float], gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def run_episode(
    env: gym.Env, policy: nn.Module, rng: np.random.Generator, seed: int | None, greedy: bool
) -> tuple[list[np.ndarray], list[int], list[float]]:
    obs, _ = env.reset(seed=seed)
    observations, actions, rewards = [], [], []
    done = False
    while not done:
        with no_grad():
            logits = policy(Tensor(obs[None].astype(np.float32))).data[0]
        if greedy:
            action = int(logits.argmax())
        else:
            p = np.exp(logits - logits.max())
            action = int(rng.choice(len(p), p=p / p.sum()))
        observations.append(obs)
        actions.append(action)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        done = terminated or truncated
    return observations, actions, rewards


def evaluate(env: gym.Env, policy: nn.Module, episodes: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    returns = [
        sum(run_episode(env, policy, rng, seed + i, greedy=True)[2]) for i in range(episodes)
    ]
    return float(np.mean(returns))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--episodes-per-batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--hidden", type=int, default=64)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    env = gym.make("CartPole-v1")
    env.action_space.seed(args.seed)
    policy = nn.Sequential(
        nn.Linear(4, args.hidden, rng=rng),
        nn.Tanh(),
        nn.Linear(args.hidden, args.hidden, rng=rng),
        nn.Tanh(),
        nn.Linear(args.hidden, 2, rng=rng),
    )
    opt = optim.Adam(policy.parameters(), lr=args.lr)

    best_score, best_state = -np.inf, policy.state_dict()
    curve = []
    start = time.perf_counter()
    episode_seed = args.seed * 1_000_000
    for it in range(args.iterations):
        obs_batch, act_batch, ret_batch, ep_returns = [], [], [], []
        for _ in range(args.episodes_per_batch):
            o, a, r = run_episode(env, policy, rng, episode_seed, greedy=False)
            episode_seed += 1
            obs_batch += o
            act_batch += a
            ret_batch.append(returns_to_go(r, args.gamma))
            ep_returns.append(sum(r))

        returns = np.concatenate(ret_batch)
        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
        log_probs = log_softmax(policy(Tensor(np.array(obs_batch, dtype=np.float32))))
        chosen = log_probs[np.arange(len(act_batch)), np.array(act_batch)]
        loss = -(chosen * advantages.astype(np.float32)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        mean_return = float(np.mean(ep_returns))
        curve.append(mean_return)
        if mean_return >= 450:  # only spend evaluation episodes on promising policies
            score = evaluate(env, policy, 20, seed=10_000_000 + it * 100)
            if score > best_score:
                best_score, best_state = score, policy.state_dict()
        if (it + 1) % 10 == 0:
            print(f"iter {it + 1}: mean return {mean_return:.1f}, best eval {best_score:.1f}")

    policy.load_state_dict(best_state)
    final = evaluate(env, policy, 100, seed=20_000_000)
    metrics = {
        "eval_mean_return_100_episodes": final,
        "train_seconds": round(time.perf_counter() - start, 1),
    }

    out = ROOT / "results" / "reinforce-cartpole" / f"seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("config.json", vars(args)), ("metrics.json", metrics)]:
        with open(out / name, "w", newline="\n") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    with open(out / "curve.csv", "w", newline="\n") as f:
        f.write("iteration,mean_train_return\n")
        f.writelines(f"{i + 1},{r}\n" for i, r in enumerate(curve))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
