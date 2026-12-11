"""Soft Actor-Critic (Haarnoja et al. 2018) with twin Q, target networks and automatic
entropy temperature, for continuous Box action spaces."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from phaethon.grad import Tensor, concat, init, nn, no_grad, optim
from phaethon.grad.distributions import TanhNormal
from phaethon.rl.logger import JSONLLogger

Array = NDArray[np.float32]
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


@dataclass
class SACConfig:
    total_steps: int = 300_000
    buffer_size: int = 1_000_000
    batch_size: int = 256
    learning_starts: int = 5_000
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    hidden: int = 256
    init_alpha: float = 1.0
    log_every: int = 2_000
    seed: int = 0


class ReplayBuffer:
    """Ring buffer of transitions. ``terminated`` (not truncated) stops bootstrapping."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(
        self, obs: Array, action: Array, reward: float, next_obs: Array, terminated: bool
    ) -> None:
        i = self.pos
        self.obs[i], self.actions[i], self.next_obs[i] = obs, action, next_obs
        self.rewards[i], self.terminated[i] = reward, terminated
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, Array]:
        idx = rng.integers(0, self.size, batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
        }


def _mlp(sizes: list[int], rng: np.random.Generator) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1], rng=rng))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """obs (N, obs_dim) -> TanhNormal over actions rescaled to the env bounds."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, rng: np.random.Generator) -> None:
        self.act_dim = act_dim
        self.net = _mlp([obs_dim, hidden, hidden, 2 * act_dim], rng)

    def dist(self, obs: Tensor) -> TanhNormal:
        out = self.net(obs)
        mean, raw = out[:, : self.act_dim], out[:, self.act_dim :]
        # squash log-std smoothly into [LOG_STD_MIN, LOG_STD_MAX]
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (raw.tanh() + 1.0)
        return TanhNormal(mean, log_std.exp())


class QNetwork(nn.Module):
    """(obs (N, obs_dim), action (N, act_dim)) -> Q (N,)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, rng: np.random.Generator) -> None:
        self.net = _mlp([obs_dim + act_dim, hidden, hidden, 1], rng)

    def q(self, obs: Tensor, action: Tensor) -> Tensor:
        return self.net(concat([obs, action], axis=1)).reshape(-1)


def _minimum(a: Tensor, b: Tensor) -> Tensor:
    return a - (a - b).relu()


class SACAgent:
    """Actor plus the action rescaling needed to act in the environment."""

    def __init__(self, actor: Actor, low: Array, high: Array) -> None:
        self.actor = actor
        self.scale = ((high - low) / 2.0).astype(np.float32)
        self.bias = ((high + low) / 2.0).astype(np.float32)

    def act(self, obs: NDArray[np.floating]) -> Array:
        """Deterministic action tanh(mean), rescaled to the env bounds. obs: (N, obs_dim)."""
        with no_grad():
            return (
                self.actor.dist(Tensor(np.asarray(obs, dtype=np.float32))).mode() * self.scale
                + self.bias
            )

    def save(self, path: str | Path) -> None:
        init.save(self.actor.state_dict(), path)

    def load(self, path: str | Path) -> None:
        self.actor.load_state_dict(init.load(path))


def train(
    make_env: Callable[[], gym.Env],
    cfg: SACConfig,
    logger: JSONLLogger | None = None,
) -> SACAgent:
    rng = np.random.default_rng(cfg.seed)
    env = make_env()
    act_space = env.action_space
    assert isinstance(act_space, gym.spaces.Box) and env.observation_space.shape
    obs_dim, act_dim = env.observation_space.shape[0], act_space.shape[0]
    act_space.seed(cfg.seed)

    actor = Actor(obs_dim, act_dim, cfg.hidden, rng)
    agent = SACAgent(actor, act_space.low, act_space.high)
    critics = [QNetwork(obs_dim, act_dim, cfg.hidden, rng) for _ in range(2)]
    targets = [QNetwork(obs_dim, act_dim, cfg.hidden, rng) for _ in range(2)]
    for c, t in zip(critics, targets, strict=True):
        t.load_state_dict(c.state_dict())
    critic_params = [p for c in critics for p in c.parameters()]
    target_pairs = [
        (tp, cp)
        for t, c in zip(targets, critics, strict=True)
        for tp, cp in zip(t.parameters(), c.parameters(), strict=True)
    ]
    log_alpha = Tensor(np.array(np.log(cfg.init_alpha), dtype=np.float32), requires_grad=True)
    target_entropy = -float(act_dim)
    # log-prob of the rescaled action = log-prob of the tanh action - sum(log scale)
    log_scale = float(np.log(agent.scale).sum())

    actor_opt = optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    critic_opt = optim.Adam(critic_params, lr=cfg.critic_lr)
    alpha_opt = optim.Adam([log_alpha], lr=cfg.actor_lr)
    buf = ReplayBuffer(min(cfg.buffer_size, cfg.total_steps), obs_dim, act_dim)

    obs, _ = env.reset(seed=cfg.seed)
    ep_return, finished = 0.0, []
    stats: dict[str, list[float]] = {}
    start = time.perf_counter()

    for step in range(1, cfg.total_steps + 1):
        if step <= cfg.learning_starts:
            action = act_space.sample()
        else:
            with no_grad():
                squashed = actor.dist(Tensor(obs[None].astype(np.float32))).sample(rng)[0]
            action = squashed * agent.scale + agent.bias
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buf.add(obs, (action - agent.bias) / agent.scale, float(reward), next_obs, terminated)
        ep_return += float(reward)
        obs = next_obs
        if terminated or truncated:
            finished.append(ep_return)
            ep_return = 0.0
            obs, _ = env.reset()

        if step > cfg.learning_starts:
            b = buf.sample(cfg.batch_size, rng)
            o, a, o2 = Tensor(b["obs"]), Tensor(b["actions"]), Tensor(b["next_obs"])
            alpha = float(np.exp(log_alpha.data))

            with no_grad():
                a2, logp2 = actor.dist(o2).rsample(rng)
                q_next = np.minimum(targets[0].q(o2, a2).data, targets[1].q(o2, a2).data)
                soft = q_next - alpha * (logp2.data - log_scale)
                y = b["rewards"] + cfg.gamma * (1.0 - b["terminated"]) * soft

            critic_loss = nn.mse_loss(critics[0].q(o, a), y) + nn.mse_loss(critics[1].q(o, a), y)
            critic_opt.zero_grad()
            critic_loss.backward()
            critic_opt.step()

            for p in critic_params:  # freeze critics: actor loss needs dQ/da only
                p.requires_grad = False
            a_pi, logp = actor.dist(o).rsample(rng)
            logp = logp - log_scale
            q_pi = _minimum(critics[0].q(o, a_pi), critics[1].q(o, a_pi))
            actor_loss = (alpha * logp - q_pi).mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()
            for p in critic_params:
                p.requires_grad = True

            alpha_loss = -(log_alpha * (logp.data + target_entropy).mean())
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            for tp, cp in target_pairs:
                tp.data *= 1.0 - cfg.tau
                tp.data += cfg.tau * cp.data

            for k, v in (
                ("critic_loss", critic_loss.item()),
                ("actor_loss", actor_loss.item()),
                ("alpha", alpha),
                ("entropy", -float(logp.data.mean())),
            ):
                stats.setdefault(k, []).append(v)

        if logger is not None and step % cfg.log_every == 0:
            metrics = {k: float(np.mean(v)) for k, v in stats.items()}
            if finished:
                metrics["episode_return"] = float(np.mean(finished))
            metrics["sps"] = step / (time.perf_counter() - start)
            logger.log(step, **metrics)
            stats.clear()
            finished.clear()

    env.close()
    return agent


def evaluate(
    agent: SACAgent, make_env: Callable[[], gym.Env], episodes: int, seed: int
) -> list[float]:
    """Undiscounted returns of the deterministic policy over ``episodes`` episodes."""
    env = make_env()
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.act(np.asarray(obs)[None])[0])
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns
