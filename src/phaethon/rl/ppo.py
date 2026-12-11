"""Proximal Policy Optimization (Schulman et al. 2017) for continuous actions.

Follows the implementation details collected by Huang et al. 2022: separate actor and
critic MLPs with orthogonal init, a state-independent log-std, GAE, per-minibatch
advantage normalization, running observation normalization, return-based reward scaling,
gradient clipping and linear LR annealing.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from phaethon.grad import Tensor, init, nn, no_grad, optim
from phaethon.grad.distributions import DiagNormal
from phaethon.rl.buffers import RolloutBuffer
from phaethon.rl.logger import JSONLLogger
from phaethon.rl.normalizer import RewardScaler, RunningMeanStd

Array = NDArray[np.float32]


@dataclass
class PPOConfig:
    total_steps: int = 1_000_000
    num_envs: int = 16
    num_steps: int = 128  # per env per rollout
    epochs: int = 10
    num_minibatches: int = 32
    lr: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 64
    init_log_std: float = 0.0
    norm_obs: bool = True
    norm_reward: bool = True
    seed: int = 0


def _mlp(sizes: list[int], out_gain: float, rng: np.random.Generator) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        layer = nn.Linear(a, b, rng=rng)
        last = i == len(sizes) - 2
        init.orthogonal_(layer.weight, gain=out_gain if last else np.sqrt(2), rng=rng)
        assert layer.bias is not None
        layer.bias.data[...] = 0.0
        layers.append(layer)
        if not last:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy with a state-independent log-std, and a separate value MLP.

    obs: (N, obs_dim) -> action mean (N, act_dim), value (N,).
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int,
        rng: np.random.Generator,
        init_log_std: float = 0.0,
    ) -> None:
        self.actor = _mlp([obs_dim, hidden, hidden, act_dim], out_gain=0.01, rng=rng)
        self.critic = _mlp([obs_dim, hidden, hidden, 1], out_gain=1.0, rng=rng)
        self.log_std = Tensor(np.full(act_dim, init_log_std, dtype=np.float32), requires_grad=True)

    def dist(self, obs: Tensor) -> DiagNormal:
        return DiagNormal(self.actor(obs), self.log_std.exp())

    def value(self, obs: Tensor) -> Tensor:
        return self.critic(obs).reshape(-1)


class PPOAgent:
    """Policy plus the observation statistics needed to act with it."""

    def __init__(self, model: ActorCritic, obs_rms: RunningMeanStd | None) -> None:
        self.model = model
        self.obs_rms = obs_rms

    def normalize(self, obs: NDArray[np.floating]) -> Array:
        if self.obs_rms is None:
            return np.asarray(obs, dtype=np.float32)
        return self.obs_rms.normalize(obs)

    def act(self, obs: NDArray[np.floating]) -> Array:
        """Deterministic (mean) action for raw observations (N, obs_dim)."""
        with no_grad():
            return self.model.actor(Tensor(self.normalize(obs))).data

    def save(self, path: str | Path) -> None:
        state = self.model.state_dict()
        if self.obs_rms is not None:
            state.update({f"obs_rms.{k}": v for k, v in self.obs_rms.state_dict().items()})
        init.save(state, path)

    def load(self, path: str | Path) -> None:
        state = init.load(path)
        rms = {k.removeprefix("obs_rms."): v for k, v in state.items() if k.startswith("obs_rms.")}
        if self.obs_rms is not None:
            self.obs_rms.load_state_dict(rms)
        self.model.load_state_dict({k: v for k, v in state.items() if not k.startswith("obs_rms.")})


def _ppo_loss(
    model: ActorCritic, batch: dict[str, NDArray[np.floating]], cfg: PPOConfig
) -> tuple[Tensor, dict[str, float]]:
    dist = model.dist(Tensor(batch["obs"]))
    log_ratio = dist.log_prob(batch["actions"]) - batch["log_probs"]
    ratio = log_ratio.exp()
    adv = batch["advantages"]
    adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32)

    surr1 = ratio * adv
    surr2 = ratio.clip(1.0 - cfg.clip, 1.0 + cfg.clip) * adv
    # min(a, b) = a - relu(a - b)
    policy_loss = -(surr1 - (surr1 - surr2).relu()).mean()
    value_loss = 0.5 * nn.mse_loss(model.value(Tensor(batch["obs"])), batch["returns"])
    entropy = dist.entropy().mean()
    loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

    r = ratio.data
    stats = {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "approx_kl": float(((r - 1.0) - log_ratio.data).mean()),
        "clip_frac": float((np.abs(r - 1.0) > cfg.clip).mean()),
    }
    return loss, stats


def train(
    make_env: Callable[[], gym.Env],
    cfg: PPOConfig,
    logger: JSONLLogger | None = None,
) -> PPOAgent:
    """Train PPO on ``cfg.num_envs`` copies of ``make_env()``. Returns the final agent."""
    rng = np.random.default_rng(cfg.seed)
    envs = gym.vector.SyncVectorEnv(
        [make_env] * cfg.num_envs, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
    )
    obs_space, act_space = envs.single_observation_space, envs.single_action_space
    assert isinstance(act_space, gym.spaces.Box) and obs_space.shape and act_space.shape
    obs_dim, act_dim = obs_space.shape[0], act_space.shape[0]

    model = ActorCritic(obs_dim, act_dim, cfg.hidden, rng, cfg.init_log_std)
    agent = PPOAgent(model, RunningMeanStd((obs_dim,)) if cfg.norm_obs else None)
    opt = optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    num_updates = cfg.total_steps // (cfg.num_envs * cfg.num_steps)
    sched = optim.LinearLR(opt, total_iters=num_updates) if cfg.anneal_lr else None
    scaler = RewardScaler(cfg.num_envs, cfg.gamma) if cfg.norm_reward else None
    buf = RolloutBuffer(cfg.num_steps, cfg.num_envs, obs_dim, act_dim)

    raw_obs, _ = envs.reset(seed=cfg.seed)
    envs.action_space.seed(cfg.seed)
    ep_return = np.zeros(cfg.num_envs)
    finished: list[float] = []
    step = 0
    start = time.perf_counter()

    def observe(raw: NDArray[np.floating]) -> Array:
        if agent.obs_rms is not None:
            agent.obs_rms.update(raw)
        return agent.normalize(raw)

    obs = observe(raw_obs)
    for _update in range(num_updates):
        for t in range(cfg.num_steps):
            with no_grad():
                dist = model.dist(Tensor(obs))
                action = dist.sample(rng)
                log_prob = dist.log_prob(action).data
                value = model.value(Tensor(obs)).data
            clipped = np.clip(action, act_space.low, act_space.high)
            raw_obs, reward, terminated, truncated, info = envs.step(clipped)
            step += cfg.num_envs
            ends = terminated | truncated
            ep_return += reward
            finished.extend(ep_return[ends].tolist())
            ep_return[ends] = 0.0

            r = scaler(reward, ends) if scaler is not None else reward.astype(np.float32)
            if truncated.any():  # bootstrap from the true final observation
                final = np.stack(info["final_obs"][truncated])
                with no_grad():
                    r[truncated] += cfg.gamma * model.value(Tensor(agent.normalize(final))).data
            buf.add(t, obs, action, log_prob, r, ends.astype(np.float32), value)
            obs = observe(raw_obs)

        with no_grad():
            last_value = model.value(Tensor(obs)).data
        buf.finish(last_value, cfg.gamma, cfg.gae_lambda)

        stats: dict[str, list[float]] = {}
        for _ in range(cfg.epochs):
            for batch in buf.minibatches(cfg.num_minibatches, rng):
                loss, s = _ppo_loss(model, batch, cfg)
                opt.zero_grad()
                loss.backward()
                optim.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                for k, v in s.items():
                    stats.setdefault(k, []).append(v)
        if sched is not None:
            sched.step()

        if logger is not None:
            metrics = {k: float(np.mean(v)) for k, v in stats.items()}
            if finished:
                metrics["episode_return"] = float(np.mean(finished))
            metrics["sps"] = step / (time.perf_counter() - start)
            metrics["lr"] = opt.lr
            logger.log(step, **metrics)
        finished.clear()

    envs.close()
    return agent


def evaluate(
    agent: PPOAgent, make_env: Callable[[], gym.Env], episodes: int, seed: int
) -> list[float]:
    """Undiscounted returns of the deterministic policy over ``episodes`` episodes."""
    env = make_env()
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            action = agent.act(np.asarray(obs)[None])[0]
            assert isinstance(env.action_space, gym.spaces.Box)
            action = np.clip(action, env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns
