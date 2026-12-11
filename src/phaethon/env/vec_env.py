"""Vectorized racing environment (Gymnasium VectorEnv API, same-step autoreset).

    env = PhaethonVecEnv(num_envs=64, tracks=["Monza"], seed=0)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(actions)  # actions: (N, 2)

Each control step applies [steer, pedal] in [-1, 1] for ``action_repeat`` physics steps.
When an episode ends the env resets immediately; the last observation of the finished
episode is in info["final_obs"] (rows where info["_final_obs"] is True).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from phaethon.sim.kinematic import kinematic_step
from phaethon.sim.params import VehicleParams, load_vehicle
from phaethon.sim.state import CarState
from phaethon.track.frenet import progress, project
from phaethon.track.loader import load_track
from phaethon.track.raycast import RAY_ANGLES, raycast
from phaethon.track.spline import Track

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
LOOKAHEAD_M = np.linspace(10.0, 200.0, 10)  # curvature preview distances
OBS_DIM = 4 + 2 + len(RAY_ANGLES) + len(LOOKAHEAD_M) + 2


@dataclass
class EnvConfig:
    vehicle: str = "open_wheel"
    dt: float = 0.01  # physics step, s (100 Hz)
    action_repeat: int = 5  # control at 20 Hz
    max_time: float = 300.0  # s per episode
    progress_scale: float = 10.0  # reward = progress / progress_scale ...
    smooth_coef: float = 0.01  # ... - smooth_coef * |a_t - a_{t-1}|^2
    off_track_penalty: float = 10.0  # ... - penalty when leaving the track
    lap_bonus: float = 10.0  # ... + bonus when a lap is completed
    off_track_margin: float = 0.5  # m beyond the edge before termination
    max_heading_err: float = 0.6 * np.pi  # rad, terminate when driving backwards
    random_start: bool = True
    start_speed: tuple[float, float] = (0.0, 30.0)  # m/s, uniform at reset


class PhaethonVecEnv(gym.vector.VectorEnv):
    metadata: dict[str, Any] = {"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP}  # noqa: RUF012

    def __init__(
        self,
        num_envs: int,
        tracks: list[str] | list[Track],
        config: EnvConfig | None = None,
        seed: int | None = None,
        autoreset: bool = True,
    ) -> None:
        self.num_envs = num_envs
        self.cfg = config or EnvConfig()
        self.params: VehicleParams = load_vehicle(self.cfg.vehicle)
        self.tracks = [t if isinstance(t, Track) else load_track(t) for t in tracks]
        self.autoreset = autoreset
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, num_envs
        )
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, num_envs)
        self.rng = np.random.default_rng(seed)

        n = num_envs
        self.state = CarState.zeros(n)
        self.track_id = np.zeros(n, dtype=np.int64)
        self.idx = np.zeros(n, dtype=np.int64)
        self.s = np.zeros(n)
        self.d = np.zeros(n)
        self.heading_err = np.zeros(n)
        self.distance = np.zeros(n)  # progress since the episode start, m
        self.time = np.zeros(n)
        self.prev_action = np.zeros((n, 2), dtype=np.float32)
        self.rays = np.zeros((n, len(RAY_ANGLES)))

    # ---- helpers --------------------------------------------------------

    def _frenet_update(self, mask: NDArray[np.bool_]) -> None:
        """Refresh s, d, heading error, index and rays for envs in ``mask``."""
        st = self.state
        for k, track in enumerate(self.tracks):
            m = np.flatnonzero(mask & (self.track_id == k))
            if len(m) == 0:
                continue
            f = project(track, st.x[m], st.y[m], st.psi[m], self.idx[m])
            self.s[m], self.d[m], self.heading_err[m], self.idx[m] = f
            self.rays[m] = raycast(track, st.x[m], st.y[m], st.psi[m], f.idx)

    def _observe(self) -> F32:
        st, p = self.state, self.params
        kappa = np.zeros((self.num_envs, len(LOOKAHEAD_M)))
        half_width = np.ones(self.num_envs)
        for k, track in enumerate(self.tracks):
            m = np.flatnonzero(self.track_id == k)
            if len(m) == 0:
                continue
            ahead = (
                self.idx[m, None] + np.round(LOOKAHEAD_M / track.ds).astype(int)
            ) % track.num_points
            kappa[m] = track.kappa[ahead]
            i = self.idx[m]
            half_width[m] = np.where(self.d[m] >= 0, track.w_left[i], track.w_right[i])
        obs = np.concatenate(
            [
                np.stack(
                    [st.vx / 50.0, st.vy / 10.0, st.r, st.delta / p.max_steer,
                     self.heading_err, self.d / half_width],
                    axis=1,
                ),
                self.rays / 100.0,
                kappa * 50.0,
                self.prev_action,
            ],
            axis=1,
        )  # fmt: skip
        return obs.astype(np.float32)

    def _reset_envs(self, mask: NDArray[np.bool_]) -> None:
        m = np.flatnonzero(mask)
        if len(m) == 0:
            return
        n, cfg = len(m), self.cfg
        self.track_id[m] = self.rng.integers(0, len(self.tracks), n)
        for k, track in enumerate(self.tracks):
            mk = m[self.track_id[m] == k]
            if len(mk) == 0:
                continue
            i = self.rng.integers(0, track.num_points, len(mk)) if cfg.random_start else 0
            self.idx[mk] = i
            self.state.x[mk], self.state.y[mk] = track.x[i], track.y[i]
            self.state.psi[mk] = track.psi[i]
        lo, hi = cfg.start_speed if cfg.random_start else (0.0, 0.0)
        self.state.vx[m] = self.rng.uniform(lo, hi, n)
        for name in ("vy", "r", "delta"):
            getattr(self.state, name)[m] = 0.0
        self.distance[m] = 0.0
        self.time[m] = 0.0
        self.prev_action[m] = 0.0
        self._frenet_update(mask)

    # ---- Gymnasium API --------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[F32, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_envs(np.ones(self.num_envs, dtype=bool))
        return self._observe(), {}

    def step(
        self, actions: NDArray[np.floating]
    ) -> tuple[F32, F32, NDArray[np.bool_], NDArray[np.bool_], dict[str, Any]]:
        cfg = self.cfg
        a = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.num_envs, 2), -1.0, 1.0)
        s_old = self.s.copy()
        for _ in range(cfg.action_repeat):
            self.state = kinematic_step(self.state, self.params, a[:, 0], a[:, 1], cfg.dt)
        self.time += cfg.dt * cfg.action_repeat
        self._frenet_update(np.ones(self.num_envs, dtype=bool))

        lengths = np.array([t.length for t in self.tracks])[self.track_id]
        delta_s = progress(self.s, s_old, lengths)  # type: ignore[arg-type]
        self.distance += delta_s
        half_width = np.empty(self.num_envs)
        for k, track in enumerate(self.tracks):
            m = self.track_id == k
            i = self.idx[m]
            half_width[m] = np.where(self.d[m] >= 0, track.w_left[i], track.w_right[i])

        off_track = np.abs(self.d) > half_width + cfg.off_track_margin
        backwards = np.abs(self.heading_err) > cfg.max_heading_err
        lap_done = self.distance >= lengths
        terminated = off_track | backwards
        truncated = ~terminated & (lap_done | (self.time >= cfg.max_time))

        reward = (
            delta_s / cfg.progress_scale
            - cfg.smooth_coef * np.sum((a - self.prev_action) ** 2, axis=1)
            - cfg.off_track_penalty * terminated
            + cfg.lap_bonus * (lap_done & ~terminated)
        ).astype(np.float32)
        self.prev_action = a.astype(np.float32)
        obs = self._observe()
        if not np.all(np.isfinite(obs)):
            raise FloatingPointError("non-finite observation; check the physics step")

        info: dict[str, Any] = {
            "lap_time": np.where(lap_done & ~terminated, self.time, np.nan),
            "off_track": off_track,
        }
        ended = terminated | truncated
        if self.autoreset and ended.any():
            info["final_obs"], info["_final_obs"] = obs.copy(), ended
            self._reset_envs(ended)
            obs = self._observe()
        return obs, reward, terminated, truncated, info


class PhaethonEnv(gym.Env):
    """Single-car view of PhaethonVecEnv without autoreset, for gymnasium's env checker."""

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012

    def __init__(self, tracks: list[str] | list[Track], config: EnvConfig | None = None) -> None:
        self.vec = PhaethonVecEnv(1, tracks, config, autoreset=False)
        self.observation_space = self.vec.single_observation_space
        self.action_space = self.vec.single_action_space

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[F32, dict[str, Any]]:
        super().reset(seed=seed)
        obs, info = self.vec.reset(seed=seed)
        return obs[0], info

    def step(self, action: NDArray[np.floating]) -> tuple[F32, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, vec_info = self.vec.step(np.asarray(action)[None])
        info: dict[str, Any] = {"off_track": bool(vec_info["off_track"][0])}
        if np.isfinite(vec_info["lap_time"][0]):
            info["lap_time"] = float(vec_info["lap_time"][0])
        return obs[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), info
