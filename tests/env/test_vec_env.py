import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from phaethon.baseline.controllers import curvature_speed_limit, pure_pursuit_steer, speed_pedal
from phaethon.env import EnvConfig, PhaethonEnv, PhaethonVecEnv
from phaethon.env.vec_env import OBS_DIM
from phaethon.track.spline import Track, build_track


@pytest.fixture(scope="module")
def oval() -> Track:
    """Stadium-shaped track: two 300 m straights joined by 80 m radius turns, 12 m wide."""
    theta = np.linspace(0, np.pi, 200, endpoint=False)
    right = np.stack([300 + 80 * np.sin(theta), 80 - 80 * np.cos(theta)], 1)  # going up at x=300
    left = np.stack([-80 * np.sin(theta), 80 + 80 * np.cos(theta)], 1)
    bottom = np.stack([np.linspace(0, 300, 300, endpoint=False), np.zeros(300)], 1)
    top = np.stack([np.linspace(300, 0, 300, endpoint=False), np.full(300, 160.0)], 1)
    pts = np.concatenate([bottom, right, top, left])
    w = np.full(len(pts), 6.0)
    return build_track("oval", pts[:, 0], pts[:, 1], w, w)


def drive(env: PhaethonVecEnv, track: Track) -> np.ndarray:
    steer = pure_pursuit_steer(track.x, track.y, env.state, env.idx, env.params, track.ds)
    target = curvature_speed_limit(track, env.idx, env.params)
    return np.stack([steer, speed_pedal(env.state.speed, target)], axis=1)


def test_env_checker(oval: Track) -> None:
    check_env(PhaethonEnv([oval]), skip_render_check=True)


def test_spaces_and_shapes(oval: Track) -> None:
    env = PhaethonVecEnv(8, [oval], seed=0)
    obs, _ = env.reset()
    assert obs.shape == (8, OBS_DIM) and obs.dtype == np.float32
    obs, reward, term, trunc, _ = env.step(np.zeros((8, 2)))
    assert reward.shape == term.shape == trunc.shape == (8,)
    assert isinstance(env.action_space, gym.spaces.Box) and env.action_space.shape == (8, 2)


def test_steering_hard_goes_off_track_and_autoresets(oval: Track) -> None:
    env = PhaethonVecEnv(4, [oval], EnvConfig(start_speed=(30.0, 30.0)), seed=0)
    env.reset()
    for _ in range(100):
        _, reward, term, _, info = env.step(np.tile([1.0, 1.0], (4, 1)))
        if term.any():
            break
    assert term.any()
    assert np.all(reward[term] < -5)
    assert info["_final_obs"][term].all()
    assert np.all(env.distance[term] == 0.0)  # reset already happened


def test_scripted_controller_completes_a_lap(oval: Track) -> None:
    cfg = EnvConfig(random_start=False)
    env = PhaethonVecEnv(2, [oval], cfg, seed=0)
    env.reset()
    total = np.zeros(2)
    for _ in range(round(cfg.max_time / (cfg.dt * cfg.action_repeat))):
        _, reward, term, trunc, info = env.step(drive(env, oval))
        total += reward
        assert not term.any(), "scripted controller left the track"
        if trunc.any():
            break
    assert np.all(np.isfinite(info["lap_time"]))
    assert 20 < info["lap_time"][0] < 60
    # progress reward over one lap = length / scale, plus the lap bonus
    assert total[0] == pytest.approx(oval.length / cfg.progress_scale + cfg.lap_bonus, rel=0.05)


def test_reversing_is_terminated(oval: Track) -> None:
    env = PhaethonVecEnv(1, [oval], EnvConfig(random_start=False), seed=0)
    env.reset()
    env.state.psi[:] += np.pi
    _, _, term, _, _ = env.step(np.zeros((1, 2)))
    assert term[0]


def test_seeded_resets_are_reproducible(oval: Track) -> None:
    a, b = PhaethonVecEnv(16, [oval], seed=5), PhaethonVecEnv(16, [oval], seed=5)
    np.testing.assert_array_equal(a.reset()[0], b.reset()[0])
