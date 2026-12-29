"""Atari preprocessing: raw 210x160 colour frames -> stacks of 84x84 grey frames."""
import collections

import ale_py
import cv2
import gymnasium as gym
import numpy as np

gym.register_envs(ale_py)


class MaxAndSkipEnv(gym.Wrapper):
    """Repeat each action `skip` times and return the pixel-wise max of the last
    two frames, because Atari sprites can flicker on alternate frames."""

    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        frames = collections.deque(maxlen=2)
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            frames.append(obs)
            total_reward += reward
            if terminated or truncated:
                break
        return np.max(np.stack(frames), axis=0), total_reward, terminated, truncated, info


class FireResetEnv(gym.Wrapper):
    """Press FIRE after a reset, for games that wait for it to start."""

    def __init__(self, env):
        super().__init__(env)
        assert env.unwrapped.get_action_meanings()[1] == "FIRE"
        assert len(env.unwrapped.get_action_meanings()) >= 3

    def reset(self, *, seed=None, options=None):
        self.env.reset(seed=seed, options=options)
        for action in (1, 2):
            obs, _, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                obs, info = self.env.reset()
        return obs, info


class ProcessFrame84(gym.ObservationWrapper):
    """Convert to grey, shrink, and crop to the 84x84 playing area."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, (84, 84), np.uint8)

    def observation(self, obs):
        grey = obs.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        small = cv2.resize(grey, (84, 110), interpolation=cv2.INTER_AREA)
        return small[18:102].astype(np.uint8)


class FrameStack(gym.ObservationWrapper):
    """Return the last n frames, so the network can see which way things move."""

    def __init__(self, env, n=4):
        super().__init__(env)
        self.frames = collections.deque(maxlen=n)
        shape = (n, *env.observation_space.shape)
        self.observation_space = gym.spaces.Box(0, 255, shape, np.uint8)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.frames.extend([obs] * self.frames.maxlen)
        return np.stack(self.frames), info

    def observation(self, obs):
        self.frames.append(obs)
        return np.stack(self.frames)


def make_env(env_name, render_mode=None, env_frameskip=1):
    """env_frameskip is the skipping done inside the Atari emulator itself.

    The ALE/...-v5 games skip 4 frames by default. MaxAndSkipEnv skips 4 more,
    so leaving that default on means acting only once every 16 frames.
    """
    env = gym.make(env_name, render_mode=render_mode, frameskip=env_frameskip)
    env = MaxAndSkipEnv(env, skip=4)
    env = FireResetEnv(env)
    env = ProcessFrame84(env)
    return FrameStack(env, 4)
