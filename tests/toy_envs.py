"""Tiny environments with known optimal policies, for validating that agents really learn."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ContextualEnv(gym.Env):
    """Observation = one-hot of a random context c in {0,1,2}; reward 1 iff action == c.
    Optimal return per 20-step episode = 20; random = ~6.7."""
    feature_names = ["c0", "c1", "c2"]

    def __init__(self, horizon=20):
        self.observation_space = spaces.Box(0, 1, (3,), np.float32)
        self.action_space = spaces.Discrete(3)
        self.horizon = horizon

    def _obs(self):
        o = np.zeros(3, np.float32)
        o[self.c] = 1.0
        return o

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.c = int(self.np_random.integers(0, 3))
        return self._obs(), {}

    def step(self, a):
        r = 1.0 if int(a) == self.c else 0.0
        self.t += 1
        self.c = int(self.np_random.integers(0, 3))
        return self._obs(), r, False, self.t >= self.horizon, {}


class DelayedRewardEnv(gym.Env):
    """Two-step chain testing bootstrapping and terminal handling.
    step0: action 0 -> reward 0.3, terminate;  action 1 -> reward 0, go to step1.
    step1: action 1 -> reward 1, terminate;    action 0 -> reward 0, terminate.
    With gamma=0.9 the optimal policy takes action 1 twice (return 1.0 > 0.3)."""
    feature_names = ["s0", "s1"]

    def __init__(self):
        self.observation_space = spaces.Box(0, 1, (2,), np.float32)
        self.action_space = spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.s = 0
        return np.array([1, 0], np.float32), {}

    def step(self, a):
        a = int(a)
        if self.s == 0:
            if a == 0:
                return np.array([1, 0], np.float32), 0.3, True, False, {}
            self.s = 1
            return np.array([0, 1], np.float32), 0.0, False, False, {}
        return np.array([0, 1], np.float32), 1.0 if a == 1 else 0.0, True, False, {}
