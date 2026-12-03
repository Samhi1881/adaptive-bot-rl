"""Replay buffers: uniform and Prioritized Experience Replay (proportional, SumTree).

Each transition stores `terminated` (true MDP end: no bootstrap) separately from
truncation (time limit: still bootstrap). Callers pass only `terminated` as `done`.

PER (Schaul et al., 2016)
    priority_i  = (|delta_i| + eps) ** alpha
    P(i)        = priority_i / sum_k priority_k
    w_i         = (N * P(i)) ** (-beta) / max_j w_j        (importance-sampling weight)
New transitions get the current max priority so each is replayed at least once.
Sampling is stratified: the total priority mass is split into `batch` equal
segments and one value is drawn uniformly from each.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Batch:
    obs: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next_obs: np.ndarray
    done: np.ndarray
    weights: np.ndarray
    indices: np.ndarray


class SumTree:
    """Binary tree whose leaves hold priorities and whose internal nodes hold sums."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)   # leaves at [capacity, 2*capacity)

    @property
    def total(self) -> float:
        return float(self.tree[1]) if self.capacity > 1 else float(self.tree[self.capacity])

    def set(self, idx: int, value: float) -> None:
        i = idx + self.capacity
        self.tree[i] = value
        i //= 2
        while i >= 1:
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]
            i //= 2

    def get(self, idx: int) -> float:
        return float(self.tree[idx + self.capacity])

    def find(self, mass: float) -> int:
        """Leaf index whose cumulative-priority interval contains `mass`."""
        i = 1
        if self.capacity == 1:
            return 0
        while i < self.capacity:
            left = 2 * i
            if mass <= self.tree[left]:
                i = left
            else:
                mass -= self.tree[left]
                i = left + 1
        return i - self.capacity


class ReplayBuffer:
    """Uniform replay."""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros(capacity, np.int64)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def _store(self, obs, action, reward, next_obs, done) -> int:
        i = self.pos
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.done[i] = next_obs, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def add(self, obs, action, reward, next_obs, done) -> None:
        self._store(obs, action, reward, next_obs, done)

    def _batch(self, idx: np.ndarray, weights: np.ndarray) -> Batch:
        return Batch(self.obs[idx], self.action[idx], self.reward[idx], self.next_obs[idx],
                     self.done[idx], weights.astype(np.float32), idx)

    def sample(self, batch_size: int, beta: float = 0.4) -> Batch:
        if self.size < 1:
            raise ValueError("cannot sample from an empty buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self._batch(idx, np.ones(batch_size))

    def update_priorities(self, indices, td_errors) -> None:   # no-op for uniform replay
        pass


class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity: int, obs_dim: int, alpha: float = 0.6, eps: float = 1e-6, seed: int = 0):
        super().__init__(capacity, obs_dim, seed)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha, self.eps = alpha, eps
        self.tree = SumTree(capacity)
        self.max_priority = 1.0

    def add(self, obs, action, reward, next_obs, done) -> None:
        i = self._store(obs, action, reward, next_obs, done)
        self.tree.set(i, self.max_priority)

    def probabilities(self) -> np.ndarray:
        p = self.tree.tree[self.capacity:self.capacity + self.size]
        return p / p.sum()

    def sample(self, batch_size: int, beta: float = 0.4) -> Batch:
        if self.size < 1:
            raise ValueError("cannot sample from an empty buffer")
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")
        total = self.tree.total
        seg = total / batch_size
        idx = np.empty(batch_size, np.int64)
        for k in range(batch_size):
            mass = self.rng.uniform(seg * k, seg * (k + 1))
            j = self.tree.find(mass)
            idx[k] = min(j, self.size - 1)            # guards against float edge at the tail
        prio = np.array([self.tree.get(int(j)) for j in idx])
        prob = np.maximum(prio / total, 1e-12)
        w = (self.size * prob) ** (-beta)
        w /= w.max()
        return self._batch(idx, w)

    def update_priorities(self, indices, td_errors) -> None:
        td = np.abs(np.asarray(td_errors, dtype=np.float64))
        if not np.all(np.isfinite(td)):
            raise ValueError("td_errors contain NaN/inf")
        pr = (td + self.eps) ** self.alpha
        for i, p in zip(np.asarray(indices), pr):
            self.tree.set(int(i), float(p))
        self.max_priority = max(self.max_priority, float(pr.max()))


def make_buffer(kind: str, capacity: int, obs_dim: int, alpha: float = 0.6, seed: int = 0) -> ReplayBuffer:
    if kind == "uniform":
        return ReplayBuffer(capacity, obs_dim, seed)
    if kind == "per":
        return PrioritizedReplayBuffer(capacity, obs_dim, alpha=alpha, seed=seed)
    raise ValueError(f"unknown buffer kind {kind!r}; use 'uniform' or 'per'")
