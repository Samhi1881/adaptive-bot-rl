"""Exploration strategies: epsilon-greedy and softmax (Boltzmann)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Schedule:
    """Linear decay from `start` to `end` over `decay_steps`, then constant."""
    start: float
    end: float
    decay_steps: int

    def __post_init__(self):
        if self.decay_steps < 1:
            raise ValueError("decay_steps must be >= 1")

    def value(self, step: int) -> float:
        frac = min(max(step, 0) / self.decay_steps, 1.0)
        return self.start + frac * (self.end - self.start)


class EpsilonGreedy:
    name = "epsilon_greedy"

    def __init__(self, n_actions: int, start: float = 1.0, end: float = 0.05, decay_steps: int = 10_000, seed: int = 0):
        if not (0 <= end <= start <= 1):
            raise ValueError("need 0 <= end <= start <= 1")
        self.n, self.sched, self.rng = n_actions, Schedule(start, end, decay_steps), np.random.default_rng(seed)

    def parameter(self, step: int) -> float:
        return self.sched.value(step)

    def select(self, q: np.ndarray, step: int, greedy: bool = False) -> int:
        if greedy or self.rng.random() >= self.parameter(step):
            return int(np.argmax(q))
        return int(self.rng.integers(0, self.n))


class Softmax:
    """Boltzmann exploration: P(a) proportional to exp((Q(a) - max Q) / tau)."""
    name = "softmax"

    def __init__(self, n_actions: int, start: float = 1.0, end: float = 0.05, decay_steps: int = 10_000, seed: int = 0):
        if not (0 < end <= start):
            raise ValueError("need 0 < end <= start (temperature must stay positive)")
        self.n, self.sched, self.rng = n_actions, Schedule(start, end, decay_steps), np.random.default_rng(seed)

    def parameter(self, step: int) -> float:
        return self.sched.value(step)

    def probs(self, q: np.ndarray, step: int) -> np.ndarray:
        tau = max(self.parameter(step), 1e-6)
        z = (np.asarray(q, np.float64) - np.max(q)) / tau
        e = np.exp(z)
        return e / e.sum()

    def select(self, q: np.ndarray, step: int, greedy: bool = False) -> int:
        if greedy:
            return int(np.argmax(q))
        return int(self.rng.choice(self.n, p=self.probs(q, step)))


def make_exploration(kind: str, n_actions: int, start: float, end: float, decay_steps: int, seed: int = 0):
    if kind == "epsilon_greedy":
        return EpsilonGreedy(n_actions, start, end, decay_steps, seed)
    if kind == "softmax":
        return Softmax(n_actions, start, end, decay_steps, seed)
    raise ValueError(f"unknown exploration {kind!r}; use 'epsilon_greedy' or 'softmax'")
