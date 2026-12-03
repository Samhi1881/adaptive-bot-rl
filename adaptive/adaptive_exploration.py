"""Adaptive exploration: detect a drop in returns and temporarily raise epsilon.

The detector sees only episode returns (what the agent observes), never labels or the shift time.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable, Optional

import numpy as np

from agents.exploration import EpsilonGreedy


class ReturnDropDetector:
    """Alarm when the mean of the last `recent_window` returns is significantly below the
    preceding `baseline_window` returns:

        z = (mean_base - mean_recent) / (max(sd_base, sd_floor) / sqrt(recent_window))
        alarm  iff  z > z_threshold  and  (mean_base - mean_recent) > min_drop

    After an alarm the history is cleared (cool-down) so one shift does not fire repeatedly.
    """

    def __init__(self, baseline_window: int = 30, recent_window: int = 5, z_threshold: float = 4.0,
                 min_drop: float = 3.0, sd_floor: float = 1.0):
        if baseline_window < 5 or recent_window < 1:
            raise ValueError("baseline_window >= 5 and recent_window >= 1 required")
        self.bw, self.rw, self.z, self.min_drop, self.sd_floor = baseline_window, recent_window, z_threshold, min_drop, sd_floor
        self.hist: deque = deque(maxlen=baseline_window + recent_window)

    def seed(self, returns: Iterable[float]) -> None:
        for r in returns:
            self.hist.append(float(r))

    def update(self, ret: float) -> bool:
        self.hist.append(float(ret))
        if len(self.hist) < self.bw + self.rw:
            return False
        h = np.array(self.hist)
        base, recent = h[:-self.rw], h[-self.rw:]
        drop = base.mean() - recent.mean()
        z = drop / (max(base.std(ddof=1), self.sd_floor) / np.sqrt(self.rw))
        if z > self.z and drop > self.min_drop:
            self.hist.clear()
            return True
        return False


class BoostedEpsilon(EpsilonGreedy):
    """Epsilon-greedy whose epsilon can be raised to `boost_eps` and then decays linearly back to the
    underlying schedule over `boost_decay_steps` environment steps."""

    def __init__(self, n_actions: int, start: float, end: float, decay_steps: int, seed: int = 0,
                 boost_eps: float = 0.5, boost_decay_steps: int = 3000):
        super().__init__(n_actions, start, end, decay_steps, seed)
        if not 0.0 < boost_eps <= 1.0 or boost_decay_steps < 1:
            raise ValueError("need 0 < boost_eps <= 1 and boost_decay_steps >= 1")
        self.boost_eps, self.boost_decay_steps = boost_eps, boost_decay_steps
        self._boost_start: Optional[int] = None

    def boost(self, step: int) -> None:
        self._boost_start = int(step)

    def parameter(self, step: int) -> float:
        base = self.sched.value(step)
        if self._boost_start is None:
            return base
        frac = max(0.0, 1.0 - (step - self._boost_start) / self.boost_decay_steps)
        return max(base, self.boost_eps * frac)
