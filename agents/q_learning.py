"""Tabular Q-Learning (off-policy): Q(s,a) += lr * (r + gamma * max_a' Q(s',a') - Q(s,a))."""
from __future__ import annotations

import numpy as np

from .tabular import TabularAgent


class QLearningAgent(TabularAgent):
    kind = "q_learning"

    def _bootstrap(self, next_obs, next_action) -> float:
        return float(np.max(self.q[self.disc(next_obs)]))
