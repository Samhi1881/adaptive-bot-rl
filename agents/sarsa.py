"""Tabular SARSA (on-policy): Q(s,a) += lr * (r + gamma * Q(s',a') - Q(s,a)), a' = the action
actually chosen next. The trainer passes `next_action` and then executes that same action."""
from __future__ import annotations

from .tabular import TabularAgent


class SarsaAgent(TabularAgent):
    kind = "sarsa"

    def _bootstrap(self, next_obs, next_action) -> float:
        if next_action is None:
            raise ValueError("SARSA needs next_action (the action that will actually be taken in s')")
        return float(self.q[self.disc(next_obs)][next_action])
