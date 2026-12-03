"""Double DQN (+ optional PER). Thin constructors over `DQNAgent`; the Double-DQN target
itself lives in `DQNAgent.compute_targets` so that every variant shares one code path."""
from __future__ import annotations

from .dqn import DQNAgent, variant_config


def make_double_dqn(obs_dim: int, n_actions: int, per: bool = False, **overrides) -> DQNAgent:
    return DQNAgent(obs_dim, n_actions, variant_config("double_dqn_per" if per else "double_dqn", **overrides))
