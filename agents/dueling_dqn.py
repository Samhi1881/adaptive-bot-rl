"""Dueling DQN constructors (architecture in `networks.DuelingQNetwork`)."""
from __future__ import annotations

from .dqn import DQNAgent, variant_config


def make_dueling_dqn(obs_dim: int, n_actions: int, per: bool = False, **overrides) -> DQNAgent:
    return DQNAgent(obs_dim, n_actions,
                    variant_config("dueling_double_dqn_per" if per else "dueling_dqn", **overrides))
