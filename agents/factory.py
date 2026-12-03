"""Build any agent by name for a given environment."""
from __future__ import annotations

from typing import Any

from .baselines import FixedAgent, RandomAgent, RuleBasedAgent
from .dqn import DQNAgent, variant_config
from .q_learning import QLearningAgent
from .sarsa import SarsaAgent
from .tabular import TabularAgent

DQN_VARIANTS = ("dqn", "double_dqn", "double_dqn_per", "dueling_dqn", "dueling_double_dqn_per")
TABULAR = {"q_learning": QLearningAgent, "sarsa": SarsaAgent}
LEARNING_AGENTS = tuple(TABULAR) + DQN_VARIANTS
ALL_AGENTS = LEARNING_AGENTS + ("rule_based", "random", "always_allow", "always_block")


def build_agent(name: str, env, seed: int = 0, **kw: Any):
    n_actions, obs_dim = env.action_space.n, env.observation_space.shape[0]
    if name in DQN_VARIANTS:
        return DQNAgent(obs_dim, n_actions, variant_config(name, seed=seed, **kw))
    if name in TABULAR:
        return TABULAR[name](env.feature_names, n_actions, seed=seed, **kw)
    if name == "rule_based":
        return RuleBasedAgent(env.feature_names)
    if name == "random":
        return RandomAgent(n_actions, seed)
    if name == "always_allow":
        return FixedAgent(0)
    if name == "always_block":
        return FixedAgent(2)
    raise ValueError(f"unknown agent {name!r}; choose from {ALL_AGENTS}")


def load_agent(path: str):
    """Load a DQN (.pt) or tabular (.pkl) checkpoint."""
    return DQNAgent.load(path) if str(path).endswith(".pt") else TabularAgent.load(path)
