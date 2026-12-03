"""Replay variants and agent forking for the adaptation experiments.

All strategies start from the SAME snapshot (network weights, optimizer state and replay
contents of a pre-trained agent) so they differ only in how they learn after the shift:

  static               frozen; never updates
  continued            keeps training; uniform replay over the whole buffer (pre- and post-shift mixed)
  recent_replay        keeps training; samples only the most recent `recent_window` transitions
  per                  keeps training; prioritized replay (new post-shift transitions have large TD error)
  adaptive_exploration keeps training (uniform replay); epsilon is boosted when a return-drop is detected
"""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Dict, Optional

import numpy as np

from agents.dqn import DQNAgent
from agents.prioritized_replay import Batch, PrioritizedReplayBuffer, ReplayBuffer

STRATEGIES = ("static", "continued", "recent_replay", "per", "adaptive_exploration")


class RecentReplayBuffer(ReplayBuffer):
    """Uniform sampling restricted to the most recent `window` transitions."""

    def __init__(self, capacity: int, obs_dim: int, window: int = 1500, seed: int = 0):
        super().__init__(capacity, obs_dim, seed)
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window

    def sample(self, batch_size: int, beta: float = 0.4) -> Batch:
        if self.size < 1:
            raise ValueError("cannot sample from an empty buffer")
        n = min(self.window, self.size)
        age = self.rng.integers(0, n, size=batch_size)          # 0 = newest
        idx = (self.pos - 1 - age) % self.capacity
        return self._batch(idx, np.ones(batch_size))


def chronological_indices(buf: ReplayBuffer) -> np.ndarray:
    if buf.size < buf.capacity:
        return np.arange(buf.size)
    return (buf.pos + np.arange(buf.capacity)) % buf.capacity


def snapshot(agent: DQNAgent) -> Dict:
    """Deep copy of everything needed to fork the agent."""
    idx = chronological_indices(agent.buffer)
    b = agent.buffer
    return {
        "cfg": copy.deepcopy(agent.cfg), "obs_dim": agent.obs_dim, "n_actions": agent.n_actions,
        "online": copy.deepcopy(agent.online.state_dict()), "target": copy.deepcopy(agent.target.state_dict()),
        "optim": copy.deepcopy(agent.optim.state_dict()),
        "env_steps": agent.env_steps, "grad_steps": agent.grad_steps,
        "replay": {"obs": b.obs[idx].copy(), "next_obs": b.next_obs[idx].copy(), "action": b.action[idx].copy(),
                   "reward": b.reward[idx].copy(), "done": b.done[idx].copy()},
    }


def fork(snap: Dict, strategy: str, seed: int = 0, recent_window: int = 1500,
         boost_eps: float = 0.5, boost_decay_steps: int = 3000) -> DQNAgent:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    cfg = replace(snap["cfg"], buffer="per" if strategy == "per" else "uniform", seed=seed)
    agent = DQNAgent(snap["obs_dim"], snap["n_actions"], cfg)
    agent.online.load_state_dict(snap["online"])
    agent.target.load_state_dict(snap["target"])
    agent.optim.load_state_dict(snap["optim"])
    agent.env_steps, agent.grad_steps = snap["env_steps"], snap["grad_steps"]
    if strategy == "recent_replay":
        agent.buffer = RecentReplayBuffer(cfg.buffer_capacity, snap["obs_dim"], window=recent_window, seed=seed)
    if strategy == "adaptive_exploration":
        from .adaptive_exploration import BoostedEpsilon
        agent.explore = BoostedEpsilon(snap["n_actions"], cfg.explore_start, cfg.explore_end,
                                       cfg.explore_decay_steps, seed + 1, boost_eps, boost_decay_steps)
    r = snap["replay"]
    for i in range(len(r["obs"])):                      # chronological, so "recent" means recent
        agent.buffer.add(r["obs"][i], int(r["action"][i]), float(r["reward"][i]), r["next_obs"][i], bool(r["done"][i]))
    return agent
