"""Shared machinery for the tabular baselines: state discretisation and the Q-table."""
from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .exploration import make_exploration

# Features the tabular agents may see by default (a handful, since tables do not scale to 14-22 dims).
DEFAULT_SYNTHETIC = ("rps", "failed_auth_ratio", "src_ip_diversity", "connection_count", "endpoint_diversity", "cpu_util")
DEFAULT_DATASET = ("log_records", "src_per_record", "frac_s0", "frac_rej", "mean_log_duration", "cpu_util")


class Discretizer:
    """Maps a scaled observation in [0,1]^d to a tuple of bin indices over selected features."""

    def __init__(self, feature_names: Sequence[str], selected: Optional[Sequence[str]] = None, bins: int = 4):
        if bins < 2:
            raise ValueError("bins must be >= 2")
        names = list(feature_names)
        if selected is None:
            pool = DEFAULT_SYNTHETIC if "rps" in names else DEFAULT_DATASET
            selected = [n for n in pool if n in names]
        missing = [n for n in selected if n not in names]
        if missing or not selected:
            raise ValueError(f"cannot select features {missing or selected}; available: {names}")
        self.selected, self.bins = list(selected), bins
        self.idx = np.array([names.index(n) for n in self.selected])

    def __call__(self, obs: np.ndarray) -> Tuple[int, ...]:
        x = np.asarray(obs, dtype=np.float64)[self.idx]
        return tuple(np.minimum((x * self.bins).astype(int), self.bins - 1).tolist())


class TabularAgent:
    kind = "tabular"

    def __init__(self, feature_names: Sequence[str], n_actions: int, lr: float = 0.1, gamma: float = 0.95,
                 exploration: str = "epsilon_greedy", explore_start: float = 1.0, explore_end: float = 0.05,
                 explore_decay_steps: int = 10_000, bins: int = 4, selected: Optional[Sequence[str]] = None,
                 seed: int = 0):
        if not 0 < lr <= 1 or not 0 <= gamma <= 1:
            raise ValueError("need 0 < lr <= 1 and 0 <= gamma <= 1")
        self.n_actions, self.lr, self.gamma, self.seed = n_actions, lr, gamma, seed
        self.disc = Discretizer(feature_names, selected, bins)
        self.feature_names = list(feature_names)
        self.explore = make_exploration(exploration, n_actions, explore_start, explore_end, explore_decay_steps, seed)
        self._explore_args = (exploration, explore_start, explore_end, explore_decay_steps)
        self.q: Dict[Tuple[int, ...], np.ndarray] = defaultdict(lambda: np.zeros(n_actions))
        self.env_steps = 0
        self.last_q: Optional[np.ndarray] = None

    def q_values(self, obs) -> np.ndarray:
        return self.q[self.disc(obs)].copy()

    def act(self, obs, greedy: bool = False) -> int:
        q = self.q_values(obs)
        self.last_q = q
        return self.explore.select(q, self.env_steps, greedy=greedy)

    @property
    def exploration_parameter(self) -> float:
        return self.explore.parameter(self.env_steps)

    def _bootstrap(self, next_obs, next_action) -> float:
        raise NotImplementedError

    def observe(self, obs, action, reward, next_obs, terminated, truncated=False, next_action=None):
        s = self.disc(obs)
        boot = 0.0 if terminated else self._bootstrap(next_obs, next_action)
        td = reward + self.gamma * boot - self.q[s][action]
        self.q[s][action] += self.lr * td
        self.env_steps += 1
        return {"td_error": float(abs(td)), "q_mean": float(self.q[s].mean())}

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"kind": self.kind, "feature_names": self.feature_names, "n_actions": self.n_actions,
                         "lr": self.lr, "gamma": self.gamma, "selected": self.disc.selected,
                         "bins": self.disc.bins, "explore_args": self._explore_args, "seed": self.seed,
                         "env_steps": self.env_steps, "q": {k: v for k, v in self.q.items()}}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)  # nosec: local checkpoints produced by this project only
        from .q_learning import QLearningAgent
        from .sarsa import SarsaAgent
        klass = {"q_learning": QLearningAgent, "sarsa": SarsaAgent}.get(d.get("kind"))
        if klass is None:
            raise ValueError(f"{path} is not a tabular checkpoint")
        ex = d["explore_args"]
        a = klass(d["feature_names"], d["n_actions"], d["lr"], d["gamma"], ex[0], ex[1], ex[2], ex[3],
                  d["bins"], d["selected"], d["seed"])
        a.env_steps = d["env_steps"]
        for k, v in d["q"].items():
            a.q[k] = v
        return a
