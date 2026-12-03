"""Non-learning reference policies. All see only the observation (never ground truth).

RuleBasedAgent uses hand-set thresholds on scaled features. The thresholds are UNTUNED
engineering heuristics, documented here so the comparison is transparent; a stronger
hand-tuned rule set could narrow the gap to learned policies.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from environment.action_executor import Action


class FixedAgent:
    def __init__(self, action: int):
        self.action, self.last_q = int(action), None
        self.env_steps = 0

    def act(self, obs, greedy: bool = True) -> int:
        return self.action

    def observe(self, *a, **k):
        return None


class RandomAgent:
    def __init__(self, n_actions: int, seed: int = 0):
        self.n, self.rng, self.last_q, self.env_steps = n_actions, np.random.default_rng(seed), None, 0

    def act(self, obs, greedy: bool = False) -> int:
        return int(self.rng.integers(0, self.n))

    def observe(self, *a, **k):
        return None


class RuleBasedAgent:
    """Threshold rules over observable features.

    synthetic features:  failed logins -> CHALLENGE; few sources + high rate -> BLOCK;
                         many connections with low sources-per-request -> THROTTLE;
                         overloaded server -> RATE_LIMIT; else ALLOW.
    dataset features:    SYN-flood / reject-heavy windows -> BLOCK; unusually many records
                         -> RATE_LIMIT; else ALLOW.
    """

    def __init__(self, feature_names: Sequence[str]):
        self.ix = {n: i for i, n in enumerate(feature_names)}
        self.mode = "synthetic" if "rps" in self.ix else "dataset"
        need = ("rps", "failed_auth_ratio", "src_ip_diversity", "connection_count", "cpu_util") \
            if self.mode == "synthetic" else ("log_records", "frac_s0", "frac_rej", "cpu_util")
        missing = [n for n in need if n not in self.ix]
        if missing:
            raise ValueError(f"RuleBasedAgent needs features {missing}")
        self.last_q, self.env_steps = None, 0

    def act(self, obs, greedy: bool = True) -> int:
        g = lambda n: float(obs[self.ix[n]])  # noqa: E731
        if self.mode == "synthetic":
            if g("failed_auth_ratio") > 0.40:
                return Action.CHALLENGE
            if g("rps") > 0.45 and g("src_ip_diversity") < 0.15:
                return Action.BLOCK
            if g("rps") > 0.40 and g("connection_count") > 0.35:
                return Action.THROTTLE
            if g("cpu_util") > 0.80:
                return Action.RATE_LIMIT
            return Action.ALLOW
        if (g("frac_s0") > 0.5 or g("frac_rej") > 0.5) and g("log_records") > 0.6:
            return Action.BLOCK
        if g("log_records") > 0.85 or g("cpu_util") > 0.80:
            return Action.RATE_LIMIT
        return Action.ALLOW

    def observe(self, *a, **k):
        return None
