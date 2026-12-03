"""A single traffic window: the unit of simulation for both data sources.

`features` is what the agent may observe (after scaling). Everything else is
simulator-internal ground truth used only for action effects, rewards and
evaluation. It is never placed in the observation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class TrafficWindow:
    features: np.ndarray              # raw (unscaled) observable traffic features
    legit_volume: float               # ground truth: legitimate requests/records
    mal_volume: float                 # ground truth: malicious requests/records
    attack_type: str = "none"         # ground truth: dominant attack in the window
    legit_class: str = "mixed"        # ground truth description (synthetic only)
    t: int = 0
    # Simulator-internal traits consumed by the action-effect model:
    #   mal_rate_limit_eff, mal_challenge_eff, mal_targetability,
    #   mal_severity, legit_burstiness
    meta: Dict[str, float] = field(default_factory=dict)

    @property
    def total_volume(self) -> float:
        return self.legit_volume + self.mal_volume

    @property
    def mal_fraction(self) -> float:
        tot = self.total_volume
        return self.mal_volume / tot if tot > 0 else 0.0
