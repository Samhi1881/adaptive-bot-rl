"""Configurable, fully transparent reward.

All volume terms are fractions of the window's severity-weighted offered volume

    V = legit_offered + severity * mal_offered

so each term lies in [0, 1] and the weighted sum is comparable across windows of
very different size. Every component is returned separately (and logged in
`info["reward_components"]`).

    r =  w_mitigation   * severity * mal_blocked / V
       - w_leak         * severity * mal_passed  / V
       - w_false_pos    * legit_blocked          / V      (false-positive penalty)
       - w_disruption   * legit_friction_volume  / V      (challenge / throttle friction)
       - w_latency      * min(latency_ms / latency_ref, 2)
       - w_resource     * cpu_utilisation
       - w_cost         * action_cost
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np

from .action_executor import ActionOutcome


@dataclass
class RewardWeights:
    mitigation: float = 1.0
    leak: float = 1.0
    false_positive: float = 0.0
    disruption: float = 0.0
    latency: float = 0.0
    resource: float = 0.0
    cost: float = 0.0

    def validate(self) -> "RewardWeights":
        for k, v in asdict(self).items():
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"reward weight {k!r} must be a finite non-negative number, got {v}")
        return self


REWARD_PRESETS: Dict[str, RewardWeights] = {
    "security_only": RewardWeights(mitigation=1.0, leak=1.0),
    "security_fp": RewardWeights(mitigation=1.0, leak=1.0, false_positive=1.5),
    "security_qos_cost": RewardWeights(mitigation=1.0, leak=1.0, false_positive=1.5, disruption=0.5,
                                       latency=0.3, resource=0.2, cost=0.3),
}


class RewardFunction:
    def __init__(self, weights: RewardWeights | str = "security_fp", latency_ref_ms: float = 500.0):
        if isinstance(weights, str):
            if weights not in REWARD_PRESETS:
                raise ValueError(f"unknown reward preset {weights!r}; choose from {tuple(REWARD_PRESETS)}")
            weights = REWARD_PRESETS[weights]
        self.w = weights.validate()
        if latency_ref_ms <= 0:
            raise ValueError("latency_ref_ms must be positive")
        self.latency_ref_ms = latency_ref_ms

    def __call__(self, o: ActionOutcome, cpu_after: float, latency_ms: float) -> Tuple[float, Dict[str, float]]:
        sev = o.mal_severity
        V = o.legit_offered + sev * o.mal_offered
        if V <= 0:
            fr = dict(mit=0.0, leak=0.0, fp=0.0, dis=0.0)
        else:
            fr = dict(mit=sev * o.mal_blocked / V, leak=sev * o.mal_passed / V,
                      fp=o.legit_blocked / V, dis=o.legit_friction_volume / V)
        lat = min(latency_ms / self.latency_ref_ms, 2.0)
        w = self.w
        comp = {
            "mitigation": w.mitigation * fr["mit"],
            "leak": -w.leak * fr["leak"],
            "false_positive": -w.false_positive * fr["fp"],
            "disruption": -w.disruption * fr["dis"],
            "latency": -w.latency * lat,
            "resource": -w.resource * cpu_after,
            "cost": -w.cost * o.action_cost,
        }
        return float(sum(comp.values())), {k: float(v) for k, v in comp.items()}
