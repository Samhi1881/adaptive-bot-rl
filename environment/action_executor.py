"""Action-effect simulation.

Every action turns the offered volumes of a window into served/blocked volumes.
These effects are COUNTERFACTUAL ASSUMPTIONS (see docs/ACTION_EFFECTS.md): no
dataset records what would have happened under each mitigation.

                 attack passes                         legit passes / friction
  ALLOW          100 %                                 100 %, no friction
  RATE_LIMIT     1 - 0.9 * rate_limit_eff(attack)      0.98 - 0.30 * legit_burstiness; 5 % friction
  BLOCK          5 %                                   1 - collateral; collateral = 0.05 + 0.60 * (1 - targetability)
  CHALLENGE      1 - 0.95 * challenge_eff(attack)      92 % (8 % abandon); 90 % of served users see friction
  THROTTLE       1 - 0.55 * volumetric(attack)         0.90 - 0.30 * legit_burstiness; 10 % friction

targetability = attack source concentration * min(1, 4 * attack share of window):
blocking is precise only when attackers are few sources AND form a visible
share of traffic. Against distributed or hidden attacks BLOCK has high collateral.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .window import TrafficWindow


class Action(IntEnum):
    ALLOW = 0
    RATE_LIMIT = 1
    BLOCK = 2
    CHALLENGE = 3
    THROTTLE = 4


ACTION_NAMES = tuple(a.name for a in Action)
N_ACTIONS = len(Action)


@dataclass
class ActionEffectsConfig:
    rl_mal_strength: float = 0.90
    rl_legit_base: float = 0.98
    rl_legit_burst_sens: float = 0.30
    rl_friction: float = 0.05
    rl_cpu: float = 0.02
    rl_latency_ms: float = 10.0
    rl_cost: float = 0.02

    block_mal_pass: float = 0.05
    block_collateral_base: float = 0.05
    block_collateral_untargeted: float = 0.60
    block_visibility_scale: float = 4.0
    block_cpu: float = 0.0
    block_latency_ms: float = 0.0
    block_cost: float = 0.05

    ch_mal_strength: float = 0.95
    ch_legit_abandon: float = 0.08
    ch_friction: float = 0.90
    ch_cpu: float = 0.10
    ch_latency_ms: float = 150.0
    ch_cost: float = 0.05

    th_mal_strength: float = 0.55
    th_legit_base: float = 0.90
    th_legit_burst_sens: float = 0.30
    th_friction: float = 0.10
    th_cpu: float = 0.0
    th_latency_ms: float = 60.0
    th_cost: float = 0.02


@dataclass
class ActionOutcome:
    action: int
    legit_offered: float
    mal_offered: float
    legit_served: float
    legit_blocked: float          # includes carry-over blocks from earlier actions
    mal_passed: float
    mal_blocked: float            # includes carry-over blocks from earlier actions
    legit_friction_volume: float  # served legit volume that experienced friction
    cpu_overhead: float
    added_latency_ms: float
    action_cost: float
    mal_severity: float

    @property
    def admitted_total(self) -> float:
        return self.legit_served + self.mal_passed


class ActionExecutor:
    def __init__(self, cfg: ActionEffectsConfig | None = None, capacity: float = 1000.0):
        self.cfg = cfg or ActionEffectsConfig()
        self.capacity = capacity

    def _fractions(self, window: TrafficWindow, action: int, legit_in: float, mal_in: float):
        """-> (mal_pass, legit_pass, friction_fraction, cpu, latency_ms, cost)."""
        c, m = self.cfg, window.meta
        burst = float(m.get("legit_burstiness", 0.0))
        if action == Action.ALLOW:
            return 1.0, 1.0, 0.0, 0.0, 0.0, 0.0
        if action == Action.RATE_LIMIT:
            mal_pass = 1.0 - c.rl_mal_strength * float(m.get("mal_rate_limit_eff", 0.0))
            legit_pass = c.rl_legit_base - c.rl_legit_burst_sens * burst
            return mal_pass, legit_pass, c.rl_friction, c.rl_cpu, c.rl_latency_ms, c.rl_cost
        if action == Action.BLOCK:
            share = mal_in / (mal_in + legit_in) if (mal_in + legit_in) > 0 else 0.0
            visibility = min(1.0, c.block_visibility_scale * share)
            target = float(m.get("mal_targetability", 0.0)) * visibility if mal_in > 0 else 0.0
            collateral = min(0.95, c.block_collateral_base + c.block_collateral_untargeted * (1.0 - target))
            return c.block_mal_pass, 1.0 - collateral, 0.0, c.block_cpu, c.block_latency_ms, c.block_cost
        if action == Action.CHALLENGE:
            mal_pass = 1.0 - c.ch_mal_strength * float(m.get("mal_challenge_eff", 0.0))
            return mal_pass, 1.0 - c.ch_legit_abandon, c.ch_friction, c.ch_cpu, c.ch_latency_ms, c.ch_cost
        if action == Action.THROTTLE:
            volumetric = float(np.clip(mal_in / self.capacity, 0.0, 1.0))
            mal_pass = 1.0 - c.th_mal_strength * volumetric
            legit_pass = c.th_legit_base - c.th_legit_burst_sens * burst
            return mal_pass, legit_pass, c.th_friction, c.th_cpu, c.th_latency_ms, c.th_cost
        raise ValueError(f"invalid action {action}")

    def apply(self, window: TrafficWindow, action: int,
              carry_legit_blocked: float = 0.0, carry_mal_blocked: float = 0.0) -> ActionOutcome:
        action = int(action)
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"action must be in [0, {N_ACTIONS}), got {action}")
        if min(carry_legit_blocked, carry_mal_blocked) < 0:
            raise ValueError("carry-over volumes must be non-negative")
        legit_in = max(window.legit_volume - carry_legit_blocked, 0.0)
        mal_in = max(window.mal_volume - carry_mal_blocked, 0.0)
        mal_pass, legit_pass, fric, cpu, lat, cost = self._fractions(window, action, legit_in, mal_in)
        mal_pass = float(np.clip(mal_pass, 0.0, 1.0))
        legit_pass = float(np.clip(legit_pass, 0.0, 1.0))
        legit_served = legit_in * legit_pass
        mal_passed = mal_in * mal_pass
        return ActionOutcome(
            action=action,
            legit_offered=window.legit_volume, mal_offered=window.mal_volume,
            legit_served=legit_served, legit_blocked=window.legit_volume - legit_served,
            mal_passed=mal_passed, mal_blocked=window.mal_volume - mal_passed,
            legit_friction_volume=legit_served * fric,
            cpu_overhead=cpu, added_latency_ms=lat, action_cost=cost,
            mal_severity=float(window.meta.get("mal_severity", 1.0)),
        )
