"""System dynamics: how actions change future states.

Actions affect the next observation through three channels:
  1. Admitted load -> CPU, queue and network load.
  2. Persistent mitigation state (block_level / limit_level) that decays
     geometrically, so a BLOCK now keeps suppressing the same sources next window.
  3. Per-action CPU/latency overhead (e.g. CHALLENGE).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .action_executor import Action


@dataclass
class SystemState:
    cpu: float = 0.15
    queue: float = 0.0
    network_load: float = 0.2
    block_level: float = 0.0
    limit_level: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.cpu, self.queue, self.network_load, self.block_level, self.limit_level],
                        dtype=np.float64)


@dataclass
class TransitionConfig:
    capacity: float = 1000.0
    cpu_base: float = 0.10
    cpu_gain: float = 0.85
    cpu_smooth: float = 0.4          # weight on previous CPU
    queue_decay: float = 0.7
    queue_gain: float = 0.8
    queue_threshold: float = 0.8     # load above this fills the queue
    block_persist: float = 0.6
    block_gain: float = 0.9
    limit_persist: float = 0.6
    limit_gain: float = 0.8
    carry_mal_block: float = 0.5     # share of attack sources still blocked next window
    carry_legit_block: float = 0.10  # share of legit sources collaterally still blocked
    carry_mal_limit: float = 0.2
    base_latency_ms: float = 20.0
    queue_latency_ms: float = 200.0
    overload_latency_ms: float = 300.0
    overload_cpu: float = 0.85


class TransitionModel:
    def __init__(self, cfg: TransitionConfig):
        if cfg.capacity <= 0:
            raise ValueError("capacity must be positive")
        self.cfg = cfg

    def carryover(self, s: SystemState) -> Tuple[float, float]:
        """Fractions of (malicious, legitimate) incoming volume suppressed by earlier actions."""
        c = self.cfg
        mal = 1.0 - (1.0 - c.carry_mal_block * s.block_level) * (1.0 - c.carry_mal_limit * s.limit_level)
        legit = c.carry_legit_block * s.block_level
        return float(np.clip(mal, 0, 1)), float(np.clip(legit, 0, 1))

    def step(self, s: SystemState, action: int, admitted_total: float,
             cpu_overhead: float, added_latency_ms: float) -> Tuple[SystemState, float]:
        c = self.cfg
        load = max(admitted_total, 0.0) / c.capacity
        cpu_target = float(np.clip(c.cpu_base + c.cpu_gain * load + cpu_overhead, 0.0, 1.0))
        cpu = float(np.clip(c.cpu_smooth * s.cpu + (1 - c.cpu_smooth) * cpu_target, 0.0, 1.0))
        queue = float(np.clip(c.queue_decay * s.queue + c.queue_gain * max(0.0, load - c.queue_threshold), 0, 1))
        net = float(np.clip(load / 1.5, 0.0, 1.0))
        block = float(np.clip(c.block_persist * s.block_level + c.block_gain * (action == Action.BLOCK), 0, 1))
        limit = float(np.clip(c.limit_persist * s.limit_level + c.limit_gain * (action == Action.RATE_LIMIT), 0, 1))
        overload = max(0.0, cpu - c.overload_cpu) / (1.0 - c.overload_cpu)
        latency = c.base_latency_ms + c.queue_latency_ms * queue + c.overload_latency_ms * overload + added_latency_ms
        return SystemState(cpu, queue, net, block, limit), float(latency)

    @staticmethod
    def saturated(s: SystemState) -> bool:
        return s.queue >= 0.98 and s.cpu >= 0.98
