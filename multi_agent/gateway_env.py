"""Cooperative multi-gateway bot mitigation as a PettingZoo ParallelEnv.

K edge gateways each see their own traffic and choose one of the 5 mitigation actions per window.
All gateways forward what they admit to ONE shared backend, so CPU, queue and latency are shared and a
decision at one gateway changes what every other gateway should do (cooperation matters: if the others
already shield the backend, a gateway need not sacrifice legitimate users).

Modelling assumptions (same spirit as the single-agent simulator, see docs/ACTION_EFFECTS.md):
  * all gateways replay the SAME scenario draw (same seed -> same timing) with different attack shares
    (`shares`, default 0.6 / 1.0 / 1.4 of the nominal attack volume); legitimate traffic is the same at every gateway;
  * block/limit memory is local to a gateway; cpu, queue and network load are shared;
  * shared capacity = nominal capacity x K x `capacity_factor` (default 0.75, so no-mitigation overloads it);
  * team reward = mean over gateways of the single-agent reward evaluated with the shared cpu/latency;
    every agent receives the same team reward (fully cooperative); collapse ends the episode for everyone.
Observation per agent (14 dims, labels never included): local traffic features, shared cpu/queue/load,
local block/limit memory. `state()` is the concatenation of all observations (used only by the QMIX mixer in training).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from environment.action_executor import ACTION_NAMES, N_ACTIONS, ActionEffectsConfig, ActionExecutor
from environment.reward_function import RewardFunction
from environment.state_builder import StateBuilder
from environment.traffic_generator import SyntheticWindowSource
from environment.transition_model import SystemState, TransitionConfig, TransitionModel


class MultiGatewayEnv(ParallelEnv):
    metadata = {"name": "multi_gateway_bot_v0", "render_modes": []}

    def __init__(self, scenarios: Sequence[str] = ("mixed",), n_gateways: int = 3, shares: Optional[Sequence[float]] = None,
                 split: str = "train", length: int = 120, reward: str = "security_fp", capacity_factor: float = 0.75,
                 collapse_steps: int = 5, collapse_penalty: float = 3.0, effects: Optional[ActionEffectsConfig] = None):
        if n_gateways < 2:
            raise ValueError("need at least 2 gateways")
        shares = list(shares) if shares is not None else list(np.linspace(0.6, 1.4, n_gateways))
        if len(shares) != n_gateways or min(shares) <= 0:
            raise ValueError("shares must be positive, one per gateway")
        if length < 20:
            raise ValueError("length must be >= 20")
        self.possible_agents: List[str] = [f"gw_{i}" for i in range(n_gateways)]
        self.agents = list(self.possible_agents)
        self.shares, self.length = shares, length
        self.sources = [SyntheticWindowSource(list(scenarios), split=split, length=length, attack_volume_scale=s) for s in shares]
        cap = float(self.sources[0].capacity)
        self.local_tm = TransitionModel(TransitionConfig(capacity=cap))
        self.shared_tm = TransitionModel(TransitionConfig(capacity=cap * n_gateways * capacity_factor))
        self.executors = [ActionExecutor(effects, capacity=cap) for _ in range(n_gateways)]
        self.reward_fn = RewardFunction(reward)
        self.sb = StateBuilder(self.sources[0].feature_names, self.sources[0].scaler)
        self.collapse_steps, self.collapse_penalty = collapse_steps, collapse_penalty
        self.obs_dim = self.sb.dim
        self._obs_spaces = {a: spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32) for a in self.possible_agents}
        self._act_spaces = {a: spaces.Discrete(N_ACTIONS) for a in self.possible_agents}
        self._windows: list = []
        self._local: List[SystemState] = []
        self._shared = SystemState()
        self._t, self._sat = 0, 0
        self._rng = np.random.default_rng(0)

    # PettingZoo spaces API
    def observation_space(self, agent):
        return self._obs_spaces[agent]

    def action_space(self, agent):
        return self._act_spaces[agent]

    @property
    def n_agents(self) -> int:
        return len(self.possible_agents)

    def _obs_all(self) -> Dict[str, np.ndarray]:
        out = {}
        for k, a in enumerate(self.possible_agents):
            s = SystemState(self._shared.cpu, self._shared.queue, self._shared.network_load,
                            self._local[k].block_level, self._local[k].limit_level)
            out[a] = self.sb.build(self._windows[k].features, s)
        return out

    def state(self) -> np.ndarray:
        return np.concatenate([self._obs_all()[a] for a in self.possible_agents]).astype(np.float32)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        s = int(self._rng.integers(0, 2**31 - 1))
        for src in self.sources:
            src.reset(s)                                    # same seed -> same scenario timing at every gateway
        self.agents = list(self.possible_agents)
        self._local = [SystemState() for _ in self.agents]
        self._shared, self._t, self._sat = SystemState(), 0, 0
        self._windows = [src.next_window() for src in self.sources]
        return self._obs_all(), {a: {} for a in self.agents}

    def step(self, actions: Dict[str, int]):
        if not self.agents:
            raise RuntimeError("episode finished; call reset()")
        missing = [a for a in self.possible_agents if a not in actions]
        if missing:
            raise ValueError(f"missing actions for {missing}")
        outcomes, admitted, overhead, added = [], 0.0, 0.0, 0.0
        for k, a in enumerate(self.possible_agents):
            act = int(actions[a])
            if not 0 <= act < N_ACTIONS:
                raise ValueError(f"action for {a} must be in [0, {N_ACTIONS}), got {act}")
            w = self._windows[k]
            mal_f, leg_f = self.local_tm.carryover(self._local[k])
            o = self.executors[k].apply(w, act, carry_legit_blocked=w.legit_volume * leg_f, carry_mal_blocked=w.mal_volume * mal_f)
            outcomes.append(o)
            admitted += o.admitted_total
            overhead += o.cpu_overhead
            added = max(added, o.added_latency_ms)
        # shared backend
        self._shared, latency = self.shared_tm.step(self._shared, 0, admitted, overhead, added)
        for k, a in enumerate(self.possible_agents):          # local memories of own BLOCK / RATE_LIMIT
            self._local[k], _ = self.local_tm.step(self._local[k], int(actions[a]), outcomes[k].admitted_total, 0.0, 0.0)
        rs, comps = [], []
        for o in outcomes:
            r, c = self.reward_fn(o, self._shared.cpu, latency)
            rs.append(r)
            comps.append(c)
        team = float(np.mean(rs))
        self._sat = self._sat + 1 if self.shared_tm.saturated(self._shared) else 0
        terminated = self._sat >= self.collapse_steps
        if terminated:
            team -= self.collapse_penalty
        self._t += 1
        nxt = [src.next_window() for src in self.sources]
        truncated = any(w is None for w in nxt) or self._t >= self.length
        info_common = {"latency_ms": latency, "cpu": self._shared.cpu, "queue": self._shared.queue, "team_reward": team}
        infos = {}
        for k, a in enumerate(self.possible_agents):
            infos[a] = {**info_common, "action_name": ACTION_NAMES[int(actions[a])], "outcome": outcomes[k].__dict__ | {"admitted_total": outcomes[k].admitted_total},
                        "reward_components": comps[k], "attack_type": self._windows[k].attack_type}
        if not (terminated or truncated):
            self._windows = nxt
        obs = self._obs_all()
        rewards = {a: team for a in self.possible_agents}
        term = {a: bool(terminated) for a in self.possible_agents}
        trunc = {a: bool(truncated and not terminated) for a in self.possible_agents}
        if terminated or truncated:
            self.agents = []
        return obs, rewards, term, trunc, infos
