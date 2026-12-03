"""Gymnasium environment: bot-traffic mitigation as an MDP.

MDP = (S, A, P, R, gamma)
  S : normalised traffic features + system state + mitigation memory (never labels)
  A : Discrete(5) = ALLOW, RATE_LIMIT, BLOCK, CHALLENGE, THROTTLE
  P : window source (synthetic scenario or dataset replay) x TransitionModel
  R : RewardFunction (configurable, components logged individually)

Episode end
  terminated : service collapse (queue and CPU saturated for `collapse_steps`
               consecutive steps); a one-off `collapse_penalty` is subtracted.
  truncated  : `max_steps` reached or the window source is exhausted.

Ground-truth volumes appear only in `info` (for evaluation), not in observations.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .action_executor import ACTION_NAMES, N_ACTIONS, ActionEffectsConfig, ActionExecutor, ActionOutcome
from .reward_function import RewardFunction, RewardWeights
from .state_builder import StateBuilder
from .transition_model import SystemState, TransitionConfig, TransitionModel


class BotTrafficEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, source, reward: RewardWeights | str = "security_fp",
                 effects: Optional[ActionEffectsConfig] = None,
                 transition: Optional[TransitionConfig] = None,
                 max_steps: int = 200, collapse_steps: int = 5, collapse_penalty: float = 3.0,
                 latency_ref_ms: float = 500.0):
        super().__init__()
        if max_steps < 1 or collapse_steps < 1:
            raise ValueError("max_steps and collapse_steps must be >= 1")
        self.source = source
        tcfg = transition or TransitionConfig(capacity=float(source.capacity))
        self.transition = TransitionModel(tcfg)
        self.executor = ActionExecutor(effects, capacity=tcfg.capacity)
        self.reward_fn = RewardFunction(reward, latency_ref_ms)
        self.state_builder = StateBuilder(source.feature_names, source.scaler)
        self.max_steps = max_steps
        self.collapse_steps = collapse_steps
        self.collapse_penalty = collapse_penalty

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.state_builder.dim,), dtype=np.float32)

        self._window = None
        self._sys: SystemState = SystemState()
        self._steps = 0
        self._sat = 0
        self._done = True

    # ------------------------------------------------------------------ helpers
    @property
    def feature_names(self):
        return self.state_builder.feature_names

    def _obs(self) -> np.ndarray:
        return self.state_builder.build(self._window.features, self._sys)

    def _evaluate(self, action: int) -> Tuple[ActionOutcome, SystemState, float, float, Dict[str, float]]:
        """Pure computation of one step's consequences for the current window."""
        w = self._window
        mal_frac, legit_frac = self.transition.carryover(self._sys)
        outcome = self.executor.apply(w, action,
                                      carry_legit_blocked=w.legit_volume * legit_frac,
                                      carry_mal_blocked=w.mal_volume * mal_frac)
        nxt, latency = self.transition.step(self._sys, action, outcome.admitted_total,
                                            outcome.cpu_overhead, outcome.added_latency_ms)
        reward, comps = self.reward_fn(outcome, nxt.cpu, latency)
        return outcome, nxt, latency, reward, comps

    def peek_reward(self, action: int) -> float:
        """Reward the action WOULD earn now, without stepping. For oracle baselines,
        reward diagnostics and tests only. Agents must not use it (it reads ground truth)."""
        if self._window is None:
            raise RuntimeError("call reset() first")
        return self._evaluate(int(action))[3]

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.source.reset(int(self.np_random.integers(0, 2**31 - 1)))
        self._sys = SystemState()
        self._steps = 0
        self._sat = 0
        self._window = self.source.next_window()
        if self._window is None:
            raise RuntimeError("window source produced no windows")
        self._done = False
        return self._obs(), {"attack_type": self._window.attack_type}

    def step(self, action):
        if self._window is None:
            raise RuntimeError("call reset() before step()")
        if self._done:
            raise RuntimeError("episode finished; call reset()")
        try:
            action = int(action)
        except (TypeError, ValueError) as e:
            raise ValueError(f"action must be an integer in [0, {N_ACTIONS})") from e
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"action must be in [0, {N_ACTIONS}), got {action}")

        w = self._window
        outcome, nxt, latency, reward, comps = self._evaluate(action)
        self._sys = nxt
        self._steps += 1
        self._sat = self._sat + 1 if self.transition.saturated(nxt) else 0
        terminated = self._sat >= self.collapse_steps
        if terminated:
            reward -= self.collapse_penalty
            comps["collapse"] = -self.collapse_penalty

        info: Dict[str, Any] = {
            "t": w.t, "action": action, "action_name": ACTION_NAMES[action],
            "attack_type": w.attack_type, "legit_class": w.legit_class,
            "outcome": asdict(outcome), "latency_ms": latency,
            "cpu": nxt.cpu, "queue": nxt.queue,
            "reward_components": comps,
        }

        truncated = False
        if not terminated:
            nxt_window = self.source.next_window()
            if nxt_window is None or self._steps >= self.max_steps:
                truncated = True
            else:
                self._window = nxt_window
        self._done = terminated or truncated
        return self._obs(), float(reward), terminated, truncated, info
