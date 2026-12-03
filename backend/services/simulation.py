"""Interactive simulation sessions and one-shot episode replay (State -> Action -> Reward -> Next state)."""
from __future__ import annotations

import threading
import time
import uuid
from typing import Dict, List, Optional

import numpy as np

from environment.action_executor import ACTION_NAMES

from .common import make_acting_agent, make_env


def _obs_dict(env, obs) -> Dict[str, float]:
    return {n: round(float(v), 4) for n, v in zip(list(env.feature_names) + ["cpu_util", "queue_util", "network_load",
                                                                                "block_level", "limit_level"], obs)}


def _q(agent, obs) -> Optional[List[float]]:
    try:
        return [round(float(x), 4) for x in agent.q_values(obs)]
    except Exception:  # noqa: BLE001 - baselines have no Q-values
        return None


class Session:
    def __init__(self, env, agent, seed: int, label: str):
        self.env, self.agent, self.label = env, agent, label
        self.obs, _ = env.reset(seed=seed)
        self.t, self.done, self.total = 0, False, 0.0
        self.lock = threading.Lock()
        self.created = time.time()

    def step(self, action: Optional[int] = None) -> dict:
        if self.done:
            raise ValueError("episode finished; start a new session")
        inference_start = time.perf_counter()
        agent_action = int(self.agent.act(self.obs, greedy=True))
        inference_ms = (time.perf_counter() - inference_start) * 1000.0
        a = agent_action if action is None else int(action)
        before = _obs_dict(self.env, self.obs)
        q = _q(self.agent, self.obs)
        nxt, r, term, trunc, info = self.env.step(a)
        self.total += r
        rec = {"t": self.t, "state": before, "q_values": q, "agent_action": ACTION_NAMES[agent_action],
               "action": info["action_name"], "manual": action is not None, "reward": round(float(r), 4),
               "reward_components": {k: round(float(v), 4) for k, v in info["reward_components"].items()},
               "next_state": _obs_dict(self.env, nxt), "outcome": info["outcome"],
               "truth": {"attack_type": info["attack_type"], "legit_class": info["legit_class"]},
               "latency_ms": round(float(info["latency_ms"]), 2), "inference_ms": round(float(inference_ms), 3),
               "terminated": bool(term), "truncated": bool(trunc),
               "return_so_far": round(self.total, 4)}
        self.obs, self.t, self.done = nxt, self.t + 1, bool(term or trunc)
        return rec


class SessionStore:
    def __init__(self, max_sessions: int = 20):
        self.sessions: Dict[str, Session] = {}
        self.max = max_sessions
        self.lock = threading.Lock()

    def create(self, env, agent, seed, label) -> str:
        with self.lock:
            if len(self.sessions) >= self.max:             # drop the oldest
                oldest = min(self.sessions, key=lambda k: self.sessions[k].created)
                del self.sessions[oldest]
            sid = uuid.uuid4().hex[:10]
            self.sessions[sid] = Session(env, agent, seed, label)
            return sid

    def get(self, sid: str) -> Session:
        try:
            return self.sessions[sid]
        except KeyError:
            raise KeyError(f"no such session {sid!r}") from None


def replay_episode(env_spec, split, seed, model_path, baseline) -> dict:
    env = make_env(env_spec, split)
    agent = make_acting_agent(env, model_path, baseline)
    s = Session(env, agent, seed, baseline or "model")
    steps = []
    while not s.done:
        steps.append(s.step())
    return {"seed": seed, "steps": steps, "return": s.total, "length": len(steps),
            "scenario": getattr(getattr(env.source, "current_scenario", None), "name", None)}
