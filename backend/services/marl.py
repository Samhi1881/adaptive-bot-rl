"""Multi-agent (cooperative gateway) jobs and rollouts."""
from __future__ import annotations

import json
import time
from typing import Optional

import numpy as np

from multi_agent.gateway_env import MultiGatewayEnv
from multi_agent.qmix import CoopAgent, CoopConfig
from multi_agent.trainer import evaluate_joint, local_baseline, train_joint

from .common import CKPT_DIR
from .jobs import Job

MARL_DIR = CKPT_DIR / "marl"
BASELINES = ("rule_based", "always_allow", "random")


def marl_paths(mid: str):
    return MARL_DIR / f"{mid}.pt", MARL_DIR / f"{mid}.json"


def find_marl(mid: str):
    if "/" in mid or ".." in mid:
        return None
    p = marl_paths(mid)[0]
    return p if p.exists() else None


def make_env(req, split: str) -> MultiGatewayEnv:
    return MultiGatewayEnv(req.scenarios, n_gateways=req.n_gateways, split=split, length=req.length, reward=req.reward)


def train_task(job: Job, req) -> dict:
    MARL_DIR.mkdir(parents=True, exist_ok=True)
    env = make_env(req, "train")
    cfg = CoopConfig(n_agents=req.n_gateways, mixer="qmix" if req.algo == "qmix" else "none", seed=req.seed,
                     eps_decay_steps=max(1000, int(0.6 * req.episodes * req.length)))
    agent = CoopAgent(cfg)
    job.emit({"type": "start", "algo": req.algo, "gateways": req.n_gateways, "episodes": req.episodes})
    hist = train_joint(agent, env, req.episodes, seed=req.seed, callback=lambda r: job.emit({"type": "episode", **r}),
                       stop_event=job.stop_event)
    pt, meta = marl_paths(job.id)
    agent.save(pt)
    job.model_id = job.id
    val = evaluate_joint(agent, lambda: make_env(req, "val"), range(5000, 5008)) if hist else {}
    meta.write_text(json.dumps({"id": job.id, "algo": req.algo, "n_gateways": req.n_gateways, "env": req.model_dump(),
                                "episodes_trained": len(hist), "val_summary": val, "created": time.time()},
                               default=lambda o: None if o != o else float(o), indent=2))
    return {"episodes_trained": len(hist), "val_summary": val}


class _Joint:
    """Adapter giving a single-gateway baseline name or a saved CoopAgent one act(obs) interface."""
    def __init__(self, env, model_id: Optional[str], baseline: Optional[str]):
        if model_id:
            p = find_marl(model_id)
            if p is None:
                raise KeyError(f"no multi-agent model {model_id!r}")
            self.agent = CoopAgent.load(p)
            if self.agent.cfg.n_agents != env.n_agents:
                raise ValueError(f"model was trained with {self.agent.cfg.n_agents} gateways, not {env.n_agents}")
            self.q = self.agent.q_values
        else:
            self.agent, self.q = local_baseline(baseline, env), None

    def act(self, obs):
        return self.agent.act(obs, greedy=True)


def rollout(req, model_id: Optional[str], baseline: Optional[str]) -> dict:
    from environment.action_executor import ACTION_NAMES
    env = make_env(req, req.split)
    joint = _Joint(env, model_id, baseline)
    obs_d, _ = env.reset(seed=req.seed)
    names = env.possible_agents
    steps, total = [], 0.0
    while True:
        obs = np.stack([obs_d[a] for a in names])
        acts = joint.act(obs)
        windows = list(env._windows)
        obs_d, rew, term, trunc, info = env.step({a: int(acts[i]) for i, a in enumerate(names)})
        total += rew[names[0]]
        steps.append({"t": len(steps), "team_reward": round(rew[names[0]], 4), "cpu": round(info[names[0]]["cpu"], 3),
                      "queue": round(info[names[0]]["queue"], 3), "latency_ms": round(info[names[0]]["latency_ms"], 1),
                      "gateways": [{"name": a, "action": ACTION_NAMES[int(acts[i])],
                                    "mal_offered": round(info[a]["outcome"]["mal_offered"], 1), "mal_blocked": round(info[a]["outcome"]["mal_blocked"], 1),
                                    "legit_offered": round(info[a]["outcome"]["legit_offered"], 1), "legit_blocked": round(info[a]["outcome"]["legit_blocked"], 1)}
                                   for i, a in enumerate(names)]})
        if term[names[0]] or trunc[names[0]]:
            return {"subject": model_id or baseline, "return": total, "length": len(steps), "collapsed": bool(term[names[0]]),
                    "shares": env.shares, "steps": steps}
