"""Training/evaluation loops for cooperative gateway agents and decentralised baselines."""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from agents.baselines import FixedAgent, RuleBasedAgent
from environment.action_executor import ACTION_NAMES, Action

from .gateway_env import MultiGatewayEnv
from .qmix import CoopAgent


class LocalPolicies:
    """Every gateway runs the same single-agent policy on its OWN observation (no coordination)."""
    kind = "local"

    def __init__(self, make_one: Callable, n: int):
        self.ones = [make_one() for _ in range(n)]

    def act(self, obs, greedy=True):
        return np.array([p.act(o, greedy=True) for p, o in zip(self.ones, obs)], dtype=np.int64)


def local_baseline(name: str, env: MultiGatewayEnv) -> LocalPolicies:
    from agents.factory import build_agent

    class _E:                                   # build_agent only needs feature names / dims from a single env
        feature_names = env.sb.feature_names
        class observation_space: shape = (env.obs_dim,)
        class action_space: n = len(ACTION_NAMES)
    return LocalPolicies(lambda: build_agent(name, _E, seed=0), env.n_agents)


def run_joint_episode(env: MultiGatewayEnv, agent, seed: int, learn: bool = False, greedy: bool = True):
    obs_d, _ = env.reset(seed=seed)
    names = env.possible_agents
    obs = np.stack([obs_d[a] for a in names])
    state = env.state()
    ret, steps, losses = 0.0, 0, []
    acts_count = np.zeros((len(names), len(ACTION_NAMES)))
    per_gateway = [dict(tp=0.0, fn=0.0, fp=0.0, tn=0.0) for _ in names]
    agg = dict(mal_blocked=0.0, mal_offered=0.0, legit_blocked=0.0, legit_offered=0.0, latency=0.0)
    terminated = False
    while True:
        actions = agent.act(obs, greedy=greedy and not learn)
        nobs_d, rew, term, trunc, info = env.step({a: int(actions[i]) for i, a in enumerate(names)})
        nobs = np.stack([nobs_d[a] for a in names])
        nstate = env.state()
        r = rew[names[0]]
        done_term, done_trunc = term[names[0]], trunc[names[0]]
        if learn:
            st = agent.observe(obs, state, actions, r, nobs, nstate, done_term)
            if st:
                losses.append(st["loss"])
        for i, a in enumerate(names):
            acts_count[i, actions[i]] += 1
            o = info[a]["outcome"]
            per_gateway[i]["tp"] += o["mal_blocked"]
            per_gateway[i]["fn"] += o["mal_passed"]
            per_gateway[i]["fp"] += o["legit_blocked"]
            per_gateway[i]["tn"] += o["legit_served"]
            agg["mal_blocked"] += o["mal_blocked"]; agg["mal_offered"] += o["mal_offered"]
            agg["legit_blocked"] += o["legit_blocked"]; agg["legit_offered"] += o["legit_offered"]
        agg["latency"] += info[names[0]]["latency_ms"]
        ret += r
        steps += 1
        terminated = done_term
        if done_term or done_trunc:
            break
        obs, state = nobs, nstate
    gateway_metrics = []
    for i, name in enumerate(names):
        g = per_gateway[i]
        action_total = max(float(acts_count[i].sum()), 1.0)
        gateway_metrics.append({
            "gateway": name,
            "individual_reward": float(ret),  # fully cooperative reward is shared identically by all gateways
            "mitigation_rate": g["tp"] / (g["tp"] + g["fn"]) if g["tp"] + g["fn"] > 0 else float("nan"),
            "false_positive_rate": g["fp"] / (g["fp"] + g["tn"]) if g["fp"] + g["tn"] > 0 else float("nan"),
            "action_distribution": {n: float(acts_count[i, j] / action_total) for j, n in enumerate(ACTION_NAMES)},
        })
    return {"return": ret, "length": steps, "collapsed": bool(terminated), "actions": acts_count,
            "gateway_metrics": gateway_metrics,
            "mitigation": agg["mal_blocked"] / (agg["mal_blocked"] + (agg["mal_offered"] - agg["mal_blocked"])) if agg["mal_offered"] > 0 else float("nan"),
            "false_positive_rate": agg["legit_blocked"] / (agg["legit_blocked"] + (agg["legit_offered"] - agg["legit_blocked"])) if agg["legit_offered"] > 0 else float("nan"),
            "latency_ms": agg["latency"] / steps, "loss": float(np.mean(losses)) if losses else None}


def evaluate_joint(agent, env_factory: Callable[[], MultiGatewayEnv], seeds: Sequence[int]) -> Dict[str, float]:
    rs = [run_joint_episode(env_factory(), agent, s, learn=False) for s in seeds]
    g = lambda k: float(np.nanmean([r[k] for r in rs])) if not all(np.isnan([r[k] for r in rs])) else float("nan")  # noqa: E731
    gateway_metrics = []
    for i in range(len(rs[0]["gateway_metrics"])):
        samples = [r["gateway_metrics"][i] for r in rs]
        gateway_metrics.append({
            "gateway": samples[0]["gateway"],
            "individual_reward_mean": float(np.mean([x["individual_reward"] for x in samples])),
            "mitigation_rate": float(np.nanmean([x["mitigation_rate"] for x in samples])),
            "false_positive_rate": float(np.nanmean([x["false_positive_rate"] for x in samples])),
            "action_distribution": {a: float(np.mean([x["action_distribution"][a] for x in samples]))
                                    for a in samples[0]["action_distribution"]},
        })
    return {"mean_episode_reward": g("return"), "mitigation_rate": g("mitigation"), "false_positive_rate": g("false_positive_rate"),
            "mean_latency_ms": g("latency_ms"), "collapse_rate": float(np.mean([r["collapsed"] for r in rs])),
            "gateway_metrics": gateway_metrics, "episodes": len(rs)}


def train_joint(agent: CoopAgent, env: MultiGatewayEnv, episodes: int, seed: int = 0, callback: Optional[Callable] = None,
                stop_event=None) -> List[dict]:
    hist, recent, t0 = [], [], time.time()
    for ep in range(episodes):
        if stop_event is not None and stop_event.is_set():
            break
        r = run_joint_episode(env, agent, seed * 1_000_003 + ep, learn=True, greedy=False)
        recent = (recent + [r["return"]])[-20:]
        share = r["actions"] / max(r["actions"].sum(1, keepdims=True).max(), 1)
        rec = {"episode": ep + 1, "reward": r["return"], "reward_ma": float(np.mean(recent)), "length": r["length"],
               "collapsed": r["collapsed"], "loss": r["loss"], "epsilon": agent.epsilon,
               "mitigation": r["mitigation"], "false_positive_rate": r["false_positive_rate"],
               "gateway_action_dist": {f"gw_{i}": {n: float(share[i, j]) for j, n in enumerate(ACTION_NAMES)} for i in range(share.shape[0])},
               "elapsed_s": time.time() - t0}
        hist.append(rec)
        if callback:
            callback(rec)
    return hist
