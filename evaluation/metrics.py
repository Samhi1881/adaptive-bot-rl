"""Evaluation of a policy on an environment, from ground truth the simulator exposes in `info`.

Volume-weighted confusion (pooled over all windows and episodes):
    TP = malicious volume blocked/dropped       FN = malicious volume that passed
    FP = legitimate volume blocked/dropped      TN = legitimate volume served
(an action other than ALLOW "flags" traffic only through the volume it actually removes, so
partial actions such as RATE_LIMIT contribute fractionally; CHALLENGE abandonment counts as FP.)

    mitigation_rate = TP / (TP + FN)  (= recall)       precision = TP / (TP + FP)
    false_positive_rate = FP / (FP + TN)               legit_acceptance = TN / (TN + FP)
    f1 = harmonic mean of precision and recall

Other: cumulative reward per episode, mean latency (ms), mean CPU, service-collapse rate,
action distribution, and inference latency (wall time of `agent.act`).
Metrics that are undefined for an episode set (e.g. recall with no attack traffic) are NaN, not 0.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from environment.action_executor import ACTION_NAMES, N_ACTIONS


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def run_episode(env, agent, seed: int, greedy: bool = True, record_steps: bool = False) -> dict:
    obs, _ = env.reset(seed=seed)
    tot = dict(tp=0.0, fp=0.0, fn=0.0, tn=0.0, reward=0.0, latency=0.0, cpu=0.0)
    actions = np.zeros(N_ACTIONS)
    infer_s, steps, collapsed = 0.0, 0, False
    trace = []
    comp_sum: Dict[str, float] = {}
    while True:
        t0 = time.perf_counter()
        a = int(agent.act(obs, greedy=greedy))
        infer_s += time.perf_counter() - t0
        nxt, r, term, trunc, info = env.step(a)
        o = info["outcome"]
        tot["tp"] += o["mal_blocked"]; tot["fn"] += o["mal_passed"]
        tot["fp"] += o["legit_blocked"]; tot["tn"] += o["legit_served"]
        tot["reward"] += r; tot["latency"] += info["latency_ms"]; tot["cpu"] += info["cpu"]
        for k, v in info["reward_components"].items():
            comp_sum[k] = comp_sum.get(k, 0.0) + v
        actions[a] += 1
        steps += 1
        if record_steps:
            q = getattr(agent, "last_q", None)
            trace.append({"t": info["t"], "obs": obs.tolist(), "action": a, "action_name": ACTION_NAMES[a],
                          "reward": r, "next_obs": nxt.tolist(), "q_values": None if q is None else [float(x) for x in q],
                          "attack_type": info["attack_type"], "reward_components": info["reward_components"],
                          "legit_blocked": o["legit_blocked"], "mal_blocked": o["mal_blocked"],
                          "mal_offered": o["mal_offered"], "legit_offered": o["legit_offered"]})
        obs = nxt
        if term or trunc:
            collapsed = bool(term)
            break
    out = {**tot, "steps": steps, "actions": actions, "collapsed": collapsed,
           "infer_ms": 1000.0 * infer_s / max(steps, 1), "components": comp_sum}
    if record_steps:
        out["trace"] = trace
    return out


def summarize(episodes: Sequence[dict]) -> Dict[str, float]:
    tp, fp = sum(e["tp"] for e in episodes), sum(e["fp"] for e in episodes)
    fn, tn = sum(e["fn"] for e in episodes), sum(e["tn"] for e in episodes)
    steps = sum(e["steps"] for e in episodes)
    prec, rec = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = float("nan") if np.isnan(prec) or np.isnan(rec) or (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    acts = np.sum([e["actions"] for e in episodes], axis=0)
    return {
        "mitigation_rate": rec, "recall": rec, "precision": prec, "f1": f1,
        "false_positive_rate": _ratio(fp, fp + tn), "legit_acceptance": _ratio(tn, tn + fp),
        "mean_latency_ms": sum(e["latency"] for e in episodes) / max(steps, 1),
        "mean_cpu": sum(e["cpu"] for e in episodes) / max(steps, 1),
        "mean_episode_reward": float(np.mean([e["reward"] for e in episodes])),
        "collapse_rate": float(np.mean([e["collapsed"] for e in episodes])),
        "inference_ms": float(np.mean([e["infer_ms"] for e in episodes])),
        "episodes": len(episodes),
        **{f"action_{n.lower()}": float(acts[i] / max(acts.sum(), 1)) for i, n in enumerate(ACTION_NAMES)},
    }


def evaluate(agent, env_factory: Callable[[], object], seeds: Sequence[int], greedy: bool = True) -> Dict[str, float]:
    env = env_factory()
    eps = [run_episode(env, agent, int(s), greedy=greedy) for s in seeds]
    return summarize(eps)


def mean_return(agent, env_factory: Callable[[], object], seeds: Sequence[int], greedy: bool = True) -> float:
    """Mean undiscounted episode return for ANY Gymnasium env (needs no ground-truth info).
    Used for validation during training and for the controlled toy-task tests."""
    env = env_factory()
    rets = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        total = 0.0
        while True:
            obs, r, term, trunc, _ = env.step(int(agent.act(obs, greedy=greedy)))
            total += r
            if term or trunc:
                break
        rets.append(total)
    return float(np.mean(rets))


class OracleAgent:
    """One-step lookahead on ground truth via `env.peek_reward`. A diagnostic UPPER BOUND, not
    deployable (it reads labels). Needs the environment instance."""
    last_q = None
    env_steps = 0

    def __init__(self, env):
        self.env = env

    def act(self, obs, greedy: bool = True) -> int:
        return int(np.argmax([self.env.peek_reward(a) for a in range(N_ACTIONS)]))

    def observe(self, *a, **k):
        return None
