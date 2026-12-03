"""Measuring adaptation: run a strategy after the shift and quantify how fast the policy recovers.

Quality is measured by GREEDY evaluation on held-out post-shift episodes (same seeds for every
strategy, so comparisons are paired), not by training returns (those are confounded by exploration).

normalized score = (R - R_random) / (R_oracle - R_random) on the post-shift regime, so 0 is a random
policy and 1 is the one-step ground-truth oracle (an upper-bound diagnostic).

    initial_score        score right after the shift, before any adaptation
    adaptation_time      first number of post-shift training episodes at which the (trailing-mean)
                         score reaches `recover_frac` x the pre-shift score; None = never within the
                         budget (right-censored, NOT zero)
    auc                  mean score over the whole post-shift window (adaptation speed and level)
    time_to_<level>      same, but to a fixed absolute normalized score (default 0.5 and 0.7). These levels
                         were chosen AFTER observing that no strategy reached 0.9 x pre-shift (the plateau
                         is ~0.8); they are post-hoc and reported as such.
    final_score          mean of the last 3 evaluation points
    online_return        mean TRAINING return during adaptation (includes the cost of exploring)
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from agents.trainer import train
from evaluation.metrics import mean_return

from .adaptive_exploration import ReturnDropDetector
from .adaptive_replay import STRATEGIES, fork


def normalized(r: float, r_random: float, r_oracle: float) -> float:
    if r_oracle <= r_random:
        raise ValueError("oracle return must exceed random return")
    return float((r - r_random) / (r_oracle - r_random))


def first_reach(episodes: Sequence[float], trail: Sequence[float], level: float) -> Optional[float]:
    hit = np.flatnonzero(np.asarray(trail) >= level)
    return float(episodes[hit[0]]) if len(hit) else None


def adaptation_metrics(episodes: Sequence[int], scores: Sequence[float], pre_score: float,
                       recover_frac: float = 0.9, smooth: int = 3,
                       levels: Sequence[float] = (0.5, 0.7)) -> Dict[str, Optional[float]]:
    ep, sc = np.asarray(episodes, float), np.asarray(scores, float)
    if len(ep) != len(sc) or len(sc) < 2:
        raise ValueError("need matching episode/score arrays with at least 2 points")
    trail = np.array([sc[max(0, i - smooth + 1):i + 1].mean() for i in range(len(sc))])
    target = recover_frac * pre_score
    hit = np.flatnonzero(trail >= target)
    t = float(ep[hit[0]]) if len(hit) else None
    out = {"initial_score": float(sc[0]), "final_score": float(sc[-3:].mean()), "target": float(target),
           "adaptation_time": t, "reached": t is not None,
           "auc": float(np.trapezoid(sc, ep) / (ep[-1] - ep[0]))}
    for lv in levels:        # fixed absolute levels (trailing-mean score); None = not reached in the budget
        out[f"time_to_{lv:g}"] = first_reach(ep, trail, lv)
    return out


def run_adaptation(snap: dict, strategy: str, post_env_factory: Callable[[], object],
                   post_eval_factory: Callable[[], object], r_random: float, r_oracle: float,
                   episodes: int = 150, eval_every: int = 5, eval_episodes: int = 8, seed: int = 0,
                   pre_returns: Sequence[float] = (), recent_window: int = 1500, boost_eps: float = 0.5,
                   boost_decay_steps: int = 3000) -> dict:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    if episodes < eval_every or eval_every < 1:
        raise ValueError("need episodes >= eval_every >= 1")
    agent = fork(snap, strategy, seed=seed, recent_window=recent_window, boost_eps=boost_eps,
                 boost_decay_steps=boost_decay_steps)
    env = post_env_factory()
    eval_seeds = list(range(9000, 9000 + eval_episodes))          # identical for all strategies
    detector, alarms = None, []
    if strategy == "adaptive_exploration":
        detector = ReturnDropDetector()
        detector.seed(pre_returns)

    ep_axis, scores, raw = [0], [], []
    r0 = mean_return(agent, post_eval_factory, eval_seeds)
    raw.append(r0); scores.append(normalized(r0, r_random, r_oracle))
    online: List[float] = []
    done = 0

    def cb(rec):
        online.append(rec["reward"])
        if detector is not None and detector.update(rec["reward"]):
            agent.explore.boost(agent.env_steps)
            alarms.append(len(online))                               # episodes since the shift

    while done < episodes:
        n = min(eval_every, episodes - done)
        if strategy != "static":
            train(agent, env, episodes=n, seed=seed, callback=cb, start_episode=10_000 + done)
        done += n
        ep_axis.append(done)
        r = mean_return(agent, post_eval_factory, eval_seeds)
        raw.append(r); scores.append(normalized(r, r_random, r_oracle))
    return {"strategy": strategy, "episodes": ep_axis, "raw_return": raw, "score": scores,
            "online_return": online, "drift_alarms": alarms,
            "online_return_mean": float(np.mean(online)) if online else None}
