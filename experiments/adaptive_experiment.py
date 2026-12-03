"""Adaptation under distribution shift: static vs continued vs recent replay vs PER vs adaptive exploration.

    python -m experiments.adaptive_experiment --seeds 0,1,2 --severity 0.3

Per seed: pre-train a Double DQN on the PRE regime (volumetric attacks, flash crowds, crawlers), snapshot
it, then switch to the POST regime (distributed / low-and-slow / credential-stuffing / scraping attacks,
with mimicry drift `--severity`) and fork the snapshot into each strategy. Quality is the GREEDY return on
held-out post-shift episodes (identical seeds for all strategies), normalized between a random policy (0)
and the one-step ground-truth oracle (1). See adaptive/adaptation_evaluation.py for metric definitions.

Everything is measured in the run; results go to --out (JSON, includes full curves).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from adaptive.adaptation_evaluation import adaptation_metrics, normalized, run_adaptation
from adaptive.adaptive_replay import STRATEGIES, snapshot
from adaptive.distribution_shift import POST_STEALTH, PRE_VOLUMETRIC, Regime, make_regime_env
from agents.factory import build_agent
from agents.trainer import train
from evaluation.metrics import OracleAgent, mean_return

REF_SEEDS = list(range(7000, 7020))


def reference_levels(regime: Regime, length: int):
    f = lambda: make_regime_env(regime, split="val", length=length)  # noqa: E731
    env = f()
    r_rand = mean_return(build_agent("random", env, 0), f, REF_SEEDS, greedy=False)
    r_orc = mean_return(OracleAgent(env), lambda: env, REF_SEEDS)
    return r_rand, r_orc, f


def run_seed(seed: int, a) -> dict:
    pre, post = Regime(PRE_VOLUMETRIC), Regime(POST_STEALTH, severity=a.severity)
    L = a.length
    env = make_regime_env(pre, length=L)
    t0 = time.time()
    base = build_agent("double_dqn", env, seed=seed, explore_decay_steps=int(0.6 * a.pretrain_episodes * L),
                       buffer_capacity=a.buffer_capacity)
    hist = train(base, env, episodes=a.pretrain_episodes, seed=seed)
    pre_rand, pre_orc, pre_eval = reference_levels(pre, L)
    pre_score = normalized(mean_return(base, pre_eval, REF_SEEDS), pre_rand, pre_orc)
    post_rand, post_orc, post_eval = reference_levels(post, L)
    snap = snapshot(base)
    out = {"seed": seed, "pre_score": pre_score, "post_random": post_rand, "post_oracle": post_orc,
           "pretrain_seconds": time.time() - t0, "runs": {}}
    print(f"[seed {seed}] pretrained: pre-shift normalized score {pre_score:.3f}", flush=True)
    for strat in a.strategies:
        t1 = time.time()
        res = run_adaptation(snap, strat, lambda: make_regime_env(post, length=L), post_eval, post_rand, post_orc,
                             episodes=a.post_episodes, eval_every=a.eval_every, eval_episodes=a.eval_episodes,
                             seed=seed, pre_returns=[h["reward"] for h in hist[-30:]],
                             recent_window=a.recent_window, boost_eps=a.boost_eps)
        res["metrics"] = adaptation_metrics(res["episodes"], res["score"], pre_score, a.recover_frac)
        out["runs"][strat] = res
        m = res["metrics"]
        print(f"[seed {seed}] {strat:20s} init={m['initial_score']:6.2f} final={m['final_score']:6.2f} "
              f"auc={m['auc']:6.2f} t_adapt={m['adaptation_time']} alarms={res['drift_alarms']} "
              f"({time.time() - t1:.0f}s)", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--severity", type=float, default=0.3)
    ap.add_argument("--pretrain-episodes", type=int, default=300)
    ap.add_argument("--post-episodes", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--length", type=int, default=120)
    ap.add_argument("--buffer-capacity", type=int, default=50_000)
    ap.add_argument("--recent-window", type=int, default=1500)
    ap.add_argument("--boost-eps", type=float, default=0.5)
    ap.add_argument("--recover-frac", type=float, default=0.9)
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--out", type=Path, default=Path("results/adaptive/adaptive.json"))
    a = ap.parse_args(argv)
    a.strategies = [s for s in a.strategies.split(",") if s]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for s in a.seeds.split(","):
        runs.append(run_seed(int(s), a))
        # save after every seed so an interrupted run keeps what it finished
        a.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "seeds": runs}, indent=1))
        print(f"saved {len(runs)} seed(s) to {a.out}", flush=True)


if __name__ == "__main__":
    main()
