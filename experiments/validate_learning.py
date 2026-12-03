"""Phase 2 validation: do the agents learn on the real bot-traffic environment?

    python -m experiments.validate_learning --agents double_dqn_per --episodes 200 --seeds 0

Trains on the synthetic TRAIN scenarios (all but the held-out one) and evaluates greedily on
fresh VALIDATION-split scenarios (different timing/intensity draws; same scenario families),
next to reference policies (random, always-allow, always-block, rule-based) and the one-step
oracle (an upper-bound diagnostic that reads ground truth). Everything printed or saved is
measured in this run; nothing is precomputed.
Outputs: results/validate_learning.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from agents.factory import build_agent
from agents.trainer import train
from environment.factory import make_synthetic_env
from evaluation.metrics import OracleAgent, evaluate

TRAIN_SCENARIOS = ["normal", "high_volume_attack", "distributed_attack", "low_and_slow", "credential_stuffing",
                   "scraping", "flash_crowd", "benign_crawler", "crawler_vs_scraper", "mixed"]
EVAL_SEEDS = list(range(5000, 5030))                 # disjoint from training seeds


def env_factory(split: str, reward: str, length: int):
    return lambda: make_synthetic_env(TRAIN_SCENARIOS, split=split, reward=reward, length=length)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--agents", default="double_dqn_per", help="comma-separated names")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seeds", default="0", help="comma-separated training seeds")
    ap.add_argument("--reward", default="security_fp")
    ap.add_argument("--length", type=int, default=120)
    ap.add_argument("--explore-decay", type=int, default=None, help="env steps for epsilon decay (default 60%% of run)")
    ap.add_argument("--out", type=Path, default=Path("results/validate_learning.json"))
    a = ap.parse_args(argv)

    seeds = [int(s) for s in a.seeds.split(",")]
    names = [n for n in a.agents.split(",") if n]
    decay = a.explore_decay or int(0.6 * a.episodes * a.length)
    val_factory = env_factory("val", a.reward, a.length)
    result = {"args": {k: str(v) for k, v in vars(a).items()}, "reference": {}, "agents": {}}

    # reference policies
    for ref in ("random", "always_allow", "always_block", "rule_based"):
        env = val_factory()
        result["reference"][ref] = evaluate(build_agent(ref, env, seed=0), val_factory, EVAL_SEEDS)
    env = val_factory()
    result["reference"]["oracle_one_step"] = evaluate(OracleAgent(env), lambda: env, EVAL_SEEDS)

    for name in names:
        result["agents"][name] = []
        for seed in seeds:
            env = env_factory("train", a.reward, a.length)()
            kw = {"explore_decay_steps": decay}
            if name not in ("rule_based", "random", "always_allow", "always_block"):
                agent = build_agent(name, env, seed=seed, **kw)
            t0 = time.time()
            hist = train(agent, env, episodes=a.episodes, seed=seed)
            metrics = evaluate(agent, val_factory, EVAL_SEEDS)
            metrics.update(train_seconds=time.time() - t0, seed=seed,
                           train_reward_first20=float(np.mean([h["reward"] for h in hist[:20]])),
                           train_reward_last20=float(np.mean([h["reward"] for h in hist[-20:]])))
            result["agents"][name].append(metrics)
            print(f"{name:24s} seed={seed} val_reward={metrics['mean_episode_reward']:8.2f} "
                  f"mitig={metrics['mitigation_rate']:.3f} fpr={metrics['false_positive_rate']:.3f} "
                  f"collapse={metrics['collapse_rate']:.2f} ({metrics['train_seconds']:.0f}s)", flush=True)

    print("\nReference policies on validation scenarios:")
    for k, m in result["reference"].items():
        print(f"  {k:16s} reward={m['mean_episode_reward']:8.2f} mitig={m['mitigation_rate']:.3f} "
              f"fpr={m['false_positive_rate']:.3f} collapse={m['collapse_rate']:.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, default=lambda o: None if o != o else float(o)))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
