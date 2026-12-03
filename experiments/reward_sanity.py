"""Reward sanity check: do fixed-action policies and a one-step oracle behave sensibly?

    python -m experiments.reward_sanity [--seeds 6] [--length 150]

For each reward preset and synthetic scenario it reports the mean episode return of
each fixed-action policy and of a greedy one-step ORACLE (reads ground truth through
`env.peek_reward`, so it is an upper-bound diagnostic, not a deployable agent), and the
oracle's action mix. A healthy design has no single fixed action that dominates every
scenario; in particular ALWAYS-BLOCK must lose under false-positive-aware rewards.
Output: results/reward_sanity.json (real measurements from this run).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from environment.action_executor import ACTION_NAMES
from environment.factory import make_synthetic_env

SCENARIOS = ["normal", "high_volume_attack", "distributed_attack", "low_and_slow",
             "credential_stuffing", "scraping", "flash_crowd", "mixed"]


def run(env, policy, seed):
    env.reset(seed=seed)
    total, acts = 0.0, []
    while True:
        a = policy(env)
        _, r, term, trunc, _ = env.step(a)
        total += r
        acts.append(a)
        if term or trunc:
            return total, acts


def oracle(env):
    return int(np.argmax([env.peek_reward(a) for a in range(len(ACTION_NAMES))]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--length", type=int, default=150)
    ap.add_argument("--out", type=Path, default=Path("results/reward_sanity.json"))
    a = ap.parse_args(argv)

    result = {"seeds": a.seeds, "length": a.length, "presets": {}}
    for preset in ("security_only", "security_fp", "security_qos_cost"):
        table = {}
        for sc in SCENARIOS:
            mk = lambda: make_synthetic_env(sc, reward=preset, length=a.length)  # noqa: E731
            fixed = {ACTION_NAMES[k]: float(np.mean([run(mk(), lambda e, k=k: k, s)[0] for s in range(a.seeds)]))
                     for k in range(len(ACTION_NAMES))}
            res = [run(mk(), oracle, s) for s in range(a.seeds)]
            mix = Counter(x for _, acts in res for x in acts)
            n = sum(mix.values())
            table[sc] = {"fixed": fixed, "oracle": float(np.mean([r for r, _ in res])),
                         "oracle_action_mix": {ACTION_NAMES[k]: mix[k] / n for k in sorted(mix)}}
        result["presets"][preset] = table
        print(f"\n== {preset} ==")
        print(f"{'scenario':22s}" + "".join(f"{n:>11s}" for n in ACTION_NAMES) + f"{'ORACLE':>10s}")
        for sc, t in table.items():
            print(f"{sc:22s}" + "".join(f"{t['fixed'][n]:11.1f}" for n in ACTION_NAMES) + f"{t['oracle']:10.1f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
