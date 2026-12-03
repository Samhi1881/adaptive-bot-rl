"""Phase 6: cooperative multi-gateway comparison (synthetic simulator).

    python -m experiments.multi_agent_experiment run --shard 0/2
    python -m experiments.multi_agent_experiment report

QMIX vs independent learners (IQL, same shared utility network and team reward, no mixer) vs decentralised
rule-based gateways vs always-allow. Same protocol as Phase 4: 300 training episodes x 120 windows on the 10 training
scenario families; greedy evaluation on 30 shared episodes of val / test (seen families) / test `unseen_mixed`.
Replication unit = training seed (8). Untuned default hyper-parameters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.statistical_tests import holm, mean_ci, paired_comparison
from multi_agent.gateway_env import MultiGatewayEnv
from multi_agent.qmix import CoopAgent, CoopConfig
from multi_agent.trainer import evaluate_joint, local_baseline, train_joint

OUT = Path("results/phase6")
TRAIN = ["normal", "high_volume_attack", "distributed_attack", "low_and_slow", "credential_stuffing", "scraping",
         "flash_crowd", "benign_crawler", "crawler_vs_scraper", "mixed"]
EPISODES, LENGTH, SEEDS = 300, 120, list(range(8))
EVAL_SEEDS = list(range(5000, 5030))
SPLITS = {"val": ("val", TRAIN), "test_seen": ("test", TRAIN), "test_unseen": ("test", ["unseen_mixed"])}
LEARNERS = {"qmix": "qmix", "iql": "none"}


def factory(split, scen):
    return lambda: MultiGatewayEnv(scen, split=split, length=LENGTH)


def evaluate_all(agent):
    return {tag: evaluate_joint(agent, factory(sp, sc), EVAL_SEEDS) for tag, (sp, sc) in SPLITS.items()}


def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    i, n = (int(x) for x in a.shard.split("/"))
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["name"], r["seed"]) for p in OUT.glob("runs_*.jsonl") for r in map(json.loads, p.read_text().splitlines())}
    jobs = [(name, s) for s in range(a.seeds) for name in LEARNERS]
    if i == 0 and not (OUT / "references.json").exists():
        env = MultiGatewayEnv(TRAIN, length=LENGTH)
        ref = {b: evaluate_all(local_baseline(b, env)) for b in ("rule_based", "always_allow", "random")}
        (OUT / "references.json").write_text(json.dumps(ref, indent=2, default=lambda o: None if o != o else float(o)))
    for k, (name, seed) in enumerate(jobs):
        if k % n != i or (name, seed) in done:
            continue
        env = MultiGatewayEnv(TRAIN, split="train", length=LENGTH)
        agent = CoopAgent(CoopConfig(mixer=LEARNERS[name], seed=seed, eps_decay_steps=int(0.6 * EPISODES * LENGTH)))
        hist = train_joint(agent, env, EPISODES, seed=seed)
        res = {"name": name, "seed": seed, "train_reward_last20": float(np.mean([h["reward"] for h in hist[-20:]])),
               "training_history": hist, **evaluate_all(agent)}
        with open(OUT / f"runs_shard{i}.jsonl", "a") as f:
            f.write(json.dumps(res, default=lambda o: None if o != o else float(o)) + "\n")
        print(f"{name:5s} seed={seed} val={res['val']['mean_episode_reward']:6.2f} test={res['test_seen']['mean_episode_reward']:6.2f} "
              f"unseen={res['test_unseen']['mean_episode_reward']:6.2f}", flush=True)


def cmd_report():
    runs = [json.loads(l) for p in sorted(OUT.glob("runs_*.jsonl")) for l in p.read_text().splitlines()]
    ref = json.loads((OUT / "references.json").read_text())
    md = ["# Phase 6 multi-agent results (synthetic simulator)", f"{len(runs)} trained joint agents. mean ± sd over seeds.", ""]
    keys = (("mean_episode_reward", "return", 2), ("mitigation_rate", "mitigation", 3), ("false_positive_rate", "FPR", 3),
            ("mean_latency_ms", "latency ms", 1), ("collapse_rate", "collapse", 2))
    for sp in SPLITS:
        md += [f"## {sp}", "| policy | n | " + " | ".join(k[1] for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
        for name in LEARNERS:
            rs = [r for r in runs if r["name"] == name]
            cells = []
            for k, _, d in keys:
                c = mean_ci([r[sp][k] for r in rs])
                cells.append("n/a" if c["n"] == 0 else f"{c['mean']:.{d}f} ± {c['sd']:.{d}f}")
            md.append(f"| {name} | {len(rs)} | " + " | ".join(cells) + " |")
        for b, v in ref.items():
            md.append(f"| {b} (decentralised, untrained) | – | " + " | ".join("n/a" if v[sp][k] is None else f"{v[sp][k]:.{d}f}" for k, _, d in keys) + " |")
        q = {r["seed"]: r[sp]["mean_episode_reward"] for r in runs if r["name"] == "qmix"}
        l = {r["seed"]: r[sp]["mean_episode_reward"] for r in runs if r["name"] == "iql"}
        common = sorted(set(q) & set(l))
        c = paired_comparison([q[s] for s in common], [l[s] for s in common])
        md += ["", f"QMIX − IQL (paired, n={c['n']}): {c['mean_diff']:+.2f} [95% CI {c['lo']:+.2f}, {c['hi']:+.2f}], dz={c['cohens_dz']:.2f}, "
               f"t p={c['t_p']:.3f}, Wilcoxon p={c['wilcoxon_p']:.3f}, QMIX better on {c['frac_a_better']:.0%} of seeds", ""]
    (OUT / "report.md").write_text("\n".join(md))
    print("\n".join(md))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shard", default="0/1")
    r.add_argument("--seeds", type=int, default=len(SEEDS), help="number of training seeds (0..N-1)")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    cmd_run(a) if a.cmd == "run" else cmd_report()


if __name__ == "__main__":
    main()
