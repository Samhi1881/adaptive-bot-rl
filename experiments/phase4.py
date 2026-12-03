"""Phase 4: multi-seed comparison, exploration ablation, reward ablation (synthetic simulator).

    python -m experiments.phase4 run --shard 0/2          # resumable; appends one JSON line per finished run
    python -m experiments.phase4 report                   # aggregates results/phase4/runs_*.jsonl

Protocol (fixed before looking at results):
  * Training: scenario families in TRAIN_SCENARIOS, split 'train', 300 episodes x 120 steps, training seed = run seed.
  * Evaluation (greedy, identical evaluation episode seeds for every agent -> paired):
      val        : same families, split 'val'
      test_seen  : same families, split 'test' (fresh timing/intensity draws)
      test_unseen: scenario 'unseen_mixed', which exists only in split 'test' and is never trained on
    All evaluation uses the security_fp reward so outcome metrics and returns are comparable across agents,
    including agents TRAINED under another reward preset.
  * No hyper-parameters were tuned on test. Defaults are the untuned DQNConfig defaults (see Optuna study separately).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from agents.factory import build_agent
from agents.trainer import train
from environment.factory import make_synthetic_env
from evaluation.metrics import OracleAgent, evaluate

OUT = Path(os.environ.get("BOTRL_PHASE4_OUT", "results/phase4"))   # phase4_real.py points this elsewhere
TRAIN_SCENARIOS = ["normal", "high_volume_attack", "distributed_attack", "low_and_slow", "credential_stuffing",
                   "scraping", "flash_crowd", "benign_crawler", "crawler_vs_scraper", "mixed"]
EPISODES, LENGTH = 300, 120
EVAL_SEEDS = list(range(5000, 5030))
COMPARE_SEEDS, ABLATION_SEEDS = list(range(8)), list(range(6))

# name -> (agent, extra DQN kwargs, training reward preset)
CONFIGS = {
    "dqn": ("dqn", {}, "security_fp"),
    "double_dqn": ("double_dqn", {}, "security_fp"),
    "double_dqn_per": ("double_dqn_per", {}, "security_fp"),
    "dueling_double_dqn_per": ("dueling_double_dqn_per", {}, "security_fp"),
    "ddqn_per_softmax": ("double_dqn_per", {"exploration": "softmax"}, "security_fp"),
    "ddqn_per_reward_security_only": ("double_dqn_per", {}, "security_only"),
    "ddqn_per_reward_security_qos_cost": ("double_dqn_per", {}, "security_qos_cost"),
}
STUDIES = {"compare": ["dqn", "double_dqn", "double_dqn_per", "dueling_double_dqn_per"],
           "exploration": ["double_dqn_per", "ddqn_per_softmax"],
           "reward": ["double_dqn_per", "ddqn_per_reward_security_only", "ddqn_per_reward_security_qos_cost"]}


def run_list():
    seen, out = set(), []
    # interleave seeds so a partial run still gives balanced agents
    for seed in COMPARE_SEEDS:
        for study, names in STUDIES.items():
            for n in names:
                if (n, seed) in seen or (study != "compare" and seed not in ABLATION_SEEDS):
                    continue
                seen.add((n, seed))
                out.append((n, seed))
    return out


def eval_factory(split, scenarios):
    return lambda: make_synthetic_env(scenarios, split=split, reward="security_fp", length=LENGTH)


def one_run(name, seed):
    agent_name, kw, reward = CONFIGS[name]
    env = make_synthetic_env(TRAIN_SCENARIOS, split="train", reward=reward, length=LENGTH)
    agent = build_agent(agent_name, env, seed=seed, explore_decay_steps=int(0.6 * EPISODES * LENGTH), **kw)
    t0 = time.time()
    hist = train(agent, env, episodes=EPISODES, seed=seed)
    res = {"name": name, "seed": seed, "train_reward": reward, "train_seconds": time.time() - t0,
           "train_reward_last20": float(np.mean([h["reward"] for h in hist[-20:]])),
           "training_history": hist}
    for tag, split, scen in (("val", "val", TRAIN_SCENARIOS), ("test_seen", "test", TRAIN_SCENARIOS),
                             ("test_unseen", "test", ["unseen_mixed"])):
        res[tag] = evaluate(agent, eval_factory(split, scen), EVAL_SEEDS)
    return res


def references():
    ref = {}
    for tag, split, scen in (("val", "val", TRAIN_SCENARIOS), ("test_seen", "test", TRAIN_SCENARIOS),
                             ("test_unseen", "test", ["unseen_mixed"])):
        f = eval_factory(split, scen)
        ref[tag] = {r: evaluate(build_agent(r, f(), seed=0), f, EVAL_SEEDS)
                    for r in ("random", "always_allow", "always_block", "rule_based")}
        env = f()
        ref[tag]["oracle_one_step"] = evaluate(OracleAgent(env), lambda: env, EVAL_SEEDS)
    return ref


def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    i, n = (int(x) for x in a.shard.split("/"))
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["name"], r["seed"]) for p in OUT.glob("runs_*.jsonl") for r in map(json.loads, p.read_text().splitlines() if p.exists() else [])}
    mine = [r for k, r in enumerate(run_list()) if k % n == i and r not in done]
    print(f"shard {i}/{n}: {len(mine)} runs to do ({len(done)} already done)", flush=True)
    if i == 0 and not (OUT / "references.json").exists():
        (OUT / "references.json").write_text(json.dumps(references(), indent=2, default=lambda o: None if o != o else float(o)))
    for name, seed in mine:
        res = one_run(name, seed)
        with open(OUT / f"runs_shard{i}.jsonl", "a") as f:
            f.write(json.dumps(res, default=lambda o: None if o != o else float(o)) + "\n")
        print(f"{name:36s} seed={seed} val={res['val']['mean_episode_reward']:7.2f} "
              f"test={res['test_seen']['mean_episode_reward']:7.2f} unseen={res['test_unseen']['mean_episode_reward']:7.2f} "
              f"({res['train_seconds']:.0f}s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shard", default="0/1")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a)
    else:
        from experiments.phase4_report import main as rep
        rep()


if __name__ == "__main__":
    main()
