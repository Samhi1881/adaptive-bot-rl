"""Phase 4 on REAL IoT-SFC windows (needs `data_pipeline.preprocess` output; not runnable without the dataset).

    python -m experiments.phase4_real run --shard 0/2 [--processed data/processed/iot_sfc_v8] [--seeds 5]
    python -m experiments.phase4_real report      # results/phase4_real/report.md + docs/figures/phase4_real_compare_*.png

Same agents, configs, seeds, 300 x 120-step training and statistics as the simulator Phase 4, so the two are
comparable. What differs is the traffic source (`DatasetWindowSource`) and the protocol below, FIXED BEFORE any
run on real data:

  * Training: split 'train', mode 'mixed' (recorded benign background + recorded attack sessions overlaid at random
    times/intensities; simulated assembly of real components), with HELD_OUT attack classes removed from the pool.
  * val        : split 'val',  mixed, held-out classes still excluded.
  * test_seen  : split 'test', mixed, held-out classes still excluded.
  * test_unseen: split 'test', mixed, overlay ONLY the HELD_OUT classes (never trained on).
  * test_natural: split 'test', natural replay of consecutive recorded windows (all classes, incl. held-out;
                  ~98% benign, attacks one at a time). Reported separately, not mixed into the others.
  * All evaluation uses the security_fp reward; greedy; 30 shared episode seeds; no tuning on test.
  * HELD_OUT = slowloris, udpflood: chosen a priori as two behaviourally different classes that have hundreds of
    test windows. Per-class numbers for the rare classes (mqtt_spoof, mqtt_brute_force, httpflood-val) are NOT
    reported because those splits hold 1-8 windows.
Rewards, action effects and outcome metrics use the assumptions in docs/ACTION_EFFECTS.md: they are a counterfactual
model on top of recorded traffic, not measured outcomes of real mitigation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("BOTRL_PHASE4_OUT", "results/phase4_real")   # must precede the phase4 import

import numpy as np  # noqa: E402

from agents.factory import build_agent  # noqa: E402
from agents.trainer import train  # noqa: E402
from environment.factory import make_dataset_env  # noqa: E402
from evaluation.metrics import OracleAgent, evaluate  # noqa: E402
from experiments import phase4 as p4  # noqa: E402

OUT = p4.OUT
HELD_OUT = ["slowloris", "udpflood"]
EPISODES, LENGTH, EVAL_SEEDS = p4.EPISODES, p4.LENGTH, p4.EVAL_SEEDS
DEFAULT_PROCESSED = os.environ.get("BOTRL_PROCESSED", "data/processed/iot_sfc_v8")

# tag -> (split, mode, extra kwargs)
EVALS = {
    "val": ("val", "mixed", {"holdout_attack_types": HELD_OUT}),
    "test_seen": ("test", "mixed", {"holdout_attack_types": HELD_OUT}),
    "test_unseen": ("test", "mixed", {"only_attack_types": HELD_OUT}),
    "test_natural": ("test", "natural", {}),
}


def train_env(processed, reward):
    return make_dataset_env(processed, split="train", mode="mixed", reward=reward, episode_length=LENGTH,
                            holdout_attack_types=HELD_OUT)


def eval_factory(processed, tag):
    split, mode, kw = EVALS[tag]
    return lambda: make_dataset_env(processed, split=split, mode=mode, reward="security_fp", episode_length=LENGTH, **kw)


def one_run(processed, name, seed):
    agent_name, kw, reward = p4.CONFIGS[name]
    env = train_env(processed, reward)
    agent = build_agent(agent_name, env, seed=seed, explore_decay_steps=int(0.6 * EPISODES * LENGTH), **kw)
    t0 = time.time()
    hist = train(agent, env, episodes=EPISODES, seed=seed)
    res = {"name": name, "seed": seed, "train_reward": reward, "train_seconds": time.time() - t0,
           "train_reward_last20": float(np.mean([h["reward"] for h in hist[-20:]])),
           "training_history": hist}
    for tag in EVALS:
        res[tag] = evaluate(agent, eval_factory(processed, tag), EVAL_SEEDS)
    return res


def references(processed):
    ref = {}
    for tag in EVALS:
        f = eval_factory(processed, tag)
        ref[tag] = {r: evaluate(build_agent(r, f(), seed=0), f, EVAL_SEEDS)
                    for r in ("random", "always_allow", "always_block", "rule_based")}
        env = f()
        ref[tag]["oracle_one_step"] = evaluate(OracleAgent(env), lambda: env, EVAL_SEEDS)
    return ref


def _json(o):
    return None if o != o else float(o)


def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    processed = str(a.processed)
    if not (Path(processed) / "windows.parquet").exists():
        sys.exit(f"No processed dataset in {processed}. Run data_pipeline.preprocess on the real CSV first.")
    i, n = (int(x) for x in a.shard.split("/"))
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(processed) / "preprocess_config.json").read_text())
    (OUT / "protocol.json").write_text(json.dumps(
        {"held_out": HELD_OUT, "evals": {k: list(v[:2]) + [v[2]] for k, v in EVALS.items()}, "episodes": EPISODES,
         "length": LENGTH, "eval_seeds": [EVAL_SEEDS[0], EVAL_SEEDS[-1]], "dataset_windows": meta["windows"]["total"],
         "preprocess_seed": meta["seed"], "preprocess_params": meta["params"]}, indent=2))
    done = {(r["name"], r["seed"]) for p in OUT.glob("runs_*.jsonl") for r in map(json.loads, p.read_text().splitlines())}
    runs = p4.run_list()
    if a.seeds:
        runs = [r for r in runs if r[1] < a.seeds]
    mine = [r for k, r in enumerate(runs) if k % n == i and r not in done]
    print(f"shard {i}/{n}: {len(mine)} runs to do ({len(done)} already done)", flush=True)
    if i == 0 and not (OUT / "references.json").exists():
        (OUT / "references.json").write_text(json.dumps(references(processed), indent=2, default=_json))
    for name, seed in mine:
        res = one_run(processed, name, seed)
        with open(OUT / f"runs_shard{i}.jsonl", "a") as f:
            f.write(json.dumps(res, default=_json) + "\n")
        print(f"{name:36s} seed={seed} val={res['val']['mean_episode_reward']:7.2f} "
              f"test={res['test_seen']['mean_episode_reward']:7.2f} unseen={res['test_unseen']['mean_episode_reward']:7.2f} "
              f"natural={res['test_natural']['mean_episode_reward']:7.2f} ({res['train_seconds']:.0f}s)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shard", default="0/1")
    r.add_argument("--processed", type=Path, default=Path(DEFAULT_PROCESSED))
    r.add_argument("--seeds", type=int, default=0, help="use only seeds < N (0 = all, as in Phase 4)")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        cmd_run(a)
    else:
        from experiments.phase4_report import main as rep
        rep()


if __name__ == "__main__":
    main()
