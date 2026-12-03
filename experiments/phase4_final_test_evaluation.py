"""Phase 4: locked final evaluation on the untouched test split.

Validation-only selection (Phase 3) selected Dueling DQN as the final policy:
it has near-best mean F1, the highest mean reward, the lowest mean latency
among the deep RL candidates, and the lowest F1 standard deviation.

This script does NOT train or tune on test data. It loads each of the five
Dueling DQN checkpoints selected using validation reward, evaluates each on
the same fixed test episode seeds, and reports mean +/- SD across training
seeds. Reference baselines are evaluated on those same test episodes.

Run from the repository root:
    python -m experiments.phase4_final_test_evaluation
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from agents.factory import build_agent, load_agent
from environment.factory import make_dataset_env
from evaluation.metrics import run_episode, summarize

ALGORITHM = "dueling_dqn"
TRAINING_SEEDS = (42, 123, 2026, 3407, 5678)
BASELINES = ("random", "always_allow", "always_block", "rule_based")
METRICS = (
    "mean_episode_reward", "precision", "recall", "f1",
    "false_positive_rate", "legit_acceptance", "mean_latency_ms",
    "mean_cpu", "collapse_rate", "inference_ms",
    "action_allow", "action_rate_limit", "action_block",
    "action_challenge", "action_throttle",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", default="data/processed/iot_sfc_v8")
    p.add_argument("--episode-length", type=int, default=32)
    p.add_argument("--test-seeds", default="2000,2001,2002,2003,2004,2005,2006,2007,2008,2009")
    p.add_argument("--checkpoint-root", default="results/real_data/phase3_multiseed/dueling_dqn")
    p.add_argument("--output", default="results/real_data/phase4_final_test")
    return p.parse_args()


def make_env(processed: str, split: str, length: int):
    return make_dataset_env(
        processed_dir=processed,
        split=split,
        mode="mixed",
        reward="security_fp",
        episode_length=length,
    )


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def main():
    args = parse_args()
    processed = Path(args.processed)
    if not (processed / "windows.parquet").is_file():
        raise SystemExit(f"Processed dataset not found: {processed / 'windows.parquet'}")
    if args.episode_length != 32:
        raise SystemExit("--episode-length must remain 32 to match Phases 2 and 3")

    test_seeds = [int(x.strip()) for x in args.test_seeds.split(",") if x.strip()]
    if not test_seeds or len(set(test_seeds)) != len(test_seeds):
        raise SystemExit("Provide unique test episode seeds")

    checkpoint_root = Path(args.checkpoint_root)
    checkpoints = {}
    for seed in TRAINING_SEEDS:
        path = checkpoint_root / f"seed_{seed}" / "best.pt"
        if not path.is_file():
            raise SystemExit(
                f"Missing validation-selected checkpoint: {path}\n"
                "The Phase 3 best.pt files must remain in this Codespaces workspace. "
                "Do not retrain or select a checkpoint using test performance."
            )
        checkpoints[seed] = path

    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "phase": 4,
        "purpose": "final held-out test evaluation",
        "dataset": "processed IoT-SFC v8 windows",
        "selected_policy": ALGORITHM,
        "selection_basis": "Phase 3 validation-only mean/std summary; no test data used for selection",
        "selection_rationale": (
            "Dueling DQN validation mean F1=0.90636 (SD=0.00632), "
            "mean reward=2.61551, mean latency=32.51418 ms. "
            "DQN has marginally higher mean F1=0.90715 but lower mean reward "
            "and higher F1 SD; Dueling DQN is selected as the balanced, more stable policy."
        ),
        "training_seeds": list(TRAINING_SEEDS),
        "test_episode_seeds": test_seeds,
        "test_split": "test",
        "test_used_for_training_or_selection": False,
        "mode": "mixed",
        "reward": "security_fp",
        "episode_length": args.episode_length,
        "checkpoint_rule": "best validation mean episode reward, as saved in Phase 3",
        "baselines": list(BASELINES),
        "metrics": list(METRICS),
        "caveat": (
            "The five Dueling DQN checkpoints are independent training-seed models. "
            "Report their test mean and SD; do not select the best one by test metrics."
        ),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    test_factory = lambda: make_env(str(processed), "test", args.episode_length)
    per_model_rows = []
    episode_rows = []

    for seed, checkpoint in checkpoints.items():
        print(f"Evaluating {ALGORITHM}, training seed={seed}, checkpoint={checkpoint}", flush=True)
        agent = load_agent(str(checkpoint))
        episodes = []
        env = test_factory()
        for test_seed in test_seeds:
            result = run_episode(env, agent, test_seed, greedy=True)
            episodes.append(result)
            episode_rows.append({
                "policy": ALGORITHM,
                "training_seed": seed,
                "test_episode_seed": test_seed,
                "reward": result["reward"],
                "precision": None,
                "recall": None,
                "f1": None,
                "false_positive_rate": None,
                "legit_acceptance": None,
                "latency_total_ms": result["latency"],
                "cpu_total": result["cpu"],
                "steps": result["steps"],
                "collapsed": result["collapsed"],
                "inference_ms": result["infer_ms"],
                **{f"action_{name}": float(result["actions"][i] / max(result["actions"].sum(), 1))
                   for i, name in enumerate(("allow", "rate_limit", "block", "challenge", "throttle"))},
            })
        metrics = summarize(episodes)
        per_model_rows.append({"policy": ALGORITHM, "training_seed": seed, **metrics})
        print(
            f"Completed {ALGORITHM} seed={seed}: F1={metrics['f1']:.4f}, "
            f"FPR={metrics['false_positive_rate']:.4f}, "
            f"reward={metrics['mean_episode_reward']:.4f}",
            flush=True,
        )

    # Evaluate reference policies over the identical held-out test episode seeds.
    baseline_env = test_factory()
    for name in BASELINES:
        agent = build_agent(name, baseline_env, seed=0)
        episodes = []
        for test_seed in test_seeds:
            result = run_episode(baseline_env, agent, test_seed, greedy=True)
            episodes.append(result)
        metrics = summarize(episodes)
        per_model_rows.append({"policy": name, "training_seed": None, **metrics})
        print(
            f"Baseline {name}: F1={metrics['f1']:.4f}, "
            f"FPR={metrics['false_positive_rate']:.4f}, "
            f"reward={metrics['mean_episode_reward']:.4f}",
            flush=True,
        )

    # One row per independently trained Dueling DQN model plus baseline rows.
    fields = ["policy", "training_seed", *METRICS]
    with (output / "per_model_test_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in per_model_rows:
            writer.writerow({key: row.get(key) for key in fields})

    # Aggregate across the five independent training seeds, not across episodes
    # as if they were independent training runs.
    rl_rows = [r for r in per_model_rows if r["policy"] == ALGORITHM]
    summary = {}
    for metric in METRICS:
        vals = np.asarray([r[metric] for r in rl_rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        summary[metric] = {
            "mean": float(vals.mean()) if len(vals) else None,
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
            "n_training_seeds": int(len(vals)),
        }
    (output / "selected_policy_test_mean_std.json").write_text(
        json.dumps(json_safe(summary), indent=2) + "\n"
    )
    with (output / "test_episode_records.csv").open("w", newline="") as f:
        episode_fields = list(episode_rows[0].keys()) if episode_rows else []
        writer = csv.DictWriter(f, fieldnames=episode_fields)
        writer.writeheader()
        writer.writerows(episode_rows)

    (output / "per_model_test_results.json").write_text(
        json.dumps(json_safe(per_model_rows), indent=2) + "\n"
    )
    print("\nPHASE 4 FINAL TEST EVALUATION COMPLETE", flush=True)
    print(f"Results: {output / 'per_model_test_results.csv'}", flush=True)
    print(f"Selected policy mean +/- SD: {output / 'selected_policy_test_mean_std.json'}", flush=True)
    print("Test split was used only for this final evaluation; no tuning was performed.", flush=True)


if __name__ == "__main__":
    main()
