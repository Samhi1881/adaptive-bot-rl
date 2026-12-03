"""Phase 5: diagnostic error and policy-behaviour analysis.

No training, checkpoint selection, or tuning is performed. The script reruns the
locked validation and held-out test episodes with the five Phase 3 Dueling DQN
checkpoints, records step traces, and exports confusion/action/attack-type
diagnostics. Test episode seeds match Phase 4; validation seeds match Phase 3.

Run from repository root:
    python -m experiments.phase5_error_policy_analysis
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from agents.factory import load_agent
from environment.factory import make_dataset_env
from evaluation.metrics import run_episode, summarize

TRAINING_SEEDS = (42, 123, 2026, 3407, 5678)
SPLIT_SEEDS = {
    "val": (1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009),
    "test": (2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009),
}
ACTION_NAMES = ("allow", "rate_limit", "block", "challenge", "throttle")


def ratio(num, den):
    return float(num / den) if den > 0 else float("nan")


def classification(tp, fp, fn, tn):
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)
          if math.isfinite(precision) and math.isfinite(recall)
          and precision + recall > 0 else float("nan"))
    return {
        "tp_malicious_blocked": tp, "fp_legitimate_blocked": fp,
        "fn_malicious_passed": fn, "tn_legitimate_served": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "false_positive_rate": ratio(fp, fp + tn),
        "legit_acceptance": ratio(tn, tn + fp),
    }


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed/iot_sfc_v8")
    parser.add_argument("--checkpoint-root", default="results/real_data/phase3_multiseed/dueling_dqn")
    parser.add_argument("--output", default="results/real_data/phase5_diagnostics")
    parser.add_argument("--episode-length", type=int, default=32)
    args = parser.parse_args()

    if args.episode_length != 32:
        raise SystemExit("Episode length is locked at 32 to match Phases 2-4.")
    processed = Path(args.processed)
    if not (processed / "windows.parquet").is_file():
        raise SystemExit(f"Processed dataset not found: {processed / 'windows.parquet'}")

    checkpoints = {}
    for seed in TRAINING_SEEDS:
        path = Path(args.checkpoint_root) / f"seed_{seed}" / "best.pt"
        if not path.is_file():
            raise SystemExit(f"Missing Phase 3 checkpoint: {path}")
        checkpoints[seed] = path

    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    episode_rows, split_model_rows, trace_rows, attack_rows = [], [], [], []

    protocol = {
        "phase": 5,
        "purpose": "diagnostic error analysis and policy behaviour analysis",
        "algorithm": "dueling_dqn",
        "training_seeds": list(TRAINING_SEEDS),
        "evaluation_episode_seeds": {k: list(v) for k, v in SPLIT_SEEDS.items()},
        "validation_seed_source": "Phase 3 protocol",
        "test_seed_source": "Phase 4 protocol",
        "mode": "mixed",
        "reward": "security_fp",
        "episode_length": 32,
        "training_or_tuning_performed": False,
        "checkpoint_selection_performed": False,
        "test_used_only_for_diagnostic_evaluation": True,
        "interpretation_caveat": (
            "Action effects and mitigation outcomes are counterfactual simulator assumptions, "
            "not measured real-world mitigation outcomes. Mixed traffic combines recorded "
            "benign and malicious components in a simulated overlay."
        ),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    for split, seeds in SPLIT_SEEDS.items():
        for train_seed, checkpoint in checkpoints.items():
            print(f"Analysing split={split}, training_seed={train_seed}", flush=True)
            agent = load_agent(str(checkpoint))
            env = make_dataset_env(
                processed_dir=str(processed), split=split, mode="mixed",
                reward="security_fp", episode_length=args.episode_length,
            )
            episodes = []
            for episode_seed in seeds:
                result = run_episode(env, agent, episode_seed, greedy=True, record_steps=True)
                episodes.append(result)
                cm = classification(result["tp"], result["fp"], result["fn"], result["tn"])
                episode_rows.append({
                    "split": split, "training_seed": train_seed,
                    "episode_seed": episode_seed, **cm,
                    "reward": result["reward"], "latency_total_ms": result["latency"],
                    "cpu_total": result["cpu"], "steps": result["steps"],
                    "collapsed": result["collapsed"], "inference_ms": result["infer_ms"],
                    **{f"action_{name}": float(result["actions"][i] / max(result["actions"].sum(), 1))
                       for i, name in enumerate(ACTION_NAMES)},
                })

                by_attack = {}
                for step in result["trace"]:
                    atype = str(step["attack_type"] or "unknown")
                    group = by_attack.setdefault(atype, {
                        "tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0,
                        "windows": 0, "actions": np.zeros(len(ACTION_NAMES)),
                    })
                    group["windows"] += 1
                    group["actions"][int(step["action"])] += 1
                    group["tp"] += float(step["mal_blocked"])
                    group["fn"] += float(step["mal_offered"] - step["mal_blocked"])
                    group["fp"] += float(step["legit_blocked"])
                    group["tn"] += max(float(step["legit_offered"]) - float(step["legit_blocked"]), 0.0)
                    trace_rows.append({
                        "split": split, "training_seed": train_seed,
                        "episode_seed": episode_seed, **step,
                        "reward_components_json": json.dumps(step["reward_components"], sort_keys=True),
                        "obs_json": json.dumps(step["obs"]),
                        "next_obs_json": json.dumps(step["next_obs"]),
                        "q_values_json": json.dumps(step["q_values"]),
                    })
                for atype, group in by_attack.items():
                    metrics = classification(group["tp"], group["fp"], group["fn"], group["tn"])
                    attack_rows.append({
                        "split": split, "training_seed": train_seed,
                        "episode_seed": episode_seed, "attack_type": atype,
                        "windows": group["windows"], **metrics,
                        **{f"action_{name}": int(group["actions"][i])
                           for i, name in enumerate(ACTION_NAMES)},
                    })

            aggregate = summarize(episodes)
            split_model_rows.append({
                "split": split, "training_seed": train_seed, **aggregate,
            })
            print(
                f"Completed split={split}, seed={train_seed}: "
                f"F1={aggregate['f1']:.4f}, "
                f"FPR={aggregate['false_positive_rate']:.4f}",
                flush=True,
            )

    write_csv(output / "per_episode_metrics.csv", episode_rows)
    write_csv(output / "per_seed_split_summary.csv", split_model_rows)
    write_csv(output / "step_action_trace.csv", trace_rows)
    write_csv(output / "attack_type_diagnostics.csv", attack_rows)

    # Aggregate confusion counts across episodes for each split and training seed.
    pooled_rows = []
    for split in SPLIT_SEEDS:
        for train_seed in TRAINING_SEEDS:
            selected = [r for r in episode_rows
                        if r["split"] == split and r["training_seed"] == train_seed]
            totals = {k: sum(float(r[k]) for r in selected) for k in (
                "tp_malicious_blocked", "fp_legitimate_blocked",
                "fn_malicious_passed", "tn_legitimate_served")}
            pooled_rows.append({
                "split": split, "training_seed": train_seed,
                **classification(
                    totals["tp_malicious_blocked"], totals["fp_legitimate_blocked"],
                    totals["fn_malicious_passed"], totals["tn_legitimate_served"]),
            })
    write_csv(output / "pooled_confusion_by_seed.csv", pooled_rows)

    print("\nPHASE 5 DIAGNOSTIC ANALYSIS COMPLETE", flush=True)
    print(f"Outputs: {output}", flush=True)
    print("No training, tuning, or checkpoint selection was performed.", flush=True)


if __name__ == "__main__":
    main()
