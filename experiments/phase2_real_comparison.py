"""Run a controlled Phase 2 comparison on processed IoT-SFC v8 windows.

This pilot deliberately matches the completed Double DQN + PER run:
  * 200 episodes x 32 steps, mixed dataset windows, security_fp reward
  * one training seed (42), 5 validation episodes every 10 episodes
  * common greedy validation evaluation seeds 1000-1009
  * no test split access

The already-trained Double DQN + PER checkpoint is reused; it is not retrained.
Other Phase 2 agents are trained from fresh initialization. This is a one-training-
seed pilot, not a multi-seed statistical comparison.

Run from the repository root:
    python -m experiments.phase2_real_comparison
    python -m experiments.phase2_real_comparison --seed 42 --episodes 200
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from agents.factory import build_agent, load_agent
from agents.trainer import train
from environment.factory import make_dataset_env
from evaluation.metrics import evaluate

ALGORITHMS = (
    "q_learning",
    "sarsa",
    "dqn",
    "double_dqn",
    "double_dqn_per",
    "dueling_dqn",
)
BASELINES = ("random", "always_allow", "always_block", "rule_based")
METRICS = (
    "mean_episode_reward",
    "precision",
    "recall",
    "f1",
    "false_positive_rate",
    "legit_acceptance",
    "mean_latency_ms",
    "mean_cpu",
    "collapse_rate",
    "inference_ms",
    "action_allow",
    "action_rate_limit",
    "action_block",
    "action_challenge",
    "action_throttle",
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", default="data/processed/iot_sfc_v8")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--episode-length", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seeds", default="1000,1001,1002,1003,1004,1005,1006,1007,1008,1009")
    p.add_argument("--per-checkpoint", default="results/real_data/ddqn_per_200ep/best.pt")
    p.add_argument("--output", default="results/real_data/phase2_comparison")
    return p.parse_args()


def make_env(processed: str, split: str, length: int):
    return make_dataset_env(
        processed_dir=processed,
        split=split,
        mode="mixed",
        reward="security_fp",
        episode_length=length,
    )


def agent_kwargs(name: str, episodes: int, length: int):
    decay = max(1, int(0.8 * episodes * length))
    if name in ("dqn", "double_dqn", "double_dqn_per", "dueling_dqn"):
        return {
            "batch_size": 64,
            "buffer_capacity": 10_000,
            "learning_starts": 256,
            "target_update_every": 250,
            "explore_decay_steps": decay,
        }
    return {
        "lr": 0.1,
        "gamma": 0.95,
        "explore_decay_steps": decay,
        "bins": 4,
    }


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


def write_summary(rows, out: Path):
    fields = ["policy", "training_seed", *METRICS]
    with (out / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})

    grouped = {}
    for row in rows:
        grouped.setdefault(row["policy"], []).append(row)
    summary = {}
    for policy, values in grouped.items():
        summary[policy] = {
            metric: {
                "mean": float(np.nanmean([v[metric] for v in values
                                          if v.get(metric) is not None])),
                "sd": (float(np.nanstd([v[metric] for v in values
                                         if v.get(metric) is not None], ddof=1))
                       if len([v for v in values if v.get(metric) is not None]) > 1
                       else 0.0),
                "n": len([v for v in values if v.get(metric) is not None]),
            }
            for metric in METRICS
        }
    (out / "comparison_summary.json").write_text(
        json.dumps(json_safe(summary), indent=2) + "\n"
    )


def main():
    args = parse_args()
    if args.seed != 42:
        raise SystemExit("--seed must be 42 to match the existing Double DQN + PER checkpoint")
    if args.episodes < 200:
        raise SystemExit("--episodes must be at least 200 to match the completed PER pilot")
    if args.episode_length != 32:
        raise SystemExit("--episode-length must be 32 to preserve the shared pilot protocol")

    processed = str(Path(args.processed))
    if not (Path(processed) / "windows.parquet").is_file():
        raise SystemExit(f"Processed dataset not found: {Path(processed) / 'windows.parquet'}")
    per_path = Path(args.per_checkpoint)
    if not per_path.is_file():
        raise SystemExit(f"Existing Double DQN + PER checkpoint not found: {per_path}")

    eval_seeds = [int(x.strip()) for x in args.eval_seeds.split(",") if x.strip()]
    if not eval_seeds:
        raise SystemExit("Provide at least one --eval-seeds value")

    torch.set_num_threads(1)
    np.random.seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    protocol = {
        "dataset": "processed IoT-SFC v8 windows",
        "training_split": "train",
        "validation_split": "val",
        "test_split_used": False,
        "dataset_mode": "mixed",
        "reward": "security_fp",
        "episodes": args.episodes,
        "episode_length": args.episode_length,
        "training_seed": args.seed,
        "validation_model_selection_seeds": list(range(10000, 10005)),
        "final_validation_evaluation_seeds": eval_seeds,
        "checkpoint_selection": "best validation mean episode reward",
        "existing_double_dqn_per_checkpoint": str(per_path),
        "algorithms": list(ALGORITHMS),
        "baselines": list(BASELINES),
        "note": "One training seed; pilot comparison only. No test split access.",
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    rows = []
    eval_factory = lambda: make_env(processed, "val", args.episode_length)

    # Evaluate the already-trained PER model using the exact shared evaluation seeds.
    print("Evaluating existing Double DQN + PER checkpoint...", flush=True)
    per_agent = load_agent(str(per_path))
    per_result = evaluate(per_agent, eval_factory, eval_seeds, greedy=True)
    rows.append({"policy": "double_dqn_per", "training_seed": 42, **per_result})

    # Train the remaining algorithms from fresh initialization.
    for name in ALGORITHMS:
        if name == "double_dqn_per":
            continue
        print(f"\nTraining {name} from fresh initialization (seed={args.seed})", flush=True)
        run_dir = out / name / f"seed_{args.seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        train_env = make_env(processed, "train", args.episode_length)
        agent = build_agent(
            name,
            train_env,
            seed=args.seed,
            **agent_kwargs(name, args.episodes, args.episode_length),
        )
        best_path = run_dir / ("best.pt" if name in (
            "dqn", "double_dqn", "dueling_dqn"
        ) else "best.pkl")
        last_path = run_dir / ("last.pt" if best_path.suffix == ".pt" else "last.pkl")
        history_path = run_dir / "training_history.json"
        config = {
            "algorithm": name,
            "initialization": "fresh_random_initialization",
            "training_seed": args.seed,
            "episodes": args.episodes,
            "episode_length": args.episode_length,
            "training_split": "train",
            "validation_split": "val",
            "mode": "mixed",
            "reward": "security_fp",
            "evaluation_seeds": eval_seeds,
            "hyperparameters": agent_kwargs(name, args.episodes, args.episode_length),
            "test_split_used": False,
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

        def progress(rec):
            if rec["episode"] % 10 == 0:
                print(
                    f"{name} episode {rec['episode']:>3}/{args.episodes} "
                    f"train={rec['reward']:.3f} val={rec.get('val_reward', float('nan')):.3f}",
                    flush=True,
                )

        started = time.time()
        history = train(
            agent,
            train_env,
            episodes=args.episodes,
            seed=args.seed,
            callback=progress,
            eval_env_factory=eval_factory,
            eval_every=10,
            eval_episodes=5,
            best_path=str(best_path),
            checkpoint_path=str(run_dir / ("checkpoint.pt" if best_path.suffix == ".pt"
                                           else "checkpoint.pkl")),
            checkpoint_every=20,
        )
        agent.save(last_path)
        history_path.write_text(json.dumps(json_safe(history), indent=2) + "\n")
        if not best_path.is_file():
            raise RuntimeError(f"{name}: no best validation checkpoint was saved")
        selected = load_agent(str(best_path))
        result = evaluate(selected, eval_factory, eval_seeds, greedy=True)
        row = {
            "policy": name,
            "training_seed": args.seed,
            "training_seconds": round(time.time() - started, 3),
            **result,
        }
        rows.append(row)
        print(f"Completed {name}: F1={result['f1']:.4f}, "
              f"FPR={result['false_positive_rate']:.4f}, "
              f"reward={result['mean_episode_reward']:.4f}", flush=True)

    # Reference policies on exactly the same validation episodes.
    for name in BASELINES:
        env = eval_factory()
        baseline = build_agent(name, env, seed=args.seed)
        result = evaluate(baseline, eval_factory, eval_seeds, greedy=True)
        rows.append({"policy": name, "training_seed": None, **result})

    (out / "comparison_results.json").write_text(
        json.dumps(json_safe(rows), indent=2) + "\n"
    )
    write_summary(rows, out)
    print("\nPHASE 2 REAL-DATA PILOT COMPLETE", flush=True)
    print(f"Results: {out / 'comparison_results.json'}", flush=True)
    print(f"CSV: {out / 'comparison.csv'}", flush=True)
    print(f"Summary: {out / 'comparison_summary.json'}", flush=True)
    print("Validation split only; no test-split evaluation was performed.", flush=True)


if __name__ == "__main__":
    main()
