"""Phase 3: multi-seed robustness evaluation for the real-data RL comparison.

Trains every selected algorithm from fresh initialization for each independent
training seed. Uses train for learning and validation for checkpoint selection
and final evaluation. The test split is never opened.

Run from the repository root:
    python -m experiments.phase3_multiseed_robustness
    python -m experiments.phase3_multiseed_robustness --seeds 42,123,2026,3407,5678
    python -m experiments.phase3_multiseed_robustness --algorithms double_dqn_per,dueling_dqn

This is intentionally a new multi-seed experiment: even Double DQN + PER is
retrained from scratch for every seed, rather than reusing the Phase 2 checkpoint.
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
    "dueling_dqn",
    "double_dqn_per",
)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed/iot_sfc_v8")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--episode-length", type=int, default=32)
    parser.add_argument("--seeds", default="42,123,2026,3407,5678")
    parser.add_argument("--eval-seeds", default="1000,1001,1002,1003,1004,1005,1006,1007,1008,1009")
    parser.add_argument("--algorithms", default=",".join(ALGORITHMS))
    parser.add_argument("--output", default="results/real_data/phase3_multiseed")
    return parser.parse_args()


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


def safe(value):
    if isinstance(value, dict):
        return {str(key): safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def aggregate(rows):
    summary = {}
    for algorithm in sorted({row["policy"] for row in rows}):
        selected = [row for row in rows if row["policy"] == algorithm]
        summary[algorithm] = {}
        for metric in METRICS:
            values = np.asarray(
                [row[metric] for row in selected if row.get(metric) is not None],
                dtype=float,
            )
            values = values[np.isfinite(values)]
            summary[algorithm][metric] = {
                "mean": float(values.mean()) if len(values) else None,
                "sd": float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) == 1 else None),
                "n": int(len(values)),
            }
    return summary


def main():
    args = parse_args()
    if args.episodes < 200:
        raise SystemExit("--episodes must be at least 200 to match the Phase 2 pilot")
    if args.episode_length != 32:
        raise SystemExit("--episode-length must be 32 to preserve the Phase 2 protocol")

    processed = Path(args.processed)
    if not (processed / "windows.parquet").is_file():
        raise SystemExit(f"Processed dataset not found: {processed / 'windows.parquet'}")

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    eval_seeds = [int(value.strip()) for value in args.eval_seeds.split(",") if value.strip()]
    algorithms = [value.strip() for value in args.algorithms.split(",") if value.strip()]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise SystemExit("Use at least 3 unique training seeds for a robustness study")
    if not eval_seeds or len(set(eval_seeds)) != len(eval_seeds):
        raise SystemExit("Provide unique validation evaluation seeds")
    unknown = sorted(set(algorithms) - set(ALGORITHMS))
    if unknown or not algorithms:
        raise SystemExit(f"Unknown or empty algorithm selection: {unknown}")

    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    eval_factory = lambda: make_env(str(processed), "val", args.episode_length)

    protocol = {
        "phase": 3,
        "purpose": "multi-seed robustness evaluation",
        "dataset": "processed IoT-SFC v8 windows",
        "training_split": "train",
        "validation_split": "val",
        "test_split_used": False,
        "dataset_mode": "mixed",
        "reward": "security_fp",
        "episodes_per_run": args.episodes,
        "episode_length": args.episode_length,
        "training_seeds": seeds,
        "validation_evaluation_seeds": eval_seeds,
        "algorithms": algorithms,
        "initialization": "fresh_random_initialization_for_every_algorithm_and_seed",
        "checkpoint_selection": "best validation mean episode reward during training",
        "evaluation": "greedy policy on the same fixed validation seeds for every run",
        "hyperparameters": "matched to Phase 2 phase2_real_comparison.py",
        "test_split_used": False,
        "caveat": "Validation-only robustness study; do not describe as held-out test performance.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    rows = []
    total_runs = len(algorithms) * len(seeds)
    run_index = 0
    for algorithm in algorithms:
        for seed in seeds:
            run_index += 1
            run_dir = output / algorithm / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            best_path = run_dir / ("best.pkl" if algorithm in ("q_learning", "sarsa") else "best.pt")
            last_path = run_dir / ("last.pkl" if best_path.suffix == ".pkl" else "last.pt")
            checkpoint_path = run_dir / ("checkpoint.pkl" if best_path.suffix == ".pkl" else "checkpoint.pt")
            history_path = run_dir / "training_history.json"
            config = {
                "algorithm": algorithm,
                "training_seed": seed,
                "episodes": args.episodes,
                "episode_length": args.episode_length,
                "training_split": "train",
                "validation_split": "val",
                "mode": "mixed",
                "reward": "security_fp",
                "validation_evaluation_seeds": eval_seeds,
                "hyperparameters": agent_kwargs(algorithm, args.episodes, args.episode_length),
                "fresh_initialization": True,
                "test_split_used": False,
            }
            (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

            print(
                f"\n[{run_index}/{total_runs}] Training {algorithm}, seed={seed}",
                flush=True,
            )
            train_env = make_env(str(processed), "train", args.episode_length)
            agent = build_agent(
                algorithm,
                train_env,
                seed=seed,
                **agent_kwargs(algorithm, args.episodes, args.episode_length),
            )

            def progress(record):
                if record["episode"] % 20 == 0:
                    validation_reward = record.get("val_reward")
                    val_text = "n/a" if validation_reward is None else f"{validation_reward:.3f}"
                    print(
                        f"{algorithm} seed={seed} episode={record['episode']}/{args.episodes} "
                        f"train={record['reward']:.3f} val={val_text}",
                        flush=True,
                    )

            started = time.time()
            history = train(
                agent,
                train_env,
                episodes=args.episodes,
                seed=seed,
                callback=progress,
                eval_env_factory=eval_factory,
                eval_every=10,
                eval_episodes=5,
                best_path=str(best_path),
                checkpoint_path=str(checkpoint_path),
                checkpoint_every=20,
            )
            agent.save(last_path)
            history_path.write_text(json.dumps(safe(history), indent=2) + "\n")
            if not best_path.is_file():
                raise RuntimeError(f"No best validation checkpoint was saved: {best_path}")

            selected_agent = load_agent(str(best_path))
            result = evaluate(selected_agent, eval_factory, eval_seeds, greedy=True)
            row = {
                "policy": algorithm,
                "training_seed": seed,
                "training_seconds": round(time.time() - started, 3),
                **result,
            }
            rows.append(row)
            (output / "per_run_results.json").write_text(json.dumps(safe(rows), indent=2) + "\n")
            print(
                f"Completed {algorithm} seed={seed}: "
                f"F1={result['f1']:.4f}, "
                f"FPR={result['false_positive_rate']:.4f}, "
                f"reward={result['mean_episode_reward']:.4f}",
                flush=True,
            )

    fields = ["policy", "training_seed", "training_seconds", *METRICS]
    with (output / "per_seed_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fields} for row in rows)

    summary = aggregate(rows)
    (output / "mean_std_summary.json").write_text(json.dumps(safe(summary), indent=2) + "\n")
    summary_fields = ["policy"] + [
        name for metric in METRICS for name in (f"{metric}_mean", f"{metric}_sd", f"{metric}_n")
    ]
    with (output / "mean_std_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for algorithm, metrics in summary.items():
            record = {"policy": algorithm}
            for metric, stats in metrics.items():
                record[f"{metric}_mean"] = stats["mean"]
                record[f"{metric}_sd"] = stats["sd"]
                record[f"{metric}_n"] = stats["n"]
            writer.writerow(record)

    print("\nPHASE 3 MULTI-SEED ROBUSTNESS RUN COMPLETE", flush=True)
    print(f"Per-seed results: {output / 'per_seed_results.csv'}", flush=True)
    print(f"Mean +/- SD: {output / 'mean_std_summary.csv'}", flush=True)
    print("Validation split only; the test split was not accessed.", flush=True)


if __name__ == "__main__":
    main()
