"""Reproducible 200-episode Double DQN + PER training run on processed IoT-SFC v8 windows.

Run from the repository root:
    python -m experiments.train_real_ddqn_per_pilot

This is a 200-episode training run (default 200 x 32 = 6,400 training
environment steps), not the full Phase 4 protocol. It uses train windows for learning and validation windows
for periodic model selection. The test split is never opened.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from agents.factory import build_agent
from agents.trainer import train
from environment.factory import make_dataset_env


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", default="data/processed/iot_sfc_v8")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--episode-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/real_data/ddqn_per_200ep")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.episodes < 200:
        raise SystemExit("--episodes must be at least 200")
    if args.episode_length < 1:
        raise SystemExit("--episode-length must be positive")

    processed = Path(args.processed)
    if not (processed / "windows.parquet").is_file():
        raise SystemExit(
            f"Processed dataset not found: {processed / 'windows.parquet'}"
        )

    torch.set_num_threads(1)
    np.random.seed(args.seed)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    best_path = output / "best.pt"
    periodic_path = output / "checkpoint.pt"
    final_path = output / "last.pt"
    history_path = output / "training_history.json"
    config_path = output / "experiment_config.json"

    def make_env(split: str):
        return make_dataset_env(
            processed_dir=str(processed),
            split=split,
            mode="mixed",
            reward="security_fp",
            episode_length=args.episode_length,
        )

    train_env = make_env("train")
    agent = build_agent(
        "double_dqn_per",
        train_env,
        seed=args.seed,
        batch_size=64,
        buffer_capacity=10_000,
        learning_starts=256,
        target_update_every=250,
        explore_decay_steps=max(1, int(0.8 * args.episodes * args.episode_length)),
    )

    config = {
        "agent": "double_dqn_per",
        "initialization": "fresh_random_weights",
        "seed": args.seed,
        "processed_dir": str(processed),
        "training_split": "train",
        "validation_split": "val",
        "mode": "mixed",
        "reward": "security_fp",
        "episodes": args.episodes,
        "episode_length": args.episode_length,
        "maximum_training_env_steps": args.episodes * args.episode_length,
        "validation_every_episodes": 10,
        "validation_episodes": 5,
        "validation_seeds": list(range(10_000, 10_005)),
        "test_split_used": False,
        "dqn_config": {
            "batch_size": 64,
            "buffer_capacity": 10_000,
            "learning_starts": 256,
            "target_update_every": 250,
            "explore_decay_steps": max(
                1, int(0.8 * args.episodes * args.episode_length)
            ),
            "replay": "prioritized",
            "double_q_learning": True,
        },
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    def progress(record):
        if record["episode"] % 10 == 0:
            val_text = (
                f"{record['val_reward']:.3f}"
                if record.get("val_reward") is not None
                else "not-run"
            )
            loss_text = (
                f"{record['loss']:.5f}"
                if record.get("loss") is not None
                else "not-started"
            )
            print(
                f"Episode {record['episode']:>3}/{args.episodes} | "
                f"train_reward={record['reward']:.3f} | "
                f"train_ma={record['reward_ma']:.3f} | "
                f"val_reward={val_text} | loss={loss_text} | "
                f"epsilon={record['exploration']:.3f}",
                flush=True,
            )

    started = time.time()
    print("Starting fresh Double DQN + PER training (minimum 200 episodes)", flush=True)
    print(f"Training steps (maximum): {args.episodes * args.episode_length}", flush=True)
    print(f"Output directory: {output}", flush=True)

    history = train(
        agent,
        train_env,
        episodes=args.episodes,
        seed=args.seed,
        callback=progress,
        eval_env_factory=lambda: make_env("val"),
        eval_every=10,
        eval_episodes=5,
        best_path=str(best_path),
        checkpoint_path=str(periodic_path),
        checkpoint_every=20,
    )

    agent.save(final_path)
    history_path.write_text(
        json.dumps(history, indent=2, allow_nan=True) + "\n"
    )

    summary = {
        "completed_episodes": len(history),
        "environment_steps": int(agent.env_steps),
        "gradient_steps": int(agent.grad_steps),
        "elapsed_seconds": round(time.time() - started, 2),
        "last_10_mean_training_reward": (
            float(np.mean([row["reward"] for row in history[-10:]]))
            if history else None
        ),
        "last_validation_reward": next(
            (row["val_reward"] for row in reversed(history)
             if row.get("val_reward") is not None),
            None,
        ),
        "best_checkpoint_saved": best_path.is_file(),
        "final_checkpoint": str(final_path),
        "history_file": str(history_path),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True) + "\n"
    )

    print("\nTRAINING FINISHED", flush=True)
    print(json.dumps(summary, indent=2, allow_nan=True), flush=True)
    print("\nNo test-split evaluation was performed.", flush=True)


if __name__ == "__main__":
    main()
