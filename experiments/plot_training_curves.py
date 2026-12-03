"""Plot Phase 3 training and validation learning curves from saved histories.

Run from the repository root:
    python experiments/plot_training_curves.py

Outputs (PNG + PDF, plus aggregated CSVs):
    results/figures/training_curves/
        training_return_mean_sd.*
        training_return_smoothed_mean_sd.*
        validation_reward_mean_sd.*
        exploration_decay_mean_sd.*
        training_validation_dueling_dqn.*
        aggregated_training_curves.csv
        aggregated_validation_curves.csv

The script reads the 30 existing Phase 3 histories (6 algorithms x 5 seeds).
It does not train agents, alter checkpoints, or access the held-out test split.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORY_ROOT = ROOT / "results/real_data/phase3_multiseed"
OUT = ROOT / "results/figures/training_curves"
ALGORITHMS = {
    "q_learning": "Q-Learning",
    "sarsa": "SARSA",
    "dqn": "DQN",
    "double_dqn": "Double DQN",
    "dueling_dqn": "Dueling DQN",
    "double_dqn_per": "Double DQN + PER",
}
SEEDS = (42,  123,  2026,  3407,  5678)


def load_histories():
    records = []
    missing = []
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            path = HISTORY_ROOT / algorithm / f"seed_{seed}" / "training_history.json"
            if not path.is_file():
                missing.append(str(path.relative_to(ROOT)))
                continue
            with path.open("r", encoding="utf-8") as handle:
                history = json.load(handle)
            if not isinstance(history, list) or not history:
                raise ValueError(f"Expected a non-empty list of episode records: {path}")
            for row in history:
                records.append({
                    "algorithm": algorithm,
                    "seed": seed,
                    "episode": int(row["episode"]),
                    "reward": row.get("reward"),
                    "reward_ma": row.get("reward_ma"),
                    "val_reward": row.get("val_reward"),
                    "exploration": row.get("exploration"),
                })
    if missing:
        raise FileNotFoundError("Missing expected training histories:\n" + "\n".join(missing))
    frame = pd.DataFrame(records)
    if frame.empty:
        raise RuntimeError("No training history records were loaded.")
    return frame


def aggregate(frame, metric):
    grouped = (
        frame.dropna(subset=[metric])
        .groupby(["algorithm", "episode"])[metric]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )
    grouped["sd"] = grouped["sd"].fillna(0.0)
    return grouped


def plot_metric(summary, metric, ylabel, title, filename, validation=False):
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    # Exploration schedules can be identical across algorithms. Distinct line
    # patterns and sparse markers make coincident series identifiable without
    # modifying the underlying logged epsilon values.
    exploration_styles = {
        "q_learning": ("-", "o"),
        "sarsa": ("--", "s"),
        "dqn": ("-.", "^"),
        "double_dqn": (":", "D"),
        "dueling_dqn": ((0, (5, 1)), "v"),
        "double_dqn_per": ((0, (3, 1, 1, 1)), "P"),
    }
    for index, (algorithm, label) in enumerate(ALGORITHMS.items()):
        subset = summary[summary["algorithm"] == algorithm].sort_values("episode")
        if subset.empty:
            continue
        x = subset["episode"].to_numpy()
        mean = subset["mean"].to_numpy()
        sd = subset["sd"].to_numpy()
        line_style, marker = exploration_styles.get(algorithm, ("-", None)) if metric == "exploration" else ("-", None)
        marker_every = max(1, len(x) // 12) if metric == "exploration" else None
        ax.plot(
            x, mean, linewidth=1.8, label=label,
            linestyle=line_style, marker=marker, markevery=marker_every,
            markersize=4, markerfacecolor="white", markeredgewidth=0.9,
            zorder=len(ALGORITHMS) - index,
        )
        if metric != "exploration":
            ax.fill_between(x, mean - sd, mean + sd, alpha=0.13)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, frameon=False)
    if validation:
        ax.set_xticks(sorted(summary["episode"].unique()))
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{filename}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dueling_train_validation(frame):
    subset = frame[frame["algorithm"] == "dueling_dqn"]
    train = aggregate(subset, "reward")
    val = aggregate(subset, "val_reward")
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    x = train["episode"].to_numpy()
    y = train["mean"].to_numpy()
    sd = train["sd"].to_numpy()
    ax.plot(x, y, label="Training episodic return", linewidth=1.7, alpha=0.65)
    ax.fill_between(x, y - sd, y + sd, alpha=0.12)
    smooth = aggregate(subset, "reward_ma")
    sx, sy, ssd = smooth["episode"].to_numpy(), smooth["mean"].to_numpy(), smooth["sd"].to_numpy()
    ax.plot(sx, sy, label="Training moving average", linewidth=2.2)
    ax.fill_between(sx, sy - ssd, sy + ssd, alpha=0.12)
    vx, vy, vsd = val["episode"].to_numpy(), val["mean"].to_numpy(), val["sd"].to_numpy()
    ax.errorbar(vx, vy, yerr=vsd, fmt="o-", capsize=3, linewidth=1.8,
                label="Validation reward (every 10 episodes)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode return")
    ax.set_title("Dueling DQN: training and validation (5 independent seeds)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"training_validation_dueling_dqn.{suffix}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_histories()

    for metric, label, title, filename, is_val in (
        ("reward", "Mean episodic training return", "Training return by episode (mean ± SD, 5 seeds)",
         "training_return_mean_sd", False),
        ("reward_ma", "Moving-average training return", "Smoothed training return by episode (mean ± SD, 5 seeds)",
         "training_return_smoothed_mean_sd", False),
        ("val_reward", "Validation episode return", "Validation reward by checkpoint episode (mean ± SD, 5 seeds)",
         "validation_reward_mean_sd", True),
        ("exploration", "Exploration rate", "Exploration decay during training (mean ± SD, 5 seeds)",
         "exploration_decay_mean_sd", False),
    ):
        summary = aggregate(frame, metric)
        summary.to_csv(OUT / f"{filename}.csv", index=False)
        if not summary.empty:
            plot_metric(summary, metric, label, title, filename, validation=is_val)

    train_summary = aggregate(frame, "reward")
    smooth_summary = aggregate(frame, "reward_ma")
    val_summary = aggregate(frame, "val_reward")
    train_summary.to_csv(OUT / "aggregated_training_curves.csv", index=False)
    smooth_summary.to_csv(OUT / "aggregated_smoothed_training_curves.csv", index=False)
    val_summary.to_csv(OUT / "aggregated_validation_curves.csv", index=False)
    plot_dueling_train_validation(frame)

    print(f"Loaded {len(frame)} episode records across "
          f"{frame['algorithm'].nunique()} algorithms and {frame['seed'].nunique()} seeds.")
    print(f"Validation observations: {len(frame.dropna(subset=['val_reward']))}")
    print(f"Saved PNG/PDF figures and CSV data to: {OUT.relative_to(ROOT)}")
    print("No held-out test episodes were evaluated or plotted across training episodes.")


if __name__ == "__main__":
    main()
