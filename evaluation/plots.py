"""Plots drawn from real experiment JSON (never from hard-coded numbers).

Colour: first five slots of the validated categorical palette (checked with the dataviz validator for
both themes). Colour follows the strategy, so a strategy keeps its colour in every chart; dash patterns
are a secondary encoding (light-mode contrast of some slots is below 3:1).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

STRATEGY_ORDER = ["static", "continued", "recent_replay", "per", "adaptive_exploration"]
LABELS = {"static": "Static (frozen)", "continued": "Continued training", "recent_replay": "Recent-experience replay",
          "per": "Prioritized replay (PER)", "adaptive_exploration": "Adaptive exploration"}
TICKS = {"static": "Static", "continued": "Continued", "recent_replay": "Recent\nreplay", "per": "PER",
         "adaptive_exploration": "Adaptive\nexploration"}
LEVEL = 0.7
DASHES = {"static": (0, (1, 2)), "continued": "-", "recent_replay": (0, (6, 2)), "per": (0, (3, 1.5, 1, 1.5)),
          "adaptive_exploration": (0, (8, 2, 2, 2))}
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]),
    "dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#2e2e2e",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]),
}


def load_runs(paths: Sequence[str | Path]) -> List[dict]:
    seeds: List[dict] = []
    for p in paths:
        seeds += json.loads(Path(p).read_text())["seeds"]
    if not seeds:
        raise ValueError("no seeds found in the given result files")
    return seeds


def _color(theme: dict, strat: str) -> str:
    return theme["series"][STRATEGY_ORDER.index(strat)]


def plot_adaptation(paths: Sequence[str | Path], out: str | Path, theme_name: str = "light", title_suffix: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from adaptive.adaptation_evaluation import adaptation_metrics

    th = THEMES[theme_name]
    seeds = load_runs(paths)
    for sd in seeds:                       # recompute from stored curves so every field is present
        for run in sd["runs"].values():
            run["metrics"] = adaptation_metrics(run["episodes"], run["score"], sd["pre_score"], levels=(0.5, LEVEL))
    strategies = [s for s in STRATEGY_ORDER if s in seeds[0]["runs"]]
    n = len(seeds)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": th["text"],
                         "axes.labelcolor": th["muted"], "xtick.color": th["muted"], "ytick.color": th["muted"]})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.7, 1, 1]}, dpi=200)
    fig.patch.set_facecolor(th["surface"])
    for ax in axes:
        ax.set_facecolor(th["surface"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(th["grid"])
        ax.grid(axis="y", color=th["grid"], linewidth=0.8)
        ax.set_axisbelow(True)

    # ---- (1) learning curves: mean +- sd over seeds
    ax = axes[0]
    for s in strategies:
        x = np.array(seeds[0]["runs"][s]["episodes"])
        Y = np.array([sd["runs"][s]["score"] for sd in seeds])
        m, sdv = Y.mean(0), Y.std(0, ddof=1) if n > 1 else np.zeros_like(Y.mean(0))
        c = _color(th, s)
        ax.fill_between(x, m - sdv, m + sdv, color=c, alpha=0.12, linewidth=0)
        ax.plot(x, m, color=c, linewidth=2, linestyle=DASHES[s], label=LABELS[s])
    pre = float(np.mean([sd["pre_score"] for sd in seeds]))
    ax.axhline(pre, color=th["muted"], linewidth=1, linestyle=(0, (1, 3)))
    ax.text(x[-1], pre, " pre-shift level", va="bottom", ha="right", color=th["muted"], fontsize=8.5)
    ax.set_xlabel("episodes of training after the shift")
    ax.set_ylabel("normalized greedy score (0 = random, 1 = oracle)")
    ax.set_title(f"Recovery after the traffic shift (mean ± sd, {n} seeds){title_suffix}", loc="left", color=th["text"], fontsize=11)
    handles = [Line2D([0], [0], color=_color(th, s), linewidth=2, linestyle=DASHES[s]) for s in strategies]
    ax.legend(handles, [LABELS[s] for s in strategies], frameon=False, loc="lower right", fontsize=8.5, labelcolor=th["text"])

    # ---- (2) AUC per seed
    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, s in enumerate(strategies):
        v = np.array([sd["runs"][s]["metrics"]["auc"] for sd in seeds])
        c = _color(th, s)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=46, color=c, edgecolor=th["surface"], linewidth=1.5, zorder=3)
        ax.hlines(v.mean(), i - 0.28, i + 0.28, color=th["text"], linewidth=2, zorder=4)
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([TICKS[s] for s in strategies], fontsize=8.5)
    ax.set_ylabel("mean normalized score over post-shift window")
    ax.set_title("Area under the recovery curve", loc="left", color=th["text"], fontsize=11)
    ax.text(0.99, 0.02, "dots = seeds, bar = mean", transform=ax.transAxes, ha="right", color=th["muted"], fontsize=8)

    # ---- (3) time to a fixed level (post-hoc); censored = never reached within the budget
    ax = axes[2]
    budget = seeds[0]["runs"][strategies[0]]["episodes"][-1]
    n_never_pre = sum(sd["runs"][s]["metrics"]["adaptation_time"] is None for sd in seeds for s in strategies)
    for i, s in enumerate(strategies):
        c = _color(th, s)
        ts = [sd["runs"][s]["metrics"][f"time_to_{LEVEL:g}"] for sd in seeds]
        hit = [t for t in ts if t is not None]
        jit = rng.uniform(-0.12, 0.12, len(ts))
        for t, j in zip(ts, jit):
            if t is None:
                ax.scatter(i + j, budget * 1.06, s=46, facecolor=th["surface"], edgecolor=c, linewidth=1.8, zorder=3, marker="^")
            else:
                ax.scatter(i + j, t, s=46, color=c, edgecolor=th["surface"], linewidth=1.5, zorder=3)
        if hit:
            ax.hlines(float(np.median(hit)), i - 0.28, i + 0.28, color=th["text"], linewidth=2, zorder=4)
    ax.set_ylim(-budget * 0.04, budget * 1.15)
    ax.set_xticks(range(len(strategies)))
    ax.set_xticklabels([TICKS[s] for s in strategies], fontsize=8.5)
    ax.set_ylabel(f"episodes until score reaches {LEVEL:g}")
    ax.set_title(f"Time to score {LEVEL:g} (post-hoc level)", loc="left", color=th["text"], fontsize=11)
    ax.text(0.99, 0.97, f"dots = seeds, bar = median; hollow ▲ = not reached\nThe pre-registered target (90% of pre-shift score)\nwas reached in {len(seeds) * len(strategies) - n_never_pre} of {len(seeds) * len(strategies)} runs",
            transform=ax.transAxes, ha="right", va="top", color=th["muted"], fontsize=7.5)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=th["surface"])
    plt.close(fig)
    return out
