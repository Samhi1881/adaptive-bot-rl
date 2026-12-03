"""Aggregate results/phase4/runs_*.jsonl into tables (markdown), paired tests and a figure. Reads only saved runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluation.plots import THEMES
from evaluation.statistical_tests import holm, mean_ci, paired_comparison
from experiments.phase4 import ABLATION_SEEDS, CONFIGS, OUT, STUDIES

SPLITS = ("val", "test_seen", "test_unseen")
REAL = OUT.name != "phase4"          # results/phase4_real: real IoT-SFC windows instead of the simulator
if REAL:
    SPLITS = SPLITS + ("test_natural",)   # extra replay evaluation; the 3-panel figure shows only the first three
METRICS = (("mean_episode_reward", "reward", 2), ("mitigation_rate", "mitigation", 3),
           ("false_positive_rate", "FPR", 3), ("mean_latency_ms", "latency ms", 1), ("collapse_rate", "collapse", 2))
PRIMARY = "mean_episode_reward"


def load():
    runs = {}
    for p in sorted(OUT.glob("runs_*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            runs[(r["name"], r["seed"])] = r
    return runs


def by_agent(runs, name, seeds=None):
    rs = sorted((r for (n, s), r in runs.items() if n == name and (seeds is None or s in seeds)), key=lambda r: r["seed"])
    return rs


def table(runs, names, split, seeds=None):
    lines = ["| agent | n | " + " | ".join(m[1] for m in METRICS) + " |", "|---|---|" + "---|" * len(METRICS)]
    for n in names:
        rs = by_agent(runs, n, seeds)
        cells = []
        for key, _, d in METRICS:
            c = mean_ci([r[split][key] for r in rs])
            cells.append("n/a" if c["n"] == 0 else f"{c['mean']:.{d}f} ± {c['sd']:.{d}f}" if c["n"] > 1 else f"{c['mean']:.{d}f}")
        lines.append(f"| {n} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pairs(runs, names, split, seeds=None, ref=None):
    """All pairs vs a reference (first name by default), paired by seed, Holm-adjusted within this family."""
    ref = ref or names[0]
    ra = {r["seed"]: r[split][PRIMARY] for r in by_agent(runs, ref, seeds)}
    rows = []
    for n in names:
        if n == ref:
            continue
        rb = {r["seed"]: r[split][PRIMARY] for r in by_agent(runs, n, seeds)}
        common = sorted(set(ra) & set(rb))
        c = paired_comparison([rb[s] for s in common], [ra[s] for s in common])
        rows.append((n, c))
    adj = holm([c["wilcoxon_p"] for _, c in rows])
    adj_t = holm([c["t_p"] for _, c in rows])
    out = ["| agent − " + ref + " | n | mean diff [95% CI] | dz | seeds better | t p (Holm) | Wilcoxon p (Holm) |",
           "|---|---|---|---|---|---|---|"]
    for (n, c), pw, pt in zip(rows, adj, adj_t):
        out.append(f"| {n} | {c['n']} | {c['mean_diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] | {c['cohens_dz']:.2f} | "
                   f"{c['frac_a_better']:.0%} | {c['t_p']:.3f} ({pt:.3f}) | {c['wilcoxon_p']:.3f} ({pw:.3f}) |")
    return "\n".join(out)


def figure(runs, theme_name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    th = THEMES[theme_name]
    names = STUDIES["compare"]
    ref = json.loads((OUT / "references.json").read_text()) if (OUT / "references.json").exists() else {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=False)
    fig.patch.set_facecolor(th["surface"])
    titles = {"val": "Validation scenarios", "test_seen": "Test (seen families)", "test_unseen": "Test (unseen attack types)" if REAL else "Test (unseen scenario)"}
    rng = np.random.default_rng(0)
    for ax, split in zip(axes, SPLITS):
        ax.set_facecolor(th["surface"])
        for i, n in enumerate(names):
            v = [r[split][PRIMARY] for r in by_agent(runs, n)]
            if not v:
                continue
            ax.scatter(i + rng.uniform(-.12, .12, len(v)), v, s=22, color=th["series"][i], alpha=.8, zorder=3,
                       edgecolor=th["surface"], linewidth=.8)
            c = mean_ci(v)
            ax.errorbar(i + .3, c["mean"], yerr=None if c["n"] < 2 else c["mean"] - c["lo"], fmt="_", markersize=14,
                        color=th["text"], capsize=4, lw=1.5, zorder=4)
        for key, ls in (("rule_based", ":"), ("oracle_one_step", "--")):
            if split in ref and key in ref[split]:
                y = ref[split][key][PRIMARY]
                ax.axhline(y, color=th["muted"], ls=ls, lw=1)
                ax.text(len(names) - .5, y, " " + key.replace("_", " "), color=th["muted"], fontsize=8, va="bottom", ha="right")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8, color=th["text"])
        ax.set_title(titles[split], color=th["text"], fontsize=10)
        ax.grid(axis="y", color=th["grid"], lw=.6)
        ax.tick_params(colors=th["muted"])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("mean episode return (greedy)", color=th["text"])
    fig.suptitle("One dot = one trained agent (seed); bar = mean with 95% t-interval", color=th["muted"], fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=th["surface"])
    plt.close(fig)


def main():
    runs = load()
    ref = json.loads((OUT / "references.json").read_text()) if (OUT / "references.json").exists() else {}
    md = [f"# Phase 4 results ({'real IoT-SFC windows' if REAL else 'synthetic simulator'}; generated by `experiments/phase4_report.py`)", "",
          f"{len(runs)} trained agents. Values are mean ± sd over training seeds; evaluation is greedy on 30 shared episodes per agent.", ""]
    for split in SPLITS:
        md += [f"## Reference policies — {split}", "| policy | reward | mitigation | FPR | latency ms | collapse |", "|---|---|---|---|---|---|"]
        for k, m in ref.get(split, {}).items():
            md.append(f"| {k} | {m['mean_episode_reward']:.2f} | {m['mitigation_rate']:.3f} | {m['false_positive_rate']:.3f} | "
                      f"{m['mean_latency_ms']:.1f} | {m['collapse_rate']:.2f} |")
        md.append("")
    for study, names in STUDIES.items():
        seeds = None if study == "compare" else set(ABLATION_SEEDS)
        for split in SPLITS:
            md += [f"## {study} — {split}", table(runs, names, split, seeds), ""]
            if len(names) > 1:
                md += [f"Paired differences in {PRIMARY} vs `{names[0]}` ({split}):", pairs(runs, names, split, seeds), ""]
    (OUT / "report.md").write_text("\n".join(md))
    docs = Path("docs/figures")
    docs.mkdir(parents=True, exist_ok=True)
    for t in ("light", "dark"):
        figure(runs, t, docs / f"{OUT.name}_compare_{t}.png")
    print("\n".join(md))


if __name__ == "__main__":
    main()
