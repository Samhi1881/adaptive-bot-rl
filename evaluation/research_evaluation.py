"""Generate the requested evaluation tables and IEEE figures from SAVED run files only.

No model is trained here. Missing experiments/results are explicitly marked unavailable.
Expected inputs:
  results/phase4/runs_*.jsonl
  results/phase4/references.json
  results/adaptive/main_*.json
  results/phase6/runs_*.jsonl
  results/phase6/references.json
  results/phase4_real/runs_*.jsonl (optional)

Run: python -m evaluation.research_evaluation
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.statistical_tests import mean_ci, paired_comparison, holm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "evaluation_tables"
FIG = RESULTS / "ieee_figures"


def read_json(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def read_jsonl(paths):
    rows = []
    for path in paths:
        if path.exists():
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSONL in {path}:{line_no}: {exc}") from exc
    return rows


def number(v):
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def csv_write(path: Path, rows: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def mean_sd(values):
    vals = [number(v) for v in values]
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "lo": None, "hi": None}
    c = mean_ci(vals)
    return {k: number(v) for k, v in c.items()}


def phase4_data():
    return read_jsonl(sorted((RESULTS / "phase4").glob("runs_*.jsonl")))


def phase6_data():
    return read_jsonl(sorted((RESULTS / "phase6").glob("runs_*.jsonl")))


def phase4_real_data():
    return read_jsonl(sorted((RESULTS / "phase4_real").glob("runs_*.jsonl")))


def algorithm_tables(runs):
    names = sorted({r.get("name", "unknown") for r in runs})
    rows, stat_rows = [], []
    for name in names:
        rs = [r for r in runs if r.get("name") == name]
        split_values = {}
        for split in ("val", "test_seen"):
            for metric in ("mean_episode_reward", "mitigation_rate", "false_positive_rate", "inference_ms"):
                vals = [r.get(split, {}).get(metric) for r in rs if isinstance(r.get(split), dict)]
                split_values[(split, metric)] = mean_sd(vals)
        val = split_values[("val", "mean_episode_reward")]
        test = split_values[("test_seen", "mean_episode_reward")]
        mit = split_values[("test_seen", "mitigation_rate")]
        fpr = split_values[("test_seen", "false_positive_rate")]
        lat = split_values[("test_seen", "inference_ms")]
        robustness = []
        for r in rs:
            seen = number(r.get("test_seen", {}).get("mean_episode_reward"))
            unseen = number(r.get("test_unseen", {}).get("mean_episode_reward"))
            if seen is not None and unseen is not None:
                robustness.append(seen - unseen)
        gap = mean_sd(robustness)
        rows.append({
            "Algorithm": name,
            "Validation Return Mean": val["mean"], "Validation Return SD": val["sd"],
            "Test Return Mean": test["mean"], "Test Return SD": test["sd"],
            "Mitigation Rate": mit["mean"], "FPR": fpr["mean"],
            "Robustness Gap": gap["mean"], "Inference Latency ms": lat["mean"],
            "n_training_seeds": len(rs), "Source": "synthetic simulator",
        })
        stat_rows.append({
            "Algorithm": name, "Number of Seeds": test["n"],
            "Mean Return": test["mean"], "Return SD": test["sd"],
            "Return 95% CI Lower": test["lo"], "Return 95% CI Upper": test["hi"],
            "Mitigation Mean": mit["mean"], "Mitigation SD": mit["sd"],
            "Mitigation 95% CI Lower": mit["lo"], "Mitigation 95% CI Upper": mit["hi"],
            "FPR Mean": fpr["mean"], "FPR SD": fpr["sd"],
            "FPR 95% CI Lower": fpr["lo"], "FPR 95% CI Upper": fpr["hi"],
            "Inference Latency Mean ms": lat["mean"], "Inference Latency SD ms": lat["sd"],
            "Inference Latency 95% CI Lower ms": lat["lo"], "Inference Latency 95% CI Upper ms": lat["hi"],
            "Robustness Gap Mean": gap["mean"], "Robustness Gap SD": gap["sd"],
            "Robustness Gap 95% CI Lower": gap["lo"], "Robustness Gap 95% CI Upper": gap["hi"],
            "Evaluation Split": "test_seen", "Source": "synthetic simulator",
        })
    return rows, stat_rows


def metric_definition_rows(algo_rows):
    definitions = [
        ("Episode Return", "Undiscounted sum of per-step rewards within an episode", "reward units", "Higher"),
        ("Mitigation Success Rate", "Volume-weighted TP / (TP + FN); TP is malicious volume removed by the simulated action effect", "%", "Higher"),
        ("False Positive Rate", "Volume-weighted FP / (FP + TN); FP is legitimate volume removed or abandoned by a challenge", "%", "Lower"),
        ("Robustness Gap", "Mean test-seen return minus mean test-unseen return; a descriptive split gap, not a causal shift effect", "reward units", "Lower absolute gap"),
        ("Inference Latency", "Mean wall-clock time of policy act() per decision in evaluation", "ms / decision", "Lower"),
    ]
    vals = {k: [] for k in ("Episode Return", "Mitigation Success Rate", "False Positive Rate", "Robustness Gap", "Inference Latency")}
    for row in algo_rows:
        vals["Episode Return"].append(row["Test Return Mean"])
        vals["Mitigation Success Rate"].append(row["Mitigation Rate"])
        vals["False Positive Rate"].append(row["FPR"])
        vals["Robustness Gap"].append(row["Robustness Gap"])
        vals["Inference Latency"].append(row["Inference Latency ms"])
    rows = []
    for name, definition, unit, desired in definitions:
        arr = [number(v) for v in vals[name]]
        arr = [v for v in arr if v is not None]
        rows.append({"Metric": name, "Definition": definition,
                     "Measured Value": (float(np.mean(arr)) if arr else None),
                     "Unit": unit, "Desired Direction": desired,
                     "Availability": "derived across available algorithm rows" if arr else "unavailable"})
    return rows


def attack_scenario_rows(runs):
    # Only scenario-aggregated results that exist in saved run JSON can be exported.
    # Current phase-4 runner aggregates several scenario families, so no per-scenario labels are inferred.
    scenarios = sorted({r.get("scenario") for r in runs if r.get("scenario")})
    out = []
    for scenario in scenarios:
        rs = [r for r in runs if r.get("scenario") == scenario]
        for split in ("val", "test_seen", "test_unseen"):
            ms = [r.get(split, {}) for r in rs]
            out.append({
                "Attack Scenario": scenario, "Evaluation Split": split,
                "Attack Intensity": None,
                "Mitigation Rate": mean_sd([m.get("mitigation_rate") for m in ms])["mean"],
                "FPR": mean_sd([m.get("false_positive_rate") for m in ms])["mean"],
                "Episode Reward": mean_sd([m.get("mean_episode_reward") for m in ms])["mean"],
                "Backend CPU": mean_sd([m.get("mean_cpu") for m in ms])["mean"],
                "Availability": "saved run file contains scenario label",
            })
    if not out:
        out.append({"Attack Scenario": "not separately logged",
                    "Evaluation Split": "not available",
                    "Attack Intensity": None, "Mitigation Rate": None, "FPR": None,
                    "Episode Reward": None, "Backend CPU": None,
                    "Availability": "Phase-4 runner logs aggregate scenario families; no per-scenario outcomes persisted"})
    return out


def adaptive_rows():
    # The experiment CLI default is adaptive.json; accept that and historical main_*.json names.
    files = sorted((RESULTS / "adaptive").glob("*.json"))
    files = [p for p in files if p.name == "adaptive.json" or p.name.startswith("main_")]
    if not files:
        return [{"Traffic Condition": "post-shift regime", "Static Policy Performance": None,
                 "Adaptive Policy Performance": None, "Improvement": None, "Recovery Time": None,
                 "Availability": "No saved results/adaptive/*.json experiment file found"}]
    seeds = []
    for p in files:
        data = read_json(p) or {}
        seeds.extend(seed for seed in data.get("seeds", []) if isinstance(seed, dict))
    if not seeds:
        return [{"Traffic Condition": "post-shift regime", "Static Policy Performance": None,
                 "Adaptive Policy Performance": None, "Improvement": None, "Recovery Time": None,
                 "Availability": "Files found but no seed-level runs were saved"}]
    strategies = sorted({k for seed in seeds for k in seed.get("runs", {}) if k != "static"})
    rows = []
    static_final = []
    for seed in seeds:
        static = seed.get("runs", {}).get("static", {})
        metrics = static.get("metrics", {})
        if metrics.get("final_score") is not None:
            static_final.append(number(metrics["final_score"]))
        elif static.get("score"):
            static_final.append(number(np.mean(static["score"][-3:])))
    static_mean = float(np.nanmean([x for x in static_final if x is not None])) if any(x is not None for x in static_final) else None
    for strategy in strategies:
        finals, aucs, recovery = [], [], []
        for seed in seeds:
            run = seed.get("runs", {}).get(strategy, {})
            metrics = run.get("metrics", {})
            val = metrics.get("final_score")
            if val is None and run.get("score"):
                val = float(np.mean(run["score"][-3:]))
            if val is not None:
                finals.append(number(val))
            if metrics.get("auc") is not None:
                aucs.append(number(metrics["auc"]))
            recovery.append(metrics.get("adaptation_time"))
        finals = [x for x in finals if x is not None]
        adapt_mean = float(np.mean(finals)) if finals else None
        reached = [number(x) for x in recovery if x is not None]
        rows.append({
            "Traffic Condition": "post-shift (severity in source experiment args)",
            "Static Policy Performance": static_mean,
            "Adaptive Policy Performance": adapt_mean,
            "Improvement": adapt_mean - static_mean if adapt_mean is not None and static_mean is not None else None,
            "Recovery Time": float(np.mean(reached)) if reached else None,
            "Strategy": strategy,
            "AUC Mean": float(np.mean(aucs)) if aucs else None,
            "Recovery Reached Seeds": len(reached),
            "Number of Seeds": len(seeds),
            "Availability": "measured normalized greedy post-shift evaluation; censored recovery times remain missing",
        })
    return rows

def multi_agent_rows(runs):
    if not runs:
        return [{"Gateway": None, "Individual Reward": None, "Mitigation Rate": None, "FPR": None,
                 "Action Distribution": None, "Availability": "No results/phase6/runs_*.jsonl found"}]
    rows = []
    for name in sorted({r.get("name") for r in runs}):
        rs = [r for r in runs if r.get("name") == name]
        for split in ("val", "test_seen", "test_unseen"):
            metrics = [r.get(split, {}) for r in rs]
            gateway_ids = sorted({g.get("gateway") for m in metrics for g in m.get("gateway_metrics", []) if g.get("gateway")})
            if gateway_ids:
                for gateway in gateway_ids:
                    records = [g for m in metrics for g in m.get("gateway_metrics", []) if g.get("gateway") == gateway]
                    action_names = sorted({a for g in records for a in g.get("action_distribution", {})})
                    action_dist = {a: mean_sd([g.get("action_distribution", {}).get(a) for g in records])["mean"] for a in action_names}
                    rows.append({"Gateway": f"{name}/{gateway}", "Individual Reward": mean_sd([g.get("individual_reward_mean") for g in records])["mean"],
                                 "Mitigation Rate": mean_sd([g.get("mitigation_rate") for g in records])["mean"],
                                 "FPR": mean_sd([g.get("false_positive_rate") for g in records])["mean"],
                                 "Action Distribution": json.dumps(action_dist, sort_keys=True), "Evaluation Split": split,
                                 "Availability": "per-gateway outcomes aggregated over evaluation seeds; reward is shared team reward"})
            else:
                rows.append({"Gateway": "team policy: " + str(name), "Individual Reward": mean_sd([m.get("mean_episode_reward") for m in metrics])["mean"],
                             "Mitigation Rate": mean_sd([m.get("mitigation_rate") for m in metrics])["mean"],
                             "FPR": mean_sd([m.get("false_positive_rate") for m in metrics])["mean"],
                             "Action Distribution": None, "Evaluation Split": split,
                             "Availability": "legacy saved run without gateway attribution"})
    return rows

def save_tables(runs, marl, real_runs):
    OUT.mkdir(parents=True, exist_ok=True)
    algo, stat = algorithm_tables(runs)
    # QMIX/IQL are genuinely trained and evaluated in Phase 6; add them to the overall comparison,
    # while keeping their team-level semantics and the latency field actually emitted by evaluate_joint.
    for name in sorted({r.get("name") for r in marl}):
        rs = [r for r in marl if r.get("name") == name]
        val = mean_sd([r.get("val", {}).get("mean_episode_reward") for r in rs])
        test = mean_sd([r.get("test_seen", {}).get("mean_episode_reward") for r in rs])
        mit = mean_sd([r.get("test_seen", {}).get("mitigation_rate") for r in rs])
        fpr = mean_sd([r.get("test_seen", {}).get("false_positive_rate") for r in rs])
        lat = mean_sd([r.get("test_seen", {}).get("mean_latency_ms") for r in rs])
        gaps = []
        for r in rs:
            seen = number(r.get("test_seen", {}).get("mean_episode_reward"))
            unseen = number(r.get("test_unseen", {}).get("mean_episode_reward"))
            if seen is not None and unseen is not None:
                gaps.append(seen - unseen)
        gap = mean_sd(gaps)
        algo.append({"Algorithm": name.upper() + " (team)", "Validation Return Mean": val["mean"],
                     "Validation Return SD": val["sd"], "Test Return Mean": test["mean"],
                     "Test Return SD": test["sd"], "Mitigation Rate": mit["mean"], "FPR": fpr["mean"],
                     "Robustness Gap": gap["mean"], "Inference Latency ms": lat["mean"],
                     "n_training_seeds": len(rs), "Source": "synthetic multi-agent simulator; shared team reward"})
        stat.append({"Algorithm": name.upper() + " (team)", "Number of Seeds": test["n"],
                     "Mean Return": test["mean"], "Return SD": test["sd"],
                     "Return 95% CI Lower": test["lo"], "Return 95% CI Upper": test["hi"],
                     "Mitigation Mean": mit["mean"], "Mitigation SD": mit["sd"],
                     "Mitigation 95% CI Lower": mit["lo"], "Mitigation 95% CI Upper": mit["hi"],
                     "FPR Mean": fpr["mean"], "FPR SD": fpr["sd"],
                     "FPR 95% CI Lower": fpr["lo"], "FPR 95% CI Upper": fpr["hi"],
                     "Inference Latency Mean ms": lat["mean"], "Inference Latency SD ms": lat["sd"],
                     "Inference Latency 95% CI Lower ms": lat["lo"], "Inference Latency 95% CI Upper ms": lat["hi"],
                     "Robustness Gap Mean": gap["mean"], "Robustness Gap SD": gap["sd"],
                     "Robustness Gap 95% CI Lower": gap["lo"], "Robustness Gap 95% CI Upper": gap["hi"],
                     "Evaluation Split": "test_seen", "Source": "synthetic multi-agent simulator"})
    csv_write(OUT / "algorithm_comparison.csv", algo, list(algo[0]) if algo else ["Algorithm"])
    metric_rows = metric_definition_rows(algo)
    csv_write(OUT / "evaluation_metrics.csv", metric_rows, list(metric_rows[0]))
    attack = attack_scenario_rows(runs)
    csv_write(OUT / "attack_scenario_results.csv", attack, list(attack[0]))
    adaptive = adaptive_rows()
    csv_write(OUT / "adaptive_policy_comparison.csv", adaptive, list(adaptive[0]))
    ma = multi_agent_rows(marl)
    csv_write(OUT / "multi_agent_results.csv", ma, list(ma[0]))
    csv_write(OUT / "statistical_summary.csv", stat, list(stat[0]) if stat else ["Algorithm"])
    # Paired comparisons use matched training seeds; evaluation episodes are not independent replicates.
    paired_rows = []
    for study_name, group_runs in (("phase4", runs), ("phase6", marl)):
        names = sorted({r.get("name") for r in group_runs})
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                left_by_seed = {r["seed"]: r for r in group_runs if r.get("name") == left}
                right_by_seed = {r["seed"]: r for r in group_runs if r.get("name") == right}
                common = sorted(set(left_by_seed) & set(right_by_seed))
                if len(common) < 2:
                    continue
                for split in ("val", "test_seen", "test_unseen"):
                    result = paired_comparison(
                        [left_by_seed[k].get(split, {}).get("mean_episode_reward", np.nan) for k in common],
                        [right_by_seed[k].get(split, {}).get("mean_episode_reward", np.nan) for k in common])
                    paired_rows.append({"Study": study_name, "Algorithm A": left, "Algorithm B": right,
                                        "Split": split, **result})
    if paired_rows:
        for split in ("val", "test_seen", "test_unseen"):
            idx = [i for i, row in enumerate(paired_rows) if row["Split"] == split]
            adjusted = holm([paired_rows[i]["t_p"] for i in idx])
            for i, p_adj in zip(idx, adjusted):
                paired_rows[i]["Holm adjusted t p"] = p_adj
        csv_write(OUT / "paired_algorithm_tests.csv", paired_rows, list(paired_rows[0]))
    if real_runs:
        rr, ss = algorithm_tables(real_runs)
        csv_write(OUT / "real_data_algorithm_comparison.csv", rr, list(rr[0]) if rr else ["Algorithm"])
        csv_write(OUT / "real_data_statistical_summary.csv", ss, list(ss[0]) if ss else ["Algorithm"])
    return {"algorithms": algo, "metrics": metric_rows, "attacks": attack, "adaptive": adaptive,
            "multi_agent": ma, "statistics": stat, "real_data_rows": len(real_runs)}

def set_ieee_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "serif", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.6, "grid.color": "#dddddd",
        "grid.linewidth": 0.5, "savefig.dpi": 320,
    })
    return plt


def save_figure(fig, base: Path, width_in: float = 7.16):
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_in, 3.0, forward=True)
    fig.tight_layout()
    fig.savefig(base.with_suffix(".png"), dpi=320, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def publication_figures(runs, adaptive):
    plt = set_ieee_style()
    import matplotlib.pyplot as mpl
    # A. algorithm training curves: available only if episode-level histories were retained.
    curve_runs = [r for r in runs if isinstance(r.get("training_history"), list)]
    if curve_runs:
        fig, ax = plt.subplots()
        for i, name in enumerate(sorted({r["name"] for r in curve_runs})):
            curves = [r["training_history"] for r in curve_runs if r["name"] == name]
            n = min(len(c) for c in curves)
            arr = np.asarray([[number(x.get("reward")) if number(x.get("reward")) is not None else np.nan for x in c[:n]] for c in curves], float)
            mean, sd = np.nanmean(arr, 0), np.nanstd(arr, 0, ddof=1) if len(arr) > 1 else np.zeros(n)
            x = np.arange(1, n + 1)
            ax.plot(x, mean, label=name)
            ax.fill_between(x, mean - sd, mean + sd, alpha=.14)
        ax.set(xlabel="Training episode", ylabel="Episode return", title="Training convergence (mean ± SD)")
        ax.grid(True); ax.legend()
        save_figure(fig, FIG / "training_curves" / "training_convergence")
    # B. evaluation metric algorithm comparisons. Use CI not SD as plot error.
    for metric, ylabel, folder, filename in [
        ("mitigation_rate", "Mitigation success rate", "mitigation_analysis", "mitigation_comparison"),
        ("false_positive_rate", "False-positive rate", "mitigation_analysis", "false_positive_comparison"),
        ("inference_ms", "Inference latency (ms)", "statistical_analysis", "inference_latency"),
    ]:
        rows = []
        for name in sorted({r.get("name") for r in runs}):
            vals = [r.get("test_seen", {}).get(metric) for r in runs if r.get("name") == name]
            rows.append((name, mean_sd(vals)))
        if rows and any(v["n"] for _, v in rows):
            fig, ax = plt.subplots()
            x = np.arange(len(rows))
            means = [v["mean"] if v["mean"] is not None else np.nan for _, v in rows]
            lows = [v["lo"] if v["lo"] is not None else np.nan for _, v in rows]
            highs = [v["hi"] if v["hi"] is not None else np.nan for _, v in rows]
            yerr = np.array([[m-l for m,l in zip(means,lows)],[h-m for m,h in zip(means,highs)]])
            ax.bar(x, means, yerr=yerr, capsize=3)
            ax.set_xticks(x, [n.replace("_", "\n") for n,_ in rows], rotation=0)
            ax.set_ylabel(ylabel); ax.grid(axis="y"); save_figure(fig, FIG / folder / filename)
    # C. Reward distribution by training seeds.
    names = sorted({r.get("name") for r in runs})
    if names:
        groups = [[r.get("test_seen", {}).get("mean_episode_reward", np.nan) for r in runs if r.get("name") == n] for n in names]
        fig, ax = plt.subplots()
        ax.boxplot(groups, tick_labels=[n.replace("_", "\n") for n in names], showmeans=True)
        ax.set_ylabel("Test-seen episode return"); ax.grid(axis="y")
        save_figure(fig, FIG / "statistical_analysis" / "reward_seed_boxplots")
    # D. Robustness gap distribution on same seed paired split outputs.
    if runs:
        gaps = {}
        for r in runs:
            a = number(r.get("test_seen", {}).get("mean_episode_reward"))
            b = number(r.get("test_unseen", {}).get("mean_episode_reward"))
            if a is not None and b is not None:
                gaps.setdefault(r["name"], []).append(a-b)
        if gaps:
            fig, ax = plt.subplots()
            ax.boxplot(list(gaps.values()), tick_labels=[k.replace("_", "\n") for k in gaps])
            ax.axhline(0, lw=.8, ls="--")
            ax.set_ylabel("Test-seen minus test-unseen return"); ax.grid(axis="y")
            save_figure(fig, FIG / "robustness_analysis" / "robustness_gap")
    # E. Static versus adaptive strategy score trajectories from saved seed-level traces.
    adapt_files = sorted((RESULTS / "adaptive").glob("*.json"))
    adapt_seeds = []
    for path in adapt_files:
        if path.name == "summary.json":
            continue
        payload = read_json(path) or {}
        adapt_seeds.extend(payload.get("seeds", []))
    if adapt_seeds:
        strategies = sorted({k for seed in adapt_seeds for k in seed.get("runs", {})})
        fig, ax = plt.subplots()
        for strategy in strategies:
            curves = [seed.get("runs", {}).get(strategy, {}).get("score", []) for seed in adapt_seeds]
            curves = [np.asarray(c, float) for c in curves if len(c)]
            if not curves:
                continue
            n = min(len(c) for c in curves)
            arr = np.stack([c[:n] for c in curves])
            x = np.arange(n)
            mean = arr.mean(axis=0)
            sd = arr.std(axis=0, ddof=1) if len(arr) > 1 else np.zeros(n)
            ax.plot(x, mean, label=strategy)
            ax.fill_between(x, mean - sd, mean + sd, alpha=.12)
        ax.set(xlabel="Post-shift adaptation evaluation checkpoint", ylabel="Normalized greedy evaluation score",
               title="Static vs adaptive policy response (mean ± SD)")
        ax.grid(True); ax.legend()
        save_figure(fig, FIG / "adaptive_learning" / "static_vs_adaptive")
    # F. Security-utility trade-off: FPR vs mitigation.
    if runs:
        xs, ys, labels = [], [], []
        for name in names:
            rs = [r for r in runs if r.get("name") == name]
            x = mean_sd([r.get("test_seen", {}).get("false_positive_rate") for r in rs])["mean"]
            y = mean_sd([r.get("test_seen", {}).get("mitigation_rate") for r in rs])["mean"]
            if x is not None and y is not None:
                xs.append(x); ys.append(y); labels.append(name)
        if xs:
            fig, ax = plt.subplots()
            ax.scatter(xs, ys)
            for x,y,label in zip(xs,ys,labels):
                ax.annotate(label, (x,y), fontsize=6)
            ax.set(xlabel="False-positive rate (lower is better)", ylabel="Mitigation success rate (higher is better)",
                   title="Security–utility trade-off")
            ax.grid(True); save_figure(fig, FIG / "statistical_analysis" / "security_utility_tradeoff")


def evaluation_report(data, runs, marl, real_runs):
    lines = [
        "# Experimental evaluation report",
        "",
        "Generated solely from saved JSON/JSONL run artifacts present at generation time.",
        "Missing artifacts are reported as unavailable; this report does not launch training.",
        "",
        f"- Synthetic Phase-4 runs: {len(runs)}",
        f"- Multi-agent Phase-6 runs: {len(marl)}",
        f"- IoT-SFC real-data Phase-4 runs: {len(real_runs)}",
        "",
        "## Counting protocol",
        "",
        "TP = malicious offered volume actually removed by the action effect; FN = malicious volume passed; "
        "FP = legitimate offered volume actually removed or abandoned after challenge; TN = legitimate volume served. "
        "RATE_LIMIT and THROTTLE are fractional according to their simulated removed volumes, not counted as full blocks. "
        "The current metric implementation pools volumes over windows and episodes (not one binary count per request).",
        "",
        "The event-level units in this simulator are traffic volumes per environment window. A dataset row represents a Zeek-derived "
        "record and a window is a fixed-width aggregation. If strict per-request event counts are required, an event/request ID and "
        "action-result mapping must first be persisted by the environment.",
        "",
        "## Experimental scope and interpretation",
        "",
        "The committed result artifacts are often git-ignored. This script reads local result files, not README prose, screenshots, "
        "training-loss curves, or source-code declarations. Algorithms are listed only when run files exist.",
        "",
        "The current robustness quantity is a descriptive test-seen minus test-unseen return gap. It is not the originally requested "
        "nominal-versus-shifted same-scenario estimate. A controlled paired distribution-shift protocol is needed for that causal claim.",
        "",
        "Legacy QMIX/IQL run files contain only team-level summaries. This branch now records gateway-wise mitigation, FPR and action "
        "distributions during Phase-6 evaluation. Individual reward is the same team reward for every gateway by the fully cooperative "
        "reward design; it is not an independent local reward. Coordination efficiency and a matched single-agent versus multi-agent "
        "study remain unavailable until those dedicated controls are run.",
        "",
        "Phase-4 and Phase-6 runners on this branch now persist episode-level training_history for future runs. "
        "Existing historical JSONL files created before this change still contain only aggregate training summaries, so they "
        "cannot retroactively provide training curves. Scenario-intensity response and per-window evaluation traces are still "
        "not persisted by the batch experiment schema and require the additional trace-logging experiment described below.",
        "",
        "## Available algorithms",
        "",
    ]
    names = sorted({r.get("name") for r in runs})
    marl_names = sorted({r.get("name") for r in marl})
    lines += [f"- {n} (Phase 4)" for n in names] + [f"- {n} (Phase 6 cooperative)" for n in marl_names]
    if not names and not marl_names:
        lines.append("- Unavailable: no Phase-4 or Phase-6 result JSONL files found.")
    lines += ["", "## Dataset-backed evidence", ""]
    if real_runs:
        lines.append("IoT-SFC result runs were found. These are recorded-traffic replay with simulated counterfactual action effects; they are not real deployment measurements.")
    else:
        lines.append("No IoT-SFC result run JSONL files were present. Repository documentation says the dataset pipeline has not yet been executed on the original 12.63 GB CSV; no real-data model comparison is claimed.")
    lines += ["", "## Multi-agent evidence", ""]
    if marl:
        lines.append(f"{len(marl)} saved multi-agent training runs found. New-schema records include gateway-wise mitigation, FPR and action distributions; legacy records may only have team metrics.")
    else:
        lines.append("No multi-agent result JSONL files found in the working tree.")
    lines += ["", "## Required new logging / experiments", "",
              "1. Persist per-episode train and validation records (reward, action counts, loss, epsilon, Q statistics, CPU, latency).",
              "2. Persist per-window evaluation traces (offered/served/mitigated legitimate and malicious volume, action, intensity, CPU, inference ms, scenario label).",
              "3. Run severity/scenario sweeps and a matched static-vs-adaptive shift protocol with shared seeds.",
              "4. Rerun Phase 6 to persist gateway-wise mitigation/FPR/action distributions; add matched one-agent vs K-gateway controls.",
              "5. Run IoT-SFC preprocess and phase4_real after downloading the official dataset.",
              "6. Only then report 95% CIs and paired tests using training seeds as replication units.",
              "",
              "## Output availability note",
              "",
              "CSV tables use blank cells for unsupported values; they never substitute zero or synthetic illustrative samples.",
              "Figures are generated only for metrics with available run records. All figure outputs have white backgrounds and PDF + 320-DPI PNG."]
    (RESULTS / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    runs = phase4_data()
    marl = phase6_data()
    real_runs = phase4_real_data()
    data = save_tables(runs, marl, real_runs)
    publication_figures(runs + marl, data["adaptive"])
    evaluation_report(data, runs, marl, real_runs)
    print(json.dumps({"synthetic_phase4_runs": len(runs), "multi_agent_runs": len(marl),
                      "iot_sfc_phase4_runs": len(real_runs), "tables_dir": str(OUT),
                      "figures_dir": str(FIG), "report": str(RESULTS / "evaluation_report.md")}, indent=2))


if __name__ == "__main__":
    main()
