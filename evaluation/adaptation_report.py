"""Aggregate saved adaptation results (computed from the stored curves; nothing is hard-coded).

    python -m evaluation.adaptation_report results/adaptive/main_*.json --out results/adaptive/summary.json

Per strategy: mean +- sd over seeds of initial/final score, AUC, online return, and the number of seeds
that reached each target. Paired differences vs `continued` (same seed, same evaluation episodes) are
given as mean difference and wins/seeds. With only a handful of seeds these are descriptive, not tests;
formal statistics belong to the Phase 4 comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from adaptive.adaptation_evaluation import adaptation_metrics
from evaluation.plots import STRATEGY_ORDER, load_runs

LEVELS = (0.5, 0.7)


def recompute(seeds: List[dict], recover_frac: float = 0.9) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for sd in seeds:
        for s, run in sd["runs"].items():
            m = adaptation_metrics(run["episodes"], run["score"], sd["pre_score"], recover_frac, levels=LEVELS)
            m.update(seed=sd["seed"], online_return_mean=run.get("online_return_mean"),
                     n_alarms=len(run.get("drift_alarms", [])), first_alarm=(run.get("drift_alarms") or [None])[0])
            out.setdefault(s, []).append(m)
    return out


def _ms(v: Sequence[float]) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"


def summarize(paths: Sequence[str | Path], baseline: str = "continued") -> dict:
    seeds = load_runs(paths)
    per = recompute(seeds)
    n = len(seeds)
    summary = {"n_seeds": n, "seeds": sorted(sd["seed"] for sd in seeds), "strategies": {}, "paired_vs_" + baseline: {}}
    for s in [x for x in STRATEGY_ORDER if x in per]:
        r = per[s]
        g = lambda k: [x[k] for x in r]  # noqa: E731
        summary["strategies"][s] = {
            "initial": _ms(g("initial_score")), "final": _ms(g("final_score")), "auc": _ms(g("auc")),
            "online_return": _ms(g("online_return_mean")),
            "reached_0.9xpre": f"{sum(x is not None for x in g('adaptation_time'))}/{n}",
            **{f"time_to_{lv:g}": {"reached": f"{sum(x is not None for x in g(f'time_to_{lv:g}'))}/{n}",
                                   "median_episodes": (float(np.median([x for x in g(f'time_to_{lv:g}') if x is not None]))
                                                       if any(x is not None for x in g(f'time_to_{lv:g}')) else None)}
               for lv in LEVELS},
            "drift_alarms": f"{sum(x['n_alarms'] > 0 for x in r)}/{n} seeds, first at episodes {[x['first_alarm'] for x in r]}",
        }
        if s != baseline and baseline in per:
            d = np.array(g("auc")) - np.array([x["auc"] for x in per[baseline]])
            df = np.array(g("final_score")) - np.array([x["final_score"] for x in per[baseline]])
            summary["paired_vs_" + baseline][s] = {
                "auc_diff_mean": float(d.mean()), "auc_wins": f"{int((d > 0).sum())}/{n}",
                "final_diff_mean": float(df.mean()), "final_wins": f"{int((df > 0).sum())}/{n}"}
    return summary


def print_summary(sm: dict) -> None:
    print(f"seeds: {sm['seeds']}")
    print(f"{'strategy':22s}{'initial':>14s}{'final':>16s}{'AUC':>16s}{'online ret':>16s}  0.9xpre  t->0.5 (reached, median)  t->0.7")
    for s, v in sm["strategies"].items():
        t5, t7 = v["time_to_0.5"], v["time_to_0.7"]
        print(f"{s:22s}{v['initial']:>14s}{v['final']:>16s}{v['auc']:>16s}{v['online_return']:>16s}  {v['reached_0.9xpre']:>6s}  "
              f"{t5['reached']:>4s} {str(t5['median_episodes']):>6s}              {t7['reached']:>4s} {str(t7['median_episodes']):>6s}")
    key = [k for k in sm if k.startswith("paired_vs_")][0]
    print(f"\n{key} (paired by seed; positive = better than baseline):")
    for s, v in sm[key].items():
        print(f"  {s:22s} AUC {v['auc_diff_mean']:+.3f} (better in {v['auc_wins']})   final {v['final_diff_mean']:+.3f} (better in {v['final_wins']})")
    print("\ndrift alarms:")
    for s in ("adaptive_exploration",):
        if s in sm["strategies"]:
            print(f"  {sm['strategies'][s]['drift_alarms']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    sm = summarize(a.files)
    print_summary(sm)
    if a.out:
        a.out.write_text(json.dumps(sm, indent=1))


if __name__ == "__main__":
    main()
