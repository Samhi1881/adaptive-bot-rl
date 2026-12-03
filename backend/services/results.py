"""Read saved experiment outputs (never fabricates: missing files give an explicit 'available: false')."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from evaluation.statistical_tests import mean_ci, paired_comparison

from .common import RESULTS_DIR

SPLITS = ("val", "test_seen", "test_unseen")
METRICS = ("mean_episode_reward", "mitigation_rate", "false_positive_rate", "mean_latency_ms", "collapse_rate", "precision", "f1")
STUDIES = {"compare": ["dqn", "double_dqn", "double_dqn_per", "dueling_double_dqn_per"],
           "exploration": ["double_dqn_per", "ddqn_per_softmax"],
           "reward": ["double_dqn_per", "ddqn_per_reward_security_only", "ddqn_per_reward_security_qos_cost"]}


def _load_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def phase4_runs() -> Dict[tuple, dict]:
    runs = {}
    for p in sorted((RESULTS_DIR / "phase4").glob("runs_*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                runs[(r["name"], r["seed"])] = r
    return runs


def comparison() -> dict:
    runs = phase4_runs()
    if not runs:
        return {"available": False, "reason": "results/phase4 has no runs; run `python -m experiments.phase4 run`"}
    out = {"available": True, "n_runs": len(runs), "references": _load_json(RESULTS_DIR / "phase4" / "references.json"),
           "studies": {}}
    for study, names in STUDIES.items():
        agents = {}
        for n in names:
            rs = sorted((r for (k, _), r in runs.items() if k == n), key=lambda r: r["seed"])
            if not rs:
                continue
            agents[n] = {"seeds": [r["seed"] for r in rs],
                         "splits": {sp: {m: mean_ci([r[sp].get(m, float("nan")) for r in rs]) for m in METRICS}
                                    for sp in SPLITS},
                         "per_seed_reward": {sp: [r[sp]["mean_episode_reward"] for r in rs] for sp in SPLITS}}
        paired = {}
        base = names[0]
        if base in agents:
            for n in names[1:]:
                if n not in agents:
                    continue
                common = sorted(set(agents[base]["seeds"]) & set(agents[n]["seeds"]))
                paired[n] = {}
                for sp in SPLITS:
                    a = [runs[(n, s)][sp]["mean_episode_reward"] for s in common]
                    b = [runs[(base, s)][sp]["mean_episode_reward"] for s in common]
                    paired[n][sp] = paired_comparison(a, b)
        out["studies"][study] = {"baseline": base, "agents": agents, "paired_vs_baseline": paired}
    return _nan_to_none(out)


def _nan_to_none(o):
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if isinstance(o, dict):
        return {k: _nan_to_none(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_nan_to_none(v) for v in o]
    return o


def adaptation() -> dict:
    files = sorted((RESULTS_DIR / "adaptive").glob("main_*.json"))
    if not files:
        return {"available": False, "reason": "results/adaptive has no experiment output"}
    seeds = []
    for f in files:
        seeds += json.loads(f.read_text())["seeds"]
    strategies: Dict[str, dict] = {}
    for strat in seeds[0]["runs"]:
        ep = seeds[0]["runs"][strat]["episodes"]
        arr = np.array([s["runs"][strat]["score"] for s in seeds])
        strategies[strat] = {"episodes": ep, "mean": arr.mean(0).tolist(), "sd": arr.std(0, ddof=1).tolist() if len(arr) > 1 else None}
    return _nan_to_none({"available": True, "n_seeds": len(seeds), "pre_score_mean": float(np.mean([s["pre_score"] for s in seeds])),
                         "strategies": strategies, "summary": _load_json(RESULTS_DIR / "adaptive" / "summary.json")})


def optuna_results() -> dict:
    d = _load_json(RESULTS_DIR / "phase4" / "optuna.json")
    return {"available": True, **_nan_to_none(d)} if d else {"available": False, "reason": "run experiments.tune_optuna"}


def overview() -> dict:
    comp = comparison()
    best = None
    if comp["available"]:
        rows = [(n, a["splits"]["test_seen"]["mean_episode_reward"]["mean"]) for n, a in comp["studies"]["compare"]["agents"].items()]
        best = max(rows, key=lambda r: r[1]) if rows else None
    return {"phase4_runs": comp.get("n_runs", 0), "best_on_test_seen": {"agent": best[0], "reward": best[1]} if best else None,
            "references": (comp.get("references") or {}).get("test_seen"),
            "adaptation_available": adaptation()["available"], "optuna_available": optuna_results()["available"]}


def export(fmt: str) -> tuple:
    comp = comparison()
    if not comp["available"]:
        raise FileNotFoundError(comp["reason"])
    if fmt == "json":
        return json.dumps({"comparison": comp, "adaptation": adaptation(), "optuna": optuna_results()}, indent=2), "application/json"
    rows = []
    for study, s in comp["studies"].items():
        for n, a in s["agents"].items():
            for sp in SPLITS:
                row = {"study": study, "agent": n, "split": sp, "n_seeds": a["splits"][sp]["mean_episode_reward"]["n"]}
                for m in METRICS:
                    c = a["splits"][sp][m]
                    row[f"{m}_mean"], row[f"{m}_sd"] = c["mean"], c["sd"]
                rows.append(row)
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue(), "text/csv"
    md = ["# Algorithm comparison (synthetic simulator)", "", "| study | agent | split | n | reward | mitigation | FPR | latency ms |", "|---|---|---|---|---|---|---|---|"]
    f = lambda v, d: "n/a" if v is None else f"{v:.{d}f}"  # noqa: E731
    for r in rows:
        md.append(f"| {r['study']} | {r['agent']} | {r['split']} | {r['n_seeds']} | {f(r['mean_episode_reward_mean'], 2)} ± {f(r['mean_episode_reward_sd'], 2)} | "
                  f"{f(r['mitigation_rate_mean'], 3)} | {f(r['false_positive_rate_mean'], 3)} | {f(r['mean_latency_ms_mean'], 1)} |")
    return "\n".join(md), "text/markdown"


def multi_agent() -> dict:
    d = RESULTS_DIR / "phase6"
    runs = [json.loads(l) for p in sorted(d.glob("runs_*.jsonl")) for l in p.read_text().splitlines() if l.strip()] if d.exists() else []
    if not runs:
        return {"available": False, "reason": "results/phase6 has no runs; run `python -m experiments.multi_agent_experiment run`"}
    out = {"available": True, "n_runs": len(runs), "references": _load_json(d / "references.json"), "learners": {}, "paired": {}}
    for name in sorted({r["name"] for r in runs}):
        rs = [r for r in runs if r["name"] == name]
        out["learners"][name] = {"seeds": sorted(r["seed"] for r in rs),
                                 "splits": {sp: {m: mean_ci([r[sp][m] for r in rs]) for m in METRICS if m in rs[0][sp]} for sp in SPLITS}}
    if {"qmix", "iql"} <= set(out["learners"]):
        q = {r["seed"]: r for r in runs if r["name"] == "qmix"}
        i = {r["seed"]: r for r in runs if r["name"] == "iql"}
        common = sorted(set(q) & set(i))
        out["paired"] = {sp: paired_comparison([q[s][sp]["mean_episode_reward"] for s in common],
                                               [i[s][sp]["mean_episode_reward"] for s in common]) for sp in SPLITS}
    return _nan_to_none(out)
