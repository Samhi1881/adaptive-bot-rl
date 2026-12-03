"""Optuna tuning of Double DQN + PER on the synthetic simulator.

    python -m experiments.tune_optuna --trials 20
Protocol: the objective is the mean greedy return on VALIDATION scenarios, averaged over 2 tuning seeds
(100, 101) with a shortened budget (150 episodes). TEST data is never touched during tuning.
Afterwards the best parameters and the untuned defaults are retrained with 6 FRESH seeds (200-205) at the full
300-episode budget and compared on the test splits (paired). Everything is written to results/phase4/optuna.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agents.factory import build_agent
from agents.trainer import train
from environment.factory import make_synthetic_env
from evaluation.metrics import evaluate
from evaluation.statistical_tests import mean_ci, paired_comparison
from experiments.phase4 import EVAL_SEEDS, LENGTH, TRAIN_SCENARIOS, eval_factory

OUT = Path("results/phase4/optuna.json")


def fit(params, seed, episodes):
    env = make_synthetic_env(TRAIN_SCENARIOS, split="train", reward="security_fp", length=LENGTH)
    agent = build_agent("double_dqn_per", env, seed=seed, explore_decay_steps=int(0.6 * episodes * LENGTH), **params)
    train(agent, env, episodes=episodes, seed=seed)
    return agent


def main(argv=None):
    import optuna
    import torch
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--tune-episodes", type=int, default=150)
    ap.add_argument("--from-log", type=Path, default=None,
                    help="skip the search and reuse the 'trial N: value {params}' lines of an earlier run's log "
                         "(used after a crash in the re-evaluation stage; the search itself is unchanged)")
    a = ap.parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        p = dict(lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
                 gamma=trial.suggest_float("gamma", 0.8, 0.99),
                 batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
                 target_update_every=trial.suggest_categorical("target_update_every", [200, 500, 1000, 2000]),
                 per_alpha=trial.suggest_float("per_alpha", 0.3, 0.9),
                 hidden=tuple(int(x) for x in trial.suggest_categorical("hidden", ["64x64", "128x128", "256x256"]).split("x")))
        vals = [evaluate(fit(p, s, a.tune_episodes), eval_factory("val", TRAIN_SCENARIOS), EVAL_SEEDS)["mean_episode_reward"]
                for s in (100, 101)]
        print(f"trial {trial.number}: {np.mean(vals):.2f} {trial.params}", flush=True)
        return float(np.mean(vals))

    if a.from_log:
        import ast
        trials = []
        for line in a.from_log.read_text().splitlines():
            if line.startswith("trial "):
                head, rest = line.split(":", 1)
                val, params = rest.strip().split(" ", 1)
                trials.append({"number": int(head.split()[1]), "value": float(val), "params": ast.literal_eval(params)})
        best = dict(max(trials, key=lambda t: t["value"])["params"])
    else:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=a.trials)
        best = dict(study.best_params)
        trials = [{"number": t.number, "value": t.value, "params": t.params} for t in study.trials]
    best["hidden"] = tuple(int(x) for x in best["hidden"].split("x"))
    res = {"trials": trials,
           "best_params": {k: list(v) if isinstance(v, tuple) else v for k, v in best.items()}, "retrain": {}}
    for tag, params in (("default", {}), ("tuned", best)):
        rows = []
        for s in range(200, 206):
            ag = fit(params, s, 300)
            rows.append({tag_: evaluate(ag, eval_factory(split, sc), EVAL_SEEDS)["mean_episode_reward"]
                         for tag_, split, sc in (("val", "val", TRAIN_SCENARIOS), ("test_seen", "test", TRAIN_SCENARIOS),
                                                 ("test_unseen", "test", ["unseen_mixed"]))})
            print(tag, s, rows[-1], flush=True)
        res["retrain"][tag] = rows
    res["paired_tuned_minus_default"] = {sp: paired_comparison([r[sp] for r in res["retrain"]["tuned"]],
                                                               [r[sp] for r in res["retrain"]["default"]])
                                         for sp in ("val", "test_seen", "test_unseen")}
    res["mean_ci"] = {tag: {sp: mean_ci([r[sp] for r in rows]) for sp in rows[0]} for tag, rows in res["retrain"].items()}
    OUT.write_text(json.dumps(res, indent=2, default=lambda o: None if o != o else float(o)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
