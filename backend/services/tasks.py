"""Worker functions run by the JobManager. They call the same library code as the experiment scripts."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from adaptive.adaptation_evaluation import adaptation_metrics, normalized, run_adaptation
from adaptive.adaptive_replay import snapshot
from adaptive.distribution_shift import Regime, POST_STEALTH, PRE_VOLUMETRIC, make_regime_env
from agents.factory import build_agent
from agents.trainer import train
from evaluation.metrics import OracleAgent, evaluate, mean_return

from .common import CKPT_DIR, RUNS_DIR, build_learning_agent, make_env
from .jobs import Job

REF_SEEDS = list(range(7000, 7010))


def model_paths(model_id: str):
    return CKPT_DIR / f"{model_id}.pt", CKPT_DIR / f"{model_id}.pkl", CKPT_DIR / f"{model_id}.json"


def find_checkpoint(model_id: str) -> Optional[Path]:
    if "/" in model_id or ".." in model_id:
        return None                                        # no path tricks
    for p in model_paths(model_id)[:2]:
        if p.exists():
            return p
    return None


def train_task(job: Job, req) -> dict:
    env = make_env(req.env, "train")
    agent = build_learning_agent(req.agent, env, req.seed, req.hyperparams, req.episodes)
    ev_factory = (lambda: make_env(req.env, "val")) if req.eval_every else None
    pt, pkl, meta_path = model_paths(job.id)
    ext_path = pt if hasattr(agent, "cfg") else pkl
    best_path = str(ext_path.with_name(f"{job.id}_best{ext_path.suffix}")) if ev_factory else None
    job.emit({"type": "start", "agent": req.agent, "episodes": req.episodes, "obs_dim": int(env.observation_space.shape[0])})

    def cb(rec):
        job.emit({"type": "episode", **rec})

    hist = train(agent, env, episodes=req.episodes, seed=req.seed, callback=cb, stop_event=job.stop_event,
                 eval_env_factory=ev_factory, eval_every=req.eval_every, best_path=best_path,
                 checkpoint_path=str(ext_path), checkpoint_every=max(1, req.episodes // 5),
                 tb_dir=str(RUNS_DIR / job.id / "tb"))
    agent.save(ext_path)
    job.model_id = job.id
    summary = evaluate(agent, lambda: make_env(req.env, "val"), range(5000, 5010)) if hist else {}
    meta_path.write_text(json.dumps({"id": job.id, "agent": req.agent, "env": req.env.model_dump(),
                                     "episodes_trained": len(hist), "seed": req.seed, "hyperparams": req.hyperparams,
                                     "val_summary": summary, "created": time.time(), "note": req.note},
                                    default=lambda o: None if o != o else float(o), indent=2))
    return {"episodes_trained": len(hist), "checkpoint": ext_path.name, "val_summary": summary}


def adaptation_task(job: Job, req) -> dict:
    """Pre-train Double DQN on the volumetric regime, then adapt to the stealth regime with each chosen strategy."""
    L = 120
    pre, post = Regime(PRE_VOLUMETRIC, attack_volume_scale=req.attack_volume_scale), \
        Regime(POST_STEALTH, severity=req.severity, attack_volume_scale=req.attack_volume_scale)

    def levels(regime):
        f = lambda: make_regime_env(regime, split="val", length=L)  # noqa: E731
        env = f()
        return (mean_return(build_agent("random", env, 0), f, REF_SEEDS, greedy=False),
                mean_return(OracleAgent(env), lambda: env, REF_SEEDS), f)

    env = make_regime_env(pre, length=L)
    base = build_agent("double_dqn", env, seed=req.seed, explore_decay_steps=int(0.6 * req.pre_episodes * L))
    job.emit({"type": "phase", "phase": "pretrain", "episodes": req.pre_episodes})
    hist = train(base, env, episodes=req.pre_episodes, seed=req.seed, stop_event=job.stop_event,
                 callback=lambda r: job.emit({"type": "episode", "phase": "pretrain", "episode": r["episode"],
                                              "reward": r["reward"], "reward_ma": r["reward_ma"]}))
    pre_rand, pre_orc, pre_eval = levels(pre)
    pre_score = normalized(mean_return(base, pre_eval, REF_SEEDS), pre_rand, pre_orc)
    post_rand, post_orc, post_eval = levels(post)
    snap = snapshot(base)
    out = {"pre_score": pre_score, "post_random": post_rand, "post_oracle": post_orc, "strategies": {}}
    for strat in req.strategies:
        if job.stop_event.is_set():
            break
        job.emit({"type": "phase", "phase": "adapt", "strategy": strat})
        res = run_adaptation(snap, strat, lambda: make_regime_env(post, length=L), post_eval, post_rand, post_orc,
                             episodes=req.post_episodes, eval_every=max(1, req.post_episodes // 8), eval_episodes=6,
                             seed=req.seed, pre_returns=[h["reward"] for h in hist[-30:]])
        res["metrics"] = adaptation_metrics(res["episodes"], res["score"], pre_score)
        out["strategies"][strat] = res
        job.emit({"type": "adaptation", "strategy": strat, "episodes": res["episodes"], "score": res["score"],
                  "metrics": res["metrics"]})
    return out


def tune_task(job: Job, req) -> dict:
    """Small Optuna study for Double DQN + PER, tuned on VALIDATION scenarios only."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from experiments.phase4 import TRAIN_SCENARIOS

    def fit(p, seed):
        env = make_env(_spec(TRAIN_SCENARIOS), "train")
        a = build_learning_agent("double_dqn_per", env, seed, p, req.episodes)
        train(a, env, episodes=req.episodes, seed=seed, stop_event=job.stop_event)
        return a

    def objective(trial):
        if job.stop_event.is_set():
            trial.study.stop()
        p = {"lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True), "gamma": trial.suggest_float("gamma", 0.8, 0.99),
             "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
             "per_alpha": trial.suggest_float("per_alpha", 0.3, 0.9)}
        v = evaluate(fit(p, req.seed), lambda: make_env(_spec(TRAIN_SCENARIOS), "val"), range(5000, 5010))["mean_episode_reward"]
        job.emit({"type": "trial", "number": trial.number, "value": v, "params": p})
        return float(v)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=req.seed))
    study.optimize(objective, n_trials=req.trials)
    return {"best_value": study.best_value, "best_params": study.best_params,
            "trials": [{"number": t.number, "value": t.value, "params": t.params} for t in study.trials if t.value is not None]}


def _spec(scenarios):
    from backend.schemas.models import EnvSpec
    return EnvSpec(scenarios=list(scenarios))
