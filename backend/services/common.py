"""Shared helpers: environment construction, agent loading, paths."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from agents.factory import DQN_VARIANTS, build_agent, load_agent
from environment.factory import make_dataset_env, make_synthetic_env
from evaluation.metrics import OracleAgent

ROOT = Path(os.environ.get("BOTRL_ROOT", Path(__file__).resolve().parents[2]))
RUNS_DIR = Path(os.environ.get("BOTRL_RUNS", ROOT / "runs"))
CKPT_DIR = Path(os.environ.get("BOTRL_CKPT", ROOT / "checkpoints"))
RESULTS_DIR = Path(os.environ.get("BOTRL_RESULTS", ROOT / "results"))
PROCESSED_DIR = Path(os.environ.get("BOTRL_PROCESSED", ROOT / "data" / "processed" / "iot_sfc_v8"))


class DataUnavailable(Exception):
    """Raised when the dataset-backed environment is requested but the data has not been preprocessed."""


def dataset_ready() -> bool:
    return (PROCESSED_DIR / "windows.parquet").exists() and (PROCESSED_DIR / "preprocess_config.json").exists()


def make_env(spec, split: str = "train"):
    """spec: EnvSpec. Raises ValueError for bad scenario/split combos, DataUnavailable for a missing dataset."""
    if spec.source == "dataset":
        if not dataset_ready():
            raise DataUnavailable("IoT-SFC has not been preprocessed on this server (see the Dataset page)")
        return make_dataset_env(str(PROCESSED_DIR), split=split, mode=spec.dataset_mode, reward=spec.reward,
                                episode_length=spec.length)
    return make_synthetic_env(spec.scenarios, split=split, reward=spec.reward, length=spec.length,
                              attack_volume_scale=spec.attack_volume_scale)


def make_acting_agent(env, model_path: str | None, baseline: str | None):
    if model_path:
        return load_agent(model_path)
    if baseline == "oracle":
        return OracleAgent(env)
    return build_agent(baseline, env, seed=0)


def build_learning_agent(name: str, env, seed: int, hp: dict, episodes: int):
    hp = dict(hp)
    if name in DQN_VARIANTS:
        if "hidden" in hp:
            hp["hidden"] = tuple(int(x) for x in hp["hidden"])
        hp.setdefault("explore_decay_steps", max(1000, int(0.6 * episodes * env.max_steps)))
    else:                                             # tabular agents accept only these
        hp = {k: v for k, v in hp.items() if k in ("lr", "gamma", "exploration", "explore_start", "explore_end")}
        hp["explore_decay_steps"] = max(1000, int(0.6 * episodes * env.max_steps))
    return build_agent(name, env, seed=seed, **hp)
