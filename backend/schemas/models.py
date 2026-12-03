"""Request/response schemas. Every incoming request is validated here (types, ranges, known names)."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from agents.factory import ALL_AGENTS, LEARNING_AGENTS
from environment.reward_function import REWARD_PRESETS
from environment.traffic_scenarios import SCENARIO_NAMES

# Hyper-parameters a client may override, with their allowed types. Anything else is rejected.
HYPERPARAM_TYPES: Dict[str, type] = {
    "lr": float, "gamma": float, "batch_size": int, "buffer_capacity": int, "learning_starts": int,
    "target_update_every": int, "tau": float, "per_alpha": float, "per_beta_start": float,
    "explore_start": float, "explore_end": float, "explore_decay_steps": int,
    "exploration": str, "hidden": list,
}
SplitName = Literal["train", "val", "test"]


def _check_scenarios(v: List[str], split: str = "train") -> List[str]:
    bad = [s for s in v if s not in SCENARIO_NAMES]
    if bad:
        raise ValueError(f"unknown scenario(s) {bad}; choose from {list(SCENARIO_NAMES)}")
    if not v:
        raise ValueError("at least one scenario is required")
    return v


class EnvSpec(BaseModel):
    source: Literal["synthetic", "dataset"] = "synthetic"
    scenarios: List[str] = Field(default_factory=lambda: ["mixed"])
    reward: str = "security_fp"
    length: int = Field(120, ge=20, le=1000)
    attack_volume_scale: float = Field(1.0, gt=0, le=5)
    dataset_mode: Literal["natural", "mixed"] = "mixed"

    @field_validator("scenarios")
    @classmethod
    def _sc(cls, v):
        return _check_scenarios(v)

    @field_validator("reward")
    @classmethod
    def _rw(cls, v):
        if v not in REWARD_PRESETS:
            raise ValueError(f"unknown reward preset; choose from {list(REWARD_PRESETS)}")
        return v


class TrainRequest(BaseModel):
    agent: str
    episodes: int = Field(100, ge=1, le=5000)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    env: EnvSpec = Field(default_factory=EnvSpec)
    hyperparams: Dict[str, Any] = Field(default_factory=dict)
    eval_every: int = Field(0, ge=0, le=1000)
    note: str = Field("", max_length=200)

    @field_validator("agent")
    @classmethod
    def _agent(cls, v):
        if v not in LEARNING_AGENTS:
            raise ValueError(f"agent must be a learning agent: {list(LEARNING_AGENTS)}")
        return v

    @field_validator("hyperparams")
    @classmethod
    def _hp(cls, v):
        for k, val in v.items():
            if k not in HYPERPARAM_TYPES:
                raise ValueError(f"unknown hyper-parameter {k!r}; allowed: {sorted(HYPERPARAM_TYPES)}")
            want = HYPERPARAM_TYPES[k]
            if want is float and isinstance(val, (int, float)) and not isinstance(val, bool):
                continue
            if not isinstance(val, want) or isinstance(val, bool):
                raise ValueError(f"hyper-parameter {k!r} must be {want.__name__}")
        return v


class EvaluateRequest(BaseModel):
    model_id: Optional[str] = None
    baseline: Optional[Literal["random", "always_allow", "always_block", "rule_based", "oracle"]] = None
    split: SplitName = "val"
    env: EnvSpec = Field(default_factory=EnvSpec)
    episodes: int = Field(10, ge=1, le=100)
    seed: int = Field(5000, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _one(self):
        if (self.model_id is None) == (self.baseline is None):
            raise ValueError("give exactly one of model_id or baseline")
        return self


class SimStart(BaseModel):
    model_id: Optional[str] = None
    baseline: Optional[Literal["random", "always_allow", "always_block", "rule_based", "oracle"]] = "rule_based"
    env: EnvSpec = Field(default_factory=EnvSpec)
    split: SplitName = "val"
    seed: int = Field(0, ge=0, le=2**31 - 1)


class SimStep(BaseModel):
    n: int = Field(1, ge=1, le=200)
    action: Optional[int] = Field(None, ge=0, le=4, description="manual override; omit to let the agent act")


class ReplayRequest(BaseModel):
    model_id: Optional[str] = None
    baseline: Optional[Literal["random", "always_allow", "always_block", "rule_based", "oracle"]] = "rule_based"
    env: EnvSpec = Field(default_factory=EnvSpec)
    split: SplitName = "val"
    seed: int = Field(0, ge=0, le=2**31 - 1)


class AdaptationRequest(BaseModel):
    pre_episodes: int = Field(60, ge=10, le=1000)
    post_episodes: int = Field(40, ge=5, le=500)
    severity: float = Field(0.3, ge=0, le=1)
    attack_volume_scale: float = Field(1.0, gt=0, le=5)
    strategies: List[Literal["static", "continued", "recent_replay", "per", "adaptive_exploration"]] = \
        Field(default_factory=lambda: ["static", "continued"])
    seed: int = Field(0, ge=0, le=1000)

    @field_validator("strategies")
    @classmethod
    def _s(cls, v):
        if not v:
            raise ValueError("choose at least one strategy")
        return list(dict.fromkeys(v))


class TuneRequest(BaseModel):
    trials: int = Field(4, ge=1, le=50)
    episodes: int = Field(40, ge=10, le=500)
    seed: int = Field(0, ge=0, le=1000)


class MarlTrainRequest(BaseModel):
    algo: Literal["qmix", "iql"] = "qmix"
    episodes: int = Field(60, ge=1, le=2000)
    seed: int = Field(0, ge=0, le=2**31 - 1)
    n_gateways: int = Field(3, ge=2, le=6)
    scenarios: List[str] = Field(default_factory=lambda: ["mixed"])
    reward: str = "security_fp"
    length: int = Field(120, ge=20, le=500)

    @field_validator("scenarios")
    @classmethod
    def _sc(cls, v):
        return _check_scenarios(v)

    @field_validator("reward")
    @classmethod
    def _rw(cls, v):
        if v not in REWARD_PRESETS:
            raise ValueError(f"unknown reward preset; choose from {list(REWARD_PRESETS)}")
        return v


class MarlRolloutRequest(BaseModel):
    model_id: Optional[str] = None
    baseline: Optional[Literal["rule_based", "always_allow", "random"]] = None
    n_gateways: int = Field(3, ge=2, le=6)
    scenarios: List[str] = Field(default_factory=lambda: ["mixed"])
    reward: str = "security_fp"
    length: int = Field(120, ge=20, le=500)
    split: SplitName = "val"
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @field_validator("scenarios")
    @classmethod
    def _sc(cls, v):
        return _check_scenarios(v)

    @model_validator(mode="after")
    def _one(self):
        if (self.model_id is None) == (self.baseline is None):
            raise ValueError("give exactly one of model_id or baseline")
        return self


class AnalyzeRequest(BaseModel):
    """Either a raw observation (scaled 0-1 traffic features) or replay parameters + a step index."""
    observation: Optional[Dict[str, float]] = None
    agent_action: Optional[str] = None
    model_id: Optional[str] = None
    baseline: Optional[Literal["random", "always_allow", "always_block", "rule_based", "oracle"]] = "rule_based"
    env: EnvSpec = Field(default_factory=EnvSpec)
    split: SplitName = "val"
    seed: int = Field(0, ge=0, le=2**31 - 1)
    step: int = Field(0, ge=0, le=2000)
    use_llm: bool = False
