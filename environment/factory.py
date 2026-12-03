"""Convenience constructors for environments."""
from __future__ import annotations

from typing import Optional, Sequence

from .action_executor import ActionEffectsConfig
from .reward_function import RewardWeights
from .traffic_env import BotTrafficEnv
from .traffic_generator import SyntheticWindowSource


def make_synthetic_env(scenarios: Sequence[str] | str = ("mixed",), split: str = "train",
                       reward: RewardWeights | str = "security_fp", length: int = 200,
                       noise_scale: float = 1.0, effects: Optional[ActionEffectsConfig] = None,
                       profiles=None, attack_volume_scale: float = 1.0, **env_kwargs) -> BotTrafficEnv:
    if isinstance(scenarios, str):
        scenarios = (scenarios,)
    src = SyntheticWindowSource(scenarios, split=split, length=length, noise_scale=noise_scale,
                                profiles=profiles, attack_volume_scale=attack_volume_scale)
    env_kwargs.setdefault("max_steps", length)
    return BotTrafficEnv(src, reward=reward, effects=effects, **env_kwargs)


def make_dataset_env(processed_dir: str, split: str = "train", mode: str = "natural",
                     reward: RewardWeights | str = "security_fp", episode_length: int = 128,
                     effects: Optional[ActionEffectsConfig] = None, **kwargs) -> BotTrafficEnv:
    from .dataset_source import DatasetWindowSource  # lazy: needs pandas/pyarrow + processed data
    src = DatasetWindowSource(processed_dir, split=split, mode=mode, episode_length=episode_length,
                              **{k: v for k, v in kwargs.items() if k in ("holdout_attack_types", "only_attack_types", "overlay")})
    env_kwargs = {k: v for k, v in kwargs.items() if k not in ("holdout_attack_types", "only_attack_types", "overlay")}
    env_kwargs.setdefault("max_steps", episode_length)
    return BotTrafficEnv(src, reward=reward, effects=effects, **env_kwargs)
