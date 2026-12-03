"""Non-stationary traffic: distribution-shift specifications with configurable severity and timing.

Two shift mechanisms (both change only the TRAFFIC DISTRIBUTION; action effects stay fixed):

  attack-mix shift   the post-shift regime contains attack families the pre-shift regime never had.
  mimicry drift      attacker features move toward ordinary-user behaviour by `severity` in [0, 1]:
                         mean' = (1 - severity) * mean + severity * normal_browsing_mean
                     (volume is unchanged). This also changes the source concentration the simulator
                     uses for BLOCK precision. The direction depends on the attack: HTTP-flood and
                     scraping sources start concentrated and become more diverse (BLOCK collateral
                     rises, measured 0.16 -> 0.41 for the flood at severity 0 -> 0.9), whereas the
                     distributed botnet starts more diverse than normal traffic and becomes MORE
                     concentrated (collateral falls 0.55 -> 0.46). Mimicry is therefore not uniformly
                     "harder"; it changes which mitigation is appropriate.
  volume surge       `attack_volume_scale` multiplies attack volumes.

Timing:
  * between episodes  - a run trains on the pre-shift regime for `shift_episode` episodes, then the
                        regime switches (used by the adaptation experiments).
  * inside an episode - `ShiftedWindowSource` switches regime at window `shift_step`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Sequence

import numpy as np

from environment.state_builder import SYNTHETIC_SCALER
from environment.traffic_generator import SyntheticWindowSource, TrafficGenerator
from environment.traffic_scenarios import (
    CAPACITY_RPS, PROFILES, TRAFFIC_FEATURES, ComponentProfile, build_scenario,
)

MIMICRY_FEATURES = tuple(f for f in TRAFFIC_FEATURES if f != "rps")

PRE_VOLUMETRIC = ("normal", "flash_crowd", "benign_crawler", "high_volume_attack")
POST_STEALTH = ("distributed_attack", "low_and_slow", "credential_stuffing", "scraping", "crawler_vs_scraper")


def mimicry_profiles(severity: float, features: Sequence[str] = MIMICRY_FEATURES) -> Dict[str, ComponentProfile]:
    """Profiles where every malicious component drifts toward `normal_browsing` by `severity`."""
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be in [0, 1]")
    ref = PROFILES["normal_browsing"].mean
    out: Dict[str, ComponentProfile] = {}
    for name, p in PROFILES.items():
        if not p.malicious or severity == 0.0:
            out[name] = p
            continue
        mean = dict(p.mean)
        for f in features:
            mean[f] = (1.0 - severity) * p.mean[f] + severity * ref[f]
        out[name] = replace(p, mean=mean)
    return out


@dataclass
class Regime:
    scenarios: Sequence[str]
    severity: float = 0.0              # mimicry severity
    attack_volume_scale: float = 1.0

    def validate(self) -> "Regime":
        if not self.scenarios:
            raise ValueError("regime needs at least one scenario")
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError("severity must be in [0, 1]")
        if self.attack_volume_scale <= 0:
            raise ValueError("attack_volume_scale must be > 0")
        for s in self.scenarios:
            build_scenario(s, "train", 0, 20)          # raises on unknown names
        return self


@dataclass
class ShiftSpec:
    pre: Regime = field(default_factory=lambda: Regime(PRE_VOLUMETRIC))
    post: Regime = field(default_factory=lambda: Regime(POST_STEALTH, severity=0.3))
    shift_episode: int = 300           # timing for between-episode shifts
    shift_step: int = 60               # timing for in-episode shifts
    name: str = "volumetric_to_stealth"

    def validate(self) -> "ShiftSpec":
        self.pre.validate()
        self.post.validate()
        if self.shift_episode < 1 or self.shift_step < 1:
            raise ValueError("shift_episode and shift_step must be >= 1")
        return self


def make_regime_source(regime: Regime, split: str = "train", length: int = 120, noise_scale: float = 1.0):
    return SyntheticWindowSource(
        regime.scenarios, split=split, length=length, noise_scale=noise_scale,
        profiles=mimicry_profiles(regime.severity) if regime.severity > 0 else None,
        attack_volume_scale=regime.attack_volume_scale)


def make_regime_env(regime: Regime, split: str = "train", length: int = 120, reward: str = "security_fp", **kw):
    from environment.traffic_env import BotTrafficEnv
    src = make_regime_source(regime.validate(), split, length)
    kw.setdefault("max_steps", length)
    return BotTrafficEnv(src, reward=reward, **kw)


class ShiftedWindowSource:
    """Inside one episode: windows [0, shift_step) come from `pre`, the rest from `post`.
    Time index keeps counting, so the system state (queues, mitigation memory) carries across the shift."""
    feature_names = TRAFFIC_FEATURES
    capacity = CAPACITY_RPS

    def __init__(self, spec: ShiftSpec, split: str = "train", length: int = 120, noise_scale: float = 1.0):
        spec.validate()
        if not 1 <= spec.shift_step < length:
            raise ValueError("need 1 <= shift_step < length")
        self.spec, self.split, self.length = spec, split, length
        self.scaler = SYNTHETIC_SCALER
        self._pre = make_regime_source(spec.pre, split, length, noise_scale)
        self._post = make_regime_source(spec.post, split, length, noise_scale)
        self._t = 0
        self._ready = False

    def reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self._pre.reset(int(rng.integers(0, 2**31 - 1)))
        self._post.reset(int(rng.integers(0, 2**31 - 1)))
        self._t, self._ready = 0, True

    @property
    def shifted(self) -> bool:
        return self._t > self.spec.shift_step

    def next_window(self):
        if not self._ready:
            raise RuntimeError("reset() must be called before next_window()")
        t = self._t
        w_pre, w_post = self._pre.next_window(), self._post.next_window()
        self._t += 1
        w = w_pre if t < self.spec.shift_step else w_post
        if w is None:
            return None
        w.t = t
        return w
