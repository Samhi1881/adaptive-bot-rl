"""Synthetic traffic generator and window source.

A *window source* is anything that yields `TrafficWindow` objects and exposes
`feature_names`, `scaler`, `capacity`, `reset(seed)` and `next_window()`.
`SyntheticWindowSource` is the simulator-backed implementation; the
dataset-backed one lives in `dataset_source.py`.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .attack_traits import SYNTHETIC_TRAITS
from .state_builder import FeatureScaler, SYNTHETIC_SCALER
from .traffic_scenarios import (
    CAPACITY_RPS, PROFILES, TRAFFIC_FEATURES, TrafficScenario, build_scenario,
)
from .window import TrafficWindow

_IDX = {n: i for i, n in enumerate(TRAFFIC_FEATURES)}
_RATIO = ("failed_auth_ratio", "src_ip_diversity", "endpoint_diversity", "user_agent_diversity")
_CONN_WEIGHTED = ("session_duration",)


class TrafficGenerator:
    """Generates the windows of one scenario, deterministically given the seed."""

    def __init__(self, scenario: TrafficScenario, seed: int = 0, noise_scale: float = 1.0,
                 diurnal_period: int = 60, profiles=None, attack_volume_scale: float = 1.0):
        if noise_scale < 0:
            raise ValueError("noise_scale must be >= 0")
        if attack_volume_scale <= 0:
            raise ValueError("attack_volume_scale must be > 0")
        self.profiles = profiles if profiles is not None else PROFILES
        self.attack_volume_scale = attack_volume_scale
        self.scenario = scenario
        self.noise_scale = noise_scale
        self.diurnal_period = diurnal_period
        self.rng = np.random.default_rng(seed)
        self.t = 0

    def _draw(self, name: str, intensity: float) -> np.ndarray:
        p = self.profiles[name]
        f = np.zeros(len(TRAFFIC_FEATURES))
        for feat, mu in p.mean.items():
            f[_IDX[feat]] = self.rng.normal(mu, p.std[feat] * self.noise_scale)
        f[_IDX["connection_count"]] *= intensity
        return f

    def next_window(self) -> Optional[TrafficWindow]:
        if self.t >= self.scenario.length:
            return None
        t = self.t
        self.t += 1
        legit, attacks = self.scenario.active(t)
        diurnal = 0.85 + 0.15 * np.sin(2 * np.pi * t / self.diurnal_period)

        comps = []  # (name, volume, features)
        for name, inten in list(legit.items()) + list(attacks.items()):
            vol = self.profiles[name].rps * inten * self.rng.lognormal(0.0, 0.15)
            if not self.profiles[name].malicious:
                vol *= diurnal
            else:
                vol *= self.attack_volume_scale
            comps.append((name, float(vol), self._draw(name, inten)))

        vols = np.array([c[1] for c in comps])
        feats = np.stack([c[2] for c in comps])
        conns = np.maximum(feats[:, _IDX["connection_count"]], 0.0)
        mix = np.zeros(len(TRAFFIC_FEATURES))
        wv = vols / max(vols.sum(), 1e-9)
        wc = conns / max(conns.sum(), 1e-9)
        for feat, i in _IDX.items():
            if feat == "rps":
                mix[i] = vols.sum()
            elif feat == "connection_count":
                mix[i] = conns.sum()
            elif feat in _CONN_WEIGHTED:
                mix[i] = float(wc @ feats[:, i])
            else:
                mix[i] = float(wv @ feats[:, i])
        for feat in _RATIO:
            mix[_IDX[feat]] = float(np.clip(mix[_IDX[feat]], 0.0, 1.0))
        mix[_IDX["burst_intensity"]] = max(mix[_IDX["burst_intensity"]], 1.0)
        mix[_IDX["session_duration"]] = max(mix[_IDX["session_duration"]], 0.5)
        mix[_IDX["interarrival_cv"]] = max(mix[_IDX["interarrival_cv"]], 0.05)

        mal = [(n, v, f) for n, v, f in comps if self.profiles[n].malicious]
        leg = [(n, v, f) for n, v, f in comps if not self.profiles[n].malicious]
        mal_vol = float(sum(v for _, v, _ in mal))
        leg_vol = float(sum(v for _, v, _ in leg))
        meta = {
            "mal_rate_limit_eff": 0.0, "mal_challenge_eff": 0.0, "mal_targetability": 0.0,
            "mal_severity": 1.0, "legit_burstiness": 0.0,
        }
        if mal_vol > 0:
            w = np.array([v for _, v, _ in mal]) / mal_vol
            tr = [SYNTHETIC_TRAITS[n] for n, _, _ in mal]
            meta["mal_rate_limit_eff"] = float(w @ [x.rate_limit_eff for x in tr])
            meta["mal_challenge_eff"] = float(w @ [x.challenge_eff for x in tr])
            meta["mal_severity"] = float(w @ [x.severity for x in tr])
            div = np.clip([f[_IDX["src_ip_diversity"]] for _, _, f in mal], 0, 1)
            meta["mal_targetability"] = float(1.0 - w @ div)
        if leg_vol > 0:
            w = np.array([v for _, v, _ in leg]) / leg_vol
            meta["legit_burstiness"] = float(w @ [self.profiles[n].burstiness for n, _, _ in leg])

        attack_type = max(mal, key=lambda c: c[1])[0] if mal else "none"
        legit_class = max(leg, key=lambda c: c[1])[0] if leg else "none"
        return TrafficWindow(features=mix.astype(np.float64), legit_volume=leg_vol, mal_volume=mal_vol,
                             attack_type=attack_type, legit_class=legit_class, t=t, meta=meta)


class SyntheticWindowSource:
    """Draws a fresh scenario (random timing/intensity) every episode."""

    feature_names = TRAFFIC_FEATURES
    capacity = CAPACITY_RPS

    def __init__(self, scenario_names: Sequence[str] = ("mixed",), split: str = "train",
                 length: int = 200, noise_scale: float = 1.0, scaler: Optional[FeatureScaler] = None,
                 profiles=None, attack_volume_scale: float = 1.0):
        self.scenario_names: List[str] = list(scenario_names)
        if not self.scenario_names:
            raise ValueError("scenario_names must not be empty")
        for n in self.scenario_names:                # fail early on bad names/splits
            build_scenario(n, split, 0, length)
        self.split = split
        self.length = length
        self.noise_scale = noise_scale
        self.profiles, self.attack_volume_scale = profiles, attack_volume_scale
        self.scaler = scaler or SYNTHETIC_SCALER
        self._gen: Optional[TrafficGenerator] = None
        self.current_scenario: Optional[TrafficScenario] = None

    def reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        name = self.scenario_names[int(rng.integers(0, len(self.scenario_names)))]
        self.current_scenario = build_scenario(name, self.split, int(rng.integers(0, 2**31 - 1)), self.length)
        self._gen = TrafficGenerator(self.current_scenario, int(rng.integers(0, 2**31 - 1)), self.noise_scale,
                                     profiles=self.profiles, attack_volume_scale=self.attack_volume_scale)

    def next_window(self) -> Optional[TrafficWindow]:
        if self._gen is None:
            raise RuntimeError("reset() must be called before next_window()")
        return self._gen.next_window()
