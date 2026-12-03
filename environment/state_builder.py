"""Builds the normalised observation vector.

Observation = [scaled traffic features] + [system state] + [active mitigation].
Ground-truth labels, attack types and malicious volumes are NEVER included.

Synthetic observation (14 dims):

  rps                   window request rate / 2000
  burst_intensity       peak-to-mean ratio / 6
  failed_auth_ratio     failed auth / attempts
  src_ip_diversity      unique source IPs / requests
  endpoint_diversity    normalised endpoint entropy
  session_duration      mean session seconds / 1200
  interarrival_cv       inter-arrival coefficient of variation / 2.5
  user_agent_diversity  unique user agents / requests
  connection_count      open connections / 2000
  cpu_util              server CPU (0-1), from the previous step
  queue_util            request queue fill (0-1), from the previous step
  network_load          admitted load / (1.5 * capacity), from the previous step
  block_level           decaying memory of recent BLOCK actions
  limit_level           decaying memory of recent RATE_LIMIT actions
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

SYSTEM_FEATURES = ("cpu_util", "queue_util", "network_load", "block_level", "limit_level")


@dataclass
class FeatureScaler:
    """Clipped min-max scaler. For datasets it is fitted on training data only."""
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        self.lo = np.asarray(self.lo, dtype=np.float64)
        self.hi = np.asarray(self.hi, dtype=np.float64)
        if self.lo.shape != self.hi.shape:
            raise ValueError("lo and hi must have the same shape")
        if np.any(self.hi <= self.lo):
            raise ValueError("every hi must be strictly greater than lo")

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(x, dtype=np.float64) - self.lo) / (self.hi - self.lo), 0.0, 1.0)

    def to_dict(self) -> Dict[str, list]:
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist()}

    @classmethod
    def from_dict(cls, d: Dict[str, list]) -> "FeatureScaler":
        return cls(np.array(d["lo"]), np.array(d["hi"]))


SYNTHETIC_SCALER = FeatureScaler(
    lo=np.zeros(9), hi=np.array([2000.0, 6.0, 1.0, 1.0, 1.0, 1200.0, 2.5, 1.0, 2000.0]),
)


class StateBuilder:
    def __init__(self, traffic_feature_names: Sequence[str], scaler: FeatureScaler):
        self.traffic_feature_names = tuple(traffic_feature_names)
        if len(scaler.lo) != len(self.traffic_feature_names):
            raise ValueError("scaler dimension does not match number of traffic features")
        self.scaler = scaler
        self.feature_names = self.traffic_feature_names + SYSTEM_FEATURES

    @property
    def dim(self) -> int:
        return len(self.feature_names)

    def build(self, raw_features: np.ndarray, system_state) -> np.ndarray:
        raw = np.asarray(raw_features, dtype=np.float64)
        if raw.shape != (len(self.traffic_feature_names),):
            raise ValueError(f"expected {len(self.traffic_feature_names)} traffic features, got {raw.shape}")
        if not np.all(np.isfinite(raw)):
            raise ValueError("traffic features contain NaN/inf")
        obs = np.concatenate([self.scaler.transform(raw), system_state.as_array()])
        return obs.astype(np.float32)
