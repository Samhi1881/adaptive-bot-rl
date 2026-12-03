"""Traffic component profiles and scenario definitions (synthetic simulator).

Each component draws the nine observable traffic features from a Gaussian
(mean, std). Profiles deliberately overlap: a flash crowd resembles a
distributed bot network on volume and source diversity, credential stuffing
resembles a busy login period on request rate, and low-and-slow attacks are
nearly invisible in volume and only show in connection count and session
length.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .attack_traits import SYNTHETIC_TRAITS

TRAFFIC_FEATURES: Tuple[str, ...] = (
    "rps",                    # requests per second (window total)
    "burst_intensity",        # peak / mean request rate over 100 ms sub-bins
    "failed_auth_ratio",      # failed authentications / auth attempts
    "src_ip_diversity",       # unique source IPs / requests
    "endpoint_diversity",     # normalised entropy of requested endpoints
    "session_duration",       # mean session length, seconds
    "interarrival_cv",        # coefficient of variation of inter-arrival times
    "user_agent_diversity",   # unique user agents / requests
    "connection_count",       # open connections
)

CAPACITY_RPS = 1000.0


@dataclass(frozen=True)
class ComponentProfile:
    name: str
    malicious: bool
    rps: float                                  # requests/s at intensity 1.0
    mean: Dict[str, float]
    std: Dict[str, float]
    burstiness: float = 0.0                     # legit sensitivity to throttling


def _profile(name, malicious, rps, burstiness=0.0, **feat) -> ComponentProfile:
    mean = {k: v[0] for k, v in feat.items()}
    std = {k: v[1] for k, v in feat.items()}
    return ComponentProfile(name, malicious, rps, mean, std, burstiness)


# fmt: off
PROFILES: Dict[str, ComponentProfile] = {p.name: p for p in [
    # ---- legitimate -------------------------------------------------------
    _profile("normal_browsing", False, 220, 0.20,
             burst_intensity=(1.6, .3), failed_auth_ratio=(.01, .01), src_ip_diversity=(.55, .10),
             endpoint_diversity=(.70, .10), session_duration=(180, 60), interarrival_cv=(1.1, .2),
             user_agent_diversity=(.50, .10), connection_count=(150, 30)),
    _profile("login_activity", False, 40, 0.30,
             burst_intensity=(1.8, .4), failed_auth_ratio=(.08, .04), src_ip_diversity=(.80, .08),
             endpoint_diversity=(.10, .05), session_duration=(30, 10), interarrival_cv=(1.2, .25),
             user_agent_diversity=(.50, .10), connection_count=(40, 10)),
    _profile("api_requests", False, 150, 0.10,
             burst_intensity=(1.4, .2), failed_auth_ratio=(.02, .01), src_ip_diversity=(.15, .05),
             endpoint_diversity=(.40, .08), session_duration=(600, 120), interarrival_cv=(.70, .15),
             user_agent_diversity=(.10, .04), connection_count=(60, 15)),
    _profile("legit_burst", False, 450, 0.80,
             burst_intensity=(3.0, .6), failed_auth_ratio=(.02, .01), src_ip_diversity=(.50, .10),
             endpoint_diversity=(.60, .10), session_duration=(120, 40), interarrival_cv=(1.6, .3),
             user_agent_diversity=(.45, .10), connection_count=(300, 60)),
    _profile("flash_crowd", False, 900, 0.90,
             burst_intensity=(2.8, .6), failed_auth_ratio=(.03, .02), src_ip_diversity=(.70, .10),
             endpoint_diversity=(.35, .08), session_duration=(60, 20), interarrival_cv=(1.4, .3),
             user_agent_diversity=(.55, .10), connection_count=(700, 120)),
    _profile("benign_crawler", False, 180, 0.05,
             burst_intensity=(1.5, .3), failed_auth_ratio=(.01, .01), src_ip_diversity=(.18, .07),
             endpoint_diversity=(.90, .05), session_duration=(350, 90), interarrival_cv=(.40, .10),
             user_agent_diversity=(.09, .04), connection_count=(55, 15)),
    # ---- malicious --------------------------------------------------------
    _profile("http_flood", True, 1400,
             burst_intensity=(4.0, .8), failed_auth_ratio=(.02, .01), src_ip_diversity=(.03, .02),
             endpoint_diversity=(.10, .05), session_duration=(5, 2), interarrival_cv=(.50, .15),
             user_agent_diversity=(.03, .02), connection_count=(900, 150)),
    _profile("distributed_bot", True, 1000,
             burst_intensity=(2.6, .6), failed_auth_ratio=(.03, .02), src_ip_diversity=(.75, .10),
             endpoint_diversity=(.30, .08), session_duration=(25, 10), interarrival_cv=(.80, .20),
             user_agent_diversity=(.25, .08), connection_count=(800, 130)),
    _profile("credential_stuffing", True, 120,
             burst_intensity=(1.9, .4), failed_auth_ratio=(.85, .08), src_ip_diversity=(.60, .10),
             endpoint_diversity=(.03, .02), session_duration=(8, 3), interarrival_cv=(.60, .15),
             user_agent_diversity=(.20, .08), connection_count=(150, 30)),
    _profile("scraping", True, 200,
             burst_intensity=(1.5, .3), failed_auth_ratio=(.01, .01), src_ip_diversity=(.20, .08),
             endpoint_diversity=(.95, .04), session_duration=(400, 100), interarrival_cv=(.35, .10),
             user_agent_diversity=(.08, .04), connection_count=(60, 15)),
    _profile("low_and_slow", True, 25,
             burst_intensity=(1.1, .1), failed_auth_ratio=(.00, .01), src_ip_diversity=(.30, .10),
             endpoint_diversity=(.20, .08), session_duration=(900, 150), interarrival_cv=(.25, .08),
             user_agent_diversity=(.10, .05), connection_count=(500, 90)),
]}
# fmt: on

assert all(p.name in SYNTHETIC_TRAITS for p in PROFILES.values() if p.malicious)

LEGIT_COMPONENTS = tuple(n for n, p in PROFILES.items() if not p.malicious)
ATTACK_COMPONENTS = tuple(n for n, p in PROFILES.items() if p.malicious)


@dataclass
class Segment:
    """Components active over windows [start, end). Overlapping segments merge."""
    start: int
    end: int
    legit: Dict[str, float] = field(default_factory=dict)
    attacks: Dict[str, float] = field(default_factory=dict)


@dataclass
class TrafficScenario:
    name: str
    split: str
    length: int
    base_legit: Dict[str, float]
    segments: List[Segment]

    def active(self, t: int) -> Tuple[Dict[str, float], Dict[str, float]]:
        legit = dict(self.base_legit)
        attacks: Dict[str, float] = {}
        for s in self.segments:
            if s.start <= t < s.end:
                for k, v in s.legit.items():
                    legit[k] = max(legit.get(k, 0.0), v)
                for k, v in s.attacks.items():
                    attacks[k] = max(attacks.get(k, 0.0), v)
        return legit, attacks


SCENARIO_NAMES = (
    "normal", "high_volume_attack", "distributed_attack", "low_and_slow",
    "credential_stuffing", "scraping", "flash_crowd", "benign_crawler", "crawler_vs_scraper",
    "mixed", "unseen_mixed",
)

# Intensity ranges per split. Test covers a wider range, including values never
# seen in training; `unseen_mixed` exists only for the test split.
_INTENSITY = {"train": (0.5, 1.0), "val": (0.5, 1.0), "test": (0.4, 1.3)}
_SPLIT_SALT = {"train": 11, "val": 23, "test": 37}


def build_scenario(name: str, split: str = "train", seed: int = 0, length: int = 200) -> TrafficScenario:
    if name not in SCENARIO_NAMES:
        raise ValueError(f"unknown scenario {name!r}; choose from {SCENARIO_NAMES}")
    if split not in _INTENSITY:
        raise ValueError(f"split must be one of {tuple(_INTENSITY)}")
    if name == "unseen_mixed" and split != "test":
        raise ValueError("'unseen_mixed' is held out and only available for split='test'")
    if length < 20:
        raise ValueError("length must be >= 20")

    rng = np.random.default_rng([seed, _SPLIT_SALT[split]])
    lo, hi = _INTENSITY[split]
    inten = lambda: float(rng.uniform(lo, hi))  # noqa: E731
    base = {"normal_browsing": 1.0, "login_activity": 1.0, "api_requests": 1.0}
    segs: List[Segment] = []

    def window(frac_lo, frac_hi):
        a = int(length * frac_lo + rng.integers(0, max(1, length // 20)))
        b = int(length * frac_hi - rng.integers(0, max(1, length // 20)))
        return a, max(b, a + 5)

    single = {
        "high_volume_attack": "http_flood", "distributed_attack": "distributed_bot",
        "low_and_slow": "low_and_slow", "credential_stuffing": "credential_stuffing",
        "scraping": "scraping",
    }
    if name == "normal":
        pass
    elif name in single:
        a, b = window(0.25, 0.75)
        segs.append(Segment(a, b, attacks={single[name]: inten()}))
    elif name == "flash_crowd":
        a, b = window(0.30, 0.65)
        segs.append(Segment(a, b, legit={"flash_crowd": inten()}))
    elif name == "benign_crawler":
        a, b = window(0.20, 0.80)
        segs.append(Segment(a, b, legit={"benign_crawler": inten()}))
    elif name == "crawler_vs_scraper":
        a, b = window(0.10, 0.60)
        segs.append(Segment(a, b, legit={"benign_crawler": inten()}))
        a, b = window(0.45, 0.90)
        segs.append(Segment(a, b, attacks={"scraping": inten()}))
    elif name == "mixed":
        a, b = window(0.10, 0.40)
        segs.append(Segment(a, b, attacks={"http_flood": inten()}))
        a, b = window(0.35, 0.60)
        segs.append(Segment(a, b, legit={"flash_crowd": inten()}))
        a, b = window(0.55, 0.85)
        segs.append(Segment(a, b, attacks={"credential_stuffing": inten(), "low_and_slow": inten()}))
    elif name == "unseen_mixed":
        a, b = window(0.10, 0.45)
        segs.append(Segment(a, b, attacks={"distributed_bot": float(rng.uniform(1.0, 1.3)),
                                           "scraping": inten()}))
        a, b = window(0.40, 0.65)
        segs.append(Segment(a, b, legit={"flash_crowd": float(rng.uniform(1.0, 1.3))},
                            attacks={"low_and_slow": float(rng.uniform(1.0, 1.3))}))
        a, b = window(0.65, 0.95)
        segs.append(Segment(a, b, attacks={"http_flood": float(rng.uniform(1.0, 1.3)),
                                           "credential_stuffing": inten()}))

    # Occasional legitimate bursts in every scenario so that "high rate" alone is
    # not a reliable attack indicator.
    for _ in range(int(rng.integers(1, 4))):
        a = int(rng.integers(0, length - 10))
        segs.append(Segment(a, a + int(rng.integers(4, 10)), legit={"legit_burst": float(rng.uniform(0.5, 1.0))}))

    return TrafficScenario(name=name, split=split, length=length, base_legit=base, segments=segs)
