"""Simulator assumptions about how each attack type responds to mitigation.

IMPORTANT: these numbers are MODELLING ASSUMPTIONS, not measurements. Neither
the synthetic generator nor the IoT-SFC dataset contains the outcome of
mitigation actions, so action effects are counterfactual simulations. They are
configurable and documented in docs/ACTION_EFFECTS.md.

Traits
------
rate_limit_eff : how well per-source rate limiting works against the attack
                 (high for concentrated floods, low for distributed / low-rate).
challenge_eff  : fraction of attack traffic stopped by an interactive challenge
                 (zero for protocol-level floods that never reach an app layer).
severity       : weight of one malicious unit relative to one legitimate unit
                 when computing harm (low-and-slow and credential attacks do
                 more damage per request than their volume suggests).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, Tuple

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttackTraits:
    rate_limit_eff: float
    challenge_eff: float
    severity: float


SYNTHETIC_TRAITS: Dict[str, AttackTraits] = {
    "http_flood": AttackTraits(0.75, 0.70, 1.0),
    "distributed_bot": AttackTraits(0.25, 0.75, 1.2),
    "credential_stuffing": AttackTraits(0.50, 0.80, 4.0),
    "scraping": AttackTraits(0.55, 0.85, 1.5),
    "low_and_slow": AttackTraits(0.08, 0.50, 5.0),
}

DEFAULT_TRAITS = AttackTraits(0.30, 0.20, 1.5)

# (required substrings, traits); first match wins. Matching is done on the
# lower-cased attack label with non-alphanumerics collapsed to "_".
_KEYWORD_RULES: Tuple[Tuple[Tuple[str, ...], AttackTraits], ...] = (
    (("http", "flood"), AttackTraits(0.75, 0.70, 1.0)),
    (("syn",), AttackTraits(0.60, 0.00, 1.0)),
    (("udp",), AttackTraits(0.60, 0.00, 1.0)),
    (("slowloris",), AttackTraits(0.08, 0.50, 5.0)),
    (("slow",), AttackTraits(0.08, 0.50, 5.0)),
    (("botnet",), AttackTraits(0.25, 0.60, 1.2)),
    (("ddos",), AttackTraits(0.25, 0.60, 1.2)),
    (("ssh",), AttackTraits(0.60, 0.20, 3.0)),
    (("brute",), AttackTraits(0.50, 0.20, 3.0)),
    (("scan",), AttackTraits(0.50, 0.10, 1.5)),
    (("arp",), AttackTraits(0.10, 0.00, 2.0)),
    (("mqtt",), AttackTraits(0.50, 0.10, 1.5)),
    (("camera",), AttackTraits(0.30, 0.10, 1.5)),
    (("tapo",), AttackTraits(0.30, 0.10, 1.5)),
)

_warned: set = set()


def normalize_label(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def traits_for(name: str) -> AttackTraits:
    key = normalize_label(name)
    if key in SYNTHETIC_TRAITS:
        return SYNTHETIC_TRAITS[key]
    for needles, traits in _KEYWORD_RULES:
        if all(n in key for n in needles):
            return traits
    if key not in _warned:
        _warned.add(key)
        log.warning("No attack traits for %r; using defaults %s", name, DEFAULT_TRAITS)
    return DEFAULT_TRAITS
