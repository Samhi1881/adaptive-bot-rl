"""Local knowledge base for threat analysis. Every chunk has an id and a source so explanations can cite it.

Sources: (a) signature notes written from the SIMULATOR's traffic profiles (environment/traffic_scenarios.py), so they
describe the simulator, not real-world attacks; (b) the action-effect assumptions in docs/ACTION_EFFECTS.md; (c) the
per-attack traits in environment/attack_traits.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from environment.attack_traits import SYNTHETIC_TRAITS

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    text: str


# Signature notes: values are the simulator profile means (scaled units documented in state_builder.py).
_SIGNATURES = {
    "http_flood": ("HTTP flood", "Very high request rate (about 1400 rps in the simulator) from very few sources "
                   "(source diversity about 0.03), very short sessions, high burst intensity (about 4), few endpoints, "
                   "very few user agents. Concentrated, so per-source rate limiting and blocking work well."),
    "distributed_bot": ("Distributed bot traffic", "High request rate (about 1000 rps) spread over MANY sources "
                        "(source diversity about 0.75), moderate burst (about 2.6), modest user-agent diversity (about 0.25). "
                        "Looks like a flash crowd except for short sessions and fewer user agents; per-source limiting is weak."),
    "credential_stuffing": ("Credential stuffing", "Low request rate (about 120 rps) but a very high failed-authentication ratio "
                            "(about 0.85) concentrated on one or two endpoints, short sessions, many sources. Harm per request is high."),
    "scraping": ("Scraping bot", "Moderate rate (about 200 rps), very high endpoint diversity (about 0.95), long sessions "
                 "(about 400 s), few sources and few user agents, low inter-arrival variability. Similar to a benign crawler; "
                 "only subtle differences separate them."),
    "low_and_slow": ("Low-and-slow attack", "Very low rate (about 25 rps) with very long sessions (about 900 s) and many open "
                     "connections (about 500) and almost no burstiness. Invisible in volume, damaging per request; rate limiting is weak."),
    "flash_crowd": ("Flash crowd (benign)", "Legitimate surge: high rate (about 900 rps), high source diversity (about 0.7), "
                    "high user-agent diversity (about 0.55), low failed-auth ratio. Blocking it causes large collateral damage."),
    "benign_crawler": ("Benign crawler", "Legitimate indexing bot: moderate rate (about 180 rps), very high endpoint diversity (about 0.9), "
                       "few sources (about 0.18) and user agents. Resembles a scraping bot; blocking it is a false positive."),
    "normal_browsing": ("Normal browsing", "Moderate rate (about 220 rps), diverse sources and endpoints, session about 180 s, low failed-auth ratio."),
}


def build_knowledge() -> List[Chunk]:
    chunks: List[Chunk] = []
    for key, (title, text) in _SIGNATURES.items():
        t = SYNTHETIC_TRAITS.get(key)
        extra = (f" Assumed mitigation traits: rate_limit_eff {t.rate_limit_eff}, challenge_eff {t.challenge_eff}, severity {t.severity}."
                 if t else "")
        chunks.append(Chunk(f"sig:{key}", "environment/traffic_scenarios.py + attack_traits.py", title, text + extra))
    doc = ROOT / "docs" / "ACTION_EFFECTS.md"
    if doc.exists():
        for i, sec in enumerate(re.split(r"\n(?=## )", doc.read_text())):
            head = sec.strip().splitlines()[0].lstrip("# ").strip() if sec.strip() else f"section {i}"
            chunks.append(Chunk(f"doc:action_effects:{i}", "docs/ACTION_EFFECTS.md", head, sec.strip()))
    chunks.append(Chunk("note:advisory", "design", "Advisory role of this module",
                        "This module only explains. It cannot execute, schedule or approve network actions: the RL policy or an operator "
                        "decides, and every suggested action here is advisory."))
    return chunks
