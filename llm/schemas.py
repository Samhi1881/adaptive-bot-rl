from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

ACTIONS = ("ALLOW", "RATE_LIMIT", "BLOCK", "CHALLENGE", "THROTTLE")


class Evidence(BaseModel):
    feature: str
    value: float
    reading: str                       # e.g. "high", "very high", "normal"
    indicates: str


class ThreatAnalysis(BaseModel):
    """Structured explanation. `advisory_only` and `executed` are fixed: this object can never represent an executed action."""
    summary: str = Field(max_length=800)
    likely_pattern: str = Field(max_length=120)
    confidence: Literal["low", "medium", "high"]
    evidence: List[Evidence]
    retrieved_context: List[str]
    agent_action: Optional[str] = None
    suggested_action: Literal["ALLOW", "RATE_LIMIT", "BLOCK", "CHALLENGE", "THROTTLE"]
    rationale: str = Field(max_length=1200)
    caveats: List[str]
    advisory_only: Literal[True] = True
    executed: Literal[False] = False
    generator: Literal["template", "llm"] = "template"
    guardrail_notes: List[str] = Field(default_factory=list)
