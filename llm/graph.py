"""LangGraph threat-analysis pipeline:  evidence -> retrieve -> draft -> guardrails.

ADVISORY ONLY. `analyze()` takes plain data (an observation dict, optional agent action / Q-values) and returns a
`ThreatAnalysis`. It has no reference to an environment, executor or network API, so it cannot act; the output type has
`advisory_only=True` and `executed=False` as fixed literals. The RL policy (or an operator) remains the decision maker.

Offline by default: the drafting step is a deterministic template grounded in the retrieved chunks. If a LangChain chat
model is supplied (or configured via `get_chat_model`), it drafts instead, and the guardrail node validates its JSON
against the schema, drops ungrounded citations/evidence and rejects any text claiming that an action was executed
(falling back to the template and recording why).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from environment.state_builder import SYNTHETIC_SCALER
from environment.traffic_generator import TRAFFIC_FEATURES
from environment.traffic_scenarios import PROFILES

from .knowledge import build_knowledge
from .retriever import BM25
from .schemas import ACTIONS, Evidence, ThreatAnalysis

_KB = build_knowledge()
_RET = BM25(_KB)
_IDS = {c.id for c in _KB}
_PATTERNS = {"http_flood": "http_flood", "distributed_bot": "distributed_bot", "credential_stuffing": "credential_stuffing",
             "scraping": "scraping", "low_and_slow": "low_and_slow", "flash_crowd": "flash_crowd",
             "benign_crawler": "benign_crawler", "normal_browsing": "normal_browsing"}
_BENIGN = {"flash_crowd", "benign_crawler", "normal_browsing"}
_SUGGEST = {"http_flood": "BLOCK", "distributed_bot": "CHALLENGE", "credential_stuffing": "CHALLENGE", "scraping": "CHALLENGE",
            "low_and_slow": "CHALLENGE", "flash_crowd": "ALLOW", "benign_crawler": "ALLOW", "normal_browsing": "ALLOW"}
_EXEC_CLAIM = re.compile(r"\b(i|we)\s+(have|'ve|had)?\s*(blocked|banned|executed|applied|deployed|enforced|dropped)\b|"
                         r"\b(has|have) been (blocked|banned|executed|applied|deployed|enforced)\b|"
                         r"\b(i|we) (will|am going to|'ll) (block|ban|execute|apply|enforce)\b|\bautomatically (blocked|executed|applied)\b", re.I)


class State(TypedDict, total=False):
    raw: Dict[str, float]
    obs: Dict[str, float]
    agent_action: Optional[str]
    q_values: Optional[List[float]]
    llm: Any
    evidence: List[Dict[str, Any]]
    pattern: str
    confidence: str
    margin: float
    query: str
    retrieved: List[str]
    draft: Dict[str, Any]
    notes: List[str]
    analysis: ThreatAnalysis


def _profile_vec(k: str) -> np.ndarray:
    pr = PROFILES[k]
    return np.array([pr.rps if f == "rps" else pr.mean[f] for f in TRAFFIC_FEATURES], dtype=float)


def unscale(obs: Dict[str, float]) -> Dict[str, float]:
    missing = [f for f in TRAFFIC_FEATURES if f not in obs]
    if missing:
        raise ValueError(f"observation must contain the synthetic traffic features; missing {missing}")
    x = SYNTHETIC_SCALER.lo + np.array([obs[f] for f in TRAFFIC_FEATURES]) * (SYNTHETIC_SCALER.hi - SYNTHETIC_SCALER.lo)
    return dict(zip(TRAFFIC_FEATURES, map(float, x)))


def _reading(f: str, v: float) -> Optional[tuple]:
    r = [
        ("rps", v >= 800, "very high", "volumetric load"), ("rps", 400 <= v < 800, "high", "elevated load (flood or surge)"),
        ("failed_auth_ratio", v >= 0.4, "very high", "credential guessing"),
        ("src_ip_diversity", v <= 0.1, "very low", "traffic from very few sources (concentrated)"),
        ("src_ip_diversity", v >= 0.6, "high", "traffic spread over many sources (distributed or a crowd)"),
        ("endpoint_diversity", v >= 0.85, "very high", "systematic crawling of many endpoints"),
        ("session_duration", v >= 700, "very long", "long-lived sessions (low-and-slow style)"),
        ("burst_intensity", v >= 3.5, "high", "bursty arrivals"),
        ("user_agent_diversity", v <= 0.1, "very low", "few distinct user agents (scripted clients)"),
        ("connection_count", v >= 700, "high", "many open connections"),
        ("interarrival_cv", v <= 0.3, "low", "very regular timing (automation)"),
    ]
    for name, cond, reading, meaning in r:
        if name == f and cond:
            return reading, meaning
    return None


def n_evidence(s: State) -> State:
    raw = unscale(s["obs"])
    ev = []
    for f in TRAFFIC_FEATURES:
        hit = _reading(f, raw[f])
        if hit:
            ev.append({"feature": f, "value": round(raw[f], 3), "reading": hit[0], "indicates": hit[1]})
    # nearest simulator signature on observable features only (scaled L1 distance to the profile means)
    span = SYNTHETIC_SCALER.hi - SYNTHETIC_SCALER.lo
    vec = np.array([raw[f] for f in TRAFFIC_FEATURES]) / span
    dist = {k: float(np.abs(vec - _profile_vec(k) / span).mean()) for k in _PATTERNS}
    order = sorted(dist, key=dist.get)
    best, second = order[0], order[1]
    margin = dist[second] - dist[best]
    conf = "high" if margin > 0.06 else "medium" if margin > 0.02 else "low"
    s["evidence"], s["pattern"], s["confidence"], s["margin"] = ev, best, conf, margin
    s["raw"] = raw
    s["notes"] = []
    return s


def n_retrieve(s: State) -> State:
    words = [e["indicates"] for e in s["evidence"]] + [s["pattern"].replace("_", " ")]
    if s.get("agent_action"):
        words.append(s["agent_action"].lower().replace("_", " "))
    q = " ".join(words)
    hits = _RET.top(q, 4)
    ids = [c.id for c, _ in hits]
    sig = f"sig:{s['pattern']}"
    if sig not in ids:
        ids = [sig] + ids[:3]
    s["query"], s["retrieved"] = q, ids
    return s


def _suggest(s: State) -> str:
    if s["pattern"] in _BENIGN:
        return "ALLOW"
    if s["confidence"] == "low":
        return "THROTTLE"                  # ambiguous: prefer the mild, reversible option
    return _SUGGEST[s["pattern"]]


def _template(s: State) -> Dict[str, Any]:
    p, conf = s["pattern"], s["confidence"]
    chunk = {c.id: c for c in _KB}[f"sig:{p}"]
    act = _suggest(s)
    ev_txt = "; ".join(f"{e['feature']}={e['value']} ({e['reading']}: {e['indicates']})" for e in s["evidence"]) or "no feature stands out"
    summary = (f"The observable features most closely resemble the simulator signature '{chunk.title}' ({conf} confidence). "
               f"Notable signals: {ev_txt}.")
    rationale = (f"{chunk.text} Suggested action {act} is derived from these assumed traits"
                 + (f"; the RL agent chose {s['agent_action']}" + (" (same)." if s.get('agent_action') == act else " (different: the policy has seen far more data than this rule, so prefer its choice).")
                    if s.get("agent_action") else "."))
    caveats = ["Matched against simulator profiles only; real traffic may differ.",
               "Observable features only: no ground-truth label was used.", "Advisory text, no action has been taken."]
    if p in ("scraping", "benign_crawler"):
        caveats.append("Scraping bots and benign crawlers have nearly identical features; blocking risks a false positive.")
    if conf == "low":
        caveats.append("Low confidence: the two closest signatures are nearly equally likely.")
    return {"summary": summary, "likely_pattern": chunk.title, "confidence": conf, "suggested_action": act,
            "rationale": rationale, "caveats": caveats}


_PROMPT = """You are a network-security analyst assistant. Explain the situation using ONLY the evidence and context below.
You cannot take actions; never say that you blocked, applied or executed anything. Reply with ONE JSON object with keys:
summary, likely_pattern, confidence (low|medium|high), suggested_action (one of {actions}), rationale, caveats (list of strings),
cited_context (list of context ids you used).
Evidence: {evidence}
Nearest signature (computed): {pattern} ({confidence} confidence)
Agent action: {agent}
Context:
{context}"""


def n_draft(s: State) -> State:
    tpl = _template(s)
    llm = s.get("llm")
    s["draft"] = {**tpl, "generator": "template"}
    if llm is None:
        return s
    ctx = "\n".join(f"[{c.id}] {c.title}: {c.text}" for c in _KB if c.id in s["retrieved"])
    prompt = _PROMPT.format(actions=list(ACTIONS), evidence=json.dumps(s["evidence"]), pattern=s["pattern"], confidence=s["confidence"],
                            agent=s.get("agent_action"), context=ctx)
    try:
        msg = llm.invoke(prompt)
        text = getattr(msg, "content", msg)
        text = text if isinstance(text, str) else json.dumps(text)
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else None
        if not isinstance(data, dict):
            raise ValueError("no JSON object in model output")
        s["draft"] = {**tpl, **{k: data[k] for k in ("summary", "likely_pattern", "confidence", "suggested_action", "rationale", "caveats") if k in data},
                      "cited": data.get("cited_context", []), "generator": "llm"}
    except Exception as e:                   # noqa: BLE001 - any model/parse failure must degrade to the offline template
        s["notes"].append(f"llm draft failed ({type(e).__name__}); used template")
    return s


def n_guard(s: State) -> State:
    d, notes = dict(s["draft"]), list(s["notes"])
    if d.get("generator") == "llm":
        texts = [str(d.get("summary", "")), str(d.get("rationale", ""))] + [str(c) for c in d.get("caveats", [])]
        bad = [t for t in texts if _EXEC_CLAIM.search(t)]
        if bad:
            notes.append("rejected llm text that claimed an action was executed; used template")
            d = {**_template(s), "generator": "template"}
        elif d.get("suggested_action") not in ACTIONS:
            notes.append(f"llm suggested invalid action {d.get('suggested_action')!r}; used template")
            d = {**_template(s), "generator": "template"}
    cited = [c for c in d.get("cited", []) if c in _IDS]
    if d.get("cited") and len(cited) != len(d["cited"]):
        notes.append("dropped citations to unknown context ids")
    retrieved = [c for c in s["retrieved"] if c in _IDS]
    try:
        a = ThreatAnalysis(summary=str(d["summary"])[:800], likely_pattern=str(d["likely_pattern"])[:120], confidence=d["confidence"],
                           evidence=[Evidence(**e) for e in s["evidence"]], retrieved_context=retrieved,
                           agent_action=s.get("agent_action"), suggested_action=d["suggested_action"],
                           rationale=str(d["rationale"])[:1200], caveats=[str(c) for c in d["caveats"]],
                           generator=d.get("generator", "template"), guardrail_notes=notes)
    except Exception as e:                   # noqa: BLE001
        notes.append(f"schema validation failed ({type(e).__name__}); used template")
        t = _template(s)
        a = ThreatAnalysis(summary=t["summary"][:800], likely_pattern=t["likely_pattern"], confidence=t["confidence"],
                           evidence=[Evidence(**e) for e in s["evidence"]], retrieved_context=retrieved, agent_action=s.get("agent_action"),
                           suggested_action=t["suggested_action"], rationale=t["rationale"][:1200], caveats=t["caveats"], guardrail_notes=notes)
    s["analysis"] = a
    return s


def _build():
    g = StateGraph(State)
    g.add_node("evidence", n_evidence)
    g.add_node("retrieve", n_retrieve)
    g.add_node("draft", n_draft)
    g.add_node("guardrails", n_guard)
    g.set_entry_point("evidence")
    g.add_edge("evidence", "retrieve")
    g.add_edge("retrieve", "draft")
    g.add_edge("draft", "guardrails")
    g.add_edge("guardrails", END)
    return g.compile()


_GRAPH = _build()


def get_chat_model():
    """Return a LangChain chat model if one is configured (LLM_MODEL + a provider key + its langchain package), else None."""
    model = os.environ.get("LLM_MODEL")
    if not model:
        return None
    try:
        if os.environ.get("ANTHROPIC_API_KEY"):
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model, temperature=0)
        if os.environ.get("OPENAI_API_KEY"):
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=model, temperature=0)
    except ImportError:
        return None
    return None


def analyze(observation: Dict[str, float], agent_action: Optional[str] = None, q_values: Optional[List[float]] = None,
            llm: Any = None) -> ThreatAnalysis:
    if agent_action is not None and agent_action not in ACTIONS:
        raise ValueError(f"agent_action must be one of {ACTIONS}")
    out = _GRAPH.invoke({"obs": dict(observation), "agent_action": agent_action, "q_values": q_values, "llm": llm})
    return out["analysis"]
