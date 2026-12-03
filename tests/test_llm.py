import inspect
import json

import numpy as np
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from pydantic import ValidationError

import llm.graph as G
from environment.state_builder import SYNTHETIC_SCALER
from environment.traffic_generator import TRAFFIC_FEATURES
from llm import analyze
from llm.graph import _profile_vec
from llm.knowledge import build_knowledge
from llm.retriever import BM25
from llm.schemas import ThreatAnalysis


def obs(profile):
    return dict(zip(TRAFFIC_FEATURES, _profile_vec(profile) / SYNTHETIC_SCALER.hi))


@pytest.mark.parametrize("profile,title", [("http_flood", "HTTP flood"), ("distributed_bot", "Distributed bot traffic"),
                                           ("credential_stuffing", "Credential stuffing"), ("low_and_slow", "Low-and-slow attack"),
                                           ("flash_crowd", "Flash crowd (benign)"), ("normal_browsing", "Normal browsing")])
def test_offline_analysis_identifies_the_closest_signature(profile, title):
    a = analyze(obs(profile))
    assert a.likely_pattern == title and a.generator == "template" and a.confidence in ("medium", "high")


def test_scraper_vs_crawler_is_flagged_as_ambiguous_and_never_blocked():
    for p in ("scraping", "benign_crawler"):
        a = analyze(obs(p))
        assert a.confidence == "low" and a.suggested_action != "BLOCK"
        assert any("low confidence" in c.lower() for c in a.caveats)


def test_suggestions_follow_traits_and_benign_traffic_is_allowed():
    assert analyze(obs("http_flood")).suggested_action == "BLOCK"
    assert analyze(obs("credential_stuffing")).suggested_action == "CHALLENGE"
    assert analyze(obs("flash_crowd")).suggested_action == "ALLOW"


def test_evidence_uses_only_observable_features_and_values_are_in_raw_units():
    a = analyze(obs("credential_stuffing"), agent_action="CHALLENGE")
    assert {e.feature for e in a.evidence} <= set(TRAFFIC_FEATURES) and a.evidence
    fa = next(e for e in a.evidence if e.feature == "failed_auth_ratio")
    assert fa.value == pytest.approx(0.85, abs=1e-6)
    assert a.agent_action == "CHALLENGE" and "sig:credential_stuffing" in a.retrieved_context


def test_output_can_never_represent_an_executed_action():
    a = analyze(obs("http_flood"), agent_action="BLOCK")
    assert a.advisory_only is True and a.executed is False
    d = a.model_dump()
    with pytest.raises(ValidationError):
        ThreatAnalysis(**{**d, "executed": True})
    with pytest.raises(ValidationError):
        ThreatAnalysis(**{**d, "advisory_only": False})


def test_module_has_no_path_to_the_environment_or_executor():
    src = inspect.getsource(G)
    for forbidden in ("traffic_env", "action_executor", "BotTrafficEnv", ".step(", "requests", "httpx", "subprocess"):
        assert forbidden not in src, forbidden


def test_input_validation():
    with pytest.raises(ValueError):
        analyze({"rps": 0.5})
    with pytest.raises(ValueError):
        analyze(obs("http_flood"), agent_action="DESTROY")


def test_retriever_ranks_relevant_chunks_first_and_is_deterministic():
    r = BM25(build_knowledge())
    top = r.top("failed authentication credential guessing", 3)
    assert top[0][0].id == "sig:credential_stuffing" and r.top("x", 3) == r.top("x", 3)
    assert r.top("zzzzqqq", 3) == []


# ---------------------------------------------------------------- guardrails with a scripted model (no network)
def _llm(payload):
    return FakeListChatModel(responses=[payload if isinstance(payload, str) else json.dumps(payload)])


GOOD = {"summary": "Credential guessing against the login endpoint.", "likely_pattern": "Credential stuffing", "confidence": "high",
        "suggested_action": "CHALLENGE", "rationale": "High failed-auth ratio; a challenge stops most scripted logins.",
        "caveats": ["Simulator signatures only."], "cited_context": ["sig:credential_stuffing", "made:up"]}


def test_valid_llm_output_is_used_and_unknown_citations_are_reported():
    a = analyze(obs("credential_stuffing"), llm=_llm(GOOD))
    assert a.generator == "llm" and a.summary.startswith("Credential guessing")
    assert any("unknown context ids" in n for n in a.guardrail_notes)


@pytest.mark.parametrize("bad", [
    {**GOOD, "summary": "I have blocked the offending IP addresses."},
    {**GOOD, "rationale": "These sources have been blocked automatically."},
    {**GOOD, "caveats": ["I will block them now."]},
    {**GOOD, "suggested_action": "NUKE"},
    "not json at all",
    "[1, 2, 3]",
])
def test_guardrails_fall_back_to_the_template(bad):
    a = analyze(obs("credential_stuffing"), llm=_llm(bad))
    assert a.generator == "template" and a.guardrail_notes and a.executed is False
    assert a.suggested_action in ("CHALLENGE", "THROTTLE")


def test_llm_exception_degrades_gracefully():
    class Boom:
        def invoke(self, _):
            raise RuntimeError("network down")
    a = analyze(obs("http_flood"), llm=Boom())
    assert a.generator == "template" and any("llm draft failed" in n for n in a.guardrail_notes)


def test_get_chat_model_is_none_without_configuration(monkeypatch):
    for k in ("LLM_MODEL", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert G.get_chat_model() is None
