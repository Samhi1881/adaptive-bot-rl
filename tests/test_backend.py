"""Backend API tests (FastAPI TestClient). Real tiny training runs, no mocks of the RL code."""
import os
import tempfile
import time

_TMP = tempfile.mkdtemp(prefix="botrl_")
os.environ["BOTRL_RUNS"] = f"{_TMP}/runs"
os.environ["BOTRL_CKPT"] = f"{_TMP}/ckpt"
os.environ["BOTRL_RESULTS"] = f"{_TMP}/results"
os.environ["BOTRL_PROCESSED"] = f"{_TMP}/processed"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402

client = TestClient(app)
TINY = {"agent": "double_dqn_per", "episodes": 3, "seed": 0,
        "env": {"scenarios": ["mixed"], "length": 20},
        "hyperparams": {"batch_size": 16, "learning_starts": 20, "hidden": [16, 16]}}


def wait(run_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = client.get(f"/api/runs/{run_id}").json()
        if m["status"] in ("completed", "failed", "stopped"):
            return m
        time.sleep(0.3)
    raise AssertionError("run did not finish")


@pytest.fixture(scope="module")
def trained():
    r = client.post("/api/train", json=TINY)
    assert r.status_code == 202, r.text
    m = wait(r.json()["id"])
    assert m["status"] == "completed", m
    return m


def test_health_and_config():
    assert client.get("/api/health").json()["status"] == "ok"
    c = client.get("/api/config").json()
    assert "double_dqn_per" in c["learning_agents"] and len(c["actions"]) == 5
    assert "unseen_mixed" in c["test_only_scenarios"] and "unseen_mixed" not in c["scenarios"]
    assert c["capabilities"] == {"multi_agent": True, "llm_analysis": True}
    assert len(c["observation_features"]) == 14


@pytest.mark.parametrize("patch,msg", [
    ({"agent": "rule_based"}, "learning agent"),
    ({"episodes": 0}, None), ({"episodes": 10**6}, None),
    ({"hyperparams": {"nonsense": 1}}, "unknown hyper-parameter"),
    ({"hyperparams": {"lr": "fast"}}, "must be float"),
    ({"env": {"scenarios": ["nope"]}}, "unknown scenario"),
    ({"env": {"reward": "x"}}, "unknown reward"),
    ({"env": {"attack_volume_scale": 0}}, None),
])
def test_training_request_validation(patch, msg):
    r = client.post("/api/train", json={**TINY, **patch})
    assert r.status_code == 422, r.text
    if msg:
        assert msg in r.text


def test_unseen_scenario_cannot_be_trained_on_and_missing_dataset_is_409():
    r = client.post("/api/train", json={**TINY, "env": {"scenarios": ["unseen_mixed"], "length": 20}})
    assert r.status_code == 400
    r = client.post("/api/train", json={**TINY, "env": {"source": "dataset"}})
    assert r.status_code == 409 and "preprocessed" in r.json()["detail"]


def test_training_run_produces_history_checkpoint_and_model_listing(trained):
    rid = trained["id"]
    assert trained["episodes_done"] == 3 and trained["model_id"] == rid
    h = client.get(f"/api/runs/{rid}?include_history=true").json()["history"]
    assert [e["episode"] for e in h] == [1, 2, 3] and all("reward" in e and "action_dist" in e for e in h)
    assert any(r["id"] == rid for r in client.get("/api/runs").json()["runs"])
    models = client.get("/api/models").json()["models"]
    assert any(m["id"] == rid and m["has_checkpoint"] for m in models)
    info = client.post(f"/api/models/{rid}/load").json()
    assert info["env_steps"] > 0
    tb = list((__import__("pathlib").Path(os.environ["BOTRL_RUNS"]) / rid / "tb").glob("events.out.tfevents.*"))
    assert tb, "TensorBoard event file missing"


def test_unknown_ids_and_path_tricks_are_rejected():
    assert client.get("/api/runs/nope").status_code == 404
    assert client.post("/api/models/nope/load").status_code == 404
    assert client.post("/api/models/..%2Fetc/load").status_code in (404, 400)
    assert client.post("/api/runs/nope/stop").status_code == 404


def test_websocket_replays_all_episodes_then_ends(trained):
    with client.websocket_connect(f"/ws/runs/{trained['id']}") as ws:
        msgs = []
        while True:
            m = ws.receive_json()
            msgs.append(m)
            if m["type"] == "end":
                break
    eps = [m for m in msgs if m["type"] == "episode"]
    assert len(eps) == 3 and msgs[-1]["status"] == "completed"
    assert {"reward", "loss", "action_dist", "exploration"} <= set(eps[-1])


def test_websocket_unknown_run_closes():
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/runs/missing"):
            pass


def test_stop_a_running_job():
    r = client.post("/api/train", json={**TINY, "episodes": 400, "env": {"scenarios": ["mixed"], "length": 60}})
    rid = r.json()["id"]
    time.sleep(1.0)
    assert client.post(f"/api/runs/{rid}/stop").status_code == 200
    m = wait(rid)
    assert m["status"] == "stopped" and m["episodes_done"] < 400
    assert client.post(f"/api/runs/{rid}/stop").status_code == 400          # already finished
    assert client.delete(f"/api/runs/{rid}").status_code == 200
    assert client.get(f"/api/runs/{rid}").status_code == 404


def test_evaluate_model_and_baselines(trained):
    body = {"split": "val", "episodes": 3, "env": {"scenarios": ["mixed"], "length": 20}}
    r = client.post("/api/evaluate", json={**body, "model_id": trained["id"]})
    assert r.status_code == 200 and "mean_episode_reward" in r.json()["metrics"]
    for b in ("rule_based", "random", "oracle"):
        assert client.post("/api/evaluate", json={**body, "baseline": b}).status_code == 200
    assert client.post("/api/evaluate", json=body).status_code == 422                       # neither
    assert client.post("/api/evaluate", json={**body, "baseline": "random", "model_id": "x"}).status_code == 422


def test_environment_length_validated_by_schema():
    assert client.post("/api/train", json={**TINY, "env": {"length": 5}}).status_code == 422


def test_scenario_generation_is_seeded_and_reports_truth_for_display_only():
    spec = {"scenarios": ["high_volume_attack"], "length": 30, "attack_volume_scale": 1.0}
    a = client.post("/api/scenarios/generate?seed=3", json=spec).json()
    b = client.post("/api/scenarios/generate?seed=3", json=spec).json()
    c = client.post("/api/scenarios/generate?seed=3", json={**spec, "attack_volume_scale": 2.0}).json()
    assert a == b and len(a["windows"]) == 30
    assert sum(w["malicious"] for w in c["windows"]) > 1.5 * sum(w["malicious"] for w in a["windows"])


def test_simulation_step_manual_override_and_websocket():
    sid = client.post("/api/simulate/start", json={"baseline": "rule_based", "env": {"length": 20}, "seed": 1}).json()["session_id"]
    s = client.post(f"/api/simulate/{sid}/step", json={"n": 2, "action": 2}).json()
    assert s["steps"][0]["manual"] and s["steps"][0]["action"] == "BLOCK" and not s["steps"][1]["manual"]
    assert {"state", "next_state", "reward_components", "outcome"} <= set(s["steps"][0])
    assert client.post(f"/api/simulate/{sid}/step", json={"n": 1, "action": 9}).status_code == 422
    with client.websocket_connect(f"/ws/simulate/{sid}?delay_ms=1") as ws:
        got = []
        while True:
            m = ws.receive_json()
            got.append(m)
            if m["type"] == "end":
                break
    assert len(got) - 1 + 2 == 20 and client.post(f"/api/simulate/{sid}/step", json={"n": 1}).status_code == 400
    assert client.post("/api/simulate/zzz/step", json={"n": 1}).status_code == 404


def test_replay_returns_state_action_reward_next_state_without_labels_in_state():
    r = client.post("/api/replay", json={"baseline": "rule_based", "env": {"length": 20}, "seed": 2}).json()
    assert r["length"] == len(r["steps"]) >= 1
    st = r["steps"][0]
    assert set(st["state"]) == set(st["next_state"]) and len(st["state"]) == 14
    assert not any(k in st["state"] for k in ("label", "attack_type", "legit_class"))
    assert abs(sum(s["reward"] for s in r["steps"]) - r["return"]) < 1e-3


def test_results_report_unavailable_instead_of_inventing_numbers():
    assert client.get("/api/results/comparison").json()["available"] is False
    assert client.get("/api/results/adaptation").json()["available"] is False
    assert client.get("/api/results/optuna").json()["available"] is False
    assert client.get("/api/results/export?format=csv").status_code == 404
    assert client.get("/api/results/export?format=xml").status_code == 422


def test_dataset_status_and_preprocess_without_data():
    d = client.get("/api/dataset/status").json()
    assert d["processed"] is False and d["raw_csv_present"] is False
    assert d["dataset"]["doi"].endswith("j9xffc2psb.8") or "j9xffc2psb" in str(d["dataset"])
    r = client.post("/api/dataset/preprocess", json={})
    assert r.status_code == 404 and "iot_dataset_v7.csv" in r.json()["detail"]


MARL = {"algo": "qmix", "episodes": 3, "n_gateways": 3, "length": 20, "scenarios": ["mixed"]}


@pytest.fixture(scope="module")
def marl_model():
    r = client.post("/api/multi-agent/train", json=MARL)
    assert r.status_code == 202, r.text
    m = wait(r.json()["id"])
    assert m["status"] == "completed", m
    return m


def test_multi_agent_training_listing_and_streaming(marl_model):
    st = client.get("/api/multi-agent/status").json()
    assert st["implemented"] is True and any(x["id"] == marl_model["id"] for x in st["models"])
    h = client.get(f"/api/runs/{marl_model['id']}?include_history=true").json()["history"]
    assert len(h) == 3 and set(h[-1]["gateway_action_dist"]) == {"gw_0", "gw_1", "gw_2"}
    # multi-agent checkpoints must not leak into the single-agent model list
    assert all(m["id"] != marl_model["id"] for m in client.get("/api/models").json()["models"])


def test_multi_agent_rollout_model_and_baselines(marl_model):
    body = {"n_gateways": 3, "length": 20, "seed": 1}
    r = client.post("/api/multi-agent/rollout", json={**body, "model_id": marl_model["id"]}).json()
    assert r["length"] == len(r["steps"]) and len(r["steps"][0]["gateways"]) == 3 and len(r["shares"]) == 3
    assert abs(sum(s["team_reward"] for s in r["steps"]) - r["return"]) < 1e-2
    for b in ("rule_based", "always_allow", "random"):
        assert client.post("/api/multi-agent/rollout", json={**body, "baseline": b}).status_code == 200
    assert client.post("/api/multi-agent/rollout", json={**body, "model_id": marl_model["id"], "n_gateways": 4}).status_code == 400
    assert client.post("/api/multi-agent/rollout", json={**body, "model_id": "nope"}).status_code == 404
    assert client.post("/api/multi-agent/rollout", json=body).status_code == 422


@pytest.mark.parametrize("patch", [{"algo": "ppo"}, {"n_gateways": 1}, {"episodes": 0}, {"scenarios": ["x"]}, {"length": 5}])
def test_multi_agent_training_validation(patch):
    assert client.post("/api/multi-agent/train", json={**MARL, **patch}).status_code == 422


def test_llm_analysis_from_replay_is_advisory_and_offline():
    r = client.post("/api/llm/analyze", json={"baseline": "rule_based", "env": {"scenarios": ["high_volume_attack"], "length": 40}, "seed": 1, "step": 25})
    assert r.status_code == 200, r.text
    a = r.json()["analysis"]
    assert a["advisory_only"] is True and a["executed"] is False and a["generator"] == "template"
    assert a["suggested_action"] in ("ALLOW", "RATE_LIMIT", "BLOCK", "CHALLENGE", "THROTTLE")
    assert r.json()["step_context"]["ground_truth_display_only"] is not None
    assert client.get("/api/llm/status").json()["llm_configured"] is False


def test_llm_analysis_from_observation_and_errors():
    obs = {"rps": 0.7, "burst_intensity": 0.66, "failed_auth_ratio": 0.02, "src_ip_diversity": 0.03, "endpoint_diversity": 0.1,
           "session_duration": 0.004, "interarrival_cv": 0.2, "user_agent_diversity": 0.03, "connection_count": 0.45}
    r = client.post("/api/llm/analyze", json={"observation": obs, "agent_action": "BLOCK"}).json()
    assert r["analysis"]["likely_pattern"] == "HTTP flood"
    assert client.post("/api/llm/analyze", json={"observation": {"rps": 1.0}}).status_code == 400
    assert client.post("/api/llm/analyze", json={"observation": obs, "agent_action": "DESTROY"}).status_code == 400
    assert client.post("/api/llm/analyze", json={"observation": obs, "use_llm": True}).status_code == 400   # no model configured
    assert client.post("/api/llm/analyze", json={"env": {"length": 20}, "step": 500}).status_code == 400


def test_multi_agent_results_unavailable_instead_of_invented():
    assert client.get("/api/results/multi-agent").json()["available"] is False


def test_adaptation_job_runs_end_to_end():
    r = client.post("/api/adaptation/run", json={"pre_episodes": 10, "post_episodes": 5, "strategies": ["static", "continued"]})
    assert r.status_code == 202, r.text
    m = wait(r.json()["id"], 240)
    assert m["status"] == "completed", m
    assert set(m["result"]["strategies"]) == {"static", "continued"}
    assert client.post("/api/adaptation/run", json={"strategies": []}).status_code == 422


def test_cors_allows_localhost_and_configured_origins(monkeypatch):
    monkeypatch.setenv("BOTRL_CORS_ORIGINS", "https://demo-3000.app.github.dev")
    from backend.main import create_app
    c = TestClient(create_app())
    for origin, ok in (("http://localhost:3000", True), ("https://demo-3000.app.github.dev", True), ("https://evil.example", False)):
        r = c.get("/api/health", headers={"Origin": origin})
        assert (r.headers.get("access-control-allow-origin") == origin) is ok, origin
