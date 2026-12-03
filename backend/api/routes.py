"""REST + WebSocket endpoints."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel, Field

from agents.factory import ALL_AGENTS, LEARNING_AGENTS
from agents.dqn import DQNConfig
from environment.action_executor import ACTION_NAMES
from environment.reward_function import REWARD_PRESETS
from environment.traffic_scenarios import SCENARIO_NAMES
from evaluation.metrics import evaluate
from backend.schemas.models import (AdaptationRequest, AnalyzeRequest, MarlRolloutRequest, MarlTrainRequest, EnvSpec, EvaluateRequest, HYPERPARAM_TYPES, ReplayRequest,
                                    SimStart, SimStep, TrainRequest, TuneRequest)
from backend.services import results as R
from backend.services import simulation as S
from backend.services import tasks as T
from backend.services.common import (PROCESSED_DIR, ROOT, dataset_ready, make_acting_agent, make_env)
from backend.services.jobs import FINAL, JobManager

router = APIRouter()
jobs = JobManager()
sessions = S.SessionStore()


def _ckpt(model_id: Optional[str]) -> Optional[str]:
    if model_id is None:
        return None
    p = T.find_checkpoint(model_id)
    if p is None:
        raise KeyError(f"no checkpoint for model {model_id!r}")
    return str(p)


# ------------------------------------------------------------------ config / health
@router.get("/api/health")
def health():
    return {"status": "ok", "dataset_ready": dataset_ready(), "active_jobs": sum(1 for j in jobs.jobs.values() if j.status == "running")}


@router.get("/api/config")
def config():
    from environment.traffic_scenarios import SCENARIO_NAMES as sc
    from environment.state_builder import SYSTEM_FEATURES
    from environment.traffic_generator import TRAFFIC_FEATURES
    dflt = DQNConfig()
    from experiments.phase4 import CONFIGS as PHASE4_CONFIGS
    training_labels = {
        "dqn": "DQN",
        "double_dqn": "Double DQN",
        "double_dqn_per": "Double DQN + PER",
        "dueling_double_dqn_per": "Dueling Double DQN + PER",
        "ddqn_per_softmax": "Double DQN + PER (Softmax)",
        "ddqn_per_reward_security_only": "Double DQN + PER (Security Reward)",
        "ddqn_per_reward_security_qos_cost": "Double DQN + PER (Security + QoS Cost)",
    }
    training_configs = [
        {"value": name, "label": training_labels[name], "agent": agent, "hyperparams": hyperparams, "reward": reward}
        for name, (agent, hyperparams, reward) in PHASE4_CONFIGS.items()
    ]
    return {"agents": list(ALL_AGENTS), "learning_agents": list(LEARNING_AGENTS), "training_configs": training_configs, "actions": list(ACTION_NAMES),
            "scenarios": [s for s in sc if s != "unseen_mixed"], "test_only_scenarios": ["unseen_mixed"],
            "reward_presets": {k: v.__dict__ if hasattr(v, "__dict__") else dict(v._asdict()) for k, v in REWARD_PRESETS.items()},
            "observation_features": list(TRAFFIC_FEATURES) + list(SYSTEM_FEATURES),
            "hyperparameters": {k: t.__name__ for k, t in HYPERPARAM_TYPES.items()},
            "dqn_defaults": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dflt.__dict__.items()},
            "dataset_ready": dataset_ready(),
            "capabilities": {"multi_agent": True, "llm_analysis": True}}


@router.post("/api/scenarios/generate")
def generate_scenario(spec: EnvSpec, seed: int = Query(0, ge=0), split: str = Query("train", pattern="^(train|val|test)$")):
    """Return the ground-truth timeline of one generated scenario draw (for the simulator preview)."""
    if spec.source != "synthetic":
        raise ValueError("scenario generation is available for the synthetic source")
    from environment.traffic_generator import SyntheticWindowSource
    src = SyntheticWindowSource(spec.scenarios, split=split, length=spec.length,
                                attack_volume_scale=spec.attack_volume_scale)
    src.reset(seed)
    rows = []
    while (w := src.next_window()) is not None:
        rows.append({"t": w.t, "legit": round(w.legit_volume, 1), "malicious": round(w.mal_volume, 1),
                     "attack_type": w.attack_type, "legit_class": w.legit_class})
    return {"scenario": src.current_scenario.name, "seed": seed, "windows": rows}


# ------------------------------------------------------------------ training
@router.post("/api/train", status_code=202)
def start_training(req: TrainRequest):
    make_env(req.env, "train").close()           # fail fast (bad scenario / missing dataset) with a proper status code
    job = jobs.submit("train", req.model_dump(), lambda j: T.train_task(j, req))
    return job.meta()


@router.get("/api/runs")
def list_runs(kind: Optional[str] = None):
    return {"runs": jobs.list(kind)}


@router.get("/api/runs/{run_id}")
def run_status(run_id: str, include_history: bool = False):
    j = jobs.get(run_id)
    m = j.meta()
    if include_history:
        m["history"] = [e for e in j.events if e.get("type") in ("episode", "trial", "adaptation")]
    return m


@router.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str):
    return jobs.stop(run_id).meta()


@router.delete("/api/runs/{run_id}")
def delete_run(run_id: str):
    jobs.delete(run_id)
    return {"deleted": run_id}


@router.websocket("/ws/runs/{run_id}")
async def ws_run(ws: WebSocket, run_id: str):
    """Replays every event so far, then follows the live run until it finishes."""
    try:
        job = jobs.get(run_id)
    except KeyError:
        await ws.close(code=4404)
        return
    await ws.accept()
    seen = 0
    try:
        while True:
            events = await asyncio.to_thread(job.wait_events, seen, 1.0)
            for ev in events:
                await ws.send_json(ev)
            seen += len(events)
            if job.status in FINAL and not events:
                await ws.send_json({"type": "end", "status": job.status})
                break
    except WebSocketDisconnect:
        return
    await ws.close()


# ------------------------------------------------------------------ models
def _model_rows():
    rows = []
    for p in sorted(T.CKPT_DIR.glob("*.json")):
        try:
            m = json.loads(p.read_text())
        except ValueError:
            continue
        m["has_checkpoint"] = T.find_checkpoint(m["id"]) is not None
        rows.append(m)
    return rows


@router.get("/api/models")
def list_models():
    return {"models": _model_rows()}


@router.post("/api/models/{model_id}/load")
def load_model(model_id: str):
    """Load a checkpoint to verify it and report what it contains."""
    from agents.factory import load_agent
    path = _ckpt(model_id)
    agent = load_agent(path)
    return {"id": model_id, "kind": getattr(agent, "kind", "dqn"), "env_steps": int(agent.env_steps),
            "exploration_parameter": float(agent.exploration_parameter) if hasattr(agent, "exploration_parameter") else None}


# ------------------------------------------------------------------ evaluation / replay / simulation
@router.post("/api/evaluate")
def evaluate_agent(req: EvaluateRequest):
    path = _ckpt(req.model_id)
    factory = lambda: make_env(req.env, req.split)  # noqa: E731
    env = factory()
    agent = make_acting_agent(env, path, req.baseline)
    if req.baseline == "oracle":
        res = evaluate(agent, lambda: env, range(req.seed, req.seed + req.episodes))
    else:
        res = evaluate(agent, factory, range(req.seed, req.seed + req.episodes))
    return {"subject": req.model_id or req.baseline, "split": req.split, "episodes": req.episodes, "metrics": R._nan_to_none(res)}


@router.post("/api/replay")
def replay(req: ReplayRequest):
    return S.replay_episode(req.env, req.split, req.seed, _ckpt(req.model_id), None if req.model_id else req.baseline)


@router.post("/api/simulate/start", status_code=201)
def sim_start(req: SimStart):
    env = make_env(req.env, req.split)
    path = _ckpt(req.model_id)
    agent = make_acting_agent(env, path, None if req.model_id else req.baseline)
    sid = sessions.create(env, agent, req.seed, req.model_id or req.baseline)
    return {"session_id": sid, "subject": req.model_id or req.baseline}


@router.post("/api/simulate/{sid}/step")
def sim_step(sid: str, req: SimStep):
    s = sessions.get(sid)
    with s.lock:
        if s.done:
            raise ValueError("episode finished; start a new session")
        out = []
        for i in range(req.n):
            if s.done:
                break
            out.append(s.step(req.action if i == 0 else None))
    return {"steps": out, "done": s.done, "return_so_far": s.total}


@router.websocket("/ws/simulate/{sid}")
async def ws_sim(ws: WebSocket, sid: str, delay_ms: int = Query(200, ge=0, le=5000)):
    """Streams steps. The client may send {"action": 0-4|null} to override the agent, {"cmd": "pause"|"resume"}."""
    try:
        s = sessions.get(sid)
    except KeyError:
        await ws.close(code=4404)
        return
    await ws.accept()
    paused, manual = False, None
    try:
        while not s.done:
            try:
                msg = await asyncio.wait_for(ws.receive_json(), timeout=max(delay_ms, 1) / 1000)
                if msg.get("cmd") == "pause":
                    paused = True
                elif msg.get("cmd") == "resume":
                    paused = False
                if "action" in msg:
                    a = msg["action"]
                    manual = a if isinstance(a, int) and 0 <= a < len(ACTION_NAMES) else None
            except asyncio.TimeoutError:
                pass
            if paused:
                continue
            with s.lock:
                rec = await asyncio.to_thread(s.step, manual)
            await ws.send_json({"type": "step", **rec})
        await ws.send_json({"type": "end", "return": s.total})
        await ws.close()
    except WebSocketDisconnect:
        return


# ------------------------------------------------------------------ adaptation / tuning jobs
@router.post("/api/adaptation/run", status_code=202)
def run_adaptation_job(req: AdaptationRequest):
    return jobs.submit("adaptation", req.model_dump(), lambda j: T.adaptation_task(j, req)).meta()


@router.post("/api/tune/run", status_code=202)
def run_tune_job(req: TuneRequest):
    return jobs.submit("tune", req.model_dump(), lambda j: T.tune_task(j, req)).meta()


# ------------------------------------------------------------------ results
@router.get("/api/results/overview")
def results_overview():
    return R.overview()


@router.get("/api/results/comparison")
def results_comparison():
    return R.comparison()


@router.get("/api/results/adaptation")
def results_adaptation():
    return R.adaptation()


@router.get("/api/results/optuna")
def results_optuna():
    return R.optuna_results()


@router.get("/api/results/export")
def results_export(format: str = Query("json", pattern="^(json|csv|md)$")):
    body, mime = R.export(format)
    ext = {"json": "json", "csv": "csv", "md": "md"}[format]
    return Response(body, media_type=mime, headers={"Content-Disposition": f'attachment; filename="report.{ext}"'})


# ------------------------------------------------------------------ dataset
class PreprocessRequest(BaseModel):
    max_rows: Optional[int] = Field(None, ge=1000)
    seed: int = Field(0, ge=0)
    window_seconds: float = Field(5.0, gt=0, le=60)


@router.get("/api/dataset/status")
def dataset_status():
    from data_pipeline.constants import DATASET
    from data_pipeline.download import local_csvs
    raw_dir = ROOT / "data" / "raw" / "iot_sfc_v8"
    out = {"dataset": DATASET, "raw_csv_present": bool(raw_dir.exists() and local_csvs(raw_dir)),
           "processed": dataset_ready(), "raw_dir": str(raw_dir.relative_to(ROOT))}
    if out["processed"]:
        m = json.loads((PROCESSED_DIR / "preprocess_config.json").read_text())
        out["summary"] = {k: m.get(k) for k in ("rows", "windows", "capacity_records_per_window", "params", "official_windows_used")}
    return out


@router.post("/api/dataset/preprocess", status_code=202)
def dataset_preprocess(req: PreprocessRequest):
    from data_pipeline.download import local_csvs
    raw_dir = ROOT / "data" / "raw" / "iot_sfc_v8"
    csvs = local_csvs(raw_dir) if raw_dir.exists() else []
    if not csvs:
        raise FileNotFoundError(f"No IoT-SFC CSV in {raw_dir.relative_to(ROOT)}. Download iot_dataset_v7.csv (Mendeley "
                                "j9xffc2psb, v8) there first, see the README.")

    def work(job):
        from data_pipeline.preprocess import preprocess
        meta = preprocess(csvs[0], PROCESSED_DIR, window_seconds=req.window_seconds, seed=req.seed, max_rows=req.max_rows)
        return {"rows": meta["rows"], "windows": meta["windows"]}
    return jobs.submit("preprocess", req.model_dump(), work).meta()


# ------------------------------------------------------------------ multi-agent (Phase 6)
@router.get("/api/multi-agent/status")
def multi_agent_status():
    from backend.services import marl
    models = []
    if marl.MARL_DIR.exists():
        for p in sorted(marl.MARL_DIR.glob("*.json")):
            try:
                models.append(json.loads(p.read_text()))
            except ValueError:
                pass
    return {"implemented": True, "algorithms": ["qmix", "iql"], "baselines": list(marl.BASELINES), "models": models,
            "detail": "Cooperative gateways over PettingZoo; QMIX vs independent learners (simulator only)."}


@router.post("/api/multi-agent/train", status_code=202)
def marl_train(req: MarlTrainRequest):
    from backend.services import marl
    return jobs.submit("marl", req.model_dump(), lambda j: marl.train_task(j, req)).meta()


@router.post("/api/multi-agent/rollout")
def marl_rollout(req: MarlRolloutRequest):
    from backend.services import marl
    return marl.rollout(req, req.model_id, req.baseline)


@router.get("/api/results/multi-agent")
def results_multi_agent():
    return R.multi_agent()


# ------------------------------------------------------------------ LLM threat analysis (Phase 6, advisory only)
@router.post("/api/llm/analyze")
def llm_analyze(req: AnalyzeRequest):
    """Explain one decision point. Never executes anything: the analysis module has no access to an environment."""
    from llm import analyze, get_chat_model
    truth = None
    obs, action, qv = req.observation, req.agent_action, None
    if obs is None:
        rep = S.replay_episode(req.env, req.split, req.seed, _ckpt(req.model_id), None if req.model_id else req.baseline)
        if req.step >= rep["length"]:
            raise ValueError(f"step {req.step} out of range; the episode has {rep['length']} steps")
        st = rep["steps"][req.step]
        obs, action, qv, truth = st["state"], st["action"], st["q_values"], st["truth"]
    llm = get_chat_model() if req.use_llm else None
    if req.use_llm and llm is None:
        raise ValueError("use_llm requested but no model is configured (set LLM_MODEL and a provider API key); "
                         "leave use_llm off for the offline template explanation")
    a = analyze(obs, agent_action=action, q_values=qv, llm=llm)
    return {"analysis": a.model_dump(), "step_context": {"observation": obs, "agent_action": action, "q_values": qv,
                                                         "ground_truth_display_only": truth}}


@router.get("/api/llm/status")
def llm_status():
    from llm import get_chat_model
    return {"implemented": True, "offline_template": True, "llm_configured": get_chat_model() is not None,
            "advisory_only": True, "note": "The analyzer cannot execute actions; with no LLM configured it uses a deterministic template."}
