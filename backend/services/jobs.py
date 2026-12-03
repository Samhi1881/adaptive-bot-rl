"""Background jobs (training, adaptation, tuning) with a thread-safe event log that WebSockets replay and follow.

Training runs in a worker thread (PyTorch releases the GIL), so the API stays responsive. Each job keeps its full
event history in memory and on disk (runs/<id>/history.jsonl), so a client that connects late, or after a restart,
still gets every episode.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .common import CKPT_DIR, RUNS_DIR

FINAL = ("completed", "failed", "stopped")


def _clean(o):
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    status: str = "queued"
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    error: Optional[str] = None
    result: Optional[dict] = None
    model_id: Optional[str] = None
    events: List[dict] = field(default_factory=list)
    stop_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)

    def meta(self) -> dict:
        last = next((e for e in reversed(self.events) if e.get("type") == "episode"), None)
        return _clean({"id": self.id, "kind": self.kind, "status": self.status, "params": self.params,
                       "created": self.created, "started": self.started, "finished": self.finished,
                       "error": self.error, "result": self.result, "model_id": self.model_id,
                       "episodes_done": sum(1 for e in self.events if e.get("type") == "episode"),
                       "last": last})

    def emit(self, ev: dict) -> None:
        ev = _clean(ev)
        with self.cond:
            ev["seq"] = len(self.events)
            self.events.append(ev)
            self.cond.notify_all()
        try:
            with open(RUNS_DIR / self.id / "history.jsonl", "a") as f:
                f.write(json.dumps(ev) + "\n")
        except OSError:
            pass

    def save_meta(self) -> None:
        (RUNS_DIR / self.id).mkdir(parents=True, exist_ok=True)
        (RUNS_DIR / self.id / "meta.json").write_text(json.dumps(self.meta(), indent=2))

    def wait_events(self, after: int, timeout: float = 1.0) -> List[dict]:
        """Blocking: events with seq >= after (waits up to `timeout` if there are none yet and the job is live)."""
        with self.cond:
            if len(self.events) <= after and self.status not in FINAL:
                self.cond.wait(timeout)
            return list(self.events[after:])


class JobManager:
    def __init__(self, max_workers: int = 2):
        self.jobs: Dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="job")
        self.lock = threading.Lock()
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        self._load_from_disk()

    # ---------------------------------------------------------------- persistence
    def _load_from_disk(self) -> None:
        for d in sorted(RUNS_DIR.glob("*/meta.json")):
            try:
                m = json.loads(d.read_text())
            except (OSError, ValueError):
                continue
            j = Job(id=m["id"], kind=m["kind"], params=m["params"], status=m["status"], created=m["created"],
                    started=m.get("started"), finished=m.get("finished"), error=m.get("error"),
                    result=m.get("result"), model_id=m.get("model_id"))
            if j.status not in FINAL:              # server restarted mid-run: the worker is gone
                j.status, j.error = "failed", "server restarted while this job was running"
            h = d.parent / "history.jsonl"
            if h.exists():
                j.events = [json.loads(x) for x in h.read_text().splitlines() if x.strip()]
            self.jobs[j.id] = j

    # ---------------------------------------------------------------- API
    def submit(self, kind: str, params: dict, fn: Callable[[Job], Optional[dict]]) -> Job:
        job = Job(id=f"{kind[:3]}-{time.strftime('%y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}", kind=kind, params=params)
        (RUNS_DIR / job.id).mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.jobs[job.id] = job
        job.save_meta()
        self.pool.submit(self._run, job, fn)
        return job

    def _run(self, job: Job, fn) -> None:
        job.status, job.started = "running", time.time()
        job.save_meta()
        job.emit({"type": "status", "status": "running"})
        try:
            job.result = fn(job)
            job.status = "stopped" if job.stop_event.is_set() else "completed"
        except Exception as e:            # noqa: BLE001 - surface any failure to the client instead of dying silently
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        job.finished = time.time()
        job.emit({"type": "status", "status": job.status, "error": job.error})
        job.save_meta()

    def get(self, job_id: str) -> Job:
        try:
            return self.jobs[job_id]
        except KeyError:
            raise KeyError(f"no such run {job_id!r}") from None

    def stop(self, job_id: str) -> Job:
        j = self.get(job_id)
        if j.status in FINAL:
            raise ValueError(f"run is already {j.status}")
        j.stop_event.set()
        return j

    def delete(self, job_id: str) -> None:
        import shutil
        j = self.get(job_id)
        if j.status not in FINAL:
            raise ValueError("stop the run before deleting it")
        del self.jobs[job_id]
        shutil.rmtree(RUNS_DIR / job_id, ignore_errors=True)

    def list(self, kind: Optional[str] = None) -> List[dict]:
        js = sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)
        return [j.meta() | {"events": None} for j in js if kind is None or j.kind == kind]
