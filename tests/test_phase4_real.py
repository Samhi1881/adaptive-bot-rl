"""Smoke test of the real-data experiment runner on the SYNTHETIC fixture in the real column layout.
Checks wiring (protocol splits, held-out classes, resumability, report) only; says nothing about IoT-SFC."""
import json

import pytest

from tests.fixtures import make_zeek_csv
from data_pipeline.preprocess import preprocess


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p4real")
    raw = make_zeek_csv(tmp / "fixture.csv", seed=0)
    out = tmp / "processed"
    preprocess(raw, out, metadata_dir=tmp / "meta", splits_dir=tmp / "splits", chunksize=20_000, seed=1)
    return str(out)


def test_protocol_pools(processed):
    from experiments import phase4_real as pr
    classes = lambda tag: {s._sess_cls[i[0]] for s in [pr.eval_factory(processed, tag)().source] for i in s._attack_sessions.values()}
    assert not classes("val") & set(pr.HELD_OUT)
    assert not classes("test_seen") & set(pr.HELD_OUT)
    assert classes("test_unseen") <= set(pr.HELD_OUT) and classes("test_unseen")
    tr = pr.train_env(processed, "security_fp").source
    assert not {tr._sess_cls[i[0]] for i in tr._attack_sessions.values()} & set(pr.HELD_OUT)


def test_run_resume_and_report(processed, tmp_path, monkeypatch):
    from experiments import phase4_real as pr, phase4_report as rep
    monkeypatch.setattr(pr.p4, "EPISODES", 3)
    monkeypatch.setattr(pr, "EPISODES", 3)
    monkeypatch.setattr(pr, "LENGTH", 30)
    monkeypatch.setattr(pr, "EVAL_SEEDS", [1, 2])
    monkeypatch.setattr(pr.p4, "COMPARE_SEEDS", [0])
    monkeypatch.setattr(pr.p4, "ABLATION_SEEDS", [0])
    monkeypatch.setattr(pr, "OUT", tmp_path / "phase4_real")
    monkeypatch.setattr(rep, "OUT", tmp_path / "phase4_real")
    monkeypatch.setattr(pr.p4, "run_list", lambda: [("dqn", 0), ("double_dqn", 0)])
    import argparse
    a = argparse.Namespace(shard="0/1", processed=processed, seeds=0)
    pr.cmd_run(a)
    lines = [json.loads(l) for p in (tmp_path / "phase4_real").glob("runs_*.jsonl") for l in p.read_text().splitlines()]
    assert {(r["name"], r["seed"]) for r in lines} == {("dqn", 0), ("double_dqn", 0)}
    assert all(t in lines[0] for t in pr.EVALS)
    pr.cmd_run(a)                                     # resume: nothing new appended
    again = [l for p in (tmp_path / "phase4_real").glob("runs_*.jsonl") for l in p.read_text().splitlines()]
    assert len(again) == 2
    assert (tmp_path / "phase4_real" / "references.json").exists()


def test_missing_dataset_exits_cleanly(tmp_path):
    from experiments import phase4_real as pr
    import argparse
    with pytest.raises(SystemExit):
        pr.cmd_run(argparse.Namespace(shard="0/1", processed=str(tmp_path), seeds=0))
