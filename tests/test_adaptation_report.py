"""Structural tests for the report and plot code. The curves below are a hand-built FIXTURE to exercise
the code paths; they are not experimental results."""
import json

import numpy as np
import pytest

from evaluation.adaptation_report import summarize
from evaluation.plots import STRATEGY_ORDER, plot_adaptation

EP = [0, 10, 20, 30, 40, 50]
CURVES = {"static": [0.2] * 6, "continued": [0.2, 0.3, 0.6, 0.75, 0.8, 0.8],
          "recent_replay": [0.2, 0.7, 0.8, 0.7, 0.7, 0.7], "per": [0.2, 0.25, 0.5, 0.7, 0.78, 0.8],
          "adaptive_exploration": [0.2, 0.25, 0.5, 0.7, 0.79, 0.8]}


def fake(path, seeds=(0, 1)):
    out = []
    for sd in seeds:
        runs = {s: {"strategy": s, "episodes": EP, "score": [v + 0.01 * sd for v in c], "raw_return": [0] * 6,
                    "online_return": [1.0], "drift_alarms": [5] if s == "adaptive_exploration" else [],
                    "online_return_mean": None if s == "static" else 1.0} for s, c in CURVES.items()}
        out.append({"seed": sd, "pre_score": 1.0, "post_random": -30, "post_oracle": 10, "runs": runs})
    path.write_text(json.dumps({"seeds": out}))
    return path


def test_summarize_counts_and_pairing(tmp_path):
    sm = summarize([fake(tmp_path / "a.json")])
    assert sm["n_seeds"] == 2 and list(sm["strategies"]) == STRATEGY_ORDER
    assert sm["strategies"]["static"]["time_to_0.5"]["reached"] == "0/2"
    # times use a 3-point trailing mean: continued -> 0.55 at ep 30, 0.717 at ep 40, so ep 40 (not 30)
    assert sm["strategies"]["continued"]["time_to_0.7"] == {"reached": "2/2", "median_episodes": 40.0}
    assert sm["strategies"]["continued"]["reached_0.9xpre"] == "0/2"          # none reach 90% of pre-shift
    p = sm["paired_vs_continued"]
    assert p["recent_replay"]["auc_wins"] == "2/2" and p["recent_replay"]["final_wins"] == "0/2"
    assert "static" in p and p["static"]["auc_diff_mean"] < 0


def test_summarize_merges_files_and_rejects_empty(tmp_path):
    sm = summarize([fake(tmp_path / "a.json", (0,)), fake(tmp_path / "b.json", (1, 2))])
    assert sm["seeds"] == [0, 1, 2]
    (tmp_path / "e.json").write_text(json.dumps({"seeds": []}))
    with pytest.raises(ValueError):
        summarize([tmp_path / "e.json"])


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_plot_renders_png(tmp_path, theme):
    out = plot_adaptation([fake(tmp_path / "a.json", (0, 1, 2))], tmp_path / f"{theme}.png", theme)
    assert out.exists() and out.stat().st_size > 20_000
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
