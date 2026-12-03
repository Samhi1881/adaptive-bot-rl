# Reproducibility

Everything below was run on CPU (2 cores, Python 3.13, torch 2.x). Seeds are explicit everywhere; the same seed reproduces the same
numbers on the same machine and library versions (tested for the environment, trainers and multi-agent training). Across different
hardware or torch builds, tiny floating-point differences can change trained networks, so expect results close to, not bit-identical with,
the tables in the README.

## Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                       # 214 tests, ~80 s
(cd frontend && npm install && npm run build)
```

## Re-run the experiments (all on the synthetic simulator)
| Step | Command | Output | Time (2 cores) |
|---|---|---|---|
| Reward sanity | `python -m experiments.reward_sanity` | `results/reward_sanity.json` | seconds |
| Phase 2 learning validation | `python -m experiments.validate_learning` | `results/phase2/` | not timed |
| Phase 3 adaptation (5 seeds) | `python -m experiments.adaptive_experiment` | `results/adaptive/` | not timed |
| Phase 4 comparison + ablations (50 agents) | `python -m experiments.phase4 run --shard 0/2` and `--shard 1/2` in two shells, then `python -m experiments.phase4 report` | `results/phase4/`, `docs/figures/phase4_*` | ~45 min |
| Optuna study + re-evaluation | `python -m experiments.tune_optuna --trials 8` | `results/phase4/optuna.json` | ~50 min |
| Phase 6 QMIX vs IQL (5 seeds) | `python -m experiments.multi_agent_experiment run --shard 0/2 --seeds 5` (+ shard 1/2), then `report` | `results/phase6/` | ~70 min |

The Phase 4 and Phase 6 runners are resumable (one JSON line per finished agent), so an interrupted run can simply be restarted.
Runs started from the API/dashboard log to TensorBoard (`tensorboard --logdir runs`, one `tb/` folder per run), the single experiment tracker. The experiment scripts above save JSON results instead and do not write TensorBoard logs.

## Run the application
```bash
uvicorn backend.main:app --port 8000          # API, WebSockets
cd frontend && npm run dev                    # http://localhost:3000
python -m pytest -q tests/test_backend.py     # API tests
# browser smoke scripts (need Playwright + both servers running): frontend/e2e/smoke.js, smoke_phase6.js
```

## Real dataset (IoT-SFC v8), not yet run by the author
```bash
# 1. get iot_dataset_v7.csv (12.6 GB, inside the v8 record; Mendeley j9xffc2psb) into data/raw/iot_sfc_v8/
python -m data_pipeline.download            # or download manually, see README
python -m data_pipeline.inspect_schema data/raw/iot_sfc_v8/iot_dataset_v7.csv   # CHECK the resolved columns first
python -m data_pipeline.preprocess --raw data/raw/iot_sfc_v8/iot_dataset_v7.csv   # chunked; writes data/processed/iot_sfc_v8/ (git-ignored)
```
After preprocessing, `make_dataset_env` and the dashboard's `dataset` source use the real windows. The agents and experiment scripts take the
environment through a factory, but the experiment scripts in this repo are written for the synthetic scenarios; running the Phase 4 protocol on
the dataset needs a small script that swaps in `make_dataset_env` (not written, because no real data was available to test it on).

## Where results live
`results/` (git-ignored, regenerate), `docs/figures/` (committed figures), `checkpoints/` and `runs/` (git-ignored). The dataset is never committed.

## GitHub Codespaces
See README "Running in GitHub Codespaces". Short version: forward ports 8000 (Public) and 3000, start the API with
`BOTRL_CORS_ORIGINS=https://<codespace>-3000.app.github.dev`, and start the dashboard with
`NEXT_PUBLIC_API_URL=https://<codespace>-8000.app.github.dev`.
