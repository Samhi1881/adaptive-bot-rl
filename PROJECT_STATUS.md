# PROJECT STATUS

Legend: [x] implemented **and tested** · [~] implemented, not validated on real data · [ ] not started

## Blockers / open items

1. **IoT-SFC v8 could not be downloaded in the development session.** `data.mendeley.com` returned
   HTTP 403 from the sandbox egress proxy (policy denial; not worked around). The dataset page was
   readable and confirms title, DOI, licence, 42,020,554 records, 87 columns, 14 attack types, and that
   the labeled file is `iot_dataset_v7.csv` (12.63 GB) inside a v8 record.
   -> Run `python -m data_pipeline.download` on a machine with open internet access, or download
   manually (see README), then `inspect_schema` and `preprocess`. **All Phase 2 results below are on
   the synthetic simulator, not on IoT-SFC.** The dataset-backed environment is ready for the same agents.
2. **Schema verified from documentation, not from data.** The user supplied `data_dictionary_v7.csv` (87
   columns), a sample of CSV rows (first 20 columns only, no label columns) and `all_attacks_logs.json`. All 20
   logical fields resolve exactly; the 14 real attack types have specific traits. Still unverified on real
   rows: actual label values/types of `attack`, the label_source mix, and preprocessing speed on 42M rows.
   Useful next step from you: the first ~50 rows of the CSV including `attack`, `type_of_attack`,
   `label_source`, `window_id`, or just run `download` + `preprocess` locally.
3. **Official windows:** `window_id` (conn/dns/... records matched by rule R1) now defines sessions; `ambiguous_*`
   records are dropped by default (`--keep-ambiguous` to keep). `attack_windows_merged.json` is not needed for
   this and was not supplied. `all_attacks_logs.json` begins with a `#` comment line (not strict JSON).
4. No earlier Q-Learning/SARSA/DQN code existed in the working directory; baselines were written fresh.
5. Diagram items not built: ns-3 / Mininet (kept as a statistical simulator + dataset replay, by default
   decision), Rainbow DQN (stretch goal after the core comparison), Weights & Biases (TensorBoard is the
   single tracker).

## Phase 1 — environment and dataset pipeline (done)
- [x] Structure, README, requirements, .env.example, .gitignore
- [x] Synthetic generator: 6 legitimate profiles (incl. **benign crawler**, added from your diagram) + 5
      malicious, overlapping features, seeds; scenarios with train/val/test separation, test-only unseen scenario
- [x] Gymnasium env (spaces, seeding, termination = service collapse, truncation), `check_env` passes
- [x] 5 actions with real effects on volumes, load, latency and future state; reward with 3 presets and logged components
- [x] No-label-leakage test; "block everything" check (`results/reward_sanity.json`)
- [~] Download script, schema inspection, chunked preprocessing, session-level splits, train-only scaler,
      dataset-backed env (natural + mixed): tested on a synthetic fixture that copies the real IoT-SFC column layout; not run on real data

## Phase 2 — RL agents (done on the simulator)
- [x] Q-Learning, SARSA (tabular) · [x] DQN · [x] Double DQN · [x] PER (SumTree, IS weights, alpha/beta,
      priority updates) · [x] Dueling DQN · [x] epsilon-greedy and softmax · [x] checkpoint save/load
- [x] Rule-based, random, fixed reference policies; one-step oracle (diagnostic upper bound)
- [x] Trainer: callbacks, safe stop, TensorBoard, best/periodic checkpoints; evaluation metrics
- [x] 139 tests passing now (107 at the end of Phase 2), including hand-computed Double DQN vs DQN targets, terminal vs truncation,
      PER sampling statistics and IS-weight formula, and **learning on two controlled tasks with known
      optimal policies** (contextual task; delayed-reward chain that requires bootstrapping) for every variant
- [x] Learning validated on the real environment: 300 episodes x 3 seeds, validation scenarios
      (table in README). Deep agents ~8.2-9.0 vs rule-based -9.9, random -27.4, oracle 11.4; no
      block-everything collapse.

Bug found by tests and fixed: the trainer passed no next action at time-limit truncation, which crashed
SARSA and would have mishandled the bootstrap; truncation now bootstraps, termination does not.

**What Phase 2 does NOT show:** (a) variants are indistinguishable at n=3 (no claim that Double DQN, PER
or dueling help); (b) validation shares scenario families with training, so no generalisation claim;
(c) nothing here involves real IoT-SFC traffic; (d) action effects are modelling assumptions.
Tabular agents see only 6 discretised features, so their gap to DQN partly reflects that handicap.

## Phase 3 — adaptive learning under distribution shift (done on the simulator)
- [x] Shifts with configurable severity (mimicry drift), attack-volume scale and timing (between episodes;
      in-episode `ShiftedWindowSource`); generator takes profile overrides
- [x] Strategies: static, continued training, recent-experience replay, PER, adaptive exploration
      (return-drop detector + boosted epsilon); all forked from one snapshot (weights, optimizer, replay)
- [x] Metrics: normalized score, initial/final, AUC, adaptation time (right-censored, never 0), fixed-level times
- [x] 5-seed experiment run, figure (light + dark, palette validated), `evaluation/adaptation_report.py`
- [x] 139 tests passing (fork independence, chronological replay after wrap, detector false-alarm/detection,
      censoring, report and plot code on a labelled fixture)

Findings (see README for the table): frozen policy 1.00 -> 0.165; all learners recover to ~0.75-0.81; recent
replay is fastest but plateaus lower and is less stable; no evidence PER or adaptive exploration help; the
pre-specified 90%-of-pre-shift target was never reached (ceiling), so fixed levels 0.5/0.7 were added post-hoc
and are labelled as such.

Process notes: the first run of seeds 0-2 was interrupted when the session paused and left no data file (the
script only saved at the end); it was re-run in full (seed 0 reproduced the interrupted log's numbers exactly)
and the script now saves after every seed. A docstring claim that mimicry always makes blocking less precise
was wrong (it depends on the attack); it was measured, corrected and tested.

**Not done in Phase 3:** severity sweep, other shift types (e.g. volume surge alone), in-episode shift
experiments, anything on IoT-SFC data, statistical tests (n=5, differences are descriptive).

## Phase 4 — multi-seed comparison, ablations, statistics (done on the simulator)
- [x] `evaluation/statistical_tests.py` (t-CI, paired t, Wilcoxon, Cohen's dz, Holm, bootstrap); 5 unit tests with hand-computed values
- [x] `experiments/phase4.py` (resumable, sharded) and `phase4_report.py`: 50 trained agents; DQN / Double DQN / Double DQN+PER /
      Dueling+Double+PER (8 seeds), epsilon vs softmax and 3 reward presets (6 seeds); val, test-seen and unseen-scenario evaluation
- [x] Figure `docs/figures/phase4_compare_{light,dark}.png`; results table and caveats in README
- [x] `experiments/tune_optuna.py`: tuned on val only (8 trials, 2 seeds, 150 episodes), re-evaluated on 6 fresh seeds vs defaults:
      +0.59 on test-seen (CI +0.06 to +1.12, Wilcoxon p 0.062), nothing on unseen; small search budget

Findings: all learners >> rule-based; Double DQN vs DQN +0.6-0.7 on seen families (borderline, reverses on the unseen scenario);
no evidence PER or softmax exploration helps; Dueling+Double+PER has the best mean and smallest spread but its CI vs DQN touches 0;
`security_only` reward yields FPR 0.36 (vs 0.08), `security_qos_cost` roughly halves latency.
**Open issue:** the unseen test scenario has very high collapse rates even for the oracle and always-allow, and its returns exceed the
oracle's; not investigated, so its numbers are exploratory. Not done: severity sweep, dataset-based experiments (data unavailable here),
Rainbow.

## Phase 5 — FastAPI backend + dashboard (done; modules for Phase 6 pages not built)
- [x] Backend: config, scenario generation, training start/status/stop/delete, run listing, checkpoint listing/loading,
      evaluation, replay, live simulation (REST + WS with manual override), adaptation and Optuna jobs, results, export, dataset status
- [x] WebSockets: live training metrics with history replay; live simulation steps
- [x] 24 backend tests (168 at the end of Phase 5; 214 after Phase 6), request validation, error codes
- [x] Next.js + TypeScript + Tailwind + Recharts dashboard, dark theme, 10 pages; `tsc` and `next build` pass
- [x] Driven end to end in a real browser against the real backend (training, simulator, replay, reports; result pages loaded) with no console errors
- [x] Multi-Agent and LLM pages were status pages here; they became functional in Phase 6
- [ ] No frontend unit tests; no authentication (local research tool: do not expose the port publicly); mobile layout unchecked

## Phase 6 — optional extensions (done on the simulator)
- [x] `multi_agent/`: PettingZoo ParallelEnv with K gateways and a shared backend (passes `parallel_api_test`), QMIX and IQL (parameter sharing),
      joint trainer; 15 tests incl. mixer monotonicity, hand-computed mixer and double-Q targets, coordination task, coupling checks
- [x] `experiments/multi_agent_experiment.py`: 5 seeds x {QMIX, IQL} + decentralised baselines, val / test / unseen. **Result: QMIX did not beat IQL**
      (IQL mean higher on all splits; nominal p = 0.031 on val only, uncorrected, n = 5). No evidence that coordination helps in this simulator.
- [x] `llm/`: LangGraph evidence -> BM25 retrieval -> draft -> guardrails; offline template by default, no key needed; advisory-only by type;
      22 tests with a scripted fake chat model
- [~] LLM path **not tested against a real provider** (no key/network); signatures are simulator profiles
- [x] API (`/api/multi-agent/*`, `/api/llm/*`) + 9 new backend tests; both dashboard pages functional and driven in a real browser without console errors
- [ ] Not done: QMIX hyper-parameter tuning, 8 seeds, heterogeneous/learned attack-share experiments, LLM evaluation of explanation quality,
      Rainbow DQN

## Phase 7 — final validation (done)
- [x] Full suite on a **clean copy** (no results/, runs/, checkpoints/, data/, node_modules): 214 passed in 84 s; 214 in the working tree
- [x] README rewritten to match reality (stale "Phases 1-3" header and layout fixed); README Phase-4 table re-checked against the saved run files (identical)
- [x] `docs/REPRODUCIBILITY.md` (commands, outputs, measured run times, real-dataset procedure) and `docs/LIMITATIONS.md` (what is and is not shown)
- [x] Audit found and fixed: TensorBoard was documented but only wired in the trainer, never used; API runs now write `runs/<id>/tb` (tested);
      the preprocess docstring still said "exact duplicate rows" (now identity-key dedupe); wrong CLI flag in the draft docs
- [ ] **Still open (cannot be done from this sandbox):** run `download` + `preprocess` on the real IoT-SFC v8 CSV and repeat the research experiments on it
      (DQN vs Double DQN, PER, exploration, reward ablation, static vs adaptive, unseen attack sessions via `--holdout-attacks`, distribution shift).
      The dataset-backed environment, mixed-traffic mode and holdout splits are implemented and unit-tested only on a fixture.
- [ ] Not built: ns-3/Mininet, Rainbow DQN, W&B (documented defaults); frontend unit tests; auth
