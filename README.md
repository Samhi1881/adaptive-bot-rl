# Adaptive and Cooperative Deep RL for Intelligent Bot-Traffic Mitigation

Research project: formulate bot-traffic mitigation as an MDP and study Double DQN + Prioritized
Experience Replay, Dueling DQN, exploration strategies, reward design and adaptation under traffic
distribution shift (optional: QMIX, LLM-based explanation).

**Current state: all seven phases are built and tested (214 tests). Every experiment so far ran on the synthetic simulator.
The mandatory IoT-SFC v8 dataset pipeline is implemented and unit-tested on a synthetic fixture that copies the real column layout,
but it has NOT been run on the real 12.6 GB data (the development sandbox cannot reach it), so there are no real-data results.**
Read [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for what the results do and do not show,
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) to re-run everything, and [PROJECT_STATUS.md](PROJECT_STATUS.md) for the checklist.

Headline findings (simulator, multi-seed, untuned unless stated; details and caveats in the sections below):
all learned agents beat the rule-based policy by a wide margin; Double DQN over DQN is a small, borderline gain that reverses on an unseen
scenario; PER and softmax exploration show no measurable effect; a reward that ignores false positives blocks about 36% of legitimate
traffic; a frozen policy collapses under a distribution shift while learners recover to about 0.75-0.81 of the oracle-normalised score;
QMIX did **not** beat independent learners.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Python 3.11+ (developed on 3.13)
python -m pytest -q                      # 214 tests, about 80 s
python -m experiments.reward_sanity      # fixed-action vs oracle diagnostic -> results/reward_sanity.json
```

## Dataset: IoT-SFC v8 (primary dataset)

| | |
|---|---|
| Title | IoT-SFC: A Labeled Network Traffic Dataset for Cyberattack Detection in IoT/IIoT Edge-Fog-Cloud Environments |
| Version / DOI | 8 / [10.17632/j9xffc2psb.8](https://doi.org/10.17632/j9xffc2psb.8) |
| Source | https://data.mendeley.com/datasets/j9xffc2psb/8 (public, no credentials) |
| Licence | CC BY 4.0 |
| Reported size | ~42.0 M records, 87 columns, 14 attack categories (as stated on the dataset page) |

**Citation (as given on the dataset page):** Oubaalla, Abdelwahid (2026), "IoT-SFC: A Labeled Network Traffic
Dataset for Cyberattack Detection in IoT/IIoT Edge-Fog-Cloud Environments", Mendeley Data, V8,
doi: [10.17632/j9xffc2psb.8](https://doi.org/10.17632/j9xffc2psb.8). Institution: Naif Arab University for
Security Sciences, Riyadh. Licence: CC BY 4.0 (attribution required). The dataset is **not** stored in this repo.

Facts from the dataset page that shape the pipeline: collected 3-17 April 2025 in an isolated lab testbed, 302
attack windows, 14 attack types **executed one at a time**; records are merged from several Zeek logs (dns.log
66 %, conn.log 28 %, weird.log 2.7 %, mqtt_publish.log 1.1 %), so protocol-specific columns are sparse. Files:
`iot_dataset_v7.zip` (741 MB; contains the 12.63 GB `iot_dataset_v7.csv` - the v8 record ships the v7-named file),
`data_dictionary_v7.csv` (6 KB), `all_attacks_logs.json` (107 KB) and `attack_windows_merged.json` (99 KB) with
precise attack start/end times, `generation_manifest.json`, `GenerateDataset_v7.py`, `zeek_backups.zip` (953 MB,
unused). The small documentation files are enough to verify the column mapping without the large CSV.

### Getting the data

```bash
python -m data_pipeline.download            # tries the official public source (skips the unused 953 MB Zeek backup)
python -m data_pipeline.download --check    # report local files only
```

If the download host is unreachable (firewall/proxy) the script exits with code 2 and prints the
manual procedure: download from the URL above, unzip the CSV into `data/raw/iot_sfc_v8/`.

### Preprocessing

```bash
python -m data_pipeline.inspect_schema data/raw/iot_sfc_v8/<file>.csv     # verify column resolution FIRST
python -m data_pipeline.preprocess --raw data/raw/iot_sfc_v8/<file>.csv \
       --window-seconds 5 [--column-map '{"ts":"...","label":"..."}'] [--holdout-attacks slowloris]
```

Chunked (500k rows) two-pass pipeline. Per chunk: identity-key duplicate removal (`ts, uid, log_type,
sensor_ip, 5-tuple`; distinct records that merely share a timestamp are kept), then removal of
`label_source = ambiguous_*` records (attacker-side traffic outside the labelling rules; their `attack=0` is
unreliable, so they are dropped and counted in the metadata; `--keep-ambiguous` keeps them). Records go into
5-s windows holding additive benign and malicious statistics separately. Attack **sessions** come from
consecutive windows, and a change of the official `window_id` always starts a new session. Splitting is
**session-level** (seeded). Scaler and server capacity are fitted on **train only**.
Outputs: `data/processed/iot_sfc_v8/windows.parquet`, `preprocess_config.json`,
`data/splits/split_manifest.json`, `data/metadata/`.

**Schema:** the 87 column names and the label semantics come from the dataset's `data_dictionary_v7.csv`
(label = `attack`, type = `type_of_attack`, provenance = `label_source`, official window = `window_id`).
All 20 logical fields resolve by exact name on that header (tested in `tests/test_dataset_pipeline.py`).
The 14 attack types (`mqtt_brute_force`, `synFlood`, `HttpFlood`, `slowloris`, ...) all map to specific
traits in `environment/attack_traits.py`, with no default fallback (tested).

**Validation status:** unit-tested on a small *synthetic* fixture that copies the real column layout
(`tests/fixtures.py`). The pipeline has **not** been run on the real 12.6 GB file, because the sandbox cannot
reach it. Run `download` or `preprocess` locally and check the `inspect_schema` report first. Caveats: the
data dictionary lists ~66% DNS records with empty connection fields, so window features are dominated by
log-type mix; the speed on 42M rows has not been measured. Note `all_attacks_logs.json` starts with a `#`
comment line, so it is not strict JSON.

### How the dataset enters the RL loop

- Observation = 17 window features (record/source/port counts, mean log duration/bytes/packets,
  protocol, `S0`/reject state and service fractions) + 5 system-state values. **Labels are never
  observed.**
- Labels and attack types are used internally to compute action effects, rewards and metrics.
- `natural` mode replays recorded windows (attacks are sequential in the data).
- `mixed` mode builds simultaneous scenarios by overlaying the malicious part of recorded attack
  sessions on benign background windows. This traffic is **simulated** from real components.
- Action consequences are **counterfactual simulation assumptions**
  ([docs/ACTION_EFFECTS.md](docs/ACTION_EFFECTS.md)); the dataset contains no outcomes for ALLOW /
  RATE_LIMIT / BLOCK / CHALLENGE / THROTTLE.

## Environment

```python
from environment.factory import make_synthetic_env, make_dataset_env
env = make_synthetic_env("mixed", split="train", reward="security_fp")     # 14-dim obs, Discrete(5)
env = make_dataset_env("data/processed/iot_sfc_v8", split="train", mode="mixed")
```

Synthetic scenarios: `normal, high_volume_attack, distributed_attack, low_and_slow,
credential_stuffing, scraping, flash_crowd, mixed` (+ `unseen_mixed`, test split only). Attack and
legitimate profiles deliberately overlap (e.g. flash crowd vs distributed bots; low-and-slow is
hidden in volume and only visible in connections/session length).

Reward presets: `security_only`, `security_fp`, `security_qos_cost`; per-component values are logged
in `info["reward_components"]`.

## Agents (Phase 2)

| name | what it is |
|---|---|
| `q_learning`, `sarsa` | tabular, 4-bin discretisation of 6 observable features |
| `dqn` | MLP Q-network, target network, uniform replay |
| `double_dqn` | `a* = argmax Q_online(s')`, `y = r + gamma * Q_target(s', a*)` |
| `double_dqn_per` | Double DQN + proportional prioritized replay (SumTree, IS weights, alpha/beta) |
| `dueling_dqn` | value + advantage streams (`Q = V + A - mean A`) |
| `rule_based`, `random`, `always_allow`, `always_block` | reference policies |

All DQN variants are one class (`agents/dqn.py`) with explicit switches, so comparisons change one
thing at a time. Terminal transitions stop bootstrapping; time-limit truncation does not. Exploration:
epsilon-greedy or softmax. Training: `agents/trainer.py` (callbacks, safe stop, TensorBoard, best/periodic
checkpoints). Evaluation: `evaluation/metrics.py` (volume-weighted precision/recall/F1/FPR, latency, CPU,
inference time; metrics undefined for a scenario are NaN, not 0).

```bash
python -m experiments.validate_learning --agents double_dqn_per --episodes 300 --seeds 0,1,2
tensorboard --logdir runs        # when tb_dir is passed to train()
```

### Phase 2 validation results (synthetic simulator, 300 episodes, 3 seeds, validation scenarios)

| agent | val reward (mean ± sd) | mitigation | FPR | F1 |
|---|---|---|---|---|
| q_learning | -0.77 ± 2.85 | 0.718 | 0.066 | 0.757 |
| sarsa | 2.48 ± 0.59 | 0.818 | 0.076 | 0.810 |
| dqn | 8.16 ± 1.11 | 0.918 | 0.083 | 0.859 |
| double_dqn | 8.97 ± 0.89 | 0.937 | 0.084 | 0.867 |
| double_dqn_per | 8.67 ± 0.36 | 0.921 | 0.077 | 0.866 |
| dueling_dqn | 8.72 ± 1.05 | 0.904 | 0.068 | 0.868 |
| *rule_based (untuned)* | -9.87 | 0.561 | 0.048 | 0.664 |
| *always_block* | -72.29 | 0.975 | 0.600 | 0.545 |
| *one-step oracle (reads ground truth)* | 11.37 | 0.945 | 0.067 | 0.891 |

Reading these honestly: the deep agents clearly learn (far above rule-based, random and both fixed
policies, none collapse into blocking everything, and their action mix resembles the oracle's) and beat
the tabular agents. **The differences among DQN, Double DQN, Double DQN + PER and Dueling DQN are within
seed noise at n=3; this run does not show that Double DQN, PER or dueling help.** That question needs
many more seeds and is the job of the Phase 4 comparison. Validation uses the same scenario families
as training (new random draws), so it does not measure generalisation to unseen attacks.
Raw numbers: `results/phase2/` (git-ignored).

## Adaptation under distribution shift (Phase 3)

`adaptive/distribution_shift.py` defines shifts with configurable **severity** (mimicry drift of attacker
features toward normal browsing, 0-1), **attack-volume scale** and **timing** (between episodes via
`shift_episode`; inside an episode via `ShiftedWindowSource(shift_step=...)`). Mimicry is not uniformly
"harder": it makes HTTP-flood/scraping sources look more diverse (BLOCK collateral rises) but concentrates the
already-diverse botnet (collateral falls), measured and tested.

Experiment (`python -m experiments.adaptive_experiment --seeds 0,1,2,3,4`): a Double DQN is pre-trained
for 300 episodes on a volumetric regime (normal, flash crowd, benign crawler, HTTP flood), snapshotted, then the
traffic switches to a stealth regime (distributed bots, low-and-slow, credential stuffing, scraping, crawler vs
scraper; mimicry severity 0.3). The snapshot (weights, optimizer, replay contents) is forked into five
strategies that differ only afterwards. Quality = greedy return on held-out post-shift episodes (same seeds for
every strategy), normalized so 0 = random policy and 1 = the one-step ground-truth oracle.

![adaptation](docs/figures/adaptation_light.png)

Results (5 seeds; the pre-shift policy scores ~1.00 on its own regime):

| strategy | score right after shift | final score | AUC | episodes to 0.7 (per seed) |
|---|---|---|---|---|
| static (frozen) | 0.165 | 0.165 | 0.165 | never |
| continued training | 0.165 | 0.808 ± 0.007 | 0.711 ± 0.020 | 30, 25, 45, 30, 35 |
| recent-experience replay | 0.165 | 0.744 ± 0.032 | 0.731 ± 0.022 | 15, 15, 25, 20, 20 |
| PER | 0.165 | 0.783 ± 0.031 | 0.701 ± 0.014 | 30, 35, 40, 40, 45 |
| adaptive exploration | 0.165 | 0.796 ± 0.014 | 0.700 ± 0.021 | 35, 35, 45, 35, 30 |

What this supports, and what it does not:

- A frozen policy collapses (1.00 -> 0.165, near random). Every learning strategy recovers to a plateau around
  0.75-0.81 within about 45 episodes.
- **Recent-experience replay recovers fastest** (earlier than continued training in 5/5 seeds) **but plateaus lower
  in 5/5 seeds** (0.744 vs 0.808) and is visibly less stable (a dip near episode 120). Its higher AUC (+0.020, better
  in 4/5 seeds) is a speed-for-stability trade, not a free win.
- **No evidence that PER or adaptive exploration help here**: both are slightly slower than continued training
  (PER slower in 3/5 seeds, faster in 1; adaptive exploration slower in 3/5, faster in 1), with differences within
  seed noise. The return-drop detector fired in only 3 of 5 seeds (episodes 5, 5, 11), so in two seeds the
  "adaptive" strategy never became adaptive.
- **The pre-specified recovery target (90% of the pre-shift score) was reached in 0 of 25 learning runs.** The
  plateau is flat from about episode 45 to 150, so this is a ceiling of the stealth regime for this agent and
  observation set, not a short budget. The metric is therefore uninformative here (all censored). The 0.5 and 0.7
  levels used above were **chosen after seeing the plateau (post-hoc)**. Times are quantised to 5 episodes
  (evaluation every 5 episodes, 3-point trailing mean).
- Limits: one shift type and one severity (0.3), one base algorithm (Double DQN), simulator only, 5 seeds,
  hyper-parameters (recency window 1500 steps, boost epsilon 0.5, detector thresholds) fixed a priori and untuned.
  A severity sweep is supported by the code but has not been run.

## Multi-seed comparison and ablations (Phase 4)

Run: `python -m experiments.phase4 run --shard 0/2` (resumable), then `python -m experiments.phase4 report`.
Full generated tables (all splits, paired tests): `results/phase4/report.md` (git-ignored; regenerate it).
Protocol, fixed before looking at results: train 300 episodes x 120 steps on 10 scenario families; evaluate greedily on
30 shared episodes of (a) validation, (b) test split of the same families, (c) `unseen_mixed`, a scenario that exists only
in the test split. Replication unit = training seed (8 seeds for the 4-variant comparison, 6 for the ablations).
No hyper-parameters were tuned on test. Statistics: paired by seed, t-interval, paired t, Wilcoxon, Holm within each family
of comparisons (`evaluation/statistical_tests.py`, unit-tested).

![comparison](docs/figures/phase4_compare_light.png)

Mean episode return (mean ± sd over seeds; synthetic simulator, **not** IoT-SFC):

| agent | val | test (seen) | test (unseen) | test mitig. / FPR |
|---|---|---|---|---|
| rule-based | -9.87 | -9.40 | 7.35 | 0.57 / 0.06 |
| DQN | 8.13 ± 1.25 | 7.89 ± 1.42 | 22.85 ± 7.64 | 0.91 / 0.085 |
| Double DQN | 8.84 ± 1.35 | 8.45 ± 1.35 | 18.00 ± 3.88 | 0.92 / 0.084 |
| Double DQN + PER | 7.98 ± 1.12 | 7.86 ± 1.23 | 26.07 ± 6.28 | 0.90 / 0.078 |
| Dueling + Double + PER | 9.15 ± 0.83 | 9.02 ± 0.46 | 24.98 ± 3.33 | 0.93 / 0.084 |
| one-step oracle (diagnostic) | 11.37 | 11.10 | 21.24 | 0.95 / 0.069 |

What the data support (paired differences vs DQN, n = 8):
- **Double DQN vs DQN:** +0.71 on val (95% CI +0.17 to +1.25) and +0.56 on test-seen (+0.17 to +0.94); Holm-adjusted t-test
  p = 0.051 and 0.034, Wilcoxon 0.023 and 0.070. Small, borderline, and on the **unseen** scenario the sign reverses
  (-4.86, CI -9.64 to -0.07). I do not claim Double DQN is better.
- **PER:** no effect on val or test-seen (-0.16 and -0.03, CIs about ±1.6). On the unseen scenario +3.2 with a CI of
  -1.1 to +7.5 (p = 0.24 adjusted). No evidence either way.
- **Dueling + Double + PER:** best mean on val/test-seen with the smallest spread (CI of the difference to DQN just touches 0:
  -0.00 to +2.03 and -0.02 to +2.26; adjusted p about 0.1). This is a combined change, so it cannot be attributed to dueling alone.
- All learners are far above rule-based on every split and within 2-3 points of the one-step oracle on seen families.
- **Exploration (6 seeds):** softmax vs epsilon-greedy -0.27 (val), -0.57 (test-seen), -4.7 (unseen); all CIs include 0.
- **Reward ablation (6 seeds):** `security_only` produces an agent that mitigates more (0.945-0.948) but blocks 36% of legitimate
  traffic (FPR 0.355 vs 0.079): ignoring false positives reproduces the "block too much" failure. `security_qos_cost` cuts latency
  (31 vs 55 ms on val) for slightly lower mitigation (0.907 vs 0.921) and a higher FPR on the unseen scenario (0.277 vs 0.212).
  The "reward" column is NOT a fair comparison here, because every agent is evaluated with the `security_fp` reward, which favours the
  agent trained on it; compare the outcome metrics.

Caveats that matter:
- **The unseen scenario is odd and not understood.** Collapse rates there are high even for the one-step oracle (0.87) and
  always-allow (1.00), and agent returns exceed the oracle's. Returns on that scenario are on a different scale from the other splits.
  The oracle is a one-step diagnostic, not an upper bound on multi-step return. Likely (untested) explanation: `unseen_mixed` overlaps
  several attacks at once at intensity 1.0-1.3 (plus a flash crowd), so there is more malicious volume to mitigate (more reward per
  blocked step; always-block scores -2.8 here vs about -72 elsewhere) and also more overload. I have not tested this, so the unseen-split
  numbers should be read as exploratory.
- With n = 6, the smallest possible two-sided Wilcoxon p is 0.031 and cannot survive Holm over two comparisons (0.062);
  n is small throughout, so intervals are wide.
- Holm correction is applied within each (study, split) family, not across all 9 families; there was no pre-registered primary test beyond
  test-seen return.
- Action effects are modelling assumptions (docs/ACTION_EFFECTS.md); nothing here involves real traffic.

### Optuna tuning (Double DQN + PER)

`python -m experiments.tune_optuna --trials 8`. Search space: lr, gamma, batch size, target-update period, PER alpha, hidden
size. Objective: validation return averaged over 2 tuning seeds at 150 episodes; **test was never used for tuning**. Only
8 trials (compute budget), so this is a small search, not an exhaustive one. Best trial (val 9.55): lr 6.5e-4, gamma 0.936,
batch 32, target update 2000, alpha 0.53, hidden 64x64 (all trials are in `results/phase4/optuna.json`). Re-trained with 6 *fresh*
seeds (200-205) at the full 300 episodes against the defaults (paired):

| split | default | tuned | tuned − default [95% CI] | t p | Wilcoxon p |
|---|---|---|---|---|---|
| val | 8.96 ± 0.61 | 9.32 ± 0.73 | +0.36 [-0.13, +0.86] | 0.12 | 0.16 |
| test (seen) | 8.53 ± 0.58 | 9.12 ± 0.64 | +0.59 [+0.06, +1.12] | 0.036 | 0.062 |
| test (unseen) | 18.9 ± 9.3 | 19.3 ± 3.6 | +0.39 [-11.0, +11.7] | 0.93 | 1.0 |

A modest gain of about 0.4-0.6 return on seen families, borderline at n = 6 and absent on the unseen scenario. Note the "default" Double DQN + PER here
(8.5 on test-seen) differs from the one in the comparison above (7.9): different seeds, which shows the seed-to-seed spread of the
untuned configuration. One trial run crashed at the re-evaluation stage on a split-name bug (fixed); the 8 search trials were reused from the
log (`--from-log`), the search itself was not rerun or altered.

## Application (Phase 5): FastAPI backend + Next.js dashboard

```bash
# backend (needs the Python requirements)
uvicorn backend.main:app --port 8000
# dashboard
cd frontend && npm install && npm run dev        # http://localhost:3000 (NEXT_PUBLIC_API_URL overrides the API address)
```

Training runs in a background worker thread; each run keeps its event log in `runs/<id>/` and its checkpoint and metadata in
`checkpoints/`, so a late WebSocket client replays the whole run and runs survive a server restart (a run that was live at the
restart is marked `failed`, because its worker is gone).

| Endpoint | Purpose |
|---|---|
| `GET /api/config` | agents, actions, scenarios, reward presets, observation features, defaults, capability flags |
| `POST /api/scenarios/generate` | seeded ground-truth traffic timeline for a scenario/intensity (display only) |
| `POST /api/train`, `GET /api/runs[/{id}]`, `POST /api/runs/{id}/stop`, `DELETE /api/runs/{id}` | start, list, inspect, stop, delete runs |
| `WS /ws/runs/{id}` | per-episode reward, loss, exploration, action mix; replays history then follows live |
| `GET /api/models`, `POST /api/models/{id}/load` | checkpoint listing and loading |
| `POST /api/evaluate`, `POST /api/replay` | evaluate a model/baseline; one episode as State, Action, Reward, Next state |
| `POST /api/simulate/start`, `POST /api/simulate/{id}/step`, `WS /ws/simulate/{id}` | live simulation with manual action override, pause/resume |
| `POST /api/adaptation/run`, `POST /api/tune/run` | small adaptation and Optuna jobs (streamed like training) |
| `GET /api/results/{overview,comparison,adaptation,optuna,export}` | saved experiment results; `available:false` instead of invented numbers |
| `GET /api/dataset/status`, `POST /api/dataset/preprocess` | IoT-SFC status and preprocessing job (404 with instructions if the CSV is absent) |
| `/api/multi-agent/*`, `/api/llm/*`, `GET /api/results/multi-agent` | Phase 6, see below |

All request bodies are validated (types, ranges, known agent/scenario/reward names, allowed hyper-parameter keys);
errors come back as 4xx with a message, and a missing dataset is 409. The unseen test scenario cannot be used for training.

Dashboard pages (all ten from the brief exist; every control calls an endpoint): Overview, Traffic Simulator, RL Training Lab,
Hyperparameter Optimization, Algorithm Comparison, Episode Replay, Adaptive Learning Experiments, Evaluation & Reports, plus
Multi-Agent RL Lab and LLM Threat Analysis (added in Phase 6, see below).
Overview, Comparison, HPO and Adaptive show the saved results from `results/` (they read the same files the experiment scripts write).

![training lab](docs/figures/dashboard_training.png)

Testing: 33 backend tests (`tests/test_backend.py`, including the Phase 6 endpoints) run real tiny trainings through the API, the WebSocket stream, stop/delete,
validation failures, the simulator with manual override, replay without labels in the state, and an end-to-end adaptation job.
The frontend has no unit tests; `frontend/e2e/smoke.js` is a Playwright script I used to drive the real pages against the
running backend (training, simulator, replay, reports, plus the result pages) while watching for console errors. It is a
manual smoke script, not part of `pytest`. Not tested: other browsers, mobile layout, long-running (hours) jobs, concurrent users.

## Optional extensions (Phase 6)

### Cooperative multi-agent RL: QMIX over PettingZoo
`multi_agent/gateway_env.py` is a PettingZoo `ParallelEnv` (passes `parallel_api_test`): K edge gateways (default 3), each with its
own observation and the 5 mitigation actions, in front of **one shared backend** (shared CPU, queue, latency; local block/limit memory).
All gateways replay the same scenario draw with different attack shares (0.6, 1.0, 1.4 of nominal) and receive the same team reward.
Collapse of the shared service ends the episode for all. Test: if the other gateways block, a gateway's backend CPU drops; if everyone
allows an attack, the service collapses. These are modelling assumptions of a simulator, not a network measurement.
`multi_agent/qmix.py` implements QMIX (shared utility network with agent id, monotonic mixing network conditioned on the global state,
double-Q targets) and IQL (same network and team reward, no mixer). Tests cover mixer monotonicity (gradient check), a hand-computed
mixer output, hand-computed double-Q and terminal targets, learning of a contextual coordination task for both, save/load,
reproducibility.

`python -m experiments.multi_agent_experiment run --shard 0/2 --seeds 5` then `... report`. Protocol as in Phase 4, 5 seeds
(fewer than Phase 4 because of compute), untuned defaults, mean ± sd over seeds:

| split | QMIX | IQL | QMIX − IQL [95% CI], paired | decentralised rule-based | always-allow |
|---|---|---|---|---|---|
| val | 5.52 ± 1.07 | 6.95 ± 0.79 | -1.43 [-2.65, -0.22] (t p = 0.031, Wilcoxon p = 0.062) | -10.15 | -11.17 |
| test (seen) | 5.25 ± 1.28 | 6.29 ± 0.67 | -1.04 [-2.81, +0.73] (p = 0.18) | -10.87 | -10.62 |
| test (unseen) | 13.5 ± 8.7 | 13.9 ± 2.4 | -0.39 [-11.9, +11.1] (p = 0.93) | -4.48 | -8.54 |

**QMIX did not beat the independent learners here**: IQL's mean is higher on every split, nominally significant on validation only
(uncorrected, n = 5), and not on test. Both learn well above the untrained decentralised baselines (mitigation about 0.71-0.78 vs 0.33).
So this experiment gives **no evidence that mixing or coordination helps**. Plausible but untested reasons: the coupling through the
shared backend is weak relative to what each gateway can infer locally (shared CPU is in every observation); QMIX is harder to train
with 300 episodes and untuned hyper-parameters; the team reward averages the gateways. Collapse rates (0.15-0.19 seen, 0.6-0.9 on the odd
unseen scenario) are higher than single-agent ones, so the multi-gateway task is harder. The unseen scenario caveat from Phase 4 applies.

### LLM threat analysis (advisory only)
`llm/` is a LangGraph pipeline: `evidence -> retrieve -> draft -> guardrails`.
- **Evidence** comes from the observable features only (raw units recovered with the scaler) plus the nearest simulator signature
  (scaled L1 distance to the profile means; confidence from the margin between the two closest). Ground truth is never an input.
- **Retrieval** is a deterministic BM25 over a local knowledge base (signature notes from the simulator profiles, `docs/ACTION_EFFECTS.md`
  sections, per-attack traits). No embeddings, no network.
- **Draft** is a deterministic template by default, so everything works with **no API key**. If `LLM_MODEL` plus a provider key (and that
  provider's LangChain package) are configured, a chat model drafts instead.
- **Guardrails** validate against a Pydantic schema, drop citations to unknown context, reject any text claiming an action was executed or
  an invalid action, and fall back to the template while recording the reason.
- **It cannot act**: the module has no path to an environment or network API (a test greps the source for it), and `ThreatAnalysis` fixes
  `advisory_only = True` and `executed = False` (a test shows constructing it otherwise fails). The agent's own choice is shown next to
  the advisory suggestion, and the text says to prefer the RL policy when they differ.
- **Tested** with a scripted fake chat model (valid JSON used; execution claims, bad actions, invalid JSON, exceptions all fall back).
  **Not tested against a real LLM provider** (no key and no network here), so real-model output quality, latency and prompt robustness are unknown.
- Limits: signatures are simulator profiles, so on real traffic the "nearest signature" is meaningless until profiles come from real data;
  scraping vs benign crawler is reported as low confidence because their features nearly coincide; datasets other than the synthetic feature set are rejected (400).

Dashboard: the Multi-Agent RL Lab (train, saved results, per-gateway action timelines) and LLM Threat Analysis pages are now functional
(`docs/figures/dashboard_multiagent.png`, `dashboard_llm.png`); the endpoints are `POST /api/multi-agent/train|rollout`,
`GET /api/multi-agent/status`, `GET /api/results/multi-agent`, `POST /api/llm/analyze`, `GET /api/llm/status`.

## Running in GitHub Codespaces

1. Create a repo, unzip the project into it (`.gitignore` already keeps data, results, runs and checkpoints out), `git add . && git commit && git push`,
   then open the repo in a Codespace (a 4-core machine is more comfortable; the 2-core default works for tests and short runs).
2. In the Codespace terminal:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt && python -m pytest -q          # 214 tests
   (cd frontend && npm install)
   ```
3. Real data (Codespaces has open internet, unlike the sandbox this was built in; check free disk first with `df -h`, you need about 15-30 GB):
   ```bash
   python -m data_pipeline.download
   python -m data_pipeline.inspect_schema data/raw/iot_sfc_v8/iot_dataset_v7.csv   # confirm column/label resolution, send me the output
   python -m data_pipeline.preprocess --raw data/raw/iot_sfc_v8/iot_dataset_v7.csv
   ```
   Note: `--max-rows N` takes the FIRST N rows, which may be benign only (no attack sessions), so use it just to smoke-test speed, not to build
   the real splits. Preprocessing 42 M rows has never been timed; run it in `nohup ... &` or `tmux` so closing the browser tab does not kill it.
4. Dashboard: in two terminals
   ```bash
   BOTRL_CORS_ORIGINS=https://<codespace-name>-3000.app.github.dev uvicorn backend.main:app --port 8000
   cd frontend && NEXT_PUBLIC_API_URL=https://<codespace-name>-8000.app.github.dev npm run dev
   ```
   In the Ports tab set port **8000 to Public** (the browser calls the API from the port-3000 origin), then open the forwarded port 3000.
   The API has no authentication, so stop it when finished.
5. Codespaces stop after inactivity and kill background jobs; the experiment runners are resumable (re-run the same command).

## Layout

```
environment/    simulator, Gymnasium env, action/reward/transition models, dataset-backed source
data_pipeline/  download, schema inspection, chunked preprocessing, session-level splits (IoT-SFC v8)
agents/         Q-Learning, SARSA, DQN / Double / Dueling, PER, exploration, baselines, trainer
adaptive/       distribution shift, recency replay, drift-triggered exploration, adaptation metrics
evaluation/     metrics, statistical tests, plots, adaptation report
multi_agent/    PettingZoo multi-gateway env, QMIX / IQL, joint trainer
llm/            LangGraph threat-analysis pipeline (advisory only), BM25 retriever, knowledge base
backend/        FastAPI + WebSockets (jobs, simulator, results, dataset, multi-agent, LLM)
frontend/       Next.js + TypeScript + Tailwind + Recharts dashboard (10 pages), e2e/ browser smoke scripts
experiments/    reward_sanity, validate_learning, adaptive_experiment, phase4 (+report), tune_optuna, multi_agent_experiment
tests/          214 tests (environment, pipeline, agents, adaptation, statistics, backend, multi-agent, LLM)
docs/           ACTION_EFFECTS.md, REPRODUCIBILITY.md, LIMITATIONS.md, figures/
```
