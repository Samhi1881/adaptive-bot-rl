# Experimental evaluation report

Generated solely from saved JSON/JSONL run artifacts present at generation time.
Missing artifacts are reported as unavailable; this report does not launch training.

- Synthetic Phase-4 runs: 50
- Multi-agent Phase-6 runs: 10
- IoT-SFC real-data Phase-4 runs: 25

## Counting protocol

TP = malicious offered volume actually removed by the action effect; FN = malicious volume passed; FP = legitimate offered volume actually removed or abandoned after challenge; TN = legitimate volume served. RATE_LIMIT and THROTTLE are fractional according to their simulated removed volumes, not counted as full blocks. The current metric implementation pools volumes over windows and episodes (not one binary count per request).

The event-level units in this simulator are traffic volumes per environment window. A dataset row represents a Zeek-derived record and a window is a fixed-width aggregation. If strict per-request event counts are required, an event/request ID and action-result mapping must first be persisted by the environment.

## Experimental scope and interpretation

The committed result artifacts are often git-ignored. This script reads local result files, not README prose, screenshots, training-loss curves, or source-code declarations. Algorithms are listed only when run files exist.

The current robustness quantity is a descriptive test-seen minus test-unseen return gap. It is not the originally requested nominal-versus-shifted same-scenario estimate. A controlled paired distribution-shift protocol is needed for that causal claim.

Legacy QMIX/IQL run files contain only team-level summaries. This branch now records gateway-wise mitigation, FPR and action distributions during Phase-6 evaluation. Individual reward is the same team reward for every gateway by the fully cooperative reward design; it is not an independent local reward. Coordination efficiency and a matched single-agent versus multi-agent study remain unavailable until those dedicated controls are run.

Phase-4 and Phase-6 runners on this branch now persist episode-level training_history for future runs. Existing historical JSONL files created before this change still contain only aggregate training summaries, so they cannot retroactively provide training curves. Scenario-intensity response and per-window evaluation traces are still not persisted by the batch experiment schema and require the additional trace-logging experiment described below.

## Available algorithms

- ddqn_per_reward_security_only (Phase 4)
- ddqn_per_reward_security_qos_cost (Phase 4)
- ddqn_per_softmax (Phase 4)
- double_dqn (Phase 4)
- double_dqn_per (Phase 4)
- dqn (Phase 4)
- dueling_double_dqn_per (Phase 4)
- iql (Phase 6 cooperative)
- qmix (Phase 6 cooperative)

## Dataset-backed evidence

IoT-SFC result runs were found. These are recorded-traffic replay with simulated counterfactual action effects; they are not real deployment measurements.

## Multi-agent evidence

10 saved multi-agent training runs found. New-schema records include gateway-wise mitigation, FPR and action distributions; legacy records may only have team metrics.

## Required new logging / experiments

1. Persist per-episode train and validation records (reward, action counts, loss, epsilon, Q statistics, CPU, latency).
2. Persist per-window evaluation traces (offered/served/mitigated legitimate and malicious volume, action, intensity, CPU, inference ms, scenario label).
3. Run severity/scenario sweeps and a matched static-vs-adaptive shift protocol with shared seeds.
4. Rerun Phase 6 to persist gateway-wise mitigation/FPR/action distributions; add matched one-agent vs K-gateway controls.
5. Run IoT-SFC preprocess and phase4_real after downloading the official dataset.
6. Only then report 95% CIs and paired tests using training seeds as replication units.

## Output availability note

CSV tables use blank cells for unsupported values; they never substitute zero or synthetic illustrative samples.
Figures are generated only for metrics with available run records. All figure outputs have white backgrounds and PDF + 320-DPI PNG.