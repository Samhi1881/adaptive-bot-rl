# Research evaluation and publication artifacts

## Rebuild outputs

From the repository root after installing `requirements.txt`:

```bash
python -m evaluation.research_evaluation
```

The exporter does not train policies. It reads saved JSON/JSONL artifacts under `results/`, writes the six requested CSV tables plus paired-test results under `results/evaluation_tables/`, publication PDF and 320-DPI PNG figures under `results/ieee_figures/`, and `results/evaluation_report.md`. Missing data remain blank and are explained in the report.

## Run or extend experiments

```bash
# Synthetic single-agent algorithm comparison; 300 episodes per seed by protocol
python -m experiments.phase4 run --shard 0/1

# Cooperative QMIX and IQL comparison; default 8 seeds
python -m experiments.multi_agent_experiment run --shard 0/1

# Adaptive post-shift strategy experiment (example uses 3 seeds)
python -m experiments.adaptive_experiment --seeds 0,1,2

# Optional real IoT-SFC replay, only after official data preprocessing
python -m data_pipeline.preprocess --raw data/raw/iot_sfc_v8/iot_dataset_v7.csv --out data/processed/iot_sfc_v8
python -m experiments.phase4_real run --shard 0/1
```

Phase-4 and Phase-6 run records on this branch persist per-episode `training_history`. Old JSONL records created before this change do not contain episode histories and cannot be retroactively used for training curves. Re-run the experiments to capture those histories. Results are intentionally git-ignored by default; keep them locally or upload the resulting JSONL/JSON artifacts when a remote evaluation is needed.

## Data provenance

- `results/phase4/runs_*.jsonl`: synthetic simulator algorithm runs (DQN family and ablations defined in `experiments/phase4.py`).
- `results/adaptive/*.json`: synthetic simulator distribution-shift runs (strategy curves and adaptation metrics).
- `results/phase6/runs_*.jsonl`: synthetic simulator QMIX/IQL runs, including gateway-wise outcome/action summaries on this branch.
- `results/phase4_real/runs_*.jsonl`: IoT-SFC window replay with simulated counterfactual action effects, only after preprocessing and real-data experiments.

Q-Learning and SARSA are implemented baselines, but they are not included in the Phase-4 multi-seed algorithm comparison unless an actual comparable experiment file is produced. Algorithm existence is not evidence of evaluation.

## Metric definitions and counting

The environment reports **traffic volume per simulation window**, not unique HTTP request IDs. Aggregate volume accounting is:

- TP: malicious offered volume removed by the action effect (`mal_blocked`).
- FN: malicious volume passed through (`mal_passed`).
- FP: legitimate offered volume not served (`legit_blocked`).
- TN: legitimate volume served (`legit_served`).

Mitigation rate = TP/(TP+FN). FPR = FP/(FP+TN). RATE_LIMIT and THROTTLE contribute only the volume actually removed, not a full blocked-request count. CHALLENGE contributes the legitimate volume abandoned under the simulator's 8% challenge abandonment assumption. Each window's volume is counted once through the `ActionOutcome` fields. Do not call these request-level counts.

Agent inference latency is wall-clock time around `agent.act()` and is reported as `inference_ms`. Simulated service/action latency from the environment is a different quantity (`latency_ms`) and must not be substituted for inference latency.

These outcomes are simulated counterfactuals, not observed outcomes of a deployed mitigation appliance. IoT-SFC contains recorded traffic labels, not observed counterfactual consequences for every possible action.

## Robustness

The current Phase-4 protocol includes test-seen scenario families and a held-out `unseen_mixed` test family. The exporter reports the descriptive return difference `test_seen - test_unseen`. This is not a matched nominal-versus-shifted causal estimate, nor a per-attack scenario breakdown. For those claims, run a controlled severity/scenario sweep with shared seeds and persist per-scenario results.

## Multi-agent semantics

QMIX and IQL use a fully cooperative shared reward: every gateway receives the same team reward by design. Phase-6 evaluation on this branch additionally records per-gateway mitigation rate, FPR and action distribution. The "individual reward" column therefore repeats the shared reward; it is not an independent local utility. Coordination efficiency and a matched single-agent versus K-gateway experiment are not currently established. The Phase-6 batch protocol uses three gateways; the interactive UI can vary gateway count, but that alone is not a controlled gateway-count study.

## Statistical unit

The independent replication unit is the training seed (one trained policy), not the 30 evaluation episodes reused to reduce evaluation noise. The exporter calculates Student-t confidence intervals and paired comparisons only where common seed IDs exist, and applies Holm correction to paired t-test p-values. Low seed counts imply low power; report effect sizes and intervals, not p-values alone. A non-significant result is not evidence of equivalence.

## Dataset citation

Oubaalla, Abdelwahid (2026), “IoT-SFC: A Labeled Network Traffic Dataset for Cyberattack Detection in IoT/IIoT Edge–Fog–Cloud Environments”, Mendeley Data, V8, doi: 10.17632/j9xffc2psb.8. CC BY 4.0.
