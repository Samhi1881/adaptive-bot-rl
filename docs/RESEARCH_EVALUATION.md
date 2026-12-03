# Research evaluation and publication artifacts

## Rebuild outputs

Run from the repository root after installing `requirements.txt`:

```bash
python -m evaluation.research_evaluation
```

This command does not train policies. It reads local JSON/JSONL artifacts under `results/`, writes CSV tables under `results/evaluation_tables/`, publication plots under `results/ieee_figures/`, and `results/evaluation_report.md`.

## Data provenance

- `results/phase4/runs_*.jsonl`: synthetic simulator multi-seed experiments.
- `results/adaptive/main_*.json`: synthetic simulator distribution-shift experiments.
- `results/phase6/runs_*.jsonl`: synthetic simulator QMIX/IQL experiments.
- `results/phase4_real/runs_*.jsonl`: IoT-SFC window replay and counterfactual action-effect simulation, only after real-data preprocessing and experiments.

These result folders are intentionally not committed by default. Run the experiment jobs locally first. The report distinguishes unavailable local artifacts from experiments described in the README.

## Metric definitions and counting

The environment currently reports volume accounting per traffic window, not unique HTTP request IDs. Aggregate volume accounting is:

- TP: malicious offered volume removed by simulated mitigation.
- FN: malicious volume passed through.
- FP: legitimate offered volume removed or abandoned after a challenge.
- TN: legitimate volume served.

Mitigation rate = TP/(TP+FN). FPR = FP/(FP+TN). RATE_LIMIT and THROTTLE contribute only the removed fraction, not a full block. CHALLENGE contributes only the legitimate volume abandoned under the environment's challenge outcome. Each traffic volume is accounted once through the environment's per-step outcome fields.

These are simulated counterfactual outcomes, not observed outcomes of a deployed mitigation appliance. The dataset contains recorded traffic and labels, not counterfactual consequences for every action.

## Robustness

The currently available Phase-4 data include test-seen and test-unseen return. The new exporter reports their descriptive difference. Do not describe it as a causal robustness gap under a matched distribution shift. For that, run a fixed severity / shift protocol with shared scenario and seed pairs, persist those per-seed values and compare the same policy before and after shift.

## Limitations of existing saved run schema

The experiment JSONL currently stores aggregate metrics per split and training reward summaries. It does not persist complete per-episode training histories, time-series evaluation traces, scenario-specific traffic intensity outcomes, or gateway-wise reward/action records. Therefore the exporter cannot produce genuine dynamic time-series training curves, all attack scenario rows, or gateway-level contribution analyses from those aggregate files.

The script leaves unsupported cells blank and lists missing experiments. It does not generate illustrative data.

## Statistical unit

For algorithm comparisons, independent replication is the training seed (the trained policy), not the 30 evaluation episodes reused to reduce evaluation noise. Pair algorithms by seed and shared evaluation episode seeds. Use the repository's t-intervals, paired tests and Holm adjustment where the design supports them. Low seed counts should be described as low power.

## Dataset citation

Oubaalla, Abdelwahid (2026), “IoT-SFC: A Labeled Network Traffic Dataset for Cyberattack Detection in IoT/IIoT Edge–Fog–Cloud Environments”, Mendeley Data, V8, doi: 10.17632/j9xffc2psb.8. CC BY 4.0.
