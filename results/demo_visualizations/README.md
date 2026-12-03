# Interactive visualization data

The dark dashboard streams live events from `/ws/runs/{run_id}` and `/ws/simulate/{session_id}`. The training view plots episode return and moving average; the simulator view plots traffic volumes, action mix, backend utilization, attack response and environment latency from actual step outcomes.

Agent inference latency is measured by `evaluation.metrics.run_episode` and exported in evaluation summaries as `inference_ms`. It is intentionally not conflated with simulated network/action latency (`latency_ms`). Gateway-specific results are available from Phase-6 evaluation runs after rerunning them with this branch.
