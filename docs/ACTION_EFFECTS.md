# Action-effect model (counterfactual assumptions)

Neither the synthetic generator nor IoT-SFC records what would have happened
under ALLOW / RATE_LIMIT / BLOCK / CHALLENGE / THROTTLE. The effects below are
**modelling assumptions** implemented in `environment/action_executor.py`
(constants in `ActionEffectsConfig`) and `environment/attack_traits.py`. Results
obtained with them describe performance *in this simulator*, not in production.

## Per-window effects

`legit_burstiness`, `mal_*` traits are simulator-internal ground truth, never observed.

| Action | Attack traffic passes | Legit traffic served | Friction (share of served legit) | CPU | Latency added | Cost |
|---|---|---|---|---|---|---|
| ALLOW | 100 % | 100 % | 0 | 0 | 0 | 0 |
| RATE_LIMIT | `1 − 0.9·rate_limit_eff` | `0.98 − 0.30·burstiness` | 5 % | +0.02 | 10 ms | 0.02 |
| BLOCK | 5 % | `1 − collateral` | 0 | 0 | 0 | 0.05 |
| CHALLENGE | `1 − 0.95·challenge_eff` | 92 % (8 % abandon) | 90 % | +0.10 | 150 ms | 0.05 |
| THROTTLE | `1 − 0.55·min(1, attack_volume/capacity)` | `0.90 − 0.30·burstiness` | 10 % | 0 | 60 ms | 0.02 |

BLOCK collateral = `0.05 + 0.60·(1 − targetability)`, where
`targetability = attack source concentration × min(1, 4 × attack share of window)`.
Blocking is precise only when attackers are few sources and form a visible share
of traffic. In a purely benign window there is nothing to target, so BLOCK
removes ~65 % of legitimate traffic.

## Persistence (how actions shape future states)

- `block_level` / `limit_level` rise on BLOCK / RATE_LIMIT and decay by 0.6 per window.
- Next window, `0.5·block_level` of attack volume and `0.10·block_level` of legitimate volume
  are still blocked (rate limiting suppresses `0.2·limit_level` of attack volume).
- Admitted load drives CPU, queue and latency; sustained saturation terminates the episode.

## Per-attack traits (assumed)

| Attack | rate_limit_eff | challenge_eff | severity |
|---|---|---|---|
| http_flood | 0.75 | 0.70 | 1.0 |
| distributed_bot / botnet DDoS | 0.25 | 0.75 / 0.60 | 1.2 |
| credential_stuffing | 0.50 | 0.80 | 4.0 |
| scraping | 0.55 | 0.85 | 1.5 |
| low_and_slow / Slowloris | 0.08 | 0.50 | 5.0 |
| SYN / UDP flood | 0.60 | 0.00 (no application layer) | 1.0 |
| SSH / other brute force | 0.50–0.60 | 0.20 | 3.0 |
| scanning | 0.50 | 0.10 | 1.5 |
| MQTT attacks | 0.50 | 0.10 | 1.5 |
| unknown label | 0.30 | 0.20 | 1.5 (a warning is logged) |

`severity` weights one malicious record against one legitimate record in the
reward. It exists because low-and-slow and credential attacks cause more harm per
request than their volume suggests. Attack labels from the real dataset are mapped
to traits by keyword (`traits_for`); verify the mapping against the actual label
values after the first real preprocessing run.

## Reward

See `environment/reward_function.py`. Every component is logged separately in
`info["reward_components"]`. Presets: `security_only`, `security_fp`,
`security_qos_cost`.

**Known property:** under `security_qos_cost`, low-and-slow attacks are barely
worth mitigating (the one-step oracle scores −27.6 vs −28.3 for always-ALLOW in
`results/reward_sanity.json`), because mitigation overhead outweighs their small
volume. This is a consequence of the chosen weights, to be examined in the reward
ablation, not a claim that such attacks are harmless.
