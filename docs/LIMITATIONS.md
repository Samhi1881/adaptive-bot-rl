# Limitations: what this project does and does not show

## Not done
- **No result on real data.** The IoT-SFC v8 pipeline exists and is unit-tested on a synthetic fixture with the real column layout, but it was never run
  on the real CSV (the sandbox could not reach the host). Real label values, preprocessing speed on 42 M rows and every real-data experiment
  (DQN vs Double DQN on IoT-SFC, unseen attack-session tests, shift on real sessions) are untested. The pipeline's DNS-dominated records (about 66%)
  mean window features may mostly reflect log-type mix.
- **No ns-3/Mininet, no Rainbow DQN, no Weights & Biases.** Chosen defaults: statistical simulator plus dataset replay, TensorBoard only.
- **LLM module never ran against a real model.** Offline template and a scripted fake model are tested; real-provider quality is unknown.
- No frontend unit tests, no authentication (local tool; do not expose the port), mobile and other browsers unchecked.

## Modelling assumptions (not measurements)
- Action effects (what BLOCK / RATE_LIMIT / CHALLENGE / THROTTLE do to attack and legitimate traffic, to CPU, queue and latency) are counterfactual
  assumptions, because neither the simulator nor the dataset records the outcome of a mitigation. All reported returns depend on them
  (`docs/ACTION_EFFECTS.md`). Different assumptions could change which agent looks best.
- The multi-gateway environment shares one scenario draw across gateways with fixed attack shares and averages the reward over gateways.

## Statistical weight
- 5-8 training seeds per configuration. Intervals are wide; with n = 6 the smallest possible two-sided Wilcoxon p is 0.031. Holm correction was applied
  only inside each comparison family, there was no global correction across about 9 families, and no pre-registered primary test beyond test-seen return.
- Findings that are **supported** (large effect, consistent across seeds): learned agents >> rule-based; a reward ignoring false positives produces
  heavy collateral blocking; a frozen policy degrades sharply under the simulated shift.
- Findings that are **not established**: Double DQN > DQN (small, borderline, reverses on the unseen scenario); any benefit of PER, dueling, softmax or
  adaptive exploration; the Optuna gain (+0.6, p about 0.06, 8 trials); QMIX > IQL (the opposite direction was observed).
- The pre-specified adaptation target (90% of pre-shift score) was never reached; fixed levels 0.5 and 0.7 were added after seeing results and are labelled as such.

## Known oddities
- The `unseen_mixed` scenario has very high collapse rates (even for the one-step oracle) and returns on a different scale, and agents exceed the "oracle",
  which is a one-step diagnostic and not an upper bound. A likely explanation (more attack volume to mitigate, more overload) was not tested, so the
  unseen-split numbers are exploratory.
- Tabular agents see only 6 discretised features, so their gap to DQN partly reflects that handicap.

## Process notes
Bugs found and fixed by tests along the way are listed in `PROJECT_STATUS.md` (trainer truncation bootstrap, a wrong docstring about mimicry, a
fixture that duplicated rows, a split-name bug in the Optuna re-evaluation). The Optuna search trials were reused from a log after that crash; the search itself
was not altered.
