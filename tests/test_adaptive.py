import numpy as np
import pytest
import torch

from adaptive.adaptation_evaluation import adaptation_metrics, normalized, run_adaptation
from adaptive.adaptive_exploration import BoostedEpsilon, ReturnDropDetector
from adaptive.adaptive_replay import STRATEGIES, RecentReplayBuffer, fork, snapshot
from adaptive.distribution_shift import (
    POST_STEALTH, PRE_VOLUMETRIC, Regime, ShiftedWindowSource, ShiftSpec, make_regime_env, mimicry_profiles,
)
from agents.dqn import DQNAgent, DQNConfig
from agents.prioritized_replay import PrioritizedReplayBuffer, ReplayBuffer
from environment.traffic_env import BotTrafficEnv
from environment.traffic_scenarios import PROFILES, TRAFFIC_FEATURES


def small_agent(seed=0, steps=300):
    env = make_regime_env(Regime(PRE_VOLUMETRIC), length=40)
    cfg = DQNConfig(hidden=(16,), batch_size=16, learning_starts=32, buffer_capacity=400, explore_decay_steps=200, seed=seed)
    ag = DQNAgent(env.observation_space.shape[0], 5, cfg)
    from agents.trainer import train
    train(ag, env, episodes=12, seed=seed)
    return ag


# ------------------------------------------------------------ shift definitions
def test_mimicry_severity_zero_is_identity_and_one_matches_normal():
    assert mimicry_profiles(0.0)["http_flood"] is PROFILES["http_flood"]
    p1 = mimicry_profiles(1.0)
    ref = PROFILES["normal_browsing"].mean
    for f in TRAFFIC_FEATURES:
        if f != "rps":
            assert p1["scraping"].mean[f] == pytest.approx(ref[f])
    assert p1["scraping"].rps == PROFILES["scraping"].rps                 # volume untouched
    assert not any(p1[n].malicious != PROFILES[n].malicious for n in PROFILES)
    assert p1["normal_browsing"] is PROFILES["normal_browsing"]            # legit profiles untouched


def test_mimicry_is_monotone_in_severity():
    ref = PROFILES["normal_browsing"].mean["endpoint_diversity"]
    dist = [abs(mimicry_profiles(s)["scraping"].mean["endpoint_diversity"] - ref) for s in (0.0, 0.3, 0.6, 1.0)]
    assert dist == sorted(dist, reverse=True) and dist[0] > dist[-1]
    with pytest.raises(ValueError):
        mimicry_profiles(1.5)


def _block_collateral(scenario, severity, seeds=range(4)):
    legit = blocked = 0.0
    for sd in seeds:
        env = make_regime_env(Regime((scenario,), severity=severity), length=60)
        env.reset(seed=sd)
        for _ in range(60):
            _, _, te, tr, info = env.step(2)
            if info["outcome"]["mal_offered"] > 0:                    # only windows with an attack present
                legit += info["outcome"]["legit_offered"]
                blocked += info["outcome"]["legit_blocked"]
            if te or tr:
                break
    return blocked / legit


def test_mimicry_effect_on_block_precision_depends_on_the_attack():
    """Drift toward normal browsing spreads out HTTP-flood sources (BLOCK gets less precise) but
    concentrates the already-diverse botnet (BLOCK gets more precise). Measured, not assumed."""
    flood = [_block_collateral("high_volume_attack", s) for s in (0.0, 0.5, 0.9)]
    assert flood[0] < flood[1] < flood[2]
    botnet = [_block_collateral("distributed_attack", s) for s in (0.0, 0.5, 0.9)]
    assert botnet[0] > botnet[1] > botnet[2]


def test_attack_volume_scale_applies_to_attacks_only():
    def vols(scale):
        env = make_regime_env(Regime(("high_volume_attack",), attack_volume_scale=scale), length=60)
        env.reset(seed=3)
        m = l = 0.0
        for w in [env.source.next_window() for _ in range(59)]:
            m += w.mal_volume; l += w.legit_volume
        return m, l
    (m1, l1), (m2, l2) = vols(1.0), vols(2.0)
    assert m2 == pytest.approx(2 * m1, rel=1e-6) and l2 == pytest.approx(l1, rel=1e-6)


def test_regime_and_spec_validation():
    with pytest.raises(ValueError):
        Regime([]).validate()
    with pytest.raises(ValueError):
        Regime(("nope",)).validate()
    with pytest.raises(ValueError):
        Regime(("normal",), severity=2).validate()
    with pytest.raises(ValueError):
        ShiftSpec(shift_episode=0).validate()
    ShiftSpec().validate()


def test_in_episode_shift_switches_regime_at_shift_step():
    spec = ShiftSpec(pre=Regime(("normal",)), post=Regime(("credential_stuffing",)), shift_step=30)
    src = ShiftedWindowSource(spec, length=80)
    env = BotTrafficEnv(src, max_steps=80)
    env.reset(seed=0)
    types, ts = [], []
    for _ in range(79):
        _, _, te, tr, info = env.step(2)
        types.append(info["attack_type"]); ts.append(info["t"])
        if te or tr:
            break
    assert ts == list(range(len(ts)))                          # continuous time index
    assert all(t == "none" for t in types[:30])                # pre-shift: no attack at all
    assert any(t == "credential_stuffing" for t in types[30:])
    with pytest.raises(ValueError):
        ShiftedWindowSource(ShiftSpec(shift_step=500), length=80)
    with pytest.raises(RuntimeError):
        ShiftedWindowSource(spec, length=80).next_window()


# ------------------------------------------------------------ replay / fork
def test_recent_buffer_samples_only_newest_window():
    b = RecentReplayBuffer(100, 1, window=10, seed=0)
    for i in range(60):
        b.add(np.full(1, i), 0, float(i), np.zeros(1), False)
    got = set(b.sample(500).reward.astype(int).tolist())
    assert got <= set(range(50, 60)) and len(got) == 10
    for i in range(60, 130):                                       # wrap around the ring
        b.add(np.full(1, i), 0, float(i), np.zeros(1), False)
    got = set(b.sample(500).reward.astype(int).tolist())
    assert got <= set(range(120, 130))
    with pytest.raises(ValueError):
        RecentReplayBuffer(10, 1, window=0)


def test_fork_copies_weights_and_replay_and_sets_strategy_features():
    base = small_agent()
    snap = snapshot(base)
    x = np.random.default_rng(0).random(base.obs_dim).astype(np.float32)
    for strat in STRATEGIES:
        a = fork(snap, strat, seed=3)
        assert np.array_equal(a.q_values(x), base.q_values(x)), strat
        assert len(a.buffer) == len(base.buffer) and a.env_steps == base.env_steps
    assert isinstance(fork(snap, "per").buffer, PrioritizedReplayBuffer)
    assert isinstance(fork(snap, "recent_replay").buffer, RecentReplayBuffer)
    assert type(fork(snap, "continued").buffer) is ReplayBuffer
    assert isinstance(fork(snap, "adaptive_exploration").explore, BoostedEpsilon)
    with pytest.raises(ValueError):
        fork(snap, "nope")


def test_fork_is_independent_of_base_and_other_forks():
    base = small_agent()
    snap = snapshot(base)
    a, b = fork(snap, "continued"), fork(snap, "continued")
    x = np.zeros(base.obs_dim, np.float32)
    q0 = base.q_values(x).copy()
    for _ in range(5):
        a.learn()
    assert not np.array_equal(a.q_values(x), q0)
    assert np.array_equal(b.q_values(x), q0) and np.array_equal(base.q_values(x), q0)


def test_fork_preserves_chronological_order_after_buffer_wrap():
    cfg = DQNConfig(hidden=(8,), batch_size=4, learning_starts=4, buffer_capacity=10)
    ag = DQNAgent(2, 2, cfg)
    for i in range(25):
        ag.buffer.add(np.full(2, i), 0, float(i), np.zeros(2), False)
    snap = snapshot(ag)
    assert snap["replay"]["reward"].tolist() == [float(i) for i in range(15, 25)]
    f = fork(snap, "recent_replay", recent_window=3)
    assert set(f.buffer.sample(200).reward.astype(int).tolist()) <= {22, 23, 24}


# ------------------------------------------------------------ detector / exploration
def test_detector_fires_on_drop_but_not_on_stationary_noise():
    rng = np.random.default_rng(0)
    d = ReturnDropDetector()
    d.seed(rng.normal(6, 1.5, 30))
    assert not any(d.update(x) for x in rng.normal(6, 1.5, 100))          # no false alarms
    d = ReturnDropDetector()
    d.seed(rng.normal(6, 1.5, 30))
    fired = [i for i, x in enumerate(rng.normal(-20, 3, 20)) if d.update(x)]
    assert fired and fired[0] <= 6                                        # quickly detects a big drop
    assert len(fired) == 1                                                # cool-down prevents repeats
    with pytest.raises(ValueError):
        ReturnDropDetector(baseline_window=2)


def test_detector_ignores_improvements():
    d = ReturnDropDetector()
    d.seed([0.0] * 30)
    assert not any(d.update(x) for x in [10.0] * 20)


def test_boosted_epsilon_boost_and_decay():
    e = BoostedEpsilon(5, 1.0, 0.05, 100, boost_eps=0.5, boost_decay_steps=100)
    assert e.parameter(10_000) == pytest.approx(0.05)
    e.boost(10_000)
    assert e.parameter(10_000) == pytest.approx(0.5)
    assert e.parameter(10_050) == pytest.approx(0.25)
    assert e.parameter(10_200) == pytest.approx(0.05)
    e.boost(10_000)
    q = np.array([0, 5.0, 1, 1, 1])
    assert len({e.select(q, 10_000) for _ in range(300)}) > 1              # actually explores
    with pytest.raises(ValueError):
        BoostedEpsilon(5, 1, .05, 100, boost_eps=0)


# ------------------------------------------------------------ metrics
def test_normalized_score_and_validation():
    assert normalized(5, 0, 10) == 0.5 and normalized(0, 0, 10) == 0 and normalized(10, 0, 10) == 1
    with pytest.raises(ValueError):
        normalized(1, 5, 5)


def test_adaptation_metrics_time_auc_and_censoring():
    ep = [0, 10, 20, 30, 40, 50]
    m = adaptation_metrics(ep, [0.1, 0.3, 0.6, 0.95, 0.97, 0.98], pre_score=1.0, recover_frac=0.9, smooth=1)
    assert m["adaptation_time"] == 30 and m["reached"] and m["initial_score"] == 0.1
    assert m["auc"] == pytest.approx(np.trapezoid([0.1, 0.3, 0.6, 0.95, 0.97, 0.98], ep) / 50)
    never = adaptation_metrics(ep, [0.1] * 6, 1.0)
    assert never["adaptation_time"] is None and not never["reached"]            # censored, not 0
    smooth = adaptation_metrics(ep, [0.1, 0.1, 0.1, 0.95, 0.95, 0.95], 1.0, smooth=3)
    assert smooth["adaptation_time"] == 50                                       # trailing mean needs 3 good points
    assert adaptation_metrics(ep, [1.0] * 6, 1.0)["adaptation_time"] == 0       # never degraded
    with pytest.raises(ValueError):
        adaptation_metrics([0], [1.0], 1.0)


# ------------------------------------------------------------ strategy runs
def _run(strategy, episodes=10):
    base = small_agent()
    snap = snapshot(base)
    post = Regime(POST_STEALTH, severity=0.3)
    return base, run_adaptation(snap, strategy, lambda: make_regime_env(post, length=40),
                                lambda: make_regime_env(post, split="val", length=40),
                                r_random=-30.0, r_oracle=10.0, episodes=episodes, eval_every=5, eval_episodes=3, seed=1,
                                pre_returns=[5.0] * 30)


def test_static_strategy_never_changes_the_policy():
    base, res = _run("static")
    assert res["episodes"] == [0, 5, 10] and len(set(res["raw_return"])) == 1       # identical every time
    assert res["online_return"] == []


@pytest.mark.parametrize("strategy", ["continued", "recent_replay", "per", "adaptive_exploration"])
def test_learning_strategies_run_and_report(strategy):
    base, res = _run(strategy)
    assert res["episodes"] == [0, 5, 10] and len(res["score"]) == 3 and len(res["online_return"]) == 10
    assert all(np.isfinite(res["score"]))
    assert res["score"][0] == pytest.approx(_run("static")[1]["score"][0])           # same starting point


def test_run_adaptation_validation():
    with pytest.raises(ValueError):
        run_adaptation({}, "nope", None, None, 0, 1)
    with pytest.raises(ValueError):
        run_adaptation({}, "static", None, None, 0, 1, episodes=2, eval_every=5)


def test_fixed_level_times_and_censoring():
    ep = [0, 10, 20, 30, 40]
    m = adaptation_metrics(ep, [0.1, 0.4, 0.6, 0.75, 0.8], pre_score=1.0, smooth=1, levels=(0.5, 0.7, 0.95))
    assert m["time_to_0.5"] == 20 and m["time_to_0.7"] == 30 and m["time_to_0.95"] is None
    assert m["adaptation_time"] is None                      # 0.9 x pre-shift never reached
