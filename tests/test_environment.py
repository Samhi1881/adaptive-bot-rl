import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from environment.action_executor import ACTION_NAMES, Action, ActionExecutor
from environment.factory import make_synthetic_env
from environment.reward_function import REWARD_PRESETS, RewardFunction, RewardWeights
from environment.state_builder import SYNTHETIC_SCALER, StateBuilder
from environment.traffic_env import BotTrafficEnv
from environment.traffic_generator import SyntheticWindowSource, TrafficGenerator
from environment.traffic_scenarios import SCENARIO_NAMES, TRAFFIC_FEATURES, build_scenario
from environment.transition_model import SystemState, TransitionConfig, TransitionModel
from environment.window import TrafficWindow


def rollout(env, policy, seed=0):
    obs, _ = env.reset(seed=seed)
    total, comps, infos = 0.0, {}, []
    while True:
        obs, r, term, trunc, info = env.step(policy(obs, env))
        total += r
        infos.append(info)
        for k, v in info["reward_components"].items():
            comps[k] = comps.get(k, 0.0) + v
        if term or trunc:
            return total, comps, infos


# ------------------------------------------------------------ spaces / API
def test_gymnasium_checker_passes():
    env = make_synthetic_env("mixed", length=60)
    check_env(env, skip_render_check=True)


def test_spaces_and_reset_step_shapes():
    env = make_synthetic_env("mixed", length=60)
    obs, info = env.reset(seed=1)
    assert env.action_space.n == 5
    assert obs.shape == env.observation_space.shape == (14,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    obs2, r, term, trunc, info = env.step(0)
    assert env.observation_space.contains(obs2)
    assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)
    assert set(info["reward_components"]) >= {"mitigation", "leak", "false_positive", "cost"}


def test_action_names_match_spec():
    assert ACTION_NAMES == ("ALLOW", "RATE_LIMIT", "BLOCK", "CHALLENGE", "THROTTLE")


@pytest.mark.parametrize("bad", [-1, 5, 99, "x", None])
def test_invalid_actions_rejected(bad):
    env = make_synthetic_env("normal", length=30)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(bad)


def test_step_before_reset_and_after_done():
    env = make_synthetic_env("normal", length=20)
    with pytest.raises(RuntimeError):
        env.step(0)
    env.reset(seed=0)
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(0)
        done = term or trunc
    with pytest.raises(RuntimeError):
        env.step(0)


def test_truncation_at_scenario_end_and_max_steps():
    env = make_synthetic_env("normal", length=25)
    _, _, infos = rollout(env, lambda o, e: 0)
    assert len(infos) == 25
    env = make_synthetic_env("normal", length=100, max_steps=10)
    _, _, infos = rollout(env, lambda o, e: 0)
    assert len(infos) == 10


def test_numpy_integer_actions_accepted():
    env = make_synthetic_env("normal", length=30)
    env.reset(seed=0)
    env.step(np.int64(2))


# ------------------------------------------------------------ reproducibility
def test_seeded_reproducibility_and_difference():
    def run(seed):
        env = make_synthetic_env("mixed", length=60)
        obs, _ = env.reset(seed=seed)
        out = [obs.copy()]
        for _ in range(30):
            obs, r, term, trunc, _ = env.step(0)
            out.append(obs.copy())
            if term or trunc:
                break
        return np.array(out)

    assert np.array_equal(run(7), run(7))
    assert not np.array_equal(run(7), run(8))


# ------------------------------------------------------------ no label leakage
def test_observation_independent_of_ground_truth():
    sb = StateBuilder(TRAFFIC_FEATURES, SYNTHETIC_SCALER)
    f = np.array([800, 3, .1, .5, .4, 100, 1, .3, 400.0])
    a = TrafficWindow(f, 800, 0, "none")
    b = TrafficWindow(f, 0, 800, "http_flood")       # same features, opposite truth
    s = SystemState()
    assert np.array_equal(sb.build(a.features, s), sb.build(b.features, s))


def test_state_dimension_and_range_over_all_scenarios():
    for name in SCENARIO_NAMES:
        split = "test" if name == "unseen_mixed" else "train"
        env = make_synthetic_env(name, split=split, length=60)
        obs, _ = env.reset(seed=3)
        for _ in range(60):
            assert env.observation_space.contains(obs), name
            obs, _, term, trunc, _ = env.step(env.action_space.sample())
            if term or trunc:
                break


# ------------------------------------------------------------ traffic generation
def test_split_separation_and_unseen_holdout():
    with pytest.raises(ValueError):
        build_scenario("unseen_mixed", "train")
    build_scenario("unseen_mixed", "test")
    a = build_scenario("mixed", "train", seed=1)
    b = build_scenario("mixed", "test", seed=1)
    assert [s.start for s in a.segments] != [s.start for s in b.segments] or \
           [s.attacks for s in a.segments] != [s.attacks for s in b.segments]


def test_attacks_not_trivially_separable():
    """A flash crowd must look like a volumetric attack on request rate (overlap)."""
    gen = lambda n, s: TrafficGenerator(build_scenario(n, "train", s, 100), s)  # noqa: E731
    rps_i = TRAFFIC_FEATURES.index("rps")
    fc, atk = [], []
    for s in range(5):
        g = gen("flash_crowd", s)
        while (w := g.next_window()) is not None:
            if w.legit_class == "flash_crowd":
                fc.append(w.features[rps_i])
        g = gen("distributed_attack", s)
        while (w := g.next_window()) is not None:
            if w.mal_volume > 0:
                atk.append(w.features[rps_i])
    assert min(atk) < np.percentile(fc, 90) and max(fc) > np.percentile(atk, 10)


def test_low_and_slow_hidden_in_volume_but_visible_in_connections():
    cidx, ridx = TRAFFIC_FEATURES.index("connection_count"), TRAFFIC_FEATURES.index("rps")
    g = TrafficGenerator(build_scenario("low_and_slow", "train", 0, 100), 0)
    quiet, attack = [], []
    while (w := g.next_window()) is not None:
        (attack if w.mal_volume > 0 else quiet).append(w.features)
    quiet, attack = np.array(quiet), np.array(attack)
    assert attack[:, cidx].mean() > 1.5 * quiet[:, cidx].mean()
    assert attack[:, ridx].mean() < 1.3 * quiet[:, ridx].mean()


# ------------------------------------------------------------ action execution
def _win(legit=400.0, mal=0.0, **meta):
    base = dict(mal_rate_limit_eff=0.7, mal_challenge_eff=0.8, mal_targetability=0.9,
                mal_severity=1.0, legit_burstiness=0.2)
    base.update(meta)
    return TrafficWindow(np.zeros(9), legit, mal, "http_flood" if mal else "none", meta=base)


def test_action_effects_ordering():
    ex = ActionExecutor()
    w = _win(legit=400, mal=1400)
    out = {a: ex.apply(w, a) for a in Action}
    assert out[Action.ALLOW].mal_passed == pytest.approx(1400)
    assert out[Action.ALLOW].legit_blocked == pytest.approx(0)
    assert out[Action.BLOCK].mal_passed < out[Action.RATE_LIMIT].mal_passed < out[Action.ALLOW].mal_passed
    assert out[Action.CHALLENGE].mal_passed < out[Action.ALLOW].mal_passed
    assert out[Action.THROTTLE].mal_passed < out[Action.ALLOW].mal_passed
    assert out[Action.CHALLENGE].legit_friction_volume > out[Action.RATE_LIMIT].legit_friction_volume
    for a in Action:                                   # conservation of volume
        o = out[a]
        assert o.legit_served + o.legit_blocked == pytest.approx(400)
        assert o.mal_passed + o.mal_blocked == pytest.approx(1400)


def test_block_in_benign_window_hurts_legit():
    ex = ActionExecutor()
    o = ex.apply(_win(legit=500, mal=0), Action.BLOCK)
    assert o.legit_blocked / 500 > 0.5


def test_challenge_useless_against_protocol_floods():
    ex = ActionExecutor()
    o = ex.apply(_win(legit=400, mal=1000, mal_challenge_eff=0.0), Action.CHALLENGE)
    assert o.mal_passed == pytest.approx(1000)


def test_rate_limit_weak_against_low_and_slow():
    ex = ActionExecutor()
    o = ex.apply(_win(legit=400, mal=25, mal_rate_limit_eff=0.08), Action.RATE_LIMIT)
    assert o.mal_passed / 25 > 0.9


def test_invalid_executor_inputs():
    with pytest.raises(ValueError):
        ActionExecutor().apply(_win(), 7)
    with pytest.raises(ValueError):
        ActionExecutor().apply(_win(), 0, carry_legit_blocked=-1)


# ------------------------------------------------------------ transitions
def test_block_persists_and_suppresses_next_window():
    tm = TransitionModel(TransitionConfig())
    s0 = SystemState()
    s1, _ = tm.step(s0, Action.BLOCK, 100, 0, 0)
    assert s1.block_level > 0.5 and s1.limit_level == 0
    mal_c, legit_c = tm.carryover(s1)
    assert mal_c > 0.3 and 0 < legit_c < mal_c
    s2, _ = tm.step(s1, Action.ALLOW, 100, 0, 0)
    assert s2.block_level < s1.block_level                       # decays


def test_overload_raises_cpu_queue_latency_and_actions_relieve_it():
    tm = TransitionModel(TransitionConfig(capacity=1000))
    s_low = s_high = SystemState()
    for _ in range(8):
        s_low, lat_low = tm.step(s_low, Action.ALLOW, 300, 0, 0)
        s_high, lat_high = tm.step(s_high, Action.ALLOW, 1800, 0, 0)
    assert s_high.cpu > s_low.cpu and s_high.queue > 0.5 and s_low.queue == 0
    assert lat_high > lat_low + 100


def test_action_changes_future_state_in_env():
    """Same traffic, different action => different next observation (actions matter)."""
    def next_obs(action):
        env = make_synthetic_env("high_volume_attack", length=80)
        env.reset(seed=5)
        for _ in range(30):
            obs, _, term, trunc, _ = env.step(action)
            if term or trunc:
                break
        return obs
    assert not np.array_equal(next_obs(0), next_obs(2))


def test_service_collapse_terminates_with_penalty():
    env = make_synthetic_env("high_volume_attack", length=200, collapse_steps=3)
    seen = False
    for seed in range(6):
        _, _, infos = rollout(env, lambda o, e: 0, seed=seed)
        if "collapse" in infos[-1]["reward_components"]:
            assert infos[-1]["reward_components"]["collapse"] < 0
            seen = True
            break
    assert seen, "always-ALLOW under flood should eventually collapse the service"


# ------------------------------------------------------------ reward
def test_reward_components_sum_to_reward():
    env = make_synthetic_env("mixed", reward="security_qos_cost", length=60)
    env.reset(seed=2)
    for a in range(5):
        _, r, term, trunc, info = env.step(a)
        assert r == pytest.approx(sum(info["reward_components"].values()))
        if term or trunc:
            break


def test_reward_weights_validated():
    with pytest.raises(ValueError):
        RewardFunction(RewardWeights(leak=-1))
    with pytest.raises(ValueError):
        RewardFunction("nope")
    assert set(REWARD_PRESETS) == {"security_only", "security_fp", "security_qos_cost"}


def test_reward_zero_volume_window_is_safe():
    env = make_synthetic_env("normal", length=30)
    env.reset(seed=0)
    w = TrafficWindow(np.zeros(9), 0.0, 0.0)
    o = env.executor.apply(w, 0)
    r, comps = env.reward_fn(o, 0.1, 20.0)
    assert np.isfinite(r)


def test_good_and_bad_actions_have_expected_sign():
    ex, rf = ActionExecutor(), RewardFunction("security_fp")
    flood = _win(legit=400, mal=1400)
    r = {a: rf(ex.apply(flood, a), 0.5, 100)[0] for a in Action}
    assert r[Action.BLOCK] > r[Action.ALLOW]
    benign = _win(legit=500, mal=0)
    rb = {a: rf(ex.apply(benign, a), 0.3, 50)[0] for a in Action}
    assert rb[Action.ALLOW] == max(rb.values())
    assert rb[Action.BLOCK] < rb[Action.ALLOW]


# ------------------------------------------------------------ "block everything" check
@pytest.mark.parametrize("preset", ["security_fp", "security_qos_cost"])
def test_block_everything_is_not_optimal_under_fp_aware_rewards(preset):
    """With false-positive penalties, always-BLOCK must lose clearly to a one-step oracle."""
    def always(a):
        return lambda o, e: a

    def oracle(o, e):
        return int(np.argmax([e.peek_reward(a) for a in range(5)]))

    tot_block = tot_oracle = 0.0
    fp_block = legit_block = 0.0
    for seed in range(4):
        env = make_synthetic_env("mixed", reward=preset, length=150)
        r, _, infos = rollout(env, always(2), seed)
        tot_block += r
        fp_block += sum(i["outcome"]["legit_blocked"] for i in infos)
        legit_block += sum(i["outcome"]["legit_offered"] for i in infos)
        env = make_synthetic_env("mixed", reward=preset, length=150)
        tot_oracle += rollout(env, oracle, seed)[0]
    assert tot_oracle > tot_block + 10
    assert fp_block / legit_block > 0.3       # the policy really does disrupt legit users


def test_block_everything_catastrophic_on_normal_traffic():
    env = make_synthetic_env("normal", reward="security_fp", length=100)
    block, _, _ = rollout(env, lambda o, e: 2)
    env = make_synthetic_env("normal", reward="security_fp", length=100)
    allow, _, _ = rollout(env, lambda o, e: 0)
    assert allow > block + 20


def test_security_only_reward_does_not_penalise_blocking_legit():
    """Documented degenerate case: without an FP term, blocking everything is not penalised on
    the false-positive component. The ablation experiments use this to show why FP terms matter."""
    env = make_synthetic_env("normal", reward="security_only", length=60)
    _, comps, _ = rollout(env, lambda o, e: 2)
    assert comps["false_positive"] == 0.0


# ------------------------------------------------------------ benign crawler
def test_benign_crawler_is_legitimate_and_resembles_scraping():
    from environment.traffic_scenarios import PROFILES
    c, sc = PROFILES["benign_crawler"], PROFILES["scraping"]
    assert not c.malicious and sc.malicious
    assert abs(c.mean["endpoint_diversity"] - sc.mean["endpoint_diversity"]) < 0.1
    assert abs(c.mean["interarrival_cv"] - sc.mean["interarrival_cv"]) < 0.1


def test_blocking_benign_crawler_is_penalised():
    env = make_synthetic_env("benign_crawler", reward="security_fp", length=100)
    block, _, _ = rollout(env, lambda o, e: 2)
    env = make_synthetic_env("benign_crawler", reward="security_fp", length=100)
    allow, _, _ = rollout(env, lambda o, e: 0)
    assert allow > block + 20


def test_crawler_vs_scraper_has_both():
    sc = build_scenario("crawler_vs_scraper", "train", seed=1, length=100)
    legit_seen = {k for t in range(100) for k in sc.active(t)[0]}
    attacks_seen = {k for t in range(100) for k in sc.active(t)[1]}
    assert "benign_crawler" in legit_seen and "scraping" in attacks_seen
    # windows where both are active simultaneously exist
    assert any("benign_crawler" in sc.active(t)[0] and "scraping" in sc.active(t)[1] for t in range(100))
