import threading

import numpy as np
import pytest
import torch
import torch.nn as nn

from agents.baselines import FixedAgent, RandomAgent, RuleBasedAgent
from agents.dqn import DQNAgent, DQNConfig, variant_config
from agents.exploration import EpsilonGreedy, Schedule, Softmax
from agents.factory import ALL_AGENTS, build_agent, load_agent
from agents.networks import DuelingQNetwork, QNetwork, build_network
from agents.prioritized_replay import PrioritizedReplayBuffer, ReplayBuffer, SumTree, make_buffer
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.tabular import Discretizer, TabularAgent
from agents.trainer import train
from environment.factory import make_synthetic_env
from evaluation.metrics import OracleAgent, evaluate, mean_return, run_episode
from tests.toy_envs import ContextualEnv, DelayedRewardEnv


class FixedQ(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.q = torch.tensor(q, dtype=torch.float32)

    def forward(self, x):
        return self.q.expand(x.shape[0], -1)


def small_cfg(**kw):
    base = dict(hidden=(32, 32), batch_size=32, buffer_capacity=5000, learning_starts=64, lr=3e-3, gamma=0.9,
                target_update_every=100, explore_decay_steps=1500, explore_end=0.05)
    base.update(kw)
    return DQNConfig(**base)


# ============================================================ targets
def _agent_with_fixed_q(double):
    ag = DQNAgent(4, 3, small_cfg(double=double, gamma=0.5))
    ag.online = FixedQ([[1.0, 5.0, 2.0]])      # online prefers action 1
    ag.target = FixedQ([[10.0, 3.0, 7.0]])     # target: action 0 is the max, action 1 is 3
    return ag


def test_double_dqn_target_uses_online_argmax_and_target_value():
    ag = _agent_with_fixed_q(double=True)
    y = ag.compute_targets(torch.tensor([1.0, 2.0]), torch.zeros(2, 4), torch.tensor([0.0, 0.0]))
    # a* = argmax online = 1 ; Q_target(s', 1) = 3 ; y = r + 0.5 * 3
    assert y.tolist() == pytest.approx([1.0 + 1.5, 2.0 + 1.5])


def test_standard_dqn_target_uses_target_max_and_differs_from_double():
    ag = _agent_with_fixed_q(double=False)
    y = ag.compute_targets(torch.tensor([1.0]), torch.zeros(1, 4), torch.tensor([0.0]))
    assert y.item() == pytest.approx(1.0 + 0.5 * 10.0)       # max_a Q_target = 10


def test_terminal_transitions_do_not_bootstrap():
    ag = _agent_with_fixed_q(double=True)
    y = ag.compute_targets(torch.tensor([1.0, 2.0]), torch.zeros(2, 4), torch.tensor([1.0, 0.0]))
    assert y[0].item() == pytest.approx(1.0)                 # terminal: y = r
    assert y[1].item() == pytest.approx(2.0 + 1.5)


def test_truncation_is_not_stored_as_terminal():
    ag = DQNAgent(2, 2, small_cfg())
    o = np.zeros(2, np.float32)
    ag.observe(o, 0, 1.0, o, terminated=False, truncated=True)
    ag.observe(o, 0, 1.0, o, terminated=True, truncated=False)
    assert ag.buffer.done[:2].tolist() == [0.0, 1.0]


def test_zero_importance_weights_give_zero_loss_and_no_update():
    ag = DQNAgent(3, 3, small_cfg(buffer="per"))
    rng = np.random.default_rng(0)
    for _ in range(100):
        ag.buffer.add(rng.random(3), int(rng.integers(0, 3)), float(rng.random()), rng.random(3), False)
    orig = ag.buffer.sample

    def zero_w(bs, beta):
        b = orig(bs, beta)
        b.weights[:] = 0.0
        return b
    ag.buffer.sample = zero_w
    before = [p.clone() for p in ag.online.parameters()]
    stats = ag.learn()
    assert stats["loss"] == 0.0
    assert all(torch.equal(a, b) for a, b in zip(before, ag.online.parameters()))


def test_learn_changes_weights_priorities_and_is_finite():
    ag = DQNAgent(3, 3, small_cfg(buffer="per"))
    rng = np.random.default_rng(1)
    for _ in range(100):
        ag.buffer.add(rng.random(3), int(rng.integers(0, 3)), float(rng.random()), rng.random(3), False)
    before = [p.clone() for p in ag.online.parameters()]
    p0 = ag.buffer.tree.tree.copy()
    stats = ag.learn()
    assert np.isfinite(stats["loss"]) and stats["td_error"] >= 0
    assert any(not torch.equal(a, b) for a, b in zip(before, ag.online.parameters()))
    assert not np.array_equal(p0, ag.buffer.tree.tree)


def test_target_network_hard_and_soft_updates():
    ag = DQNAgent(2, 2, small_cfg(target_update_every=3, learning_starts=32))
    o = np.zeros(2, np.float32)
    for p in ag.online.parameters():
        nn.init.constant_(p, 0.5)
    assert not all(torch.equal(a, b) for a, b in zip(ag.online.parameters(), ag.target.parameters()))
    for _ in range(3):
        ag.observe(o, 0, 0.0, o, False)
    assert all(torch.equal(a, b) for a, b in zip(ag.online.parameters(), ag.target.parameters()))
    soft = DQNAgent(2, 2, small_cfg(tau=0.1, learning_starts=32))
    with torch.no_grad():
        for p in soft.online.parameters():
            p.fill_(1.0)
        for p in soft.target.parameters():
            p.fill_(0.0)
    soft._update_target()
    assert all(torch.allclose(p, torch.full_like(p, 0.1)) for p in soft.target.parameters())


def test_config_validation():
    for bad in (dict(gamma=1.5), dict(lr=0), dict(batch_size=0), dict(buffer_capacity=10, batch_size=64),
                dict(learning_starts=10, batch_size=64), dict(tau=0.0), dict(target_update_every=0)):
        with pytest.raises(ValueError):
            DQNConfig(**bad).validate()
    with pytest.raises(ValueError):
        variant_config("nope")


# ============================================================ networks
def test_network_shapes_and_dueling_identity():
    x = torch.randn(5, 7)
    assert QNetwork(7, 4)(x).shape == (5, 4)
    net = DuelingQNetwork(7, 4)
    q = net(x)
    assert q.shape == (5, 4)
    z = net.body(x)
    assert torch.allclose(q.mean(dim=1, keepdim=True), net.value(z), atol=1e-5)    # mean_a Q == V
    assert isinstance(build_network("dueling", 7, 4), DuelingQNetwork)
    with pytest.raises(ValueError):
        build_network("x", 7, 4)


# ============================================================ replay
def test_sumtree_total_and_find():
    t = SumTree(4)
    for i, v in enumerate([1.0, 2.0, 3.0, 4.0]):
        t.set(i, v)
    assert t.total == pytest.approx(10.0)
    assert [t.find(m) for m in (0.5, 1.5, 2.9, 3.1, 5.9, 6.1, 9.9)] == [0, 1, 1, 2, 2, 3, 3]
    t.set(1, 0.0)
    assert t.total == pytest.approx(8.0)


def test_uniform_buffer_wraparound_and_shapes():
    b = ReplayBuffer(5, 2)
    for i in range(8):
        b.add(np.full(2, i), i % 3, float(i), np.full(2, i + 1), i == 7)
    assert len(b) == 5 and sorted(b.reward.tolist()) == [3, 4, 5, 6, 7]
    s = b.sample(4)
    assert s.obs.shape == (4, 2) and s.weights.tolist() == [1, 1, 1, 1]
    with pytest.raises(ValueError):
        ReplayBuffer(5, 2).sample(2)


def _per_with_priorities(prios, alpha=1.0, seed=0):
    b = PrioritizedReplayBuffer(len(prios), 1, alpha=alpha, eps=1e-12, seed=seed)
    for i in range(len(prios)):
        b.add(np.zeros(1), 0, 0.0, np.zeros(1), False)
    b.update_priorities(np.arange(len(prios)), np.array(prios, float))
    return b


def test_per_sampling_frequencies_match_probabilities():
    b = _per_with_priorities([1, 2, 3, 4, 5, 6, 7, 8])
    counts = np.zeros(8)
    for _ in range(300):
        for i in b.sample(100).indices:
            counts[i] += 1
    freq = counts / counts.sum()
    assert np.abs(freq - b.probabilities()).max() < 0.012
    assert freq[7] > 4 * freq[0]


def test_per_importance_weights_formula():
    b = _per_with_priorities([1, 2, 3, 4], alpha=1.0)
    s = b.sample(64, beta=1.0)
    p = b.probabilities()[s.indices]
    expected = (4 * p) ** -1.0
    expected /= expected.max()
    assert np.allclose(s.weights, expected, atol=1e-5)
    assert s.weights.max() == pytest.approx(1.0)
    s0 = b.sample(64, beta=0.0)
    assert np.allclose(s0.weights, 1.0)               # beta=0 -> no correction
    hi, lo = s.indices == 3, s.indices == 0
    if hi.any() and lo.any():
        assert s.weights[hi].max() < s.weights[lo].min()      # frequently sampled -> smaller weight


def test_per_alpha_zero_is_uniform_and_alpha_shapes_priorities():
    b = _per_with_priorities([1, 5, 50, 500], alpha=0.0)
    assert np.allclose(b.probabilities(), 0.25)
    b = _per_with_priorities([1, 4], alpha=0.5)
    assert b.probabilities()[1] / b.probabilities()[0] == pytest.approx(2.0)


def test_per_priority_update_and_new_items_get_max_priority():
    b = _per_with_priorities([1, 1, 1, 1])
    b.update_priorities([2], [10.0])
    assert b.probabilities()[2] > 0.7
    b2 = PrioritizedReplayBuffer(4, 1, alpha=1.0, eps=1e-12)
    b2.add(np.zeros(1), 0, 0, np.zeros(1), False)
    b2.update_priorities([0], [7.0])
    b2.add(np.zeros(1), 0, 0, np.zeros(1), False)
    assert b2.tree.get(1) == pytest.approx(7.0)                # new transition = current max
    with pytest.raises(ValueError):
        b2.update_priorities([0], [np.nan])
    with pytest.raises(ValueError):
        b2.sample(2, beta=1.5)
    with pytest.raises(ValueError):
        PrioritizedReplayBuffer(4, 1, alpha=2.0)


def test_per_sample_only_from_filled_region_and_overwrite():
    b = PrioritizedReplayBuffer(8, 1, alpha=1.0, seed=3)
    for i in range(3):
        b.add(np.full(1, i), 0, 0.0, np.zeros(1), False)
    assert set(b.sample(50).indices.tolist()) <= {0, 1, 2}
    for i in range(10):
        b.add(np.full(1, i), 0, 0.0, np.zeros(1), False)
    assert len(b) == 8 and b.sample(16).obs.shape == (16, 1)
    with pytest.raises(ValueError):
        make_buffer("x", 4, 1)


# ============================================================ exploration
def test_schedule_and_epsilon_greedy():
    s = Schedule(1.0, 0.1, 100)
    assert s.value(0) == 1.0 and s.value(50) == pytest.approx(0.55) and s.value(10_000) == pytest.approx(0.1)
    q = np.array([0.0, 3.0, 1.0])
    g = EpsilonGreedy(3, 1.0, 0.0, 10)
    assert all(g.select(q, 10_000) == 1 for _ in range(50))
    assert all(g.select(q, 0, greedy=True) == 1 for _ in range(20))
    picks = [EpsilonGreedy(3, 1.0, 1.0, 10, seed=1).select(q, 0) for _ in range(1)]
    r = EpsilonGreedy(3, 1.0, 1.0, 10, seed=2)
    assert set(r.select(q, 0) for _ in range(200)) == {0, 1, 2}
    with pytest.raises(ValueError):
        EpsilonGreedy(3, 0.1, 0.5, 10)


def test_softmax_probabilities_and_temperature_limits():
    sm = Softmax(3, 5.0, 0.05, 100)
    q = np.array([0.0, 1.0, 2.0])
    p_hot, p_cold = sm.probs(q, 0), sm.probs(q, 100)
    assert p_hot.sum() == pytest.approx(1) and p_cold.sum() == pytest.approx(1)
    assert p_cold[2] > 0.99 and p_hot.max() - p_hot.min() < 0.3
    assert np.all(np.isfinite(sm.probs(np.array([1e6, 0.0, -1e6]), 100)))      # numerically stable
    assert sm.select(q, 100, greedy=True) == 2
    with pytest.raises(ValueError):
        Softmax(3, 1.0, 0.0, 10)
    counts = np.bincount([Softmax(3, 1, 1, 10, seed=4).select(q, 0) for _ in range(1)], minlength=3)
    sm2 = Softmax(3, 1.0, 1.0, 10, seed=5)
    freq = np.bincount([sm2.select(q, 0) for _ in range(5000)], minlength=3) / 5000
    assert np.abs(freq - sm2.probs(q, 0)).max() < 0.03


# ============================================================ tabular
def test_q_learning_update_matches_hand_computation():
    ag = QLearningAgent(["a", "b"], 2, lr=0.5, gamma=0.9, selected=["a", "b"], bins=2)
    s, s2 = np.array([0.1, 0.1]), np.array([0.9, 0.9])
    ag.q[ag.disc(s2)][:] = [1.0, 4.0]
    ag.observe(s, 0, 1.0, s2, terminated=False)
    assert ag.q[ag.disc(s)][0] == pytest.approx(0.5 * (1.0 + 0.9 * 4.0))
    ag.observe(s, 1, 2.0, s2, terminated=True)                                  # terminal: no bootstrap
    assert ag.q[ag.disc(s)][1] == pytest.approx(0.5 * 2.0)


def test_sarsa_uses_next_action_not_max():
    ag = SarsaAgent(["a", "b"], 2, lr=1.0, gamma=0.9, selected=["a", "b"], bins=2)
    s, s2 = np.array([0.1, 0.1]), np.array([0.9, 0.9])
    ag.q[ag.disc(s2)][:] = [1.0, 4.0]
    ag.observe(s, 0, 0.0, s2, False, next_action=0)
    assert ag.q[ag.disc(s)][0] == pytest.approx(0.9 * 1.0)
    with pytest.raises(ValueError):
        ag.observe(s, 0, 0.0, s2, False)


def test_discretizer():
    d = Discretizer(["x", "y", "z"], ["x", "z"], bins=4)
    assert d(np.array([0.0, 0.5, 1.0])) == (0, 3) and d(np.array([0.26, 0, 0.74])) == (1, 2)
    with pytest.raises(ValueError):
        Discretizer(["x"], ["nope"])
    with pytest.raises(ValueError):
        Discretizer(["x"], ["x"], bins=1)


# ============================================================ checkpoints
@pytest.mark.parametrize("variant", ["dqn", "double_dqn_per", "dueling_double_dqn_per"])
def test_dqn_checkpoint_roundtrip(tmp_path, variant):
    ag = DQNAgent(5, 3, variant_config(variant, hidden=(16,), batch_size=8, learning_starts=8, buffer_capacity=64))
    rng = np.random.default_rng(0)
    for _ in range(40):
        ag.observe(rng.random(5).astype(np.float32), int(rng.integers(0, 3)), 1.0, rng.random(5).astype(np.float32), False)
    p = tmp_path / "m.pt"
    ag.save(p)
    ag2 = load_agent(str(p))
    x = rng.random(5).astype(np.float32)
    assert np.array_equal(ag.q_values(x), ag2.q_values(x))
    assert ag2.env_steps == ag.env_steps and ag2.cfg.double == ag.cfg.double and ag2.cfg.network == ag.cfg.network


def test_tabular_checkpoint_roundtrip_and_wrong_type(tmp_path):
    ag = SarsaAgent(["a", "b"], 3, selected=["a", "b"])
    ag.observe(np.array([.2, .2]), 1, 1.0, np.array([.8, .8]), False, next_action=2)
    p = tmp_path / "t.pkl"
    ag.save(p)
    ag2 = load_agent(str(p))
    assert isinstance(ag2, SarsaAgent)
    assert np.array_equal(ag.q_values(np.array([.2, .2])), ag2.q_values(np.array([.2, .2])))
    ag.save(tmp_path / "x.pt") if False else None
    torch.save({"kind": "other"}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        DQNAgent.load(tmp_path / "bad.pt")


# ============================================================ trainer
def test_trainer_stop_event_callback_and_history():
    env = ContextualEnv()
    ag = DQNAgent(3, 3, small_cfg())
    seen, stop = [], threading.Event()

    def cb(rec):
        seen.append(rec["episode"])
        if rec["episode"] == 3:
            stop.set()
    hist = train(ag, env, episodes=50, seed=0, callback=cb, stop_event=stop)
    assert len(hist) == 3 and seen == [1, 2, 3]
    assert set(hist[0]) >= {"reward", "reward_ma", "length", "exploration", "action_dist", "elapsed_s"}
    assert abs(sum(hist[0]["action_dist"].values()) - 1) < 1e-9
    with pytest.raises(ValueError):
        train(ag, env, episodes=0)


def test_trainer_sarsa_executes_the_action_it_bootstrapped_on():
    class Spy(SarsaAgent):
        log = []

        def observe(self, obs, action, reward, next_obs, terminated, truncated=False, next_action=None):
            Spy.log.append((action, next_action))
            return super().observe(obs, action, reward, next_obs, terminated, truncated, next_action)
    ag = Spy(ContextualEnv.feature_names, 3, selected=ContextualEnv.feature_names)
    taken = []
    env = ContextualEnv(horizon=6)
    orig = env.step
    env.step = lambda a: (taken.append(int(a)), orig(a))[1]
    train(ag, env, episodes=2)
    log = Spy.log
    assert len(log) == 12                           # 2 episodes x 6 steps
    for i in range(len(log) - 1):
        if i % 6 != 5:                              # within an episode
            assert log[i][1] == log[i + 1][0]       # next_action of step t is the action executed at t+1
        else:                                       # episode end (truncation): bootstrap action is not executed
            assert log[i][1] is not None
    assert [a for a, _ in log] == taken


def test_trainer_tensorboard_and_best_checkpoint(tmp_path):
    ag = DQNAgent(3, 3, small_cfg())
    hist = train(ag, ContextualEnv(), episodes=6, tb_dir=str(tmp_path / "tb"),
                 eval_env_factory=ContextualEnv, eval_every=2, eval_episodes=2,
                 best_path=str(tmp_path / "best.pt"), checkpoint_path=str(tmp_path / "last.pt"), checkpoint_every=3)
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    assert any(r.get("new_best") for r in hist) and list((tmp_path / "tb").iterdir())


# ============================================================ learning on controlled problems
def greedy_return(agent, env_factory, n=10):
    return mean_return(agent, env_factory, seeds=[500 + i for i in range(n)])


@pytest.mark.parametrize("variant", ["dqn", "double_dqn", "double_dqn_per", "dueling_dqn", "dueling_double_dqn_per"])
def test_dqn_variants_learn_contextual_task(variant):
    env = ContextualEnv()
    ag = DQNAgent(3, 3, variant_config(variant, hidden=(32,), batch_size=32, learning_starts=64, buffer_capacity=5000,
                                       lr=3e-3, gamma=0.5, target_update_every=100, explore_decay_steps=1200, seed=1))
    train(ag, env, episodes=120, seed=1)
    ret = greedy_return(ag, ContextualEnv)
    assert ret >= 18.0, f"{variant}: greedy return {ret} (optimal 20, random ~6.7)"


@pytest.mark.parametrize("variant", ["dqn", "double_dqn", "double_dqn_per", "dueling_dqn"])
def test_dqn_variants_learn_delayed_reward_requires_bootstrapping(variant):
    ag = DQNAgent(2, 2, variant_config(variant, hidden=(16,), batch_size=16, learning_starts=32, buffer_capacity=2000,
                                       lr=5e-3, gamma=0.9, target_update_every=50, explore_decay_steps=600, seed=2))
    train(ag, DelayedRewardEnv(), episodes=500, seed=2)
    q0 = ag.q_values(np.array([1, 0], np.float32))
    assert int(np.argmax(q0)) == 1, f"{variant}: Q(step0)={q0}; the delayed route (return 0.9) must beat 0.3"
    assert q0[1] == pytest.approx(0.9, abs=0.25)
    assert greedy_return(ag, DelayedRewardEnv) == pytest.approx(1.0)


@pytest.mark.parametrize("cls", [QLearningAgent, SarsaAgent])
def test_tabular_agents_learn_contextual_task(cls):
    env = ContextualEnv()
    ag = cls(env.feature_names, 3, lr=0.3, gamma=0.5, selected=env.feature_names, explore_decay_steps=1000, seed=0)
    train(ag, env, episodes=120, seed=0)
    assert greedy_return(ag, ContextualEnv) >= 18.0


def test_tabular_q_learning_learns_delayed_reward():
    env = DelayedRewardEnv()
    ag = QLearningAgent(env.feature_names, 2, lr=0.3, gamma=0.9, selected=env.feature_names, explore_decay_steps=400, seed=0)
    train(ag, env, episodes=400, seed=0)
    assert int(np.argmax(ag.q_values(np.array([1, 0], np.float32)))) == 1


# ============================================================ baselines, factory, metrics
def test_factory_builds_everything_and_rejects_unknown():
    env = make_synthetic_env("mixed", length=30)
    obs, _ = env.reset(seed=0)
    for name in ALL_AGENTS:
        ag = build_agent(name, env, seed=0, **({"hidden": (16,), "batch_size": 8, "learning_starts": 8, "buffer_capacity": 64}
                                               if name.endswith(("dqn", "per")) or name == "dqn" else {}))
        assert 0 <= int(ag.act(obs)) < 5, name
    with pytest.raises(ValueError):
        build_agent("nope", env)


def test_rule_based_depends_only_on_observation_and_has_all_branches():
    env = make_synthetic_env("mixed", length=30)
    rb = RuleBasedAgent(env.feature_names)
    ix = {n: i for i, n in enumerate(env.feature_names)}
    def o(**kw):
        v = np.zeros(len(ix), np.float32)
        v[ix["src_ip_diversity"]] = 0.5
        for k, x in kw.items():
            v[ix[k]] = x
        return v
    assert rb.act(o(failed_auth_ratio=0.9)) == 3
    assert rb.act(o(rps=0.8, src_ip_diversity=0.05)) == 2
    assert rb.act(o(rps=0.6, connection_count=0.6)) == 4
    assert rb.act(o(cpu_util=0.95)) == 1
    assert rb.act(o()) == 0
    with pytest.raises(ValueError):
        RuleBasedAgent(["foo"])


def test_metrics_confusion_and_relationships():
    env = make_synthetic_env("mixed", length=80)
    allow = evaluate(FixedAgent(0), lambda: make_synthetic_env("mixed", length=80), seeds=range(3))
    block = evaluate(FixedAgent(2), lambda: make_synthetic_env("mixed", length=80), seeds=range(3))
    assert allow["false_positive_rate"] == pytest.approx(0.0) and allow["legit_acceptance"] == pytest.approx(1.0)
    assert allow["mitigation_rate"] == pytest.approx(0.0)
    assert block["mitigation_rate"] > 0.9 and block["false_positive_rate"] > 0.3
    assert block["legit_acceptance"] == pytest.approx(1 - block["false_positive_rate"])
    assert block["action_block"] == pytest.approx(1.0)
    assert allow["inference_ms"] >= 0


def test_metrics_nan_when_undefined():
    m = evaluate(FixedAgent(0), lambda: make_synthetic_env("normal", length=40), seeds=range(2))
    assert np.isnan(m["recall"]) and np.isnan(m["f1"])           # no attack traffic -> undefined, not 0
    assert m["false_positive_rate"] == 0.0


def test_oracle_beats_fixed_policies_and_trace_recording():
    mk = lambda: make_synthetic_env("mixed", length=80)  # noqa: E731
    env = mk()
    orc = evaluate(OracleAgent(env), lambda: env, seeds=range(3))
    assert orc["mean_episode_reward"] > evaluate(FixedAgent(0), mk, seeds=range(3))["mean_episode_reward"]
    ep = run_episode(mk(), RandomAgent(5, 0), seed=0, record_steps=True)
    assert len(ep["trace"]) == ep["steps"] and {"obs", "action", "reward", "next_obs"} <= set(ep["trace"][0])
