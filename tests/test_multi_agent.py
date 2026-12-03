import numpy as np
import pytest
import torch
from pettingzoo.test import parallel_api_test

from environment.action_executor import Action
from multi_agent.gateway_env import MultiGatewayEnv
from multi_agent.qmix import CoopAgent, CoopConfig, Mixer
from multi_agent.trainer import evaluate_joint, local_baseline, run_joint_episode, train_joint


# ------------------------------------------------------------------ environment
def test_pettingzoo_parallel_api():
    parallel_api_test(MultiGatewayEnv(length=30), num_cycles=70)


def test_observations_have_no_labels_and_state_is_their_concatenation():
    env = MultiGatewayEnv(length=30)
    obs, _ = env.reset(seed=0)
    assert all(o.shape == (14,) and o.min() >= 0 and o.max() <= 1 for o in obs.values())
    assert np.allclose(env.state(), np.concatenate([obs[a] for a in env.possible_agents]))


def test_determinism_and_seed_dependence():
    def roll(seed):
        env = MultiGatewayEnv(length=30)
        env.reset(seed=seed)
        out = []
        for _ in range(10):
            _, r, *_ = env.step({a: Action.RATE_LIMIT for a in env.possible_agents})
            out.append(r["gw_0"])
        return out
    assert roll(1) == roll(1) and roll(1) != roll(2)


def test_gateways_share_one_scenario_with_different_attack_shares():
    env = MultiGatewayEnv(scenarios=["high_volume_attack"], length=40, shares=[0.5, 1.0, 2.0])
    env.reset(seed=3)
    mal = [[] for _ in range(3)]
    legit = [[] for _ in range(3)]
    for _ in range(25):
        for k, w in enumerate(env._windows):
            mal[k].append(w.mal_volume); legit[k].append(w.legit_volume)
        env.step({a: Action.ALLOW for a in env.possible_agents})
        if not env.agents:
            break
    assert sum(mal[2]) > 1.5 * sum(mal[1]) > 0.0 and sum(mal[1]) > 1.5 * sum(mal[0])
    assert np.allclose(legit[0], legit[2])
    assert (np.array(mal[0]) > 0).tolist() == (np.array(mal[2]) > 0).tolist()      # same timing


def test_shared_backend_couples_the_gateways():
    """One gateway's CPU depends on what the OTHER gateways admit: if the others block, the shared backend is calmer."""
    def cpu_after(others):
        env = MultiGatewayEnv(scenarios=["high_volume_attack"], length=60, shares=[1.0, 1.0, 1.0])
        env.reset(seed=1)
        cpu = []
        for _ in range(20):
            _, _, _, _, info = env.step({"gw_0": Action.ALLOW, "gw_1": others, "gw_2": others})
            cpu.append(info["gw_0"]["cpu"])
            if not env.agents:
                break
        return np.mean(cpu)
    assert cpu_after(Action.BLOCK) < cpu_after(Action.ALLOW) - 0.05


def test_everyone_allowing_an_attack_collapses_the_service_and_ends_the_episode_for_all():
    env = MultiGatewayEnv(scenarios=["high_volume_attack"], length=120)
    env.reset(seed=0)
    for _ in range(120):
        _, r, term, trunc, _ = env.step({a: Action.ALLOW for a in env.possible_agents})
        if not env.agents:
            break
    assert all(term.values()) and not any(trunc.values()) and len(set(r.values())) == 1     # shared team reward
    with pytest.raises(RuntimeError):
        env.step({a: 0 for a in env.possible_agents})


def test_validation_errors():
    with pytest.raises(ValueError):
        MultiGatewayEnv(n_gateways=1)
    with pytest.raises(ValueError):
        MultiGatewayEnv(shares=[1.0, -1.0, 1.0])
    env = MultiGatewayEnv(length=30)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step({"gw_0": 0, "gw_1": 0})
    with pytest.raises(ValueError):
        env.step({"gw_0": 0, "gw_1": 0, "gw_2": 9})


# ------------------------------------------------------------------ QMIX
def test_mixer_is_monotonic_in_every_agent_utility():
    torch.manual_seed(0)
    m = Mixer(3, 6, 8)
    for _ in range(20):
        s = torch.randn(1, 6).repeat(5, 1)
        q = torch.randn(1, 3).repeat(5, 1).requires_grad_(True)
        m(q, s).sum().backward()
        assert (q.grad >= -1e-7).all()


def test_mixer_matches_hand_computation():
    m = Mixer(2, 1, 1)
    with torch.no_grad():
        m.w1.weight.zero_(); m.w1.bias.copy_(torch.tensor([1.0, -2.0]))             # |w1| = [1, 2]
        m.b1.weight.zero_(); m.b1.bias.fill_(0.5)
        m.w2.weight.zero_(); m.w2.bias.fill_(-3.0)                                # |w2| = 3
        m.b2[0].weight.zero_(); m.b2[0].bias.zero_(); m.b2[2].weight.zero_(); m.b2[2].bias.fill_(1.0)
    out = m(torch.tensor([[1.0, 2.0]]), torch.zeros(1, 1)).item()
    expected = 3.0 * torch.nn.functional.elu(torch.tensor(1 * 1.0 + 2 * 2.0 + 0.5)).item() + 1.0
    assert out == pytest.approx(expected)


def test_double_q_target_and_terminal_cut_by_hand():
    cfg = CoopConfig(n_agents=2, obs_dim=1, n_actions=2, mixer="none", gamma=0.5, double=True)
    ag = CoopAgent(cfg)
    q_on = torch.tensor([[[1.0, 5.0], [9.0, 2.0]]]); q_tg = torch.tensor([[[4.0, 3.0], [1.0, 7.0]]])
    ag.q = lambda o: q_on; ag.qt = lambda o: q_tg          # online picks (1, 0); target values there: 3 and 1
    r, term = torch.tensor([1.0]), torch.tensor([0.0])
    t = ag.targets(r, torch.zeros(1, 2, 1), torch.zeros(1, 2), term)
    assert t.tolist() == [[1.0 + 0.5 * 3.0, 1.0 + 0.5 * 1.0]]
    t0 = ag.targets(r, torch.zeros(1, 2, 1), torch.zeros(1, 2), torch.tensor([1.0]))
    assert t0.tolist() == [[1.0, 1.0]]                      # terminated -> no bootstrap


def _toy(mixer, steps=2500):
    """Contextual coordination: both agents see bit b and are paid 1 only if BOTH choose b (else 0)."""
    cfg = CoopConfig(n_agents=2, obs_dim=1, n_actions=2, mixer=mixer, hidden=16, mix_embed=8, lr=3e-3, gamma=0.0,
                     learning_starts=64, batch_size=64, target_update_every=50, eps_decay_steps=1, seed=0)
    ag, rng = CoopAgent(cfg), np.random.default_rng(0)
    for _ in range(steps):
        b = rng.integers(0, 2)
        o = np.full((2, 1), b, np.float32)
        a = rng.integers(0, 2, 2)
        r = float(a[0] == b and a[1] == b)
        ag.observe(o, o.reshape(-1), a, r, o, o.reshape(-1), True)
    return ag, [tuple(ag.act(np.full((2, 1), b, np.float32), greedy=True)) for b in (0, 1)]


def test_qmix_learns_contextual_coordination():
    _, pol = _toy("qmix")
    assert pol == [(0, 0), (1, 1)]


def test_iql_pipeline_also_runs_and_learns_this_easy_task():
    _, pol = _toy("none")
    assert pol == [(0, 0), (1, 1)]


def test_save_load_roundtrip(tmp_path):
    ag, _ = _toy("qmix", steps=300)
    ag.save(tmp_path / "m.pt")
    ag2 = CoopAgent.load(tmp_path / "m.pt")
    o = np.random.default_rng(0).random((2, 1)).astype(np.float32)
    assert np.allclose(ag.q_values(o), ag2.q_values(o)) and ag2.cfg.mixer == "qmix"


# ------------------------------------------------------------------ trainer
def test_train_and_evaluate_run_end_to_end_and_baselines_behave_sensibly():
    env = MultiGatewayEnv(length=40)
    ag = CoopAgent(CoopConfig(hidden=16, mix_embed=8, learning_starts=60, eps_decay_steps=300))
    hist = train_joint(ag, env, 4, seed=0)
    assert len(hist) == 4 and hist[-1]["loss"] is not None and set(hist[-1]["gateway_action_dist"]) == set(env.possible_agents)
    f = lambda: MultiGatewayEnv(length=40, split="val")  # noqa: E731
    allow = evaluate_joint(local_baseline("always_allow", env), f, range(4))
    rule = evaluate_joint(local_baseline("rule_based", env), f, range(4))
    assert allow["mitigation_rate"] == 0.0 and allow["collapse_rate"] > rule["collapse_rate"]
    assert rule["mitigation_rate"] > 0.3


def test_training_is_reproducible():
    def run():
        ag = CoopAgent(CoopConfig(hidden=16, mix_embed=8, learning_starts=60, eps_decay_steps=300, seed=1))
        return [h["reward"] for h in train_joint(ag, MultiGatewayEnv(length=30), 3, seed=1)]
    assert run() == run()
