"""QMIX and an independent-learners baseline (IQL), with parameter sharing.

Agents share one utility network that receives [local obs, one-hot agent id]. QMIX mixes the chosen per-agent
utilities with a monotonic hyper-network conditioned on the global state:
    Q_tot(s, u) = w2(s) . elu(W1(s) q + b1(s)) + b2(s),   W1(s), w2(s) >= 0 (absolute value)
so argmax over the joint action decomposes into per-agent argmax (decentralised execution) while training uses the
centralised state. `mixer="none"` gives IQL: every agent regresses its own utility onto the SAME team reward target
(no credit assignment), the standard cooperative baseline.
TD target uses double-Q action selection by default; terminated cuts the bootstrap, truncation still bootstraps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CoopConfig:
    n_agents: int = 3
    obs_dim: int = 14
    n_actions: int = 5
    mixer: str = "qmix"                 # "qmix" | "none"
    hidden: int = 64
    mix_embed: int = 32
    lr: float = 1e-3
    gamma: float = 0.95
    batch_size: int = 64
    buffer_capacity: int = 20_000
    learning_starts: int = 500
    target_update_every: int = 500
    double: bool = True
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000
    grad_clip: float = 10.0
    seed: int = 0

    def validate(self):
        if self.mixer not in ("qmix", "none"):
            raise ValueError("mixer must be 'qmix' or 'none'")
        if self.n_agents < 2 or not 0 <= self.gamma <= 1 or self.batch_size < 1:
            raise ValueError("invalid config")
        return self


class UtilityNet(nn.Module):
    def __init__(self, obs_dim, n_agents, n_actions, hidden):
        super().__init__()
        self.n_agents = n_agents
        self.net = nn.Sequential(nn.Linear(obs_dim + n_agents, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, obs):                      # obs: (B, N, D) -> (B, N, A)
        B, N, _ = obs.shape
        ids = torch.eye(N, device=obs.device).expand(B, N, N)
        return self.net(torch.cat([obs, ids], -1))


class Mixer(nn.Module):
    def __init__(self, n_agents, state_dim, embed):
        super().__init__()
        self.n, self.e = n_agents, embed
        self.w1 = nn.Linear(state_dim, n_agents * embed)
        self.b1 = nn.Linear(state_dim, embed)
        self.w2 = nn.Linear(state_dim, embed)
        self.b2 = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, state):                 # q: (B, N), state: (B, S) -> (B,)
        B = q.shape[0]
        w1 = torch.abs(self.w1(state)).view(B, self.n, self.e)
        h = F.elu(torch.bmm(q.unsqueeze(1), w1).squeeze(1) + self.b1(state))
        return (h * torch.abs(self.w2(state))).sum(-1, keepdim=True).squeeze(-1) + self.b2(state).squeeze(-1)


class JointBuffer:
    def __init__(self, cap, n, d, s):
        self.cap, self.i, self.size = cap, 0, 0
        self.o, self.no = np.zeros((cap, n, d), np.float32), np.zeros((cap, n, d), np.float32)
        self.s, self.ns = np.zeros((cap, s), np.float32), np.zeros((cap, s), np.float32)
        self.a, self.r, self.t = np.zeros((cap, n), np.int64), np.zeros(cap, np.float32), np.zeros(cap, np.float32)

    def add(self, o, s, a, r, no, ns, term):
        i = self.i
        self.o[i], self.s[i], self.a[i], self.r[i], self.no[i], self.ns[i], self.t[i] = o, s, a, r, no, ns, float(term)
        self.i, self.size = (i + 1) % self.cap, min(self.size + 1, self.cap)

    def sample(self, n, rng):
        idx = rng.integers(0, self.size, n)
        T = torch.as_tensor
        return T(self.o[idx]), T(self.s[idx]), T(self.a[idx]), T(self.r[idx]), T(self.no[idx]), T(self.ns[idx]), T(self.t[idx])


class CoopAgent:
    """Joint learner for K cooperating agents. act() takes a (K, D) array and returns K actions."""
    kind = "coop"

    def __init__(self, cfg: CoopConfig):
        self.cfg = cfg.validate()
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        n, d, a = cfg.n_agents, cfg.obs_dim, cfg.n_actions
        self.q = UtilityNet(d, n, a, cfg.hidden)
        self.qt = UtilityNet(d, n, a, cfg.hidden)
        self.mix = Mixer(n, n * d, cfg.mix_embed) if cfg.mixer == "qmix" else None
        self.mixt = Mixer(n, n * d, cfg.mix_embed) if cfg.mixer == "qmix" else None
        self.qt.load_state_dict(self.q.state_dict())
        if self.mixt:
            self.mixt.load_state_dict(self.mix.state_dict())
        params = list(self.q.parameters()) + (list(self.mix.parameters()) if self.mix else [])
        self.opt = torch.optim.Adam(params, lr=cfg.lr)
        self.buf = JointBuffer(cfg.buffer_capacity, n, d, n * d)
        self.env_steps = 0
        self.learn_steps = 0

    @property
    def epsilon(self) -> float:
        c = self.cfg
        return float(max(c.eps_end, c.eps_start - (c.eps_start - c.eps_end) * self.env_steps / max(1, c.eps_decay_steps)))

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()

    def act(self, obs: np.ndarray, greedy: bool = False) -> np.ndarray:
        qv = self.q_values(obs)
        acts = qv.argmax(-1)
        if not greedy:
            explore = self.rng.random(len(acts)) < self.epsilon
            acts = np.where(explore, self.rng.integers(0, self.cfg.n_actions, len(acts)), acts)
        return acts.astype(np.int64)

    def observe(self, obs, state, actions, reward, next_obs, next_state, terminated) -> Optional[Dict[str, float]]:
        self.buf.add(obs, state, actions, reward, next_obs, next_state, terminated)
        self.env_steps += 1
        if self.buf.size >= max(self.cfg.learning_starts, self.cfg.batch_size):
            return self.learn()
        return None

    def targets(self, r, no, ns, term):
        """Bootstrapped TD target. Returns (B,) for QMIX (joint) or (B, N) for IQL (per agent)."""
        with torch.no_grad():
            qt = self.qt(no)
            if self.cfg.double:
                best = self.q(no).argmax(-1, keepdim=True)
            else:
                best = qt.argmax(-1, keepdim=True)
            qn = qt.gather(-1, best).squeeze(-1)                       # (B, N)
            if self.mix is not None:
                return r + self.cfg.gamma * (1 - term) * self.mixt(qn, ns)
            return r.unsqueeze(1) + self.cfg.gamma * (1 - term).unsqueeze(1) * qn

    def learn(self) -> Dict[str, float]:
        o, s, a, r, no, ns, term = self.buf.sample(self.cfg.batch_size, self.rng)
        chosen = self.q(o).gather(-1, a.unsqueeze(-1)).squeeze(-1)    # (B, N)
        pred = self.mix(chosen, s) if self.mix is not None else chosen
        loss = F.smooth_l1_loss(pred, self.targets(r, no, ns, term))
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.opt.param_groups[0]["params"], self.cfg.grad_clip)
        self.opt.step()
        self.learn_steps += 1
        if self.learn_steps % self.cfg.target_update_every == 0:
            self.qt.load_state_dict(self.q.state_dict())
            if self.mixt:
                self.mixt.load_state_dict(self.mix.state_dict())
        return {"loss": float(loss.item()), "q_mean": float(chosen.mean().item())}

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": asdict(self.cfg), "q": self.q.state_dict(), "mix": self.mix.state_dict() if self.mix else None,
                    "env_steps": self.env_steps}, path)

    @classmethod
    def load(cls, path) -> "CoopAgent":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        a = cls(CoopConfig(**ck["cfg"]))
        a.q.load_state_dict(ck["q"])
        a.qt.load_state_dict(ck["q"])
        if ck["mix"] is not None:
            a.mix.load_state_dict(ck["mix"])
            a.mixt.load_state_dict(ck["mix"])
        a.env_steps = ck["env_steps"]
        return a
