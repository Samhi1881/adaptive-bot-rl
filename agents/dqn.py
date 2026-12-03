"""DQN family in one class, with the differences between variants as explicit switches.

    standard DQN          double=False  network='standard'  buffer='uniform'
    Double DQN            double=True   network='standard'  buffer='uniform'
    Double DQN + PER      double=True   network='standard'  buffer='per'      (proposed)
    Dueling (+Double)     network='dueling'

Target (y):
    DQN:         y = r + gamma * (1 - terminated) * max_a' Q_target(s', a')
    Double DQN:  a* = argmax_a' Q_online(s', a');  y = r + gamma * (1 - terminated) * Q_target(s', a*)

`terminated` (a real MDP end, e.g. service collapse) cuts the bootstrap. A time-limit
truncation does NOT: the state still has value, so the trainer stores done=terminated only.

Loss: importance-sampling-weighted Huber loss on the TD error. With uniform replay all
weights are 1. With PER, priorities are updated from |TD error| after every gradient step.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .exploration import make_exploration
from .networks import build_network
from .prioritized_replay import make_buffer


@dataclass
class DQNConfig:
    lr: float = 1e-3
    gamma: float = 0.95
    batch_size: int = 64
    buffer_capacity: int = 50_000
    learning_starts: int = 1_000
    train_freq: int = 1
    target_update_every: int = 500          # hard update period (gradient steps are not counted; env steps are)
    tau: Optional[float] = None             # if set, use soft updates instead of hard ones
    grad_clip: float = 10.0
    hidden: Sequence[int] = (128, 128)
    double: bool = True
    network: str = "standard"               # 'standard' | 'dueling'
    buffer: str = "uniform"                 # 'uniform' | 'per'
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_steps: int = 20_000
    exploration: str = "epsilon_greedy"     # 'epsilon_greedy' | 'softmax'
    explore_start: float = 1.0
    explore_end: float = 0.05
    explore_decay_steps: int = 10_000
    seed: int = 0

    def validate(self) -> "DQNConfig":
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.batch_size < 1 or self.buffer_capacity < self.batch_size:
            raise ValueError("need batch_size >= 1 and buffer_capacity >= batch_size")
        if self.learning_starts < self.batch_size:
            raise ValueError("learning_starts must be >= batch_size")
        if self.train_freq < 1 or self.target_update_every < 1:
            raise ValueError("train_freq and target_update_every must be >= 1")
        if self.tau is not None and not 0 < self.tau <= 1:
            raise ValueError("tau must be in (0, 1]")
        return self


def variant_config(name: str, **overrides) -> DQNConfig:
    """Named variants used throughout the experiments."""
    presets = {
        "dqn": dict(double=False, network="standard", buffer="uniform"),
        "double_dqn": dict(double=True, network="standard", buffer="uniform"),
        "double_dqn_per": dict(double=True, network="standard", buffer="per"),
        "dueling_dqn": dict(double=True, network="dueling", buffer="uniform"),
        "dueling_double_dqn_per": dict(double=True, network="dueling", buffer="per"),
    }
    if name not in presets:
        raise ValueError(f"unknown variant {name!r}; choose from {tuple(presets)}")
    return DQNConfig(**{**presets[name], **overrides}).validate()


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, config: Optional[DQNConfig] = None):
        self.cfg = (config or DQNConfig()).validate()
        self.obs_dim, self.n_actions = obs_dim, n_actions
        torch.manual_seed(self.cfg.seed)                       # NOTE: seeds torch's global RNG
        self.device = torch.device("cpu")
        self.online = build_network(self.cfg.network, obs_dim, n_actions, self.cfg.hidden).to(self.device)
        self.target = build_network(self.cfg.network, obs_dim, n_actions, self.cfg.hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optim = torch.optim.Adam(self.online.parameters(), lr=self.cfg.lr)
        self.buffer = make_buffer(self.cfg.buffer, self.cfg.buffer_capacity, obs_dim, self.cfg.per_alpha, self.cfg.seed)
        self.explore = make_exploration(self.cfg.exploration, n_actions, self.cfg.explore_start,
                                        self.cfg.explore_end, self.cfg.explore_decay_steps, self.cfg.seed + 1)
        self.env_steps = 0
        self.grad_steps = 0
        self.last_q: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ acting
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs, np.float32), device=self.device).unsqueeze(0)
            return self.online(x).squeeze(0).cpu().numpy()

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        q = self.q_values(obs)
        self.last_q = q
        return self.explore.select(q, self.env_steps, greedy=greedy)

    @property
    def exploration_parameter(self) -> float:
        return self.explore.parameter(self.env_steps)

    @property
    def beta(self) -> float:
        c = self.cfg
        frac = min(self.grad_steps / max(c.per_beta_steps, 1), 1.0)
        return c.per_beta_start + frac * (1.0 - c.per_beta_start)

    # ------------------------------------------------------------------ learning
    def compute_targets(self, reward: torch.Tensor, next_obs: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
        """TD targets y. `terminated` is 1.0 for true terminal transitions."""
        with torch.no_grad():
            if self.cfg.double:
                a_star = self.online(next_obs).argmax(dim=1, keepdim=True)
                q_next = self.target(next_obs).gather(1, a_star).squeeze(1)
            else:
                q_next = self.target(next_obs).max(dim=1).values
            return reward + self.cfg.gamma * (1.0 - terminated) * q_next

    def observe(self, obs, action, reward, next_obs, terminated, truncated=False, next_action=None) -> Optional[Dict[str, float]]:
        """Store a transition; learn when due. `truncated` is intentionally not stored as terminal."""
        self.buffer.add(obs, action, reward, next_obs, bool(terminated))
        self.env_steps += 1
        stats = None
        if len(self.buffer) >= self.cfg.learning_starts and self.env_steps % self.cfg.train_freq == 0:
            stats = self.learn()
        self._update_target()
        return stats

    def learn(self) -> Dict[str, float]:
        c = self.cfg
        b = self.buffer.sample(c.batch_size, self.beta)
        t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=self.device)  # noqa: E731
        obs, nxt = t(b.obs), t(b.next_obs)
        act, rew, done, w = t(b.action, torch.int64), t(b.reward), t(b.done), t(b.weights)
        y = self.compute_targets(rew, nxt, done)
        q_all = self.online(obs)
        q_sa = q_all.gather(1, act.unsqueeze(1)).squeeze(1)
        td = y - q_sa
        loss = (w * F.smooth_l1_loss(q_sa, y, reduction="none")).mean()
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), c.grad_clip)
        self.optim.step()
        self.grad_steps += 1
        td_np = td.detach().cpu().numpy()
        self.buffer.update_priorities(b.indices, td_np)
        return {"loss": float(loss.item()), "td_error": float(np.abs(td_np).mean()),
                "q_mean": float(q_all.detach().mean().item()), "beta": self.beta}

    def _update_target(self) -> None:
        c = self.cfg
        if c.tau is not None:
            with torch.no_grad():
                for tp, op in zip(self.target.parameters(), self.online.parameters()):
                    tp.mul_(1 - c.tau).add_(c.tau * op)
        elif self.env_steps % c.target_update_every == 0:
            self.target.load_state_dict(self.online.state_dict())

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = asdict(self.cfg)
        cfg["hidden"] = list(cfg["hidden"])
        torch.save({"kind": "dqn", "obs_dim": self.obs_dim, "n_actions": self.n_actions, "config": cfg,
                    "online": self.online.state_dict(), "target": self.target.state_dict(),
                    "optim": self.optim.state_dict(), "env_steps": self.env_steps,
                    "grad_steps": self.grad_steps}, path)

    @classmethod
    def load(cls, path: str | Path) -> "DQNAgent":
        ck = torch.load(Path(path), map_location="cpu", weights_only=False)
        if ck.get("kind") != "dqn":
            raise ValueError(f"{path} is not a DQN checkpoint")
        cfg = DQNConfig(**{**ck["config"], "hidden": tuple(ck["config"]["hidden"])})
        agent = cls(ck["obs_dim"], ck["n_actions"], cfg)
        agent.online.load_state_dict(ck["online"])
        agent.target.load_state_dict(ck["target"])
        agent.optim.load_state_dict(ck["optim"])
        agent.env_steps, agent.grad_steps = ck["env_steps"], ck["grad_steps"]
        return agent
