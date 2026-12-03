"""Q-network architectures."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden: Sequence[int]) -> tuple[nn.Sequential, int]:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers), d


class QNetwork(nn.Module):
    """Plain MLP: state -> Q(s, a) for every action."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: Sequence[int] = (128, 128)):
        super().__init__()
        self.body, d = _mlp(obs_dim, hidden)
        self.head = nn.Linear(d, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class DuelingQNetwork(nn.Module):
    """Dueling architecture: Q = V(s) + A(s,a) - mean_a A(s,a)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: Sequence[int] = (128, 128)):
        super().__init__()
        self.body, d = _mlp(obs_dim, hidden)
        self.value = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.body(x)
        a = self.advantage(z)
        return self.value(z) + a - a.mean(dim=1, keepdim=True)


def build_network(kind: str, obs_dim: int, n_actions: int, hidden: Sequence[int] = (128, 128)) -> nn.Module:
    if kind == "standard":
        return QNetwork(obs_dim, n_actions, hidden)
    if kind == "dueling":
        return DuelingQNetwork(obs_dim, n_actions, hidden)
    raise ValueError(f"unknown network kind {kind!r}; use 'standard' or 'dueling'")
