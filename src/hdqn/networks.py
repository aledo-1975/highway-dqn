"""Redes neuronales: MLP estándar (DQN) y MLP con arquitectura Dueling."""
import torch
import torch.nn as nn


def mlp(in_dim: int, hidden: list[int]) -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Q(s, ·): recibe el estado (25 valores) y devuelve un valor Q por cada acción (5)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        self.body = mlp(obs_dim, hidden)
        self.head = nn.Linear(hidden[-1], n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


class DuelingQNetwork(nn.Module):
    """Dueling DQN (Wang et al., 2016).

    Separa la red en dos cabezas que comparten el cuerpo:
      - V(s): cuánto vale estar en el estado s (un número).
      - A(s, a): ventaja de cada acción respecto a las demás.
    Se combinan como Q(s,a) = V(s) + A(s,a) - media_a' A(s,a').
    Restar la media hace la descomposición identificable (si no, se podría sumar una
    constante a V y restarla de A sin cambiar Q).
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        self.body = mlp(obs_dim, hidden[:-1]) if len(hidden) > 1 else nn.Identity()
        d = hidden[-2] if len(hidden) > 1 else obs_dim
        h = hidden[-1]
        self.value = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 1))
        self.advantage = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.body(x)
        v = self.value(z)                       # (batch, 1)
        a = self.advantage(z)                   # (batch, n_actions)
        return v + a - a.mean(dim=1, keepdim=True)
