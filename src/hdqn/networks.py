"""
networks.py — Las redes neuronales que ponen nota a cada acción.

QUÉ HACE ESTE FICHERO
    La red recibe lo que ve el coche (25 números) y devuelve 5 notas Q,
    una por acción (izquierda, mantener, derecha, acelerar, frenar).
    El coche elige la acción con la nota más alta.

    Hay dos tipos de red:
      1. QNetwork        -> la normal, para DQN y Double DQN.
                            25 -> 256 -> 256 -> 5
      2. DuelingQNetwork -> la de Dueling DQN. Después de la primera capa se
                            divide en dos ramas: V (lo buena que es la situación)
                            y A (cuánto mejor o peor es cada acción).
"""
import torch
import torch.nn as nn


def mlp(in_dim: int, hidden: list[int]) -> nn.Sequential:
    """Monta capas de neuronas una detrás de otra.

    Cada capa es: neuronas (nn.Linear) + ReLU (deja pasar los positivos y
    convierte los negativos en 0). Con hidden = [256, 256] salen dos capas de 256.
    """
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Red normal: 25 números de entrada -> 5 notas de salida."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        self.body = mlp(obs_dim, hidden)                 # las dos capas de 256
        self.head = nn.Linear(hidden[-1], n_actions)     # la capa final: 5 notas

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pasamos los 25 números por las capas y sacamos las 5 notas
        return self.head(self.body(x))


class DuelingQNetwork(nn.Module):
    """Red Dueling: separa "lo buena que es la situación" de "lo buena que es cada acción".

      - V: un solo número, cuánto vale la situación en general.
      - A: 5 números, cuánto mejor o peor es cada acción.
    La nota final de cada acción es:  Q = V + A - (media de las 5 A).
    Se resta la media de A para que el reparto entre V y A sea único
    (si no, se podría sumar algo a V y restarlo a A y la nota sería la misma).
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        # Parte común: la primera capa de 256 (con hidden = [256, 256])
        self.body = mlp(obs_dim, hidden[:-1]) if len(hidden) > 1 else nn.Identity()
        d = hidden[-2] if len(hidden) > 1 else obs_dim
        h = hidden[-1]
        # Rama V: su propia capa de 256 y al final 1 número
        self.value = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 1))
        # Rama A: su propia capa de 256 y al final 5 números (uno por acción)
        self.advantage = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.body(x)          # parte común
        v = self.value(z)         # V: 1 número por situación
        a = self.advantage(z)     # A: 5 números por situación
        return v + a - a.mean(dim=1, keepdim=True)   # Q = V + A - media(A)
