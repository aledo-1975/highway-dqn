"""Agente DQN con opciones Double DQN y Dueling DQN.

- DQN (Mnih et al., 2015): red Q + memoria de repetición + red objetivo.
- Double DQN (van Hasselt et al., 2016): la red online ELIGE la acción del siguiente estado
  y la red objetivo la EVALÚA, para reducir la sobreestimación de los valores Q.
- Dueling DQN (Wang et al., 2016): cambia la arquitectura (ver networks.py).

Para el ablation study se puede desactivar la red objetivo (use_target_net: false) o la
memoria de repetición (use_replay: false -> buffer de tamaño = batch, solo lo más reciente).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import DuelingQNetwork, QNetwork
from .replay import ReplayBuffer


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict, seed: int):
        self.cfg = cfg
        self.n_actions = n_actions
        self.gamma = cfg["gamma"]
        self.batch_size = cfg["batch_size"]
        self.double = cfg.get("double", False)
        self.use_target = cfg.get("use_target_net", True)
        self.rng = np.random.default_rng(seed)
        self.device = torch.device("cpu")

        Net = DuelingQNetwork if cfg.get("dueling", False) else QNetwork
        self.q = Net(obs_dim, n_actions, cfg["hidden"]).to(self.device)
        self.q_target = Net(obs_dim, n_actions, cfg["hidden"]).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())   # al principio son iguales
        self.q_target.eval()
        self.optim = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])

        capacity = cfg["buffer_size"] if cfg.get("use_replay", True) else cfg["batch_size"]
        self.buffer = ReplayBuffer(capacity, obs_dim, self.rng)
        self.n_updates = 0

    # ---------------- política ----------------
    def epsilon(self, step: int) -> float:
        """Decaimiento lineal de epsilon desde eps_start hasta eps_end en eps_decay_steps."""
        c = self.cfg
        frac = min(1.0, step / c["eps_decay_steps"])
        return c["eps_start"] + frac * (c["eps_end"] - c["eps_start"])

    @torch.no_grad()
    def greedy_action(self, obs: np.ndarray) -> int:
        q = self.q(torch.as_tensor(obs, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def act(self, obs: np.ndarray, step: int) -> int:
        """epsilon-greedy: con prob. epsilon acción aleatoria (explorar), si no la mejor (explotar)."""
        if self.rng.random() < self.epsilon(step):
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(obs)

    # ---------------- aprendizaje ----------------
    def update(self) -> float:
        o, a, r, o2, d = self.buffer.sample(self.batch_size)
        o = torch.as_tensor(o)
        a = torch.as_tensor(a)
        r = torch.as_tensor(r)
        o2 = torch.as_tensor(o2)
        d = torch.as_tensor(d)

        # Q(s, a) de las acciones que realmente se tomaron
        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            target_net = self.q_target if self.use_target else self.q
            if self.double:
                # Double DQN: argmax con la red online, valor con la red objetivo
                a2 = self.q(o2).argmax(dim=1, keepdim=True)
                q_next = target_net(o2).gather(1, a2).squeeze(1)
            else:
                # DQN: max con la red objetivo (tiende a sobreestimar)
                q_next = target_net(o2).max(dim=1).values
            # Objetivo de Bellman: y = r + gamma * max_a' Q(s',a') ; si el episodio terminó, y = r
            y = r + self.gamma * (1.0 - d) * q_next

        loss = F.smooth_l1_loss(q_sa, y)  # pérdida de Huber: menos sensible a errores grandes
        self.optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg["grad_clip"])
        self.optim.step()

        self.n_updates += 1
        if self.use_target and self.n_updates % self.cfg["target_update"] == 0:
            self.q_target.load_state_dict(self.q.state_dict())  # copia "dura" cada C updates
        return float(loss.item())

    def save(self, path: str):
        torch.save(self.q.state_dict(), path)

    def load(self, path: str):
        self.q.load_state_dict(torch.load(path, map_location=self.device))
