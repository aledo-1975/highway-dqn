"""
dqn.py — El agente que aprende a conducir (DQN, Double DQN y Dueling DQN).

QUÉ HACE ESTE FICHERO
    1. Elige qué hacer en cada segundo (act).
    2. Aprende de sus recuerdos corrigiendo los pesos de la red (update).

LAS TRES VERSIONES
    - DQN:         red que pone nota a cada acción + memoria de experiencias
                   + red objetivo (una copia de la red que se actualiza cada 10 pasos).
    - Double DQN:  cambia UNA línea: la red principal ELIGE la mejor acción
                   y la red objetivo le PONE LA NOTA. Así no es tan optimista.
    - Dueling DQN: cambia la forma de la red (ver networks.py).

PRUEBAS EXTRA (ablation)
    Se puede quitar la red objetivo (use_target_net: false) o la memoria
    (use_replay: false -> la memoria solo guarda los últimos 32 recuerdos).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import DuelingQNetwork, QNetwork
from .replay import ReplayBuffer


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict, seed: int):
        # cfg son los ajustes que vienen del archivo YAML (configs/)
        self.cfg = cfg
        self.n_actions = n_actions              # 5 acciones
        self.gamma = cfg["gamma"]               # cuánto importa el futuro (0.8)
        self.batch_size = cfg["batch_size"]     # recuerdos por corrección (32)
        self.double = cfg.get("double", False)  # True = Double DQN
        self.use_target = cfg.get("use_target_net", True)
        self.rng = np.random.default_rng(seed)  # azar con semilla fija
        self.device = torch.device("cpu")

        # Creamos la red principal y la red objetivo (normal o Dueling)
        Net = DuelingQNetwork if cfg.get("dueling", False) else QNetwork
        self.q = Net(obs_dim, n_actions, cfg["hidden"]).to(self.device)          # red principal
        self.q_target = Net(obs_dim, n_actions, cfg["hidden"]).to(self.device)   # red objetivo
        self.q_target.load_state_dict(self.q.state_dict())   # al principio son iguales
        self.q_target.eval()
        # Adam: el método que decide cuánto mover cada peso al corregir.
        # lr es la tasa de aprendizaje (0.003).
        self.optim = torch.optim.Adam(self.q.parameters(), lr=cfg["lr"])

        # Memoria de experiencias: 15 000 recuerdos (o solo 32 si la quitamos)
        capacity = cfg["buffer_size"] if cfg.get("use_replay", True) else cfg["batch_size"]
        self.buffer = ReplayBuffer(capacity, obs_dim, self.rng)
        self.n_updates = 0   # cuántas correcciones lleva (para saber cuándo copiar la red)

    # ------------------------------------------------------------------
    # 1. ELEGIR QUÉ HACER
    # ------------------------------------------------------------------
    def epsilon(self, step: int) -> float:
        """Probabilidad de hacer algo al azar para explorar.

        Empieza en 1 (todo al azar) y baja poco a poco hasta 0.05 en los
        primeros 10 000 pasos. Después se queda en 0.05.
        """
        c = self.cfg
        frac = min(1.0, step / c["eps_decay_steps"])
        return c["eps_start"] + frac * (c["eps_end"] - c["eps_start"])

    @torch.no_grad()
    def greedy_action(self, obs: np.ndarray) -> int:
        """La acción con la nota más alta (sin azar). Es la que se usa en el examen."""
        q = self.q(torch.as_tensor(obs, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def act(self, obs: np.ndarray, step: int) -> int:
        """Durante el entrenamiento: a veces al azar (explorar), si no, la mejor nota."""
        if self.rng.random() < self.epsilon(step):
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(obs)

    # ------------------------------------------------------------------
    # 2. APRENDER (una corrección de los pesos)
    # ------------------------------------------------------------------
    def update(self) -> float:
        # Cogemos 32 recuerdos al azar de la memoria:
        # o = dónde estaba, a = qué hizo, r = puntos, o2 = dónde acabó, d = si chocó
        o, a, r, o2, d = self.buffer.sample(self.batch_size)
        o = torch.as_tensor(o)
        a = torch.as_tensor(a)
        r = torch.as_tensor(r)
        o2 = torch.as_tensor(o2)
        d = torch.as_tensor(d)

        # La nota que la red le da AHORA a la acción que hizo en cada recuerdo
        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)

        # Calculamos el OBJETIVO con la ecuación de Bellman (sin aprender de esta parte)
        with torch.no_grad():
            target_net = self.q_target if self.use_target else self.q
            if self.double:
                # Double DQN: la red principal ELIGE la mejor acción en la situación nueva...
                a2 = self.q(o2).argmax(dim=1, keepdim=True)
                # ...y la red objetivo le PONE LA NOTA
                q_next = target_net(o2).gather(1, a2).squeeze(1)
            else:
                # DQN: la red objetivo elige y pone la nota (coge la nota más alta)
                q_next = target_net(o2).max(dim=1).values
            # Objetivo = puntos de ahora + 0.8 * mejor nota de después.
            # Si chocó (d = 1), no hay después: el objetivo son solo los puntos.
            y = r + self.gamma * (1.0 - d) * q_next

        # Error entre la nota de la red y el objetivo (pérdida de Huber:
        # si el error es grande, la corrección tiene un tope)
        loss = F.smooth_l1_loss(q_sa, y)
        self.optim.zero_grad()
        loss.backward()   # calcula hacia dónde hay que mover cada peso
        # Tope al tamaño de la corrección, para que la red no cambie de golpe
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg["grad_clip"])
        self.optim.step()  # mueve los pesos un poquito

        # Cada 10 correcciones copiamos la red principal en la red objetivo
        self.n_updates += 1
        if self.use_target and self.n_updates % self.cfg["target_update"] == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    # ------------------------------------------------------------------
    # GUARDAR Y CARGAR LA RED ENTRENADA
    # ------------------------------------------------------------------
    def save(self, path: str):
        torch.save(self.q.state_dict(), path)

    def load(self, path: str):
        self.q.load_state_dict(torch.load(path, map_location=self.device))
