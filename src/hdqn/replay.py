"""
replay.py — Memoria de experiencias (experience replay).

QUÉ HACE ESTE FICHERO
    Guarda lo que le va pasando al coche para poder repasarlo después.
    Cada segundo se guarda un "recuerdo" con 5 cosas:
        - dónde estaba          (obs: los 25 números que veía)
        - qué hizo              (action: 0 a 4)
        - cuántos puntos ganó   (reward)
        - dónde acabó           (next_obs)
        - si chocó              (done: 1 si chocó, 0 si no)

POR QUÉ HACE FALTA
    Si el coche aprendiera solo del último segundo, aprendería de situaciones
    casi iguales seguidas y se olvidaría de lo anterior. Por eso, para aprender,
    coge 32 recuerdos AL AZAR de toda la memoria.
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        # capacity: cuántos recuerdos caben (15 000 en nuestro caso)
        self.capacity = capacity
        self.rng = rng  # generador de números al azar (con semilla fija)
        # Una tabla para cada cosa que se guarda. La fila i es el recuerdo número i.
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)  # 1 solo si la partida acaba por CHOQUE
        self.idx = 0   # en qué fila se escribe el siguiente recuerdo
        self.size = 0  # cuántos recuerdos hay guardados ahora mismo

    def add(self, o, a, r, o2, done):
        """Guarda un recuerdo nuevo."""
        self.obs[self.idx] = o
        self.actions[self.idx] = a
        self.rewards[self.idx] = r
        self.next_obs[self.idx] = o2
        self.dones[self.idx] = done
        # Avanzamos a la siguiente fila. Cuando la memoria se llena, volvemos a la
        # fila 0 y se va borrando lo más viejo.
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        """Coge `batch_size` recuerdos al azar (32) para aprender de ellos."""
        i = self.rng.integers(0, self.size, size=batch_size)
        return self.obs[i], self.actions[i], self.rewards[i], self.next_obs[i], self.dones[i]

    def __len__(self):
        return self.size
