"""Memoria de repetición (experience replay) con buffer circular en NumPy."""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)  # 1 solo si el episodio TERMINA (choque)
        self.idx = 0
        self.size = 0

    def add(self, o, a, r, o2, done):
        self.obs[self.idx] = o
        self.actions[self.idx] = a
        self.rewards[self.idx] = r
        self.next_obs[self.idx] = o2
        self.dones[self.idx] = done
        self.idx = (self.idx + 1) % self.capacity       # cuando se llena, sobrescribe lo más viejo
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        """Muestreo uniforme: rompe la correlación temporal entre transiciones consecutivas."""
        i = self.rng.integers(0, self.size, size=batch_size)
        return self.obs[i], self.actions[i], self.rewards[i], self.next_obs[i], self.dones[i]

    def __len__(self):
        return self.size
