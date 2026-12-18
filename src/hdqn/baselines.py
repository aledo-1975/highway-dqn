"""Baselines: agente aleatorio y regla sencilla."""
import numpy as np

# Acciones de DiscreteMetaAction en highway-env
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4


class RandomAgent:
    def __init__(self, n_actions: int, seed: int):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def greedy_action(self, obs):
        return int(self.rng.integers(self.n_actions))


class RuleAgent:
    """Regla: acelerar si no hay nadie delante en el carril; frenar si hay un coche cerca.

    La observación Kinematics (5x5, normalizada) tiene en la fila 0 nuestro coche y en las
    filas 1-4 los otros coches con posición RELATIVA. x está dividido entre 200 m y y entre
    12 m, y cada carril mide 4 m (=0.333 normalizado). Un coche está "en nuestro carril" si
    |dy| < medio carril y "delante" si dx > 0.
    """

    def __init__(self, safe_distance_m: float = 25.0, x_scale: float = 200.0,
                 y_scale: float = 12.0, lane_width: float = 4.0):
        self.safe = safe_distance_m / x_scale
        self.half_lane = 0.5 * lane_width / y_scale

    def greedy_action(self, obs):
        obs = np.asarray(obs).reshape(5, 5)
        others = obs[1:]
        present = others[:, 0] > 0.5
        same_lane = np.abs(others[:, 2]) < self.half_lane
        ahead = others[:, 1] > 0
        dx = others[present & same_lane & ahead, 1]
        if dx.size > 0 and dx.min() < self.safe:
            return SLOWER
        return FASTER
