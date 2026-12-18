"""
baselines.py — Los dos agentes de referencia, que NO aprenden.

QUÉ HACE ESTE FICHERO
    Sirven para comparar. Si mi coche no les gana, es que no ha aprendido nada útil.
      1. RandomAgent -> elige cada acción al azar.
      2. RuleAgent   -> una regla escrita a mano: si hay un coche delante en mi
                        carril a menos de 25 m, frena; si no, acelera.
                        Nunca cambia de carril.
"""
import numpy as np

# Números de las 5 acciones en HighwayEnv
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4


class RandomAgent:
    """Agente al azar."""

    def __init__(self, n_actions: int, seed: int):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def greedy_action(self, obs):
        # No mira lo que ve: elige una de las 5 acciones al azar
        return int(self.rng.integers(self.n_actions))


class RuleAgent:
    """Regla fija: acelerar si no hay nadie cerca delante; frenar si lo hay.

    Lo que ve el coche es una tabla 5x5:
      - fila 0: mi coche
      - filas 1 a 4: los otros coches, con su posición RESPECTO al mío.
    Columnas: [existe, x, y, vx, vy]. La x está dividida entre 200 m y la y entre
    12 m. Un carril mide 4 m. Un coche está "en mi carril" si la diferencia de y es
    menor que medio carril, y "delante" si su x es positiva.
    """

    def __init__(self, safe_distance_m: float = 25.0, x_scale: float = 200.0,
                 y_scale: float = 12.0, lane_width: float = 4.0):
        self.safe = safe_distance_m / x_scale          # 25 m en las unidades de la tabla
        self.half_lane = 0.5 * lane_width / y_scale    # medio carril en las unidades de la tabla

    def greedy_action(self, obs):
        obs = np.asarray(obs).reshape(5, 5)       # volvemos a poner los 25 números en tabla 5x5
        others = obs[1:]                          # los otros 4 coches
        present = others[:, 0] > 0.5              # ¿existe ese coche?
        same_lane = np.abs(others[:, 2]) < self.half_lane   # ¿está en mi carril?
        ahead = others[:, 1] > 0                  # ¿está delante?
        dx = others[present & same_lane & ahead, 1]         # distancias de los que cumplen todo
        if dx.size > 0 and dx.min() < self.safe:  # si el más cercano está a menos de 25 m
            return SLOWER                         # frena
        return FASTER                             # si no, acelera
