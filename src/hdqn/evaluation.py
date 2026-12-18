"""
evaluation.py — El "examen" del coche.

QUÉ HACE ESTE FICHERO
    Hace jugar al coche varias partidas SIN explorar (siempre elige la acción con
    la nota más alta) y apunta cómo le ha ido: puntos, si chocó, velocidad...

    - Durante el entrenamiento: cada 1 000 pasos, examen de 10 partidas
      (de ahí salen las curvas de aprendizaje).
    - Al final: examen de 50 partidas (de ahí sale la tabla de resultados).

    Los puntos se cuentan SIEMPRE con la recompensa original del simulador,
    aunque se haya entrenado con reward shaping, para que la comparación sea justa.
    Las partidas del examen usan semillas distintas a las del entrenamiento.
"""
import numpy as np

from .envs import flatten_obs


def evaluate(policy, env, n_episodes: int, seed: int) -> dict:
    """Juega `n_episodes` partidas y devuelve las medias."""
    returns, crashes, speeds, lengths = [], [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)   # cada partida con su semilla
        done, R, n, ep_speeds = False, 0.0, 0, []
        while not done:
            a = policy.greedy_action(flatten_obs(obs))   # la mejor acción, sin azar
            obs, r, terminated, truncated, info = env.step(a)
            R += info.get("original_reward", r)          # puntos originales
            ep_speeds.append(info["speed"])
            n += 1
            done = terminated or truncated               # acaba si choca o a los 30 s
        returns.append(R)
        crashes.append(bool(info["crashed"]))
        speeds.append(float(np.mean(ep_speeds)))
        lengths.append(n)
    returns = np.array(returns)
    return {
        "return_mean": float(returns.mean()),                 # puntos de media
        "return_std": float(returns.std()),                   # cuánto cambian entre partidas
        "success_rate": float(1.0 - np.mean(crashes)),        # % de partidas sin chocar
        "crash_rate": float(np.mean(crashes)),                # % de partidas con choque
        "speed_mean": float(np.mean(speeds)),                 # velocidad media (m/s)
        "length_mean": float(np.mean(lengths)),               # duración media (segundos)
        "returns": returns.tolist(),
    }
