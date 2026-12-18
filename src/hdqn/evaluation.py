"""Evaluación de una política en modo voraz (epsilon = 0), separada del entrenamiento."""
import numpy as np

from .envs import flatten_obs


def evaluate(policy, env, n_episodes: int, seed: int) -> dict:
    """Ejecuta `n_episodes` episodios con `policy.greedy_action` y devuelve métricas.

    Siempre se mide con la recompensa ORIGINAL del entorno (aunque se haya entrenado con
    reward shaping), para que todos los métodos se comparen en las mismas condiciones.
    Las semillas de evaluación son distintas de las de entrenamiento.
    """
    returns, crashes, speeds, lengths = [], [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        done, R, n, ep_speeds = False, 0.0, 0, []
        while not done:
            a = policy.greedy_action(flatten_obs(obs))
            obs, r, terminated, truncated, info = env.step(a)
            R += info.get("original_reward", r)
            ep_speeds.append(info["speed"])
            n += 1
            done = terminated or truncated
        returns.append(R)
        crashes.append(bool(info["crashed"]))
        speeds.append(float(np.mean(ep_speeds)))
        lengths.append(n)
    returns = np.array(returns)
    return {
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "success_rate": float(1.0 - np.mean(crashes)),  # % episodios sin choque
        "crash_rate": float(np.mean(crashes)),
        "speed_mean": float(np.mean(speeds)),
        "length_mean": float(np.mean(lengths)),
        "returns": returns.tolist(),
    }
