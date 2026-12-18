"""
train.py — El bucle de entrenamiento.

QUÉ HACE ESTE FICHERO
    Entrena un agente (DQN, Double o Dueling) durante 20 000 pasos. En cada paso:
      1. El coche elige una acción.
      2. El simulador avanza 1 segundo y le da los puntos.
      3. Se guarda el recuerdo en la memoria.
      4. A partir del paso 1 000, se hace una corrección de la red.
    Cada 1 000 pasos se hace un examen de 10 partidas (curva de aprendizaje),
    y al final un examen de 50 partidas. Todo se guarda en un JSON (results/).
"""
import os
import time

import numpy as np
import torch

from .dqn import DQNAgent
from .envs import flatten_obs, make_env
from .evaluation import evaluate
from .utils import save_json, set_seed


def train(cfg: dict, seed: int, out_path: str, model_path: str | None = None,
          verbose: bool = True) -> dict:
    torch.set_num_threads(1)  # entreno varios a la vez: cada uno usa un solo núcleo
    set_seed(seed)            # fijamos el azar para poder repetir el experimento
    tr = cfg["train"]

    # Dos autopistas: una para entrenar y otra aparte para los exámenes
    env = make_env(cfg["env"], cfg.get("shaping"))
    eval_env = make_env(cfg["env"])  # el examen SIEMPRE sin shaping
    obs_dim = int(np.prod(env.observation_space.shape))   # 25 números
    n_actions = env.action_space.n                         # 5 acciones
    env.action_space.seed(seed)

    agent = DQNAgent(obs_dim, n_actions, cfg["agent"], seed)

    # Aquí apuntamos todo lo que pasa
    log = {"train_episodes": [], "eval_curve": [], "losses": []}
    obs, _ = env.reset(seed=seed)  # empieza la primera partida
    obs = flatten_obs(obs)         # tabla 5x5 -> 25 números
    ep_ret, ep_ret_orig, ep_len, losses = 0.0, 0.0, 0, []
    t0 = time.time()
    eval_seed = 10_000 + 1000 * seed  # semillas del examen, distintas de las de entrenar

    for step in range(1, tr["total_steps"] + 1):
        # 1. Elegir acción y 2. avanzar un segundo
        a = agent.act(obs, step)
        nxt, r, terminated, truncated, info = env.step(a)
        nxt = flatten_obs(nxt)
        # 3. Guardar el recuerdo. Ojo: solo se marca como final si CHOCA (terminated).
        # Si la partida se corta por tiempo, el coche podría haber seguido ganando puntos.
        agent.buffer.add(obs, a, r, nxt, float(terminated))
        obs = nxt
        ep_ret += r
        ep_ret_orig += info.get("original_reward", r)
        ep_len += 1

        # 4. Aprender (los primeros 1 000 pasos solo se llena la memoria)
        if step >= tr["learning_starts"] and step % tr["train_freq"] == 0:
            losses.append(agent.update())

        # Si la partida ha acabado (choque o 30 s), apuntamos y empezamos otra
        if terminated or truncated:
            log["train_episodes"].append({
                "step": step, "return": ep_ret_orig, "shaped_return": ep_ret,
                "length": ep_len, "crashed": bool(info["crashed"]),
            })
            obs, _ = env.reset()
            obs = flatten_obs(obs)
            ep_ret, ep_ret_orig, ep_len = 0.0, 0.0, 0

        # Cada 1 000 pasos: examen de 10 partidas (un punto de la curva de aprendizaje)
        if step % tr["eval_every"] == 0:
            m = evaluate(agent, eval_env, tr["eval_episodes"], eval_seed)
            m.pop("returns")
            m["step"] = step
            m["epsilon"] = agent.epsilon(step)
            m["loss"] = float(np.mean(losses)) if losses else None
            log["eval_curve"].append(m)
            log["losses"].append({"step": step, "loss": m["loss"]})
            losses = []
            if verbose:
                print(f"[seed {seed}] paso {step:6d} | eps {m['epsilon']:.2f} | "
                      f"retorno eval {m['return_mean']:5.2f} ± {m['return_std']:4.2f} | "
                      f"sin choque {100*m['success_rate']:3.0f}% | {time.time()-t0:5.0f}s",
                      flush=True)

    train_time = time.time() - t0
    # Examen final de 50 partidas
    final = evaluate(agent, eval_env, tr["final_eval_episodes"], eval_seed + 500)

    # Primer paso en que el examen llega a 22 puntos (cuánto tarda en aprender)
    thr = tr["return_threshold"]
    steps_to_thr = next((e["step"] for e in log["eval_curve"] if e["return_mean"] >= thr), None)

    # Guardamos los resultados y la red entrenada
    result = {
        "config": cfg, "seed": seed, "final_eval": final,
        "steps_to_threshold": steps_to_thr, "train_time_s": train_time, **log,
    }
    save_json(result, out_path)
    if model_path:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        agent.save(model_path)
    env.close()
    eval_env.close()
    return result
