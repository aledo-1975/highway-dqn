"""Bucle de entrenamiento de DQN / Double DQN / Dueling DQN."""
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
    torch.set_num_threads(1)  # varios procesos en paralelo: un hilo por proceso
    set_seed(seed)
    tr = cfg["train"]

    env = make_env(cfg["env"], cfg.get("shaping"))
    eval_env = make_env(cfg["env"])  # evaluación SIEMPRE sin shaping
    obs_dim = int(np.prod(env.observation_space.shape))
    n_actions = env.action_space.n
    env.action_space.seed(seed)

    agent = DQNAgent(obs_dim, n_actions, cfg["agent"], seed)

    log = {"train_episodes": [], "eval_curve": [], "losses": []}
    obs, _ = env.reset(seed=seed)  # la semilla solo en el primer reset; luego sigue la secuencia
    obs = flatten_obs(obs)
    ep_ret, ep_ret_orig, ep_len, losses = 0.0, 0.0, 0, []
    t0 = time.time()
    eval_seed = 10_000 + 1000 * seed  # semillas de evaluación distintas de las de entrenamiento

    for step in range(1, tr["total_steps"] + 1):
        a = agent.act(obs, step)
        nxt, r, terminated, truncated, info = env.step(a)
        nxt = flatten_obs(nxt)
        # IMPORTANTE: solo 'terminated' (choque) corta el bootstrap. Si el episodio se
        # trunca por tiempo, el estado siguiente sigue teniendo valor futuro.
        agent.buffer.add(obs, a, r, nxt, float(terminated))
        obs = nxt
        ep_ret += r
        ep_ret_orig += info.get("original_reward", r)
        ep_len += 1

        if step >= tr["learning_starts"] and step % tr["train_freq"] == 0:
            losses.append(agent.update())

        if terminated or truncated:
            log["train_episodes"].append({
                "step": step, "return": ep_ret_orig, "shaped_return": ep_ret,
                "length": ep_len, "crashed": bool(info["crashed"]),
            })
            obs, _ = env.reset()
            obs = flatten_obs(obs)
            ep_ret, ep_ret_orig, ep_len = 0.0, 0.0, 0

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
    final = evaluate(agent, eval_env, tr["final_eval_episodes"], eval_seed + 500)

    # Eficiencia de muestras: primer paso en que la evaluación periódica supera el umbral
    thr = tr["return_threshold"]
    steps_to_thr = next((e["step"] for e in log["eval_curve"] if e["return_mean"] >= thr), None)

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
