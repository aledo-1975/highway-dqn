"""Evalúa los baselines (aleatorio y regla) con las mismas semillas de evaluación que DQN."""
import os

import numpy as np
from _common import CONFIGS, RESULTS, load_config
from hdqn.baselines import RandomAgent, RuleAgent
from hdqn.envs import make_env
from hdqn.evaluation import evaluate
from hdqn.utils import save_json, set_seed

cfg = load_config(os.path.join(CONFIGS, "baselines.yaml"))
exp = load_config(os.path.join(CONFIGS, "experiments.yaml"))
n_eps = cfg["train"]["final_eval_episodes"]

for seed in exp["seeds_main"]:
    set_seed(seed)
    env = make_env(cfg["env"])
    eval_seed = 10_000 + 1000 * seed + 500  # mismas semillas que la evaluación final de DQN
    for name, agent in [("random", RandomAgent(env.action_space.n, seed)),
                        ("rule", RuleAgent(cfg["rule"]["safe_distance_m"]))]:
        m = evaluate(agent, env, n_eps, eval_seed)
        save_json({"method": name, "seed": seed, "final_eval": m},
                  os.path.join(RESULTS, "baselines", f"{name}_seed{seed}.json"))
        print(f"{name:6s} semilla {seed}: retorno {m['return_mean']:.2f} ± {m['return_std']:.2f}, "
              f"sin choque {100*m['success_rate']:.0f}%, velocidad {m['speed_mean']:.1f} m/s")
    env.close()
