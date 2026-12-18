"""Graba un vídeo del agente entrenado (política voraz) para la exposición.

    python scripts/record_video.py --config configs/double_dqn.yaml --model models/double_dqn_seed0.pt
"""
import argparse
import os

import gymnasium as gym
from _common import ROOT, load_config
from hdqn.baselines import RandomAgent
from hdqn.dqn import DQNAgent
from hdqn.envs import flatten_obs, make_env

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--model", default=None, help="si no se pasa, agente aleatorio")
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--seed", type=int, default=123)
args = p.parse_args()

cfg = load_config(args.config)
env = make_env(cfg["env"], render_mode="rgb_array")
name = os.path.splitext(os.path.basename(args.model))[0] if args.model else "random"
env = gym.wrappers.RecordVideo(env, os.path.join(ROOT, "videos"), name_prefix=name,
                               episode_trigger=lambda e: True)
if args.model:
    agent = DQNAgent(25, env.action_space.n, cfg["agent"], args.seed)
    agent.load(args.model)
else:
    agent = RandomAgent(env.action_space.n, args.seed)

for ep in range(args.episodes):
    obs, _ = env.reset(seed=args.seed + ep)
    done, R = False, 0.0
    while not done:
        obs, r, term, trunc, info = env.step(agent.greedy_action(flatten_obs(obs)))
        R += r
        done = term or trunc
    print(f"Episodio {ep}: retorno {R:.2f}, choque: {info['crashed']}")
env.close()
print("Vídeos en", os.path.join(ROOT, "videos"))
