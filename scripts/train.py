"""Entrena UNA configuración con UNA semilla.

Ejemplo:
    python scripts/train.py --config configs/dqn.yaml --seed 0
    python scripts/train.py --config configs/dqn.yaml --seed 0 --set agent.lr=0.001 --set train.total_steps=5000
"""
import argparse
import os

from _common import MODELS, RESULTS, load_config, set_by_path, train
from hdqn.utils import parse_override

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--set", action="append", default=[], help="cambia un valor: clave.anidada=valor")
p.add_argument("--out", default=None)
args = p.parse_args()

cfg = load_config(args.config)
for s in args.set:
    k, v = parse_override(s)
    set_by_path(cfg, k, v)
out = args.out or os.path.join(RESULTS, "single", f"{cfg['name']}_seed{args.seed}.json")
model = os.path.join(MODELS, f"{cfg['name']}_seed{args.seed}.pt")
r = train(cfg, args.seed, out, model)
print("Evaluación final:", {k: v for k, v in r["final_eval"].items() if k != "returns"})
