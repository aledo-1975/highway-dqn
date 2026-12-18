#!/usr/bin/env bash
# Reproduce TODOS los experimentos de la memoria y genera las figuras.
# Uso: bash run_all.sh [num_procesos]
# Orden: 1) baselines, 2) barrido sobre DQN, 3) comparación principal y ampliaciones
# con los hiperparámetros elegidos en el barrido (ya escritos en configs/base.yaml).
set -e
W=${1:-6}
python scripts/run_baselines.py
python scripts/sweep.py --workers "$W"
python scripts/run_main.py --workers "$W"
python scripts/make_figures.py
