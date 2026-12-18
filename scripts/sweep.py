"""Barrido de hiperparámetros uno a uno sobre DQN (definido en configs/experiments.yaml).

    python scripts/sweep.py --workers 6
    python scripts/sweep.py --workers 6 --param agent.lr
"""
import argparse
import copy
import os

from _common import CONFIGS, RESULTS, load_config, run_jobs, set_by_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    p.add_argument("--param", default=None, help="barrer solo este hiperparámetro")
    args = p.parse_args()

    exp = load_config(os.path.join(CONFIGS, "experiments.yaml"))["sweep"]
    base = load_config(os.path.join(CONFIGS, exp["base_config"]))
    jobs = []
    for key, values in exp["params"].items():
        if args.param and key != args.param:
            continue
        for v in values:
            cfg = copy.deepcopy(base)
            set_by_path(cfg, key, v)
            cfg["name"] = f"{key}={v}"
            cfg["sweep"] = {"param": key, "value": v}
            for s in exp["seeds"]:
                jobs.append((cfg, s, os.path.join(RESULTS, "sweep", f"{key}={v}_seed{s}.json"), None))
    print(f"{len(jobs)} ejecuciones con {args.workers} procesos en paralelo")
    run_jobs(jobs, args.workers)


# En Windows los procesos hijos vuelven a importar este fichero: sin esta
# protección cada hijo relanzaría todos los experimentos.
if __name__ == "__main__":
    main()
