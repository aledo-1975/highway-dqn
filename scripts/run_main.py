"""Comparación principal (DQN, Double DQN, Dueling DQN, 5 semillas) y ampliaciones.

    python scripts/run_main.py --workers 6            # todo
    python scripts/run_main.py --workers 6 --only main
    python scripts/run_main.py --workers 6 --only extras
"""
import argparse
import os

from _common import CONFIGS, MODELS, RESULTS, load_config, run_jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    p.add_argument("--only", choices=["main", "extras", "all"], default="all")
    args = p.parse_args()

    exp = load_config(os.path.join(CONFIGS, "experiments.yaml"))
    jobs = []
    if args.only in ("main", "all"):
        for c in exp["methods"]:
            cfg = load_config(os.path.join(CONFIGS, c))
            for s in exp["seeds_main"]:
                jobs.append((cfg, s, os.path.join(RESULTS, "main", f"{cfg['name']}_seed{s}.json"),
                             os.path.join(MODELS, f"{cfg['name']}_seed{s}.pt")))
    if args.only in ("extras", "all"):
        for c in exp["extras"]["configs"]:
            cfg = load_config(os.path.join(CONFIGS, c))
            for s in exp["extras"]["seeds"]:
                jobs.append((cfg, s, os.path.join(RESULTS, "extras", f"{cfg['name']}_seed{s}.json"), None))
    print(f"{len(jobs)} ejecuciones con {args.workers} procesos en paralelo")
    run_jobs(jobs, args.workers)


# En Windows los procesos hijos vuelven a importar este fichero: sin esta
# protección cada hijo relanzaría todos los experimentos.
if __name__ == "__main__":
    main()
