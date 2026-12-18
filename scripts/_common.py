"""Funciones comunes de los scripts: rutas y ejecución en paralelo."""
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from hdqn.train import train  # noqa: E402
from hdqn.utils import load_config, set_by_path  # noqa: E402

CONFIGS = os.path.join(ROOT, "configs")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")


def _run_job(job):
    cfg, seed, out, model = job
    if os.path.exists(out):  # permite reanudar: no repite lo que ya está hecho
        print(f"Ya existe {os.path.relpath(out, ROOT)}, se salta.")
        return
    print(f"==> Lanzando {cfg['name']} semilla {seed}", flush=True)
    train(cfg, seed, out, model, verbose=True)


def run_jobs(jobs, workers):
    if workers <= 1:
        for j in jobs:
            _run_job(j)
    else:
        with Pool(workers) as p:
            p.map(_run_job, jobs, chunksize=1)
