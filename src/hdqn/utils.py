"""Utilidades: semillas, lectura de configuración YAML y guardado de resultados."""
import copy
import json
import os
import random

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """Fija las semillas de Python, NumPy y PyTorch (la del entorno se fija en reset)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def deep_update(base: dict, new: dict) -> dict:
    """Mezcla dos diccionarios anidados: los valores de `new` sobrescriben a `base`."""
    out = copy.deepcopy(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str) -> dict:
    """Carga un YAML. Si tiene la clave `base`, primero carga ese fichero y lo sobrescribe."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        base_path = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = deep_update(load_config(base_path), cfg)
    return cfg


def set_by_path(cfg: dict, dotted_key: str, value) -> None:
    """Cambia un valor anidado, p. ej. set_by_path(cfg, 'agent.lr', 1e-3)."""
    keys = dotted_key.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def parse_override(s: str):
    """Convierte 'agent.lr=0.001' en ('agent.lr', 0.001) usando el parser de YAML."""
    key, val = s.split("=", 1)
    return key, yaml.safe_load(val)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
