"""Genera las figuras y tablas obligatorias a partir de los resultados en crudo (JSON).

    python scripts/make_figures.py

Salida en figures/: learning_curves.pdf, sweep.pdf, extras.pdf, results_table.csv y
results_table.tex (lista para \\input en la memoria).
"""
import glob
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import RESULTS, ROOT  # noqa: E402
from hdqn.utils import load_json  # noqa: E402

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

NAMES = {"dqn": "DQN", "double_dqn": "Double DQN", "dueling_dqn": "Dueling DQN",
         "dqn_shaping": "DQN + reward shaping", "dqn_no_target": "DQN sin red objetivo",
         "dqn_no_replay": "DQN sin memoria de repetición",
         "random": "Aleatorio", "rule": "Regla"}
COLORS = {"dqn": "#2a6fdb", "double_dqn": "#e07a1f", "dueling_dqn": "#2e9e5b",
          "dqn_shaping": "#8e44ad", "dqn_no_target": "#c0392b", "dqn_no_replay": "#7f8c8d",
          "random": "#555555", "rule": "#b5651d"}


def load_group(folder):
    """Devuelve {nombre_método: [resultado_semilla0, resultado_semilla1, ...]}"""
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RESULTS, folder, "*.json"))):
        name = re.sub(r"_seed\d+\.json$", "", os.path.basename(f))
        groups[name].append(load_json(f))
    return groups


def curve(runs, key):
    steps = [e["step"] for e in runs[0]["eval_curve"]]
    vals = np.array([[e[key] for e in r["eval_curve"]] for r in runs])
    return np.array(steps), vals.mean(0), vals.std(0)


def plot_curves(ax_ret, ax_suc, groups, baselines, title_suffix=""):
    for name, runs in groups.items():
        s, m, sd = curve(runs, "return_mean")
        lab = f"{NAMES.get(name, name)} ({len(runs)} semillas)"
        ax_ret.plot(s, m, color=COLORS.get(name), label=lab)
        ax_ret.fill_between(s, m - sd, m + sd, color=COLORS.get(name), alpha=0.2)
        s, m, sd = curve(runs, "success_rate")
        ax_suc.plot(s, 100 * m, color=COLORS.get(name), label=lab)
        ax_suc.fill_between(s, 100 * (m - sd), 100 * (m + sd), color=COLORS.get(name), alpha=0.2)
    for name, runs in baselines.items():
        ret = np.mean([r["final_eval"]["return_mean"] for r in runs])
        suc = np.mean([r["final_eval"]["success_rate"] for r in runs])
        lab = f"{NAMES[name]} ({len(runs)} semillas)"
        ax_ret.axhline(ret, ls="--", color=COLORS[name], label=lab)
        ax_suc.axhline(100 * suc, ls="--", color=COLORS[name], label=lab)
    ax_ret.set(xlabel="Pasos de entorno", ylabel="Retorno de evaluación voraz (media ± d.t.)",
               title="Retorno" + title_suffix)
    ax_suc.set(xlabel="Pasos de entorno", ylabel="Episodios sin choque (%)",
               title="Tasa de éxito" + title_suffix, ylim=(-5, 105))
    ax_ret.legend(fontsize=7)


main = load_group("main")
base = load_group("baselines")
extras = load_group("extras")
sweep = load_group("sweep")

# ---------- Figura 1: curvas de aprendizaje (métodos + baseline en el mismo plot) ----------
if main:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    plot_curves(a, b, main, base)
    fig.savefig(os.path.join(FIG, "learning_curves.pdf"))
    fig.savefig(os.path.join(FIG, "learning_curves.png"))
    plt.close(fig)

    # Curva con el retorno de los episodios de ENTRENAMIENTO (con exploración), por bloques
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    bins = np.arange(0, main[next(iter(main))][0]["config"]["train"]["total_steps"] + 1, 1000)
    for name, runs in main.items():
        per_seed = []
        for r in runs:
            st = np.array([e["step"] for e in r["train_episodes"]])
            rt = np.array([e["return"] for e in r["train_episodes"]])
            idx = np.digitize(st, bins)
            per_seed.append([rt[idx == i].mean() if np.any(idx == i) else np.nan
                             for i in range(1, len(bins))])
        per_seed = np.array(per_seed)
        m, sd = np.nanmean(per_seed, 0), np.nanstd(per_seed, 0)
        ax.plot(bins[1:], m, color=COLORS.get(name), label=f"{NAMES.get(name, name)} ({len(runs)} sem.)")
        ax.fill_between(bins[1:], m - sd, m + sd, color=COLORS.get(name), alpha=0.2)
    ax.set(xlabel="Pasos de entorno", ylabel="Retorno por episodio (bloques de 1000 pasos)",
           title="Retorno durante el entrenamiento (ε-greedy)")
    ax.legend(fontsize=7)
    fig.savefig(os.path.join(FIG, "train_returns.pdf"))
    plt.close(fig)

# ---------- Figura 2: barrido de hiperparámetros ----------
if sweep:
    by_param = defaultdict(list)
    for name, runs in sweep.items():
        p = runs[0]["config"]["sweep"]
        rets = [r["final_eval"]["return_mean"] for r in runs]
        sucs = [r["final_eval"]["success_rate"] for r in runs]
        by_param[p["param"]].append((p["value"], np.mean(rets), np.std(rets),
                                     np.mean(sucs), len(runs)))
    labels = {"agent.lr": "Tasa de aprendizaje α", "agent.target_update": "Actualización de la red objetivo C (updates)",
              "agent.gamma": "Factor de descuento γ", "agent.buffer_size": "Tamaño de la memoria"}
    fig, axes = plt.subplots(1, len(by_param), figsize=(3.3 * len(by_param), 3.0), squeeze=False)
    for ax, (param, rows) in zip(axes[0], sorted(by_param.items())):
        rows.sort()
        x = np.array([r[0] for r in rows])
        m = np.array([r[1] for r in rows])
        sd = np.array([r[2] for r in rows])
        ax.errorbar(x, m, yerr=sd, marker="o", capsize=3, color="#2a6fdb", label="Retorno")
        ax.set(xlabel=labels.get(param, param), ylabel="Retorno final voraz (media ± d.t.)")
        if param in ("agent.lr", "agent.target_update"):
            ax.set_xscale("log")
        ax2 = ax.twinx()
        ax2.plot(x, 100 * np.array([r[3] for r in rows]), "s--", color="#e07a1f", label="% sin choque")
        ax2.set_ylabel("Episodios sin choque (%)")
        ax2.set_ylim(-5, 105)
        ax2.grid(False)
        ax.set_title(f"DQN, {rows[0][4]} semillas por valor")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "sweep.pdf"))
    fig.savefig(os.path.join(FIG, "sweep.png"))
    plt.close(fig)

# ---------- Figura 3: ampliaciones (shaping y ablation) frente a DQN ----------
if extras and "dqn" in main:
    seeds_extra = {r["seed"] for runs in extras.values() for r in runs}
    groups = {"dqn": [r for r in main["dqn"] if r["seed"] in seeds_extra], **extras}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    plot_curves(a, b, groups, {})
    fig.savefig(os.path.join(FIG, "extras.pdf"))
    plt.close(fig)

# ---------- Tabla final con todas las métricas ----------
rows = []


def summarize(name, runs, trained=True):
    f = [r["final_eval"] for r in runs]
    row = {
        "Método": NAMES.get(name, name),
        "Semillas": len(runs),
        "Retorno": np.mean([x["return_mean"] for x in f]),
        "Retorno_dt": np.std([x["return_mean"] for x in f]),
        "Sin choque (%)": 100 * np.mean([x["success_rate"] for x in f]),
        "Sin choque_dt": 100 * np.std([x["success_rate"] for x in f]),
        "Velocidad (m/s)": np.mean([x["speed_mean"] for x in f]),
    }
    if trained:
        st = [r["steps_to_threshold"] for r in runs]
        ok = [s for s in st if s is not None]
        row["Pasos hasta umbral"] = f"{np.mean(ok):.0f} ({len(ok)}/{len(st)})" if ok else f"— (0/{len(st)})"
        row["Tiempo (min)"] = np.mean([r["train_time_s"] for r in runs]) / 60
    else:
        row["Pasos hasta umbral"] = "—"
        row["Tiempo (min)"] = 0.0
    return row


for name in ["random", "rule"]:
    if name in base:
        rows.append(summarize(name, base[name], trained=False))
for name in ["dqn", "double_dqn", "dueling_dqn"]:
    if name in main:
        rows.append(summarize(name, main[name]))
for name in ["dqn_shaping", "dqn_no_target", "dqn_no_replay"]:
    if name in extras:
        rows.append(summarize(name, extras[name]))

if rows:
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(FIG, "results_table.csv"), index=False)
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Método & Retorno & Sin choque (\%) & Vel. (m/s) & Pasos hasta umbral & Tiempo (min) \\",
             r"\midrule"]
    for r in rows:
        lines.append(f"{r['Método']} ({r['Semillas']}) & {r['Retorno']:.2f} $\\pm$ {r['Retorno_dt']:.2f} & "
                     f"{r['Sin choque (%)']:.0f} $\\pm$ {r['Sin choque_dt']:.0f} & {r['Velocidad (m/s)']:.1f} & "
                     f"{r['Pasos hasta umbral']} & {r['Tiempo (min)']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(FIG, "results_table.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(df.to_string(index=False))
print("Figuras guardadas en", FIG)
