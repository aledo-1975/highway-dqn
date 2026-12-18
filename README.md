# Conducción en autopista con DQN, Double DQN y Dueling DQN

Trabajo de **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).
Autor: **Samuel Aledo Seva**.

Un coche aprende a circular rápido por una autopista de 3 carriles sin chocar, en el entorno
[`highway-fast-v0`](https://github.com/Farama-Foundation/HighwayEnv) (ecosistema Farama, interfaz
`reset()/step()` de Gymnasium). Se comparan dos métodos programados desde cero en PyTorch
(**DQN** y **Double DQN**), una tercera variante (**Dueling DQN**), un agente aleatorio y una regla
sencilla. Sin Stable-Baselines3.

## Estructura

```
configs/            Configuración de cada experimento (YAML). Nada de hiperparámetros escritos a mano en el código.
  base.yaml           valores comunes (entorno, red, hiperparámetros, presupuesto)
  dqn.yaml, double_dqn.yaml, dueling_dqn.yaml
  dqn_shaping.yaml    ampliación: reward shaping (distancia de seguridad)
  ablation_*.yaml     ampliación: DQN sin red objetivo / sin memoria de repetición
  sweep_base.yaml     punto de partida del barrido (valores iniciales, antes de elegir)
  experiments.yaml    semillas, métodos y valores del barrido
src/hdqn/           Código del proyecto
  envs.py             creación del entorno y wrapper de reward shaping
  networks.py         red Q (MLP) y red Dueling
  replay.py           memoria de repetición
  dqn.py              agente DQN / Double DQN / Dueling DQN
  baselines.py        agente aleatorio y regla
  evaluation.py       evaluación voraz (ε = 0) separada del entrenamiento
  train.py            bucle de entrenamiento
scripts/            Puntos de entrada (ver abajo)
results/            Resultados en crudo (JSON) de todas las ejecuciones
figures/            Figuras y tablas generadas a partir de results/
models/             Pesos de las redes entrenadas (comparación principal)
memoria/            Fuente LaTeX de la memoria
```

## Instalación

Probado con Python 3.13 en Linux, solo CPU.

```bash
git clone https://github.com/aledo-1975/highway-dqn.git
cd highway-dqn
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No hace falta GPU: la observación es un vector de 25 números y la red es pequeña. Lo que más
tiempo consume es la simulación del tráfico.

## Reproducir los experimentos

Todo de una vez (`6` = número de procesos en paralelo; usa núcleos − 2). `run_all.sh` es para Linux, macOS o Git Bash; en Windows (PowerShell) ejecuta los comandos del paso a paso:

```bash
bash run_all.sh 6
```

O paso a paso, en este orden:

```bash
python scripts/run_baselines.py              # 1. aleatorio y regla, 5 semillas
python scripts/sweep.py --workers 6          # 2. barrido sobre DQN: lr, frecuencia red objetivo, gamma (5 valores x 3 semillas)
python scripts/make_figures.py               #    -> mirar figures/sweep.pdf y poner los mejores valores en configs/base.yaml
python scripts/run_main.py --workers 6       # 3. DQN, Double DQN, Dueling (5 semillas) + ampliaciones (3 semillas)
python scripts/make_figures.py               # 4. figuras y tabla final en figures/
```

Los hiperparámetros de la comparación principal son los que salen del barrido (paso 2), no
elegidos a ojo: α = 0,003, C = 10 y γ = 0,8, ya escritos en `configs/base.yaml`. El barrido parte
siempre de `configs/sweep_base.yaml`, así que se reproduce igual aunque `base.yaml` ya tenga los valores elegidos. Los tres métodos usan exactamente los mismos.

Los scripts se pueden interrumpir y relanzar: las ejecuciones cuyo JSON ya existe se saltan.

Una sola ejecución, cambiando cualquier valor del YAML desde la línea de comandos:

```bash
python scripts/train.py --config configs/double_dqn.yaml --seed 0
python scripts/train.py --config configs/dqn.yaml --seed 0 --set agent.lr=0.001
```

Vídeo del agente entrenado (para la exposición):

```bash
python scripts/record_video.py --config configs/double_dqn.yaml --model models/double_dqn_seed0.pt
# Vista 3D en tercera persona dibujada a partir del estado real del simulador (conduce la red entrenada)
python scripts/tesla_view.py --config configs/double_dqn.yaml --model models/double_dqn_seed0.pt --out video.mp4 --still foto.png
```

### Coste

Cada ejecución de 20 000 pasos tarda unos 10 minutos en un núcleo de CPU (incluida la evaluación
periódica). En total son 69 ejecuciones (15 principales + 9 ampliaciones + 45 del barrido), unas
2 horas con 6 procesos en paralelo. Hardware usado: CPU Intel Xeon a 2,3 GHz, 4 núcleos, 15 GB de RAM, sin GPU, con 4 procesos en paralelo (unos 8,5 min por ejecución y unas 3 horas en total).

## Reproducibilidad

- Semillas fijadas en Python, NumPy, PyTorch, el entorno (`reset(seed=...)`) y el espacio de acciones.
- Las semillas de evaluación (`10000 + 1000·semilla`) son distintas de las de entrenamiento.
- Cada JSON de `results/` guarda la configuración completa con la que se generó.
- Criterio de parada fijado de antemano: presupuesto de 20 000 pasos de entorno.

## Referencias

- Mnih et al. (2015). *Human-level control through deep reinforcement learning*. Nature 518.
- van Hasselt, Guez y Silver (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI.
- Wang et al. (2016). *Dueling Network Architectures for Deep Reinforcement Learning*. ICML.
- Leurent (2018). *An Environment for Autonomous Driving Decision-Making*. GitHub: HighwayEnv.

## Uso de IA

Ver la sección correspondiente de la memoria.
