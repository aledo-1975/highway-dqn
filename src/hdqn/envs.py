"""
envs.py — Creación del entorno (la autopista) y reward shaping.

QUÉ HACE ESTE FICHERO
    Prepara el "mundo" en el que aprende el agente. Tiene tres piezas:
      1. make_env            -> crea la autopista según la configuración del YAML.
      2. SafeDistanceShaping -> wrapper opcional que penaliza ir pegado al de delante.
      3. flatten_obs         -> convierte lo que ve el coche (matriz 5x5) en un
                                vector de 25 números para la red neuronal.

LA AUTOPISTA NO SE PROGRAMA AQUÍ
    La proporciona la librería HighwayEnv (coches, carriles, tráfico, choques y
    recompensa). Nosotros solo la creamos, la configuramos y, si hace falta, le
    añadimos nuestra regla extra.

CÓMO SE HABLA CON UN ENTORNO (interfaz estándar de Gymnasium)
    obs, info = env.reset()
        Empieza un episodio nuevo y devuelve la primera observación.
    obs, reward, terminated, truncated, info = env.step(accion)
        Ejecuta una acción, avanza un paso (1 segundo) y devuelve:
          - obs        : lo que ve el coche ahora (matriz 5x5).
          - reward     : recompensa de este paso, entre 0 y 1.
          - terminated : True si el episodio acaba DE VERDAD (el coche ha chocado).
                         Tras un choque no hay futuro: su valor futuro es 0.
          - truncated  : True si el episodio se CORTA por tiempo (30 s). El coche
                         podría seguir conduciendo; cortamos solo por poner un límite.
          - info       : diccionario con datos extra (velocidad, si chocó...).
                         Es para nosotros (análisis), el agente no lo usa para decidir.
"""

# ---------------------------------------------------------------------------
# IMPORTAMOS LIBRERIAS
# ---------------------------------------------------------------------------

# Gymnasium: librería estándar de aprendizaje por refuerzo. Define CÓMO es un
# entorno (gym.make para crearlo; reset y step para usarlo) y nos da gym.Wrapper,
# la clase base para envolver entornos.
import gymnasium as gym

# HighwayEnv: la librería que contiene la autopista programada. No la usamos
# directamente en este fichero, pero al importarla se REGISTRA el entorno
# "highway-fast-v0" en Gymnasium; sin esta línea, gym.make no lo encontraría.
# "noqa: F401" avisa a los revisores automáticos de código de que el import
# parece no usarse, pero es intencionado.
import highway_env  # noqa: F401

# NumPy: librería para trabajar con vectores y matrices de números. Aquí la
# usamos para aplanar la observación 5x5 en flatten_obs. 
import numpy as np


# ---------------------------------------------------------------------------
# 1. REWARD SHAPING (ampliación del trabajo)
# ---------------------------------------------------------------------------

class SafeDistanceShaping(gym.Wrapper):
    """
    Wrapper que penaliza circular demasiado cerca del coche de delante.

    QUÉ ES UN WRAPPER
        Un intermediario que se pone entre el programa y el entorno. Deja pasar
        todo igual excepto lo que queramos cambiar (aquí, la recompensa). Así
        modificamos el comportamiento SIN tocar el código de HighwayEnv, que
        no es nuestro. Para el resto del programa se usa exactamente igual que
        el entorno original (reset, step...): no nota que hay un intermediario.


    POR QUÉ HEREDA DE gym.Wrapper
        Lo que va entre paréntesis en la línea "class" NO es un argumento: es
        HERENCIA. gym.Wrapper es una clase de Gymnasium que guarda un entorno
        dentro (en self.env) y le reenvía todas las órdenes sin cambiar nada.
        Al heredar de ella obtenemos todo eso gratis (por ejemplo, reset) y
        solo reescribimos lo que nos interesa cambiar: el método step.

    FÓRMULA DE LA PENALIZACIÓN (en cada paso)
        r' = r - beta * max(0, (d_safe - d) / d_safe)

        d      = distancia en metros al coche de delante en nuestro carril.
        d_safe = distancia de seguridad (20 m por defecto).
        beta   = penalización máxima (0.2 por defecto).

        Es lineal: 0 si d >= 20 m, y crece hasta beta cuando d -> 0.
            d = 20 m -> penalización 0
            d = 15 m -> 0.2 * 5/20  = 0.05
            d = 10 m -> 0.2 * 10/20 = 0.10
            d =  0 m -> 0.2

    IMPORTANTE: el wrapper NO controla el coche (no frena ni le impide nada).
    Solo cambia la recompensa. Es el agente quien, al aprender, descubre que
    pegarse da menos puntos y decide por sí mismo mantener la distancia.

    POR QUÉ beta = 0.2 Y NO MÁS
        La recompensa normal por paso está entre 0 y 1. Una penalización
        pequeña (máx. 0.2) orienta al agente sin dominar la recompensa original
        (ir rápido y no chocar). Si fuera muy grande, el agente podría aprender
        a ir siempre lento y lejos de todos.

    LIMITACIÓN
        Esta regla cambia cómo se dan los puntos, y eso puede cambiar cuál es
        la mejor forma de conducir (la política óptima). Por ejemplo, sin
        shaping a veces conviene acercarse un momento al de delante para
        adelantarlo; con shaping eso resta puntos, así que el agente podría
        aprender a no adelantar nunca. Es decir, el agente aprende un problema
        algo distinto del original.
        Por eso, al evaluar, puntuamos SIEMPRE con la recompensa original del
        entorno (guardada en info["original_reward"]): así todos los métodos
        se comparan con las mismas reglas.
        (Existe un tipo de shaping, el "basado en potencial" de Ng et al.,
        1999, que garantiza no cambiar la mejor política; el nuestro no es de
        ese tipo.)
    """

    def __init__(self, env: gym.Env, d_safe: float = 20.0, beta: float = 0.2):
        """
        Se ejecuta UNA vez, al crear el wrapper. Prepara el objeto; NO crea la
        autopista (esa ya existe y nos la pasan en 'env').

        Parámetros:
            self   : el propio objeto que se está creando 
            env    : la autopista ya creada que vamos a envolver.
            d_safe : distancia de seguridad en metros. ": float" indica que es
                     un número decimal; "= 20.0" es el valor por defecto si no
                     se indica otro.
            beta   : penalización máxima por paso (cuando la distancia es 0).

        Ejemplo de uso:
            autopista = gym.make("highway-fast-v0")
            env = SafeDistanceShaping(autopista, 20.0, 0.2)
        """
        # super() = la clase de la que heredamos (gym.Wrapper). Ejecutamos su
        # __init__, que guarda la autopista original en self.env. A partir de
        # aquí el wrapper "lleva dentro" la autopista.
        super().__init__(env)

        # Guardamos los parámetros en el objeto (self.) para poder usarlos
        # después en step. Los parámetros de __init__ desaparecen al terminar
        # la función; lo guardado en self permanece mientras exista el objeto.
        self.d_safe = d_safe
        self.beta = beta

    def step(self, action):
        """
        SUSTITUYE al step del entorno original. Se ejecuta en CADA paso del
        entrenamiento, cada vez que el agente hace una acción.

        Parámetro:
            action : número de la acción elegida por el agente (0 a 4):
                     0 = carril izquierdo, 1 = mantener (IDLE),
                     2 = carril derecho, 3 = acelerar, 4 = frenar.

        Devuelve las MISMAS cinco cosas que el step normal de Gymnasium
        (obs, reward, terminated, truncated, info), pero con la recompensa ya
        penalizada. Así el resto del código no tiene que cambiar nada.
        """
        # --- 1) Paso normal en la autopista real ---------------------------
        # self.env es la autopista original guardada por super().__init__.
        # Hacemos exactamente lo que haría el entorno sin wrapper.
        obs, reward, terminated, truncated, info = self.env.step(action)

        #cogemos el coche para calcular la distancia con el de delante 
        mi_coche = self.env.unwrapped.vehicle

        # neighbour_vehicles(mi_coche) devuelve dos vehículos de NUESTRO carril:
        # (el de delante, el de detrás). Si no hay ninguno, devuelve None.
        # El de detrás no nos interesa: lo asignamos a "_", que en Python es
        # la convención para "este valor lo descarto".
        front, _ = self.env.unwrapped.road.neighbour_vehicles(mi_coche)

        # Por defecto no hay penalización.
        penalizacion = 0.0

        # None significa "no hay nada": solo calculamos si hay coche delante.
        if front is not None:
            # Distancia longitudinal (a lo largo de la carretera) en metros.
            d = mi_coche.lane_distance_to(front)

            # Solo penalizamos si está DELANTE (d >= 0) y más cerca que d_safe.
            if 0 <= d < self.d_safe:
                # Penalización lineal: 0 en d_safe y beta cuando d = 0.
                penalizacion = self.beta * (self.d_safe - d) / self.d_safe

        # --- 3) Guardar información y devolver -------------------------------
        # Apuntamos en info la penalización (para analizar) y la recompensa
        # ORIGINAL. La original es clave: evaluation.py la usa para puntuar a
        # todos los métodos con la misma recompensa. Si no, el agente con
        # shaping jugaría con otras reglas y la comparación no sería justa.
        info["shaping_penalty"] = penalizacion
        info["original_reward"] = reward

        # Devolvemos lo mismo que el entorno normal, pero con la recompensa
        # penalizada. Es la recompensa con la que APRENDE el agente.
        return obs, reward - penalizacion, terminated, truncated, info


# ---------------------------------------------------------------------------
# 2. CREACIÓN DEL ENTORNO
# ---------------------------------------------------------------------------

def make_env(env_cfg: dict, shaping_cfg: dict | None = None, render_mode=None) -> gym.Env:
    """
    "Fábrica" de autopistas: la llaman train.py, run_baselines.py y
    record_video.py cada vez que necesitan un entorno.

    Parámetros:
        env_cfg     : sección "env" del YAML, es un dict  
        shaping_cfg : sección "shaping" del YAML "dict | None = None" significa que puede ser un
                      diccionario o nada, y que por defecto es nada.
        render_mode : "rgb_array" para dibujar la escena (solo al grabar el
                      vídeo). None durante el entrenamiento: no dibujar es
                      mucho más rápido.

    Devuelve:
        El entorno listo para usar con reset() y step().

    POR QUÉ LA CONFIGURACIÓN VIENE DEL YAML
        Para no escribir valores a mano en el código: así se pueden lanzar
        experimentos distintos (con o sin shaping) con el mismo código, y cada
        resultado guarda la configuración exacta que lo produjo
        (reproducibilidad, como exige la guía).
    """
    # Creamos la autopista: le pedimos a Gymnasium el entorno cuyo nombre está
    # en el YAML ("highway-fast-v0") y le indicamos si hay que dibujarlo
    # (solo al grabar el vídeo) o no (durante el entrenamiento, más rápido).
    # La autopista creada se guarda en "env".
    env = gym.make(env_cfg["id"], render_mode=render_mode)

    # Cambios a la autopista pedidos en el YAML (p. ej. menos coches). Si no hay, queda vacío.
    overrides = env_cfg.get("config", {}) or {}

    # Si hay cambios, se aplican; si no, se usa la autopista tal cual viene.
    if overrides:
        env.unwrapped.configure(overrides)

    #Estas líneas activan la regla de distancia de seguridad solo en el experimento de reward shaping.""
    #Así, con el mismo código, podemos comparar el coche que aprende con la regla y el que aprende sin ella."
    if shaping_cfg and shaping_cfg.get("enabled", False):
        # Envolvemos la autopista: a partir de aquí, "env" es la autopista con
        # nuestra regla extra incluida.
        env = SafeDistanceShaping(env, shaping_cfg["d_safe"], shaping_cfg["beta"])

    return env


# ---------------------------------------------------------------------------
# 3. ADAPTAR LA OBSERVACIÓN A LA RED NEURONAL
# ---------------------------------------------------------------------------

def flatten_obs(obs) -> np.ndarray:
    """
    Convierte la observación Kinematics (matriz 5x5) en un vector de 25 valores.

    QUÉ CONTIENE LA OBSERVACIÓN
        5 filas = 5 vehículos:
            fila 0     -> nuestro coche.
            filas 1..4 -> los 4 vehículos más cercanos.
        5 columnas = (presencia, x, y, vx, vy):
            presencia -> 1 si hay vehículo en esa fila, 0 si no.
            x, y      -> posición longitudinal y lateral.
            vx, vy    -> velocidad longitudinal y lateral.
        Para los otros coches, posición y velocidad son RELATIVAS a nosotros
        (x > 0: está delante; y = 0: está en nuestro carril).
        Los valores están NORMALIZADOS (aprox. entre -1 y 1): x / 200 m, # la normalizacion la hace  la libreria highway_env, no nosotros
        y / 12 m, v / 80 m/s. Un carril mide 4 m, es decir, 0.33 normalizado.
        Se normaliza porque las redes neuronales aprenden mejor con números de
        escala parecida.

       POR QUÉ APLANAR
        Aplanamos porque la red es un MLP (perceptrón multicapa: una red de
        capas de neuronas en la que cada neurona está conectada con todas las
        de la capa siguiente; cada neurona multiplica sus entradas por unos
        pesos, las suma y aplica ReLU, que convierte los negativos en 0).
        Un MLP recibe un vector y no una tabla. No se pierde información: son
        los mismos 25 números en el mismo orden, y la red aprende qué
        significa cada posición. Usamos un MLP porque la observación es
        pequeña y no es una imagen; una red convolucional no aportaría nada.

    POR QUÉ float32
        Es el tipo de número decimal que usa PyTorch por defecto. Usar el mismo
        tipo evita conversiones y errores al pasar los datos a la red.

    POR QUÉ ES MÁS O MENOS MARKOV 
        Incluye posiciones Y velocidades, que es lo necesario para predecir el
        siguiente paso. Pero solo ve 4 coches y no las intenciones de los
        demás, así que en realidad es parcialmente observable.
    """
    return np.asarray(obs, dtype=np.float32).reshape(-1)