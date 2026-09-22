"""
@file verificar_equivalencia_n_robots.py
@brief Proves that generalising the controller to N robots leaves N = 3 unchanged.

Why this exists
---------------
The closed campaigns of scenes 1, 6 and 9 were run with three robots. Extending the
controller to four robots for the adaptability experiments touches the code that
produced them, so every offline-computable piece of the 3-robot controller is
captured BEFORE the change and compared AFTER it, value by value, with fixed seeds.

Captured with three robots:
    offsets        Metricas_Formacion.offsets_formacion
    objetivos      Swarm_controller_coppeliasim.objetivos_de_formacion
    signos         Swarm_controller_coppeliasim.signos_por_sentido
    selector       Swarm_Controller.red_selector over the three datasets
    formacion      Swarm_Controller.formacion_en_punto
    evasion        EVA_robot.rumbo_con_evasion
    meta_fuera     EVA_robot.meta_fuera_de_obstaculos
    inspeccion     select_scene_class.select_inspection_values
    reagrupamiento Swarm_Controller.planificar_reagrupamiento

Usage:
    python verificar_equivalencia_n_robots.py capture reference.json
    python verificar_equivalencia_n_robots.py compare reference.json

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import io
import json
import os
import random
import sys

import numpy as np

CARPETA = os.path.dirname(os.path.abspath(__file__))
os.chdir(CARPETA)
sys.path.insert(0, CARPETA)

import construir_datos_selector as CDS                  # noqa: E402
import Libraries.Espacio_Libre as EL                    # noqa: E402
import Libraries.EVA_Class_bioinspired as EVA           # noqa: E402
import Libraries.Metricas_Formacion as MF               # noqa: E402
import Libraries.Scenery as SC                          # noqa: E402
import Libraries.Swarm_controller_coppeliasim as SWP    # noqa: E402

SEMILLA = 20260917
N = 3
FORMACIONES = ["n-gone", "Line_x", "Line_y"]
SIGNOS = [1, -1, (1, 1), (1, -1), (-1, 1), (-1, -1)]
ESCENAS = ["scenario_test_factory_1", "scenario_test_factory_9", "scenario_test_factory_6"]


def exacto(v):
    """JSON-safe copy that keeps every float bit-exact through repr."""

    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (np.floating,)):
        return repr(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return [exacto(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [exacto(x) for x in v]
    if isinstance(v, dict):
        return {str(k): exacto(x) for k, x in v.items()}
    return v


def seccion(nombre, funcion, captura):
    try:
        captura[nombre] = exacto(funcion())
    except Exception as e:  # noqa: BLE001
        captura[nombre] = "ERROR %s: %s" % (type(e).__name__, e)
    print("  %-15s %s" % (nombre, "error" if isinstance(captura[nombre], str) else "ok"), flush=True)


def punto_libre(rng, rect, margen=0.15):
    while True:
        x, y = rng.uniform(0.3, 10.2), rng.uniform(0.6, 10.2)
        if not EL.punto_ocupado(x, y, rect, margen):
            return x, y


def c_offsets():
    return [[f, str(s), MF.offsets_formacion(f, N, s)] for f in FORMACIONES for s in SIGNOS]


def c_objetivos():
    rng = random.Random(SEMILLA)
    salida = []
    for _ in range(150):
        xs = [rng.uniform(0, 10) for _ in range(N)]
        ys = [rng.uniform(0, 10) for _ in range(N)]
        f = rng.choice(FORMACIONES)
        s = rng.choice(SIGNOS)
        ox, oy = MF.offsets_formacion(f, N, s)
        for k in range(N):
            for radio in (SWP.RADIO_ENJAMBRE_M, 1.0):
                for primero in (False, True):
                    salida.append(SWP.objetivos_de_formacion(xs, ys, k, ox, oy, radio=radio,
                                                             solo_primer_vecino=primero))
    return salida


def c_signos():
    rng = random.Random(SEMILLA + 1)
    salida = []
    for _ in range(100):
        m = rng.randint(2, 30)
        ruta = [[rng.uniform(0, 10) for _ in range(m)], [rng.uniform(0, 10) for _ in range(m)]]
        salida.append(SWP.signos_por_sentido(ruta, rng.choice(SIGNOS)))
    return salida


def c_selector():
    control = SWP.Swarm_Controller()
    pesos = SWP.pesos_del_selector("PSO")
    salida = []
    for escenas in CDS.CONJUNTOS.values():
        for fila in CDS.generar(escenas):
            salida.append(control.red_selector(pesos, fila["area"], fila["x_max"], fila["y_max"]))
    return salida


def c_formacion():
    control = SWP.Swarm_Controller()
    pesos = SWP.pesos_del_selector("PSO")
    rng = random.Random(SEMILLA + 2)
    salida = []
    for escena in ESCENAS:
        rect = EL.rectangulos_de_escena(escena)
        for _ in range(60):
            x, y = punto_libre(rng, rect)
            salida.append(control.formacion_en_punto(pesos, escena, x, y))
    return salida


def c_evasion():
    rng = random.Random(SEMILLA + 3)
    rect = EL.rectangulos_de_escena("scenario_test_factory_1")
    salida = []
    for _ in range(300):
        robot = EVA.EVA_robot()
        posiciones = [list(punto_libre(rng, rect)) for _ in range(N)]
        i = rng.randrange(N)
        objetivo = list(punto_libre(rng, rect))
        rumbo = rng.choice([None, rng.uniform(-3.14, 3.14)])
        metas = rng.choice([None, [list(punto_libre(rng, rect)) for _ in range(N)]])
        formacion = rng.choice([False, True])
        salida.append(robot.rumbo_con_evasion(i, posiciones, objetivo, rect, rumbo_actual=rumbo,
                                              metas_robots=metas, en_formacion=formacion))
    return salida


def c_meta_fuera():
    rng = random.Random(SEMILLA + 4)
    rect = EL.rectangulos_de_escena("scenario_test_factory_1")
    robot = EVA.EVA_robot()
    return [robot.meta_fuera_de_obstaculos(rng.uniform(0, 10.5), rng.uniform(0, 10.5), rect)
            for _ in range(200)]


def c_inspeccion():
    escena = SC.select_scene_class()
    salida = []
    for nombre in ESCENAS:
        for etapa in range(4):
            for n in (2, 3, 5):
                try:
                    salida.append([nombre, etapa, n, escena.select_inspection_values(nombre, etapa, [0] * n)])
                except Exception as e:  # noqa: BLE001
                    salida.append([nombre, etapa, n, "error %s" % type(e).__name__])
    return salida


def c_reagrupamiento():
    """Regrouping plans from real end-of-stage poses of a closed scene 1 run."""

    import rutas_corridas

    carpeta = rutas_corridas.ruta("20260914_223312_V2D-cg-col-obs-h3-sal-reag-ev-evf-anc-rum-et4-rep1_scene_1")
    filas = list(csv.DictReader(io.open(os.path.join(carpeta, "trayectorias.csv"), encoding="utf-8")))
    escena_obj = SC.select_scene_class()
    _, _, sqx, sqy = escena_obj.select_ends_square("scenario_test_factory_1")
    control = SWP.Swarm_Controller()
    salida = []
    for etapa in (2, 3, 4):
        previas = [f for f in filas if int(f["etapa"]) == etapa - 1]
        ultimo = {}
        for f in previas:
            ultimo[f["robot"]] = (float(f["x"]), float(f["y"]))
        x_med = [ultimo[r][0] for r in ("EVA_0", "EVA_0#0", "EVA_0#1")]
        y_med = [ultimo[r][1] for r in ("EVA_0", "EVA_0#0", "EVA_0#1")]
        form = [f for f in filas if int(f["etapa"]) == etapa and f["fase"] == "formacion"
                and f["robot"] == "EVA_0#1"][::60]
        if len(form) < 4:
            continue
        ruta = [[float(f["x_meta"]) for f in form], [float(f["y_meta"]) for f in form]]
        random.seed(SEMILLA + etapa)
        np.random.seed(SEMILLA + etapa)
        movimientos, formacion = control.planificar_reagrupamiento(
            ruta, x_med, y_med, ["n-gone", "Line_x", "Line_y"], "PSO", "PSO", "PP",
            "scenario_test_factory_1", sqx, sqy, (1, 1))
        salida.append([etapa, formacion, movimientos])
    return salida


SECCIONES = [("offsets", c_offsets), ("objetivos", c_objetivos), ("signos", c_signos),
             ("selector", c_selector), ("formacion", c_formacion), ("evasion", c_evasion),
             ("meta_fuera", c_meta_fuera), ("inspeccion", c_inspeccion),
             ("reagrupamiento", c_reagrupamiento)]


def capturar():
    captura = {}
    for nombre, funcion in SECCIONES:
        seccion(nombre, funcion, captura)
    return captura


def diferencias(a, b, ruta="", salida=None, limite=5):
    if salida is None:
        salida = []
    if len(salida) >= limite:
        return salida
    if type(a) is not type(b):
        salida.append("%s: %r != %r" % (ruta, a, b))
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            diferencias(a.get(k), b.get(k), ruta + "/" + k, salida, limite)
    elif isinstance(a, list):
        if len(a) != len(b):
            salida.append("%s: length %d != %d" % (ruta, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            diferencias(x, y, "%s[%d]" % (ruta, i), salida, limite)
    elif a != b:
        salida.append("%s: %r != %r" % (ruta, a, b))
    return salida


if __name__ == "__main__":

    if len(sys.argv) != 3 or sys.argv[1] not in ("capture", "compare"):
        print(__doc__)
        sys.exit(2)

    modo, archivo = sys.argv[1], sys.argv[2]
    print("Capturing the 3-robot behaviour (seed %d)..." % SEMILLA, flush=True)
    actual = capturar()

    if modo == "capture":
        with io.open(archivo, "w", encoding="utf-8") as fh:
            json.dump(actual, fh)
        print("Reference written to %s" % archivo)
        sys.exit(0)

    with io.open(archivo, encoding="utf-8") as fh:
        referencia = json.load(fh)

    fallos = 0
    print()
    for nombre, _ in SECCIONES:
        difs = diferencias(referencia.get(nombre), actual.get(nombre), nombre)
        n = len(referencia.get(nombre)) if isinstance(referencia.get(nombre), list) else 1
        estado = "IDENTICAL" if not difs else "DIFFERENT"
        print("  %-15s %-10s (%d entries)" % (nombre, estado, n))
        for d in difs:
            print("      " + d[:160])
        fallos += bool(difs)

    print()
    print("RESULT: %s" % ("N = 3 behaviour unchanged" if not fallos else "%d section(s) changed" % fallos))
    sys.exit(1 if fallos else 0)
