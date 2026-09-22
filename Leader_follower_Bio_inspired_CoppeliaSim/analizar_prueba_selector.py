"""
@file analizar_prueba_selector.py
@brief Reads a simulation log and checks the formations the swarm actually adopted.

Why this exists
---------------
The confusion matrices say how the Formation Selector behaves on a grid of points
sampled from the floor plan. A simulation is a different question: the swarm only
visits the places its route crosses, the controller confirms a new formation only
after it has been proposed several steps in a row, and the position it evaluates
is a robot moving through the scene, not a grid node. This reads what happened in
one run and puts it next to what the geometry says should have happened.

For every control step logged it compares three things at the leader position:

    adoptada   the formation the log reports the swarm was holding
    red        what the trained network answers for the descriptors there
    regla      the label the dataset rule gives for the same place

'red' against 'regla' is the selector's accuracy along the route. 'adoptada'
against 'red' is how much the hysteresis delays it. The log prints the leader,
while the selector evaluates the central robot, so a disagreement right at the
edge of a corridor is expected and says nothing wrong about either.

Usage:
    python analizar_prueba_selector.py logs_prueba_selector/V3_factory1_rep91.log
    python analizar_prueba_selector.py <log> scenario_test_factory_6

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

import Libraries.Espacio_Libre as EL
import Libraries.Swarm_controller_coppeliasim as SW
import construir_datos_selector as C


PATRON = re.compile(
    r"\[etapa (\d+)/(\d+)\]\s+paso\s+(\d+)/(\d+).*?formacion=(\S+)\s+"
    r"lider=\(\s*([-\d.]+),\s*([-\d.]+)\).*?e_form=([-\d.]+)")

NOMBRES = {"n-gone": "n-gone", "n-gon": "n-gone", "Line_x": "Line_x",
           "Line_y": "Line_y"}


def leer_log(ruta):
    """Every control step the log reports, in order."""

    pasos = []

    with open(ruta, encoding="utf-8", errors="ignore") as fh:

        for linea in fh:

            m = PATRON.search(linea)

            if not m:
                continue

            pasos.append({
                "etapa": int(m.group(1)),
                "paso": int(m.group(3)),
                "formacion": NOMBRES.get(m.group(5), m.group(5)),
                "x": float(m.group(6)),
                "y": float(m.group(7)),
                "error": float(m.group(8)),
            })

    return pasos


def red_en(pesos, controlador, escena, x, y):
    """What the deployed selector answers at a point."""

    controlador.ultimos_descriptores = None

    return C.FORMACIONES[controlador.Formation_controller(pesos, escena, x, y)]


def regla_en(rectangulos, x, y):
    """Label the dataset rule gives at a point, or None where nothing fits."""

    if EL.punto_ocupado(x, y, rectangulos, C.DIAMETRO_ROBOT_M / 2.0):
        return None

    _a, vx, vy = EL.descriptores(x, y, rectangulos)

    adm = C.admisibles(vx, vy)

    return adm[0] if adm else None


if __name__ == "__main__":

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)

    ruta = sys.argv[1]
    escena = sys.argv[2] if len(sys.argv) > 2 else "scenario_test_factory_1"

    pasos = leer_log(ruta)

    if not pasos:
        raise SystemExit("El log no contiene pasos de control: %s" % ruta)

    rectangulos = EL.rectangulos_de_escena(escena)
    pesos = SW.pesos_del_selector("PSO")
    controlador = SW.Swarm_Controller()

    for p in pasos:
        p["red"] = red_en(pesos, controlador, escena, p["x"], p["y"])
        p["regla"] = regla_en(rectangulos, p["x"], p["y"])

    print("=" * 70)
    print("%s   (%s)" % (os.path.basename(ruta), escena))
    print("=" * 70)
    print("pasos de control registrados: %d" % len(pasos))
    print()

    ### Per stage ###

    por_etapa = defaultdict(list)

    for p in pasos:
        por_etapa[p["etapa"]].append(p)

    print("%-6s %6s %8s  %-32s %s" % ("etapa", "pasos", "cambios",
                                      "formaciones adoptadas", "error medio"))

    for etapa in sorted(por_etapa):

        lista = por_etapa[etapa]

        cambios = sum(1 for a, b in zip(lista, lista[1:])
                      if a["formacion"] != b["formacion"])

        reparto = Counter(p["formacion"] for p in lista)

        print("%-6d %6d %8d  %-32s %.3f m"
              % (etapa, len(lista), cambios,
                 ", ".join("%s %d" % (f, reparto[f]) for f in C.FORMACIONES
                           if reparto[f]),
                 float(np.mean([p["error"] for p in lista]))))

    print()

    ### Every change of formation, with where it happened ###

    print("CAMBIOS DE FORMACION")

    hubo = False

    for a, b in zip(pasos, pasos[1:]):

        if a["formacion"] != b["formacion"]:

            hubo = True

            print("   etapa %d paso %3d   %-7s -> %-7s   lider (%.2f, %.2f)"
                  "   regla ahi: %s"
                  % (b["etapa"], b["paso"], a["formacion"], b["formacion"],
                     b["x"], b["y"], b["regla"]))

    if not hubo:
        print("   ninguno: el enjambre mantuvo la misma formacion toda la corrida")

    print()

    ### Agreement ###

    con_regla = [p for p in pasos if p["regla"] is not None]

    if con_regla:

        red_ok = sum(1 for p in con_regla if p["red"] == p["regla"])
        adop_ok = sum(1 for p in con_regla if p["formacion"] == p["regla"])

        print("ACUERDO EN LA POSICION DEL LIDER (%d pasos con etiqueta)"
              % len(con_regla))
        print("   red      == regla : %d  (%.1f %%)"
              % (red_ok, 100.0 * red_ok / len(con_regla)))
        print("   adoptada == regla : %d  (%.1f %%)"
              % (adop_ok, 100.0 * adop_ok / len(con_regla)))

    adop_red = sum(1 for p in pasos if p["formacion"] == p["red"])

    print("   adoptada == red   : %d  (%.1f %%)   <- lo que retrasa la histeresis"
          % (adop_red, 100.0 * adop_red / len(pasos)))

    print()

    ### Error by formation held ###

    print("ERROR DE FORMACION SEGUN LA FORMACION ADOPTADA")

    for f in C.FORMACIONES:

        errores = [p["error"] for p in pasos if p["formacion"] == f]

        if errores:
            print("   %-7s %4d pasos   media %.3f m   mediana %.3f m"
                  % (f, len(errores), float(np.mean(errores)),
                     float(np.median(errores))))
