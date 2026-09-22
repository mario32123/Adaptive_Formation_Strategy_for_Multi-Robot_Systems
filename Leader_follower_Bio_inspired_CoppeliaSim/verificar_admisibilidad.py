"""
@file verificar_admisibilidad.py
@brief Checks which formations each scenario admits, point by point.

Why this exists
---------------
The Formation Selector dataset is only as good as the scenarios behind it. Two
earlier attempts failed for reasons that a sweep like this one exposes in seconds:

    - labelling by the formation the controller happened to hold produced a label
      that was not a function of the descriptors (44 % of the span pairs carried
      more than one label);

    - labelling by feasibility over the original four training layouts produced
      1 077 'n-gone' against 11 'Line_x', because every open factory floor admits
      every formation and the priority order then always picks the first.

So before generating any dataset, this sweep answers the only question that
matters: does the scenario set actually contain regions where the lines are the
only option? It prints the class balance and an ASCII map per scenario, which is
enough to see whether an aisle came out one grid row too wide.

The geometry behind the thresholds, with a neighbour spacing of 0.30 m and the
agreed clearance of two robot diameters (0.438 m):

    formation   footprint        needs vano_x   needs vano_y
    n-gone      0.60 x 0.30 m        1.038          0.738
    Line_x      0.60 x 0.00 m        1.038          0.438
    Line_y      0.00 x 0.60 m        0.438          1.038

Note that 'n-gone' is harder than 'Line_x' in y and identical in x. That is the
whole reason 'Line_x' is rare: it is selected only where the free vertical span
falls in the 0.30 m window between 0.438 and 0.738 m. A layout that wants to
teach 'Line_x' has to contain aisles inside that window.

Usage:
    python verificar_admisibilidad.py
    python verificar_admisibilidad.py scenario_test_factory_11

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import sys
from collections import Counter

import Libraries.Espacio_Libre as EL
import Libraries.Metricas_Formacion as MF


FORMACIONES = ["n-gone", "Line_x", "Line_y"]

DIAMETRO_ROBOT_M = 0.219
MARGEN_FACTIBILIDAD_M = 2 * DIAMETRO_ROBOT_M

PASO_REJILLA_M = 0.5

### Scenario set after the aisle redesign: two open layouts that teach 'n-gone' ###
### and two aisle layouts that teach the lines.                                  ###

ENTRENAMIENTO = ["scenario_test_factory_13", "scenario_test_factory_16",
                 "scenario_test_factory_17", "scenario_test_factory_14"]

PRUEBA = ["scenario_test_factory_1", "scenario_test_factory_6",
          "scenario_test_factory_8", "scenario_test_factory_9"]

SIMBOLO = {"n-gone": "o", "Line_x": "-", "Line_y": "|", None: ".", "ocupado": "#"}


def huella(formacion):
    """
    Width and height the formation occupies, from the offsets the controller uses.

    Return:

        (Float, Float) = extent along x and along y, in metres
    """
    offsets_x, offsets_y = MF.offsets_formacion(formacion, 3, 1)

    relativos_x = [0.0] * 3
    relativos_y = [0.0] * 3

    for i in range(1, -1, -1):
        relativos_x[i] = relativos_x[i + 1] - offsets_x[i]
        relativos_y[i] = relativos_y[i + 1] - offsets_y[i]

    return (max(relativos_x) - min(relativos_x),
            max(relativos_y) - min(relativos_y))


UMBRALES = {f: (huella(f)[0] + MARGEN_FACTIBILIDAD_M,
                huella(f)[1] + MARGEN_FACTIBILIDAD_M) for f in FORMACIONES}


def admisibles(vano_x, vano_y):
    """Formations whose footprint fits the spans with the agreed margin."""

    return [f for f in FORMACIONES
            if vano_x >= UMBRALES[f][0] and vano_y >= UMBRALES[f][1]]


def recorrer(escena):
    """
    Label every free grid point of one scenario.

    Return:

        (List Tuple) = (x, y, vano_x, vano_y, label or None)
    """
    rectangulos = EL.rectangulos_de_escena(escena)

    puntos = []

    y = PASO_REJILLA_M / 2.0

    while y < 10.5:

        x = PASO_REJILLA_M / 2.0

        while x < 10.5:

            if EL.punto_ocupado(x, y, rectangulos, DIAMETRO_ROBOT_M / 2.0):
                puntos.append((x, y, 0.0, 0.0, "ocupado"))
                x += PASO_REJILLA_M
                continue

            _, vano_x, vano_y = EL.descriptores(x, y, rectangulos)

            candidatas = admisibles(vano_x, vano_y)

            puntos.append((x, y, vano_x, vano_y,
                           candidatas[0] if candidatas else None))

            x += PASO_REJILLA_M

        y += PASO_REJILLA_M

    return puntos


def mapa(puntos):
    """ASCII picture of the labels, y growing upwards as in the figures."""

    filas = {}

    for x, y, _vx, _vy, etiqueta in puntos:
        filas.setdefault(round(y, 3), []).append((x, etiqueta))

    lineas = []

    for y in sorted(filas, reverse=True):
        celdas = "".join(SIMBOLO[e] for _x, e in sorted(filas[y]))
        lineas.append("   %5.2f  %s" % (y, celdas))

    return "\n".join(lineas)


if __name__ == "__main__":

    print("UMBRALES (margen de %.3f m, dos diametros de robot)" % MARGEN_FACTIBILIDAD_M)
    print()

    for f in FORMACIONES:
        ancho, alto = huella(f)
        print("   %-7s huella %.3f x %.3f   exige vano_x >= %.3f, vano_y >= %.3f"
              % (f, ancho, alto, UMBRALES[f][0], UMBRALES[f][1]))

    print()
    print("   prioridad: " + " > ".join(FORMACIONES))
    print()

    if len(sys.argv) > 1:
        escenas = sys.argv[1:]
        detalle = True
    else:
        escenas = ENTRENAMIENTO + PRUEBA
        detalle = False

    global_entrena = Counter()
    global_prueba = Counter()

    for escena in escenas:

        puntos = recorrer(escena)

        reparto = Counter(e for _x, _y, _vx, _vy, e in puntos
                          if e not in ("ocupado", None))

        sin_formacion = sum(1 for _x, _y, _vx, _vy, e in puntos if e is None)
        utiles = sum(reparto.values())

        conjunto = ("entrenamiento" if escena in ENTRENAMIENTO
                    else "prueba" if escena in PRUEBA else "-")

        print("=" * 72)
        print("%s   [%s]" % (escena, conjunto))
        print("   muestras utiles: %d    sin formacion admisible: %d"
              % (utiles, sin_formacion))

        for f in FORMACIONES:
            cuenta = reparto.get(f, 0)
            porcentaje = (100.0 * cuenta / utiles) if utiles else 0.0
            print("   %-7s %5d  (%4.1f %%)" % (f, cuenta, porcentaje))

        if escena in ENTRENAMIENTO:
            global_entrena.update(reparto)
        if escena in PRUEBA:
            global_prueba.update(reparto)

        if detalle:
            print()
            print("   mapa  ( o = n-gone, - = Line_x, | = Line_y, "
                  ". = ninguna, # = ocupado )")
            print()
            print(mapa(puntos))

        print()

    for nombre, total in [("ENTRENAMIENTO", global_entrena),
                          ("PRUEBA", global_prueba)]:

        suma = sum(total.values())

        if not suma:
            continue

        print("=" * 72)
        print("%s, conjunto completo: %d muestras" % (nombre, suma))

        for f in FORMACIONES:
            cuenta = total.get(f, 0)
            print("   %-7s %5d  (%4.1f %%)" % (f, cuenta, 100.0 * cuenta / suma))

        mayoritaria = max(total, key=total.get)

        print("   clase mayoritaria: %s -> linea base a superar = %.1f %%"
              % (mayoritaria, 100.0 * total[mayoritaria] / suma))
        print()
