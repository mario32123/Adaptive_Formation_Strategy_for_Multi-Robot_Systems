"""
@file construir_datos_selector.py
@brief Builds the Formation Selector datasets from scenario geometry.

What replaces what
------------------
The original dataset was ten rows of three integers, read visually off four plots,
with the formation chosen by judgement. It had three defects that no amount of
training could repair:

    - the third input was exactly the product of the other two, so only two of the
      three carried information;
    - the labels were not consistent with any simple function of the inputs, which
      is why leave-one-out accuracy (60 %) matched the majority-class baseline
      (60 %) exactly;
    - training and execution used two different hand-written tables for the same
      scenarios, so the network was trained on one set of descriptors and deployed
      on another.

Here the inputs are computed from the scenario rectangles and the label follows a
rule fixed in advance, so the whole set is reproducible, training and execution
share one definition by construction, and a new scenario needs no human input.

How a sample is labelled
------------------------
A formation is admissible at a point when its footprint fits inside the free spans
through that point with a clearance of two robot diameters. Among the admissible
ones the label is the first in the order 'n-gone' > 'Line_x' > 'Line_y', which
prefers the formation that covers the most ground and falls back to a single file
only where the space demands it.

With a neighbour spacing of 0.30 m the three footprints and their requirements are:

    formation   footprint        needs x_max   needs y_max
    n-gone      0.60 x 0.30 m       1.038         0.738
    Line_x      0.60 x 0.00 m       1.038         0.438
    Line_y      0.00 x 0.60 m       0.438         1.038

Note that 'n-gone' is harder than 'Line_x' along y and identical along x, so
'Line_x' is selected only in the 0.30 m window between 0.438 and 0.738 m. That is
why the original open-floor layouts produced almost no 'Line_x' samples and why
the training scenarios were redesigned around aisles of 0.90 m and 0.70 m.

The three sets
--------------
    entrenamiento       the four redesigned training layouts, balanced by design
    prueba_inspeccion   the four inspection scenarios of figure 9, never seen
    prueba_pasillos     one unseen aisle layout whose aisles are 0.80 m and
                        0.65 m instead of 0.90 m and 0.70 m

The last one exists because the inspection scenarios are open floors: 96 % of
their samples are 'n-gone', so a network that answered 'n-gone' everywhere would
score 96 % on them. The aisle layout uses widths that fall in the same
admissibility windows but were never presented during training, which separates a
network that learnt the rule from one that memorised two numbers.

Usage:
    python construir_datos_selector.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import os
from collections import Counter

import Libraries.Espacio_Libre as EL
import Libraries.Metricas_Formacion as MF


### Order fixed by the deployed controller: argmax indexes this list directly,  ###
### so 0 = n-gone, 1 = Line_x, 2 = Line_y in Swarm_controller_coppeliasim.py.   ###

FORMACIONES = ["n-gone", "Line_x", "Line_y"]

### Robot diameter read from the scene model, 0.081 m by 0.204 m, so 0.219 m    ###
### across. The clearance is two of them, as agreed.                            ###

DIAMETRO_ROBOT_M = 0.219
MARGEN_FACTIBILIDAD_M = 2 * DIAMETRO_ROBOT_M

### 0.5 m is smaller than the narrowest aisle, so no passage is skipped         ###

PASO_REJILLA_M = 0.5

CONJUNTOS = {
    "entrenamiento": ["scenario_test_factory_13", "scenario_test_factory_16",
                      "scenario_test_factory_17", "scenario_test_factory_14"],
    ### scenario_test_factory_8 was the fourth test scenario; it was withdrawn from ###
    ### the article on 2026-09-14 and its panel now shows the unseen aisle layout.  ###
    "prueba_inspeccion": ["scenario_test_factory_1", "scenario_test_factory_6",
                          "scenario_test_factory_9"],
    "prueba_pasillos": ["scenario_test_factory_15"],
}

### Written straight into the folder that consumes them, so there is one copy   ###

CARPETA_SALIDA = os.path.join("..", "Selector_Controller_Bio-inspired",
                              "datos_selector")


def huella(formacion):
    """
    Width and height the formation occupies, from the offsets the controller uses.

    Arguments:

        formacion (String) = 'n-gone', 'Line_x' or 'Line_y'

    Return:

        (Float, Float) = extent along x and along y, in metres
    """
    offsets_x, offsets_y = MF.offsets_formacion(formacion, 3, 1)

    relativos_x = [0.0] * 3
    relativos_y = [0.0] * 3

    ### The offsets are applied as a chain, each robot relative to the previous ###

    for i in range(1, -1, -1):
        relativos_x[i] = relativos_x[i + 1] - offsets_x[i]
        relativos_y[i] = relativos_y[i + 1] - offsets_y[i]

    return (max(relativos_x) - min(relativos_x),
            max(relativos_y) - min(relativos_y))


UMBRALES = {f: (huella(f)[0] + MARGEN_FACTIBILIDAD_M,
                huella(f)[1] + MARGEN_FACTIBILIDAD_M) for f in FORMACIONES}


def admisibles(vano_x, vano_y):
    """
    Formations whose footprint fits the spans with the agreed clearance.

    Arguments:

        vano_x, vano_y (Float) = free spans through the point, in metres

    Return:

        (List String) = admissible formations, in priority order
    """
    return [f for f in FORMACIONES
            if vano_x >= UMBRALES[f][0] and vano_y >= UMBRALES[f][1]]


def generar(escenas):
    """
    Labels every free grid point of the given scenarios.

    Arguments:

        escenas (List String) = scenario keys of Scenery.py

    Return:

        (List Dict) = one row per sample
    """
    filas = []

    for escena in escenas:

        rectangulos = EL.rectangulos_de_escena(escena)

        y = PASO_REJILLA_M / 2.0

        while y < 10.5:

            x = PASO_REJILLA_M / 2.0

            while x < 10.5:

                ### Half a diameter, so the robot body itself fits at the point ###

                if EL.punto_ocupado(x, y, rectangulos, DIAMETRO_ROBOT_M / 2.0):
                    x += PASO_REJILLA_M
                    continue

                area, vano_x, vano_y = EL.descriptores(x, y, rectangulos)

                candidatas = admisibles(vano_x, vano_y)

                if not candidatas:
                    x += PASO_REJILLA_M
                    continue

                filas.append({
                    "escena": escena,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "area": round(area, 4),
                    "x_max": round(vano_x, 4),
                    "y_max": round(vano_y, 4),
                    "admisibles": "|".join(candidatas),
                    "formacion": candidatas[0],
                    "etiqueta": FORMACIONES.index(candidatas[0]),
                })

                x += PASO_REJILLA_M

            y += PASO_REJILLA_M

    return filas


def escribir(filas, ruta):
    """Writes one dataset to disc."""

    carpeta = os.path.dirname(ruta)

    if carpeta:
        if not os.path.isdir(carpeta):
            os.makedirs(carpeta)

    with open(ruta, "w", newline='') as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)


if __name__ == "__main__":

    print("UMBRALES (holgura de %.3f m, dos diametros de robot)"
          % MARGEN_FACTIBILIDAD_M)
    print()

    for f in FORMACIONES:
        ancho, alto = huella(f)
        print("   %-7s huella %.3f x %.3f   exige x_max >= %.3f, y_max >= %.3f"
              % (f, ancho, alto, UMBRALES[f][0], UMBRALES[f][1]))

    print()
    print("   prioridad: " + " > ".join(FORMACIONES))
    print()

    for nombre, escenas in CONJUNTOS.items():

        filas = generar(escenas)

        if not filas:
            print("%s: no se genero ninguna muestra" % nombre)
            continue

        ruta = os.path.join(CARPETA_SALIDA, "%s.csv" % nombre)
        escribir(filas, ruta)

        reparto = Counter(f["formacion"] for f in filas)

        print("=" * 68)
        print("%s: %d muestras -> %s" % (nombre, len(filas), ruta))

        for f in FORMACIONES:
            cuenta = reparto.get(f, 0)
            print("   %-7s %5d  (%4.1f %%)"
                  % (f, cuenta, 100.0 * cuenta / len(filas)))

        mayoritaria = max(reparto, key=reparto.get)

        print("   clase mayoritaria: %s -> linea base a superar = %.1f %%"
              % (mayoritaria, 100.0 * reparto[mayoritaria] / len(filas)))
        print()
