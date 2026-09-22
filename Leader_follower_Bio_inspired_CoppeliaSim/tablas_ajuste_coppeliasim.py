"""
@file tablas_ajuste_coppeliasim.py
@brief Work list to bring the CoppeliaSim scenes back in line with Scenery.py.

Why this is needed
------------------
Every test scenario exists twice: as rectangles in Scenery.py, which the path
planner and the Formation Selector read, and as bodies in the .ttt scene, where
the robots actually drive. When one is edited the other does not follow, and the
planner then reasons over a floor that is not the one the robots are on.

The corridors of the four test scenarios were narrowed by enlarging their blue
blocks, so the scenes are behind. The remote API can move and rotate a body but
cannot resize one, and these scenes expose no Lua function to call into, so the
correction has to be made by hand in the CoppeliaSim dialogue. This produces the
list: for every body that changed, what it measures now and what it should
measure.

The comparison is against a copy of Scenery.py taken before the change, not
against a description of what was intended, so a block that was edited twice or
by hand still shows up correctly.

Sizes are given world-aligned. For a body rotated a quarter turn the two
horizontal sides are swapped with respect to the dialogue, exactly as in
comparar_escena_python.py.

Usage:
    python tablas_ajuste_coppeliasim.py
    python tablas_ajuste_coppeliasim.py Libraries/Scenery.py.bak_antes_pasillos_test

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import importlib.util
import os
import shutil
import sys
import tempfile

import Libraries.Espacio_Libre as EL


ESCENAS = ["scenario_test_factory_1", "scenario_test_factory_6",
           "scenario_test_factory_8", "scenario_test_factory_9"]

### The copy taken before the corridors were narrowed ###

REFERENCIA = os.path.join("Libraries", "Scenery.py.bak_antes_pasillos_test")

### Below this a difference is not worth a manual edit ###

UMBRAL_M = 0.02

SALIDA = "ajustes_coppeliasim.txt"


def cargar_referencia(ruta):
    """
    Imports a copy of Scenery.py under its own name.

    Arguments:

        ruta (String) = path of the backup

    Return:

        (Module) = the old Scenery
    """
    destino = os.path.join(tempfile.gettempdir(), "Scenery_referencia.py")

    shutil.copy(ruta, destino)

    spec = importlib.util.spec_from_file_location("Scenery_referencia", destino)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)

    return modulo


def rectangulos_de(modulo, escena):
    """Obstacle rectangles of one scenario, from the given Scenery module."""

    objeto = modulo.select_scene_class()

    _xe, _ye, sx, sy = objeto.select_ends_square(escena)

    return [(min(px), max(px), min(py), max(py)) for px, py in zip(sx, sy)]


def caja(t):
    """(centre x, centre y, width, length) of a rectangle."""

    return ((t[0] + t[1]) / 2.0, (t[2] + t[3]) / 2.0, t[1] - t[0], t[3] - t[2])


def emparejar(viejos, nuevos):
    """
    One-to-one assignment between the old bodies and the new ones.

    Nearest centre alone would let two old bodies claim the same new one and
    leave another unmatched, which would then be reported as a body to create.
    Pairs are taken in order of increasing cost, each consumed once.

    Return:

        (Dict) = index in viejos -> index in nuevos
    """
    candidatos = []

    for i, v in enumerate(viejos):
        for j, n in enumerate(nuevos):

            cv, cn = caja(v), caja(n)

            coste = (abs(cv[0] - cn[0]) + abs(cv[1] - cn[1])
                     + abs(cv[2] - cn[2]) + abs(cv[3] - cn[3]))

            candidatos.append((coste, i, j))

    candidatos.sort()

    asignado = {}
    usados = set()

    for _coste, i, j in candidatos:

        if i in asignado or j in usados:
            continue

        asignado[i] = j
        usados.add(j)

    return asignado


def informe(escena, viejos, nuevos, salida):
    """Writes the work list of one scenario."""

    asignacion = emparejar(viejos, nuevos)

    cambios = []

    for i, v in enumerate(viejos):

        j = asignacion.get(i)

        if j is None:
            continue

        cv, cn = caja(v), caja(nuevos[j])

        peor = max(abs(a - b) for a, b in zip(cv, cn))

        if peor >= UMBRAL_M:
            cambios.append((cv, cn, peor))

    salida.append("=" * 74)
    salida.append("ESCENA  %s" % escena)
    salida.append("=" * 74)
    salida.append("")

    if not cambios:
        salida.append("   Nada que cambiar: la escena ya coincide con Scenery.py.")
        salida.append("")
        return 0

    salida.append("   %d objeto(s) por ajustar. Localizalos por su posicion y"
                  % len(cambios))
    salida.append("   tamano ACTUAL, y ponles los valores NUEVOS.")
    salida.append("")
    salida.append("   %-30s   %-30s" % ("ACTUAL", "NUEVO"))
    salida.append("   %-7s %-7s %-7s %-7s   %-7s %-7s %-7s %-7s"
                  % ("x", "y", "ancho", "largo", "x", "y", "ancho", "largo"))
    salida.append("   " + "-" * 68)

    for cv, cn, _peor in cambios:
        salida.append("   %-7.3f %-7.3f %-7.3f %-7.3f   %-7.3f %-7.3f %-7.3f %-7.3f"
                      % (cv + cn))

    salida.append("")

    return len(cambios)


if __name__ == "__main__":

    referencia = sys.argv[1] if len(sys.argv) > 1 else REFERENCIA

    if not os.path.isfile(referencia):
        raise SystemExit("No existe la copia de referencia: %s" % referencia)

    viejo = cargar_referencia(referencia)

    lineas = []

    lineas.append("AJUSTES A APLICAR EN COPPELIASIM")
    lineas.append("")
    lineas.append("Comparacion entre %s y el Scenery.py actual." % referencia)
    lineas.append("")
    lineas.append("Solo cambiaron los bloques azules: las maquinas y las paredes")
    lineas.append("conservan la posicion y el tamano que siempre tuvieron, asi que")
    lineas.append("no aparecen aqui. Los lados van alineados con el mundo; en un")
    lineas.append("objeto girado un cuarto de vuelta, ancho y largo se intercambian")
    lineas.append("respecto al dialogo de CoppeliaSim.")
    lineas.append("")

    total = 0

    for escena in ESCENAS:

        viejos = rectangulos_de(viejo, escena)
        nuevos = EL.rectangulos_de_escena(escena)

        total += informe(escena, viejos, nuevos, lineas)

    lineas.append("=" * 74)
    lineas.append("TOTAL: %d objetos por ajustar en los cuatro escenarios." % total)
    lineas.append("")
    lineas.append("Despues de aplicarlos, verifica escena por escena con:")
    lineas.append("    python comparar_escena_python.py scenario_test_factory_1")

    texto = "\n".join(lineas)

    with open(SALIDA, "w") as fh:
        fh.write(texto + "\n")

    print(texto)
    print()
    print("escrito", SALIDA)
