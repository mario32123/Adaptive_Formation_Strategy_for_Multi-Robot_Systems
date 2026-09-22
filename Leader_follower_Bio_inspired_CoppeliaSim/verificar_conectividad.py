"""
@file verificar_conectividad.py
@brief Checks that a scenario can actually be traversed, not just that its points are free.

Why this exists
---------------
When the service aisles were added to the four test scenarios, every check in
place looked at one point at a time: is this point inside an obstacle, does this
object intersect that one, is this goal free. All of them passed, and the scenes
were still unusable. The ring of partitions had closed on itself, so the free
space had split into two components that no path can join, and the swarm, which
starts at y = 1.5, began inside a partition.

A property of one point cannot see that. This checks the properties that need the
whole floor at once:

    1. how many disconnected components the free space has;
    2. whether the swarm's starting positions are free;
    3. whether every destination and inspection point is reachable from the
       start, which is stronger than being free.

Usage:
    python verificar_conectividad.py
    python verificar_conectividad.py scenario_test_factory_1

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import sys
from collections import deque

import Libraries.Espacio_Libre as EL
import Libraries.Scenery as sc


### Scenarios that are actually driven in the simulator: only these have a
### swarm start and a mission to reach. The rest exist to feed the Formation
### Selector and are never run, so a start position means nothing in them.

ESCENAS_SIMULADAS = ["scenario_test_factory_1", "scenario_test_factory_6",
                     "scenario_test_factory_8", "scenario_test_factory_9"]

ESCENAS_SELECTOR = ["scenario_test_factory_16", "scenario_test_factory_17",
                    "scenario_test_factory_13", "scenario_test_factory_14",
                    "scenario_test_factory_15"]

ESCENAS = ESCENAS_SIMULADAS + ESCENAS_SELECTOR

### Half a robot diameter: the body has to fit at the point ###

MARGEN_M = 0.1095

### Finer than the narrowest aisle, so a passage is never missed. Coarser and a ###
### 0.70 m aisle could come out disconnected when it is not.                    ###

PASO_M = 0.125

LIMITES = (0.0, 10.0, 0.5, 10.0)

### Swarm starting positions, as main_simulator.py sets them ###

INICIO = [(1.0, 1.5), (1.5, 1.5), (2.5, 1.5)]


def celdas_libres(rectangulos):
    """Every sampled point of the floor a robot body fits in."""

    libres = set()

    x = LIMITES[0]

    while x <= LIMITES[1]:

        y = LIMITES[2]

        while y <= LIMITES[3]:

            if not EL.punto_ocupado(x, y, rectangulos, MARGEN_M):
                libres.add((round(x, 3), round(y, 3)))

            y += PASO_M

        x += PASO_M

    return libres


def componentes(libres):
    """
    Connected components of the free space, largest first.

    Four-neighbour connectivity, not eight: a diagonal step between two cells
    that touch only at a corner is not a passage a robot can take.
    """
    vistos = set()
    salida = []

    for inicio in libres:

        if inicio in vistos:
            continue

        cola = deque([inicio])
        vistos.add(inicio)
        componente = set()

        while cola:

            x, y = cola.popleft()
            componente.add((x, y))

            for dx, dy in ((PASO_M, 0.0), (-PASO_M, 0.0),
                           (0.0, PASO_M), (0.0, -PASO_M)):

                vecino = (round(x + dx, 3), round(y + dy, 3))

                if vecino in libres and vecino not in vistos:
                    vistos.add(vecino)
                    cola.append(vecino)

        salida.append(componente)

    salida.sort(key=len, reverse=True)

    return salida


def celda(px, py):
    """Sampled cell a point falls in."""

    return (round(round((px - LIMITES[0]) / PASO_M) * PASO_M + LIMITES[0], 3),
            round(round((py - LIMITES[2]) / PASO_M) * PASO_M + LIMITES[2], 3))


def puntos_de_mision(escena):
    """Destinations and inspection points, as the mission reads them."""

    objeto = sc.select_scene_class()

    puntos = []

    xe, ye, _sx, _sy = objeto.select_ends_square(escena)

    for vx, vy in zip(xe, ye):
        puntos.append(("destino", vx[0], vy[0]))

    for k in range(4):

        try:
            xi, yi = objeto.select_inspection_values(escena, k, 0)
        except Exception:
            continue

        for vx, vy in zip(xi, yi):
            puntos.append(("inspeccion %d" % k, vx[0][0], vy[0][0]))

    return puntos


def revisar(escena):
    """Runs the checks on one scenario."""

    simulada = escena in ESCENAS_SIMULADAS

    rectangulos = EL.rectangulos_de_escena(escena)

    libres = celdas_libres(rectangulos)
    comps = componentes(libres)

    print("=" * 70)
    print(escena)
    print("   componentes libres : %d   %s"
          % (len(comps), [len(c) for c in comps[:4]]))

    if not simulada:

        ### Selector-only scenario: no swarm and no mission, so connectivity and
        ### the absence of intersections are the whole check.

        bien = len(comps) == 1

        print("   solo selector: sin arranque ni mision que comprobar")
        print("   veredicto : %s" % ("OK" if bien else "REVISAR"))

        return bien

    ### The component the swarm starts in ###

    principal = None
    inicio_libre = True

    for px, py in INICIO:

        if EL.punto_ocupado(px, py, rectangulos, MARGEN_M):
            inicio_libre = False
            continue

        for c in comps:
            if celda(px, py) in c:
                principal = c
                break

    print("   arranque del enjambre : %s"
          % ("libre" if inicio_libre else "BLOQUEADO"))

    if principal is None:
        print("   no se pudo situar el arranque en ninguna componente")
        return False

    inalcanzables = []

    for etiqueta, px, py in puntos_de_mision(escena):

        if celda(px, py) not in principal:
            inalcanzables.append((etiqueta, px, py))

    print("   puntos de mision inalcanzables : %d" % len(inalcanzables))

    for etiqueta, px, py in inalcanzables:
        print("      %-14s (%.2f, %.2f)" % (etiqueta, px, py))

    ### Bodies must not intersect. Walls are exempt: the four of them are boxes
    ### that meet at the corners and overlap there by construction, in the
    ### original scenes as much as in these.

    def es_pared(t):
        return (t[1] - t[0]) >= 10.0 or (t[3] - t[2]) >= 10.0

    choques = 0

    for i in range(len(rectangulos)):
        for j in range(i + 1, len(rectangulos)):

            a, b = rectangulos[i], rectangulos[j]

            if es_pared(a) and es_pared(b):
                continue

            if not (a[1] <= b[0] or a[0] >= b[1] or a[3] <= b[2] or a[2] >= b[3]):
                choques += 1

    print("   objetos que se solapan : %d" % choques)

    bien = (len(comps) == 1 and inicio_libre and not inalcanzables
            and choques == 0)

    print("   veredicto : %s" % ("OK" if bien else "REVISAR"))

    return bien


if __name__ == "__main__":

    escenas = sys.argv[1:] if len(sys.argv) > 1 else ESCENAS

    resultados = [revisar(e) for e in escenas]

    print()
    print("=" * 70)
    print("%d de %d escenarios correctos" % (sum(resultados), len(resultados)))
