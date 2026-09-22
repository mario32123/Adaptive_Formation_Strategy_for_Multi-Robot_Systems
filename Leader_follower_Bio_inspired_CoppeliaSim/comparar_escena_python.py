"""
@file comparar_escena_python.py
@brief Lists, object by object, how a CoppeliaSim scene differs from its Python definition.

Why this exists
---------------
The path planner reasons over the rectangles defined in Scenery.py, while the
robots move in the CoppeliaSim scene, and the two were built independently. On
Scenario_Factory_1 they disagree by up to 0.75 m, which is more than the 0.30 m
the planner inflates obstacles by, so the planner can believe a wall is further
away than it is.

The remote API can move and rotate objects but cannot resize them, and this scene
exposes no Lua function to call into, so the correction cannot be applied
automatically. This script therefore produces the work list instead: for every
obstacle, what it measures now and what it should measure.

Sizes are reported in the object's OWN frame, which is what the CoppeliaSim
dialogue edits. For an object rotated about 90 degrees the two horizontal sides
are swapped with respect to the world, and that swap is already applied here.

Usage:
    python comparar_escena_python.py scenario_test_factory_1

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import sys

import Libraries.sim as sim
import Libraries.Scenery as sc


PUERTO = 19999

### Below this, the difference is not worth a manual edit ###

UMBRAL_M = 0.02


### The scenes name the three families differently, and the Python drawing code
### colours them: walls in red, obstacles in blue, machines in cyan. Matching on
### "Cuboid" alone missed obstacles created later as Obstaculo_N and reported them
### as absent from a scene where they were present.

FAMILIAS_OBSTACULO = ("cuboid", "wall", "obstaculo", "obstacle", "object", "machine")


def es_obstaculo(nombre):
    """Whether a scene object is one of the obstacles the planner models."""

    minusculas = nombre.lower()

    return any(familia in minusculas for familia in FAMILIAS_OBSTACULO)


def leer_obstaculos(clientID):
    """
    Every obstacle with its pose and its world-aligned extent.

    Return:

        (List Dict) = name, centre, world extent, local size and yaw
    """
    returnCode, handles, _, _, nombres = sim.simxGetObjectGroupData(
        clientID, sim.sim_appobj_object_type, 0, sim.simx_opmode_blocking)

    if returnCode != 0:
        return []

    objetos = []

    for handle, nombre in zip(handles, nombres):

        if not es_obstaculo(nombre):
            continue

        _, posicion = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)
        _, orientacion = sim.simxGetObjectOrientation(
            clientID, handle, -1, sim.simx_opmode_blocking)

        limites = {}

        for parametro, clave in [(21, "min_x"), (22, "min_y"),
                                 (24, "max_x"), (25, "max_y")]:
            _, valor = sim.simxGetObjectFloatParameter(
                clientID, handle, parametro, sim.simx_opmode_blocking)
            limites[clave] = valor

        lado_propio_x = limites["max_x"] - limites["min_x"]
        lado_propio_y = limites["max_y"] - limites["min_y"]

        ### A quarter turn swaps the two horizontal sides as the world sees them ###

        giro = abs(math.degrees(orientacion[2])) % 180.0
        rotado = 45.0 < giro < 135.0

        lado_mundo_x = lado_propio_y if rotado else lado_propio_x
        lado_mundo_y = lado_propio_x if rotado else lado_propio_y

        objetos.append({
            "nombre": nombre,
            "cx": posicion[0],
            "cy": posicion[1],
            "mundo_x": lado_mundo_x,
            "mundo_y": lado_mundo_y,
            "propio_x": lado_propio_x,
            "propio_y": lado_propio_y,
            "rotado": rotado,
        })

    return objetos


def emparejar(objetos, rectangulos):
    """
    One-to-one assignment between scene objects and Python rectangles.

    Nearest-neighbour alone would let two objects claim the same rectangle and
    leave another unmatched, which would then be reported as a huge correction.
    Pairs are therefore taken in order of increasing distance, each rectangle
    being consumed once.
    """
    candidatos = []

    for indice_objeto, objeto in enumerate(objetos):
        for indice_rect, (x0, x1, y0, y1) in enumerate(rectangulos):

            centro_x = (x0 + x1) / 2.0
            centro_y = (y0 + y1) / 2.0

            coste = (abs(objeto["cx"] - centro_x)
                     + abs(objeto["cy"] - centro_y)
                     + abs(objeto["mundo_x"] - (x1 - x0))
                     + abs(objeto["mundo_y"] - (y1 - y0)))

            candidatos.append((coste, indice_objeto, indice_rect))

    candidatos.sort()

    asignado_objeto = {}
    usado_rect = set()

    for coste, indice_objeto, indice_rect in candidatos:

        if indice_objeto in asignado_objeto or indice_rect in usado_rect:
            continue

        asignado_objeto[indice_objeto] = indice_rect
        usado_rect.add(indice_rect)

    return asignado_objeto


if __name__ == "__main__":

    escena = sys.argv[1] if len(sys.argv) > 1 else "scenario_test_factory_1"

    escenario = sc.select_scene_class()

    try:
        _, _, sx, sy = escenario.select_ends_square(escena)
    except Exception as excepcion:
        print(f"No se pudo leer {escena} de Scenery.py: {excepcion}")
        raise SystemExit(1)

    rectangulos = [(min(px), max(px), min(py), max(py))
                   for px, py in zip(sx, sy)]

    sim.simxFinish(-1)
    clientID = sim.simxStart("127.0.0.1", PUERTO, True, True, 5000, 5)

    if clientID == -1:
        print("Sin conexion con CoppeliaSim.")
        raise SystemExit(1)

    objetos = leer_obstaculos(clientID)
    sim.simxFinish(clientID)

    print(f"ESCENA: {escena}")
    print(f"objetos en la escena: {len(objetos)}   "
          f"rectangulos en Python: {len(rectangulos)}")
    print()

    if len(objetos) != len(rectangulos):
        print("AVISO: los conteos no coinciden; algun objeto quedara sin pareja.")
        print()

    asignacion = emparejar(objetos, rectangulos)

    filas = []

    for indice, objeto in enumerate(objetos):

        indice_rect = asignacion.get(indice)

        if indice_rect is None:
            filas.append((None, objeto["nombre"], None, None))
            continue

        x0, x1, y0, y1 = rectangulos[indice_rect]

        objetivo_cx = (x0 + x1) / 2.0
        objetivo_cy = (y0 + y1) / 2.0

        ### Sides in the frame the dialogue edits: a quarter turn swaps them ###

        if objeto["rotado"]:
            objetivo_ancho = y1 - y0
            objetivo_largo = x1 - x0
        else:
            objetivo_ancho = x1 - x0
            objetivo_largo = y1 - y0

        peor = max(abs(objeto["cx"] - objetivo_cx),
                   abs(objeto["cy"] - objetivo_cy),
                   abs(objeto["propio_x"] - objetivo_ancho),
                   abs(objeto["propio_y"] - objetivo_largo))

        filas.append((peor, objeto["nombre"],
                      (objetivo_cx, objetivo_cy, objetivo_ancho, objetivo_largo),
                      objeto))

    filas.sort(key=lambda f: f[1])

    print("VALORES QUE DEBE TENER CADA OBJETO")
    print()
    print("%-13s %8s %8s %8s %8s   %s"
          % ("objeto", "x", "y", "ancho", "largo", "estado"))
    print("-" * 66)

    pendientes = 0

    for peor, nombre, objetivo, objeto in filas:

        if objetivo is None:
            print(f"{nombre:<13}  sin pareja en la definicion de Python")
            continue

        cx, cy, ancho, largo = objetivo

        if peor < UMBRAL_M:
            estado = "ya correcto"
        else:
            estado = f"cambiar ({peor:.2f} m)"
            pendientes += 1

        print("%-13s %8.2f %8.2f %8.2f %8.2f   %s"
              % (nombre, cx, cy, ancho, largo, estado))

    ### Rectangles with no object at all: these have to be created, not moved ###

    sin_objeto = [i for i in range(len(rectangulos))
                  if i not in set(asignacion.values())]

    if sin_objeto:
        print()
        print("FALTAN EN LA ESCENA, hay que crearlos:")
        for i in sin_objeto:
            x0, x1, y0, y1 = rectangulos[i]
            print("   centro (%5.2f,%5.2f)   tamano %4.2f x %4.2f"
                  % ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))

    print()
    print(f"objetos que requieren ajuste: {pendientes} de {len(objetos)}")
    print()
    print("Los lados se dan en el marco propio del objeto, que es el que edita el")
    print("dialogo de CoppeliaSim. En los marcados (rotado) ya va aplicado el")
    print("intercambio de lados respecto al mundo.")
