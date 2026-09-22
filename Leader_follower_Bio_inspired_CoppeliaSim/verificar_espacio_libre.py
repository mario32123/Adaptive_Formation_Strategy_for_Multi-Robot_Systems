"""
@file verificar_espacio_libre.py
@brief Checks that the scene geometry can replace the hand-written descriptor tables.

Why this runs before anything else
----------------------------------
The plan replaces two hand-written tables of free-space descriptors with a
computation over the scene geometry. That only works if two things hold, and both
are cheaper to test than to assume:

    1. the obstacle geometry can be read from the running simulator at a cost
       compatible with the control loop;
    2. the geometry the computation sees is the geometry the robots are in.

The second is the one that matters. It is checked against the infrared ring: for
each sensor, the distance to the nearest obstacle along its ray is predicted from
the rectangles and compared with what the sensor actually reports. If the two
disagree, the rectangles are not a faithful model of the scene and the whole
approach fails here rather than three phases later.

Usage:
    python verificar_espacio_libre.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import time

import Libraries.sim as sim
import Libraries.Scenery as sc
import Libraries.Swarm_controller_coppeliasim as SW


ESCENA = "scenario_test_factory_1"
PUERTO = 19999

### A ray is marched in small steps; finer than the smallest obstacle feature ###

PASO_RAYO_M = 0.005
ALCANCE_RAYO_M = 1.0

TOLERANCIA_M = 0.05


def leer_obstaculos_de_la_escena(clientID):
    """
    Obstacle rectangles as the simulator holds them, with the time it took.

    Return:

        (List, Float) = rectangles as (x0, x1, y0, y1), and the elapsed seconds
    """
    inicio = time.time()

    returnCode, handles, _, _, nombres = sim.simxGetObjectGroupData(
        clientID, sim.sim_appobj_object_type, 0, sim.simx_opmode_blocking)

    if returnCode != 0:
        return [], time.time() - inicio

    rectangulos = []

    for handle, nombre in zip(handles, nombres):

        if not nombre.startswith("Cuboid"):
            continue

        returnCode, posicion = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)

        if returnCode != 0:
            continue

        limites = {}

        for parametro, clave in [(21, "min_x"), (22, "min_y"),
                                 (24, "max_x"), (25, "max_y")]:
            _, valor = sim.simxGetObjectFloatParameter(
                clientID, handle, parametro, sim.simx_opmode_blocking)
            limites[clave] = valor

        rectangulos.append((posicion[0] + limites["min_x"],
                            posicion[0] + limites["max_x"],
                            posicion[1] + limites["min_y"],
                            posicion[1] + limites["max_y"]))

    return rectangulos, time.time() - inicio


def punto_ocupado(x, y, rectangulos):
    """Whether a point falls inside any rectangle."""

    for x0, x1, y0, y1 in rectangulos:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True

    return False


def distancia_por_rayo(x, y, theta, rectangulos, alcance=ALCANCE_RAYO_M):
    """
    Distance to the first obstacle along a ray, or None when nothing is hit.

    Marching beats solving each rectangle analytically here: the cost is trivial
    at this resolution and it cannot disagree with punto_ocupado, which is what
    the rest of the pipeline uses.
    """
    pasos = int(alcance / PASO_RAYO_M)

    for i in range(1, pasos + 1):

        distancia = i * PASO_RAYO_M
        px = x + distancia * math.cos(theta)
        py = y + distancia * math.sin(theta)

        if punto_ocupado(px, py, rectangulos):
            return distancia

    return None


def leer_infrarrojos(clientID, handles):
    """Distance reported by each sensor of one robot, None where nothing is seen."""

    lecturas = []

    for handle in handles:

        returnCode, detecta, punto, _, _ = sim.simxReadProximitySensor(
            clientID, handle, sim.simx_opmode_buffer)

        if returnCode != 0 or not detecta:
            lecturas.append(None)
            continue

        lecturas.append(math.sqrt(punto[0] ** 2 + punto[1] ** 2 + punto[2] ** 2))

    return lecturas


if __name__ == "__main__":

    sim.simxFinish(-1)
    clientID = sim.simxStart("127.0.0.1", PUERTO, True, True, 5000, 5)

    if clientID == -1:
        print("Sin conexion con CoppeliaSim.")
        raise SystemExit(1)

    print("PRUEBA 1 - leer la geometria de la escena en vivo")
    print()

    rectangulos, segundos = leer_obstaculos_de_la_escena(clientID)

    print(f"  obstaculos leidos : {len(rectangulos)}")
    print(f"  tiempo            : {segundos:.2f} s")
    print(f"  veredicto         : "
          f"{'viable, se lee una vez al inicio' if segundos < 30 else 'demasiado lento'}")

    ### The same rectangles, taken from the static definition, for comparison ###

    escenario = sc.select_scene_class()
    _, _, sx, sy = escenario.select_ends_square(ESCENA)

    estaticos = [(min(px), max(px), min(py), max(py)) for px, py in zip(sx, sy)]

    print()
    print(f"  definicion estatica de {ESCENA}: {len(estaticos)} rectangulos")

    print()
    print("PRUEBA 2 - la geometria calculada contra lo que miden los infrarrojos")
    print()

    ### Prime the sensors so that buffered reads return real values ###

    handles_ir = []

    for fila in SW.NOMBRES_SENSORES_IR:

        handles_robot = []

        for nombre in fila:
            returnCode, handle = sim.simxGetObjectHandle(
                clientID, nombre, sim.simx_opmode_blocking)
            handles_robot.append(handle if returnCode == 0 else None)
            if returnCode == 0:
                sim.simxReadProximitySensor(clientID, handle,
                                            sim.simx_opmode_streaming)

        handles_ir.append(handles_robot)

    time.sleep(0.6)

    angulos = [math.radians(a) for a in SW.ANGULOS_IR_DEG]

    comparaciones = []

    for indice, nombre_robot in enumerate(["EVA_0", "EVA_0#0", "EVA_0#1"]):

        returnCode, handle = sim.simxGetObjectHandle(
            clientID, nombre_robot, sim.simx_opmode_blocking)
        returnCode, posicion = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)
        returnCode, orientacion = sim.simxGetObjectOrientation(
            clientID, handle, -1, sim.simx_opmode_blocking)

        ### EVA() adds pi to the chassis yaw to obtain the direction of travel ###

        rumbo = orientacion[2] + math.pi

        medidas = leer_infrarrojos(clientID, handles_ir[indice])

        for sensor, (medido, angulo) in enumerate(zip(medidas, angulos), start=1):

            theta = rumbo + SW.SIGNO_ANGULO_IR * angulo

            predicho = distancia_por_rayo(posicion[0], posicion[1], theta,
                                          estaticos)

            comparaciones.append((nombre_robot, sensor, medido, predicho))

    print("%-9s %7s %12s %12s %10s" % ("robot", "sensor", "medido", "predicho",
                                       "diferencia"))
    print("-" * 56)

    acuerdos = 0
    comparables = 0

    for nombre_robot, sensor, medido, predicho in comparaciones:

        if medido is None and predicho is None:
            estado = "ambos libres"
            acuerdos += 1
            comparables += 1
            texto_medido = texto_predicho = "  --  "
            texto_diferencia = "     -"

        elif medido is None or predicho is None:
            estado = "DISCREPA"
            comparables += 1
            texto_medido = f"{medido:.3f}" if medido is not None else "  --  "
            texto_predicho = f"{predicho:.3f}" if predicho is not None else "  --  "
            texto_diferencia = "     -"

        else:
            diferencia = abs(medido - predicho)
            dentro = diferencia <= TOLERANCIA_M
            acuerdos += dentro
            comparables += 1
            estado = "ok" if dentro else "DISCREPA"
            texto_medido = f"{medido:.3f}"
            texto_predicho = f"{predicho:.3f}"
            texto_diferencia = f"{diferencia:.3f}"

        print("%-9s %7d %12s %12s %10s  %s"
              % (nombre_robot, sensor, texto_medido, texto_predicho,
                 texto_diferencia, estado))

    print()
    print(f"  acuerdo: {acuerdos} de {comparables} "
          f"(tolerancia {TOLERANCIA_M} m)")

    sim.simxFinish(clientID)

    print()

    if comparables and acuerdos == comparables:
        print("VEREDICTO: la geometria estatica reproduce lo que miden los")
        print("sensores. Los descriptores se pueden calcular de ella.")
    else:
        print("VEREDICTO: hay discrepancias. Revisar antes de seguir, porque")
        print("todo el conjunto de datos dependeria de esta geometria.")
