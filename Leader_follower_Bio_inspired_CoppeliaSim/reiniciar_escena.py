"""
@file reiniciar_escena.py
@brief Gives the next run a pristine scene, by relaunching CoppeliaSim.

Why this exists
---------------
A run that ends with a robot pinned against a wall leaves it there: stopping the
simulation does NOT restore the start pose in these scenes, so the next run would
begin from the wreck and its metrics would not be comparable with earlier ones.

Two shortcuts do not work here and are deliberately not used:

  * simxLoadScene is refused by this build over the remote API (error 8).
  * simxStopSimulation kills the remote API server, because it is started by the
    in-scene script and only lives while the simulation runs. After calling it,
    nothing listens on the port and the session can only be recovered by
    relaunching the simulator anyway.

So the reset is a relaunch: close CoppeliaSim, reopen it on the scene, start the
simulation over the API, and verify the swarm is at its start pose.

Usage:
    python reiniciar_escena.py [escena.ttt]

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import os
import subprocess
import sys
import time

import Libraries.sim as sim
import Libraries.Swarm_controller_coppeliasim as SW


PUERTO = 19999
EJECUTABLE = r"C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe"
ESCENA_POR_DEFECTO = os.path.join("scenerios", "Scenario_Factory_1.ttt")

### Start pose of Scenario_Factory_1, used only to verify the relaunch ###

### Updated on 2026-09-13: the swarm now starts inside the left aisle, as set in
### main_coppeliasim.py (x_init, y_init) and saved in the scene. Starting where
### the old pose was left the leader planner unable to enter the corridor.

### Robots 0 and 1 swapped the same day, in main_coppeliasim.py and in the saved
### scene: with robot 0 above and robot 1 below, forming Line_y under the leader
### made their paths cross at the start.

POSE_ESPERADA = [("EVA_0", 0.300, 1.500),
                 ("EVA_0#0", 0.250, 2.000),
                 ("EVA_0#1", 0.600, 2.000)]

### The other scenes start from the pose set for them in main_coppeliasim.py
### (x_init, y_init of scenes 6, 8 and 9) and saved in their .ttt files. Verifying
### every scene against the pose of Scenario_Factory_1 aborted every repetition of
### a campaign on another scene as "scene not ready".

POSE_OTRAS_ESCENAS = [("EVA_0", 1.000, 1.500),
                      ("EVA_0#0", 1.500, 1.000),
                      ("EVA_0#1", 2.000, 1.500)]

### Four-robot copy of Scenario_Factory_1 for the adaptability experiments: the
### three robots keep their pose and EVA_0#2 waits in the lower corridor.

POSE_ESCENA_1_CUATRO_ROBOTS = POSE_ESPERADA + [("EVA_0#2", 5.000, 1.000)]


def pose_de_escena(escena):
    """Start pose to verify for a scene file; Scenario_Factory_1 has its own."""

    if os.path.basename(escena) == "Scenario_Factory_1.ttt":
        return POSE_ESPERADA

    if os.path.basename(escena) == "Scenario_Factory_1_4robots.ttt":
        return POSE_ESCENA_1_CUATRO_ROBOTS

    return POSE_OTRAS_ESCENAS

TOLERANCIA_M = 0.05
INTENTOS_CONEXION = 25
INTENTOS_ARRANQUE = 15
ESPERA_ARRANQUE_S = 6.0
ESPERA_ENTRE_INTENTOS_S = 8.0


def cerrar_simulador():
    """Closes any running CoppeliaSim, ignoring the case where none is open."""

    subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Stop-Process -Name coppeliaSim -Force -ErrorAction SilentlyContinue"],
        capture_output=True)

    time.sleep(4.0)


def abrir_simulador(escena):
    """Launches CoppeliaSim on the given scene."""

    ### -s makes CoppeliaSim open the scene ready to run. Without it the remote
    ### API server never comes up on this build and the port stays silent.
    ###
    ### The pipes matter as much as the flag. A caller that runs this script with
    ### capture_output=True waits for its pipes to close, and a child launched
    ### without redirection INHERITS them: CoppeliaSim then holds them open for as
    ### long as it lives, so the caller blocks forever even though this script has
    ### already exited. Handing the simulator its own null streams breaks that.

    subprocess.Popen([EJECUTABLE, "-s", os.path.abspath(escena)],
                     stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)

    time.sleep(15.0)


def esperar_conexion():
    """Returns a clientID once the remote API answers, or -1 after giving up."""

    for intento in range(1, INTENTOS_CONEXION + 1):

        if intento % 5 == 0:
            print(f"  waiting for the simulator ({intento}/{INTENTOS_CONEXION})...",
                  flush=True)

        sim.simxFinish(-1)
        clientID = sim.simxStart("127.0.0.1", PUERTO, True, True, 3000, 5)

        if clientID != -1:

            returnCode, handle = sim.simxGetObjectHandle(
                clientID, POSE_ESPERADA[0][0], sim.simx_opmode_blocking)

            if returnCode == 0:
                return clientID

            sim.simxFinish(clientID)

        time.sleep(ESPERA_ENTRE_INTENTOS_S)

    return -1


def verificar(clientID):
    """Checks the swarm really is at its start pose, and reports each robot."""

    correctos = 0

    for nombre, x, y in POSE_ESPERADA:

        returnCode, handle = sim.simxGetObjectHandle(
            clientID, nombre, sim.simx_opmode_blocking)
        returnCode, posicion = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)

        desvio = math.hypot(posicion[0] - x, posicion[1] - y)

        if desvio < TOLERANCIA_M:
            correctos += 1
            estado = "OK"
        else:
            estado = f"OFF BY {desvio:.3f} m"

        print(f"  {nombre:<9} ({posicion[0]:+.3f}, {posicion[1]:+.3f})  {estado}")

    return correctos == len(POSE_ESPERADA)


if __name__ == "__main__":

    escena = sys.argv[1] if len(sys.argv) > 1 else ESCENA_POR_DEFECTO

    ### Module level: esperar_conexion() and verificar() read this name ###

    POSE_ESPERADA = pose_de_escena(escena)

    if not os.path.exists(escena):
        print(f"Scene not found: {escena}")
        raise SystemExit(1)

    print(f"Relaunching CoppeliaSim on {escena} ...")

    cerrar_simulador()
    abrir_simulador(escena)

    clientID = esperar_conexion()

    if clientID == -1:
        print("The simulator did not answer on port "
              f"{PUERTO} after the relaunch.")
        raise SystemExit(1)

    ### The scene opens stopped even with -s, so the run is started here.
    ###
    ### One start command and a fixed sleep is not enough: right after a cold load
    ### the scene can accept the command and still not be running when the state is
    ### read. So the start is retried until the server actually reports it, which
    ### is the only evidence that matters.

    corriendo = False

    ### Accepting connections and resolving handles does not mean the scene will
    ### accept a start command yet: measured on a cold load, the port answers and
    ### handles resolve while starting still does nothing for another minute. So
    ### the retries are spaced generously rather than tightly.

    for intento in range(1, INTENTOS_ARRANQUE + 1):

        codigo = sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)
        time.sleep(2.0)

        corriendo = SW.simulacion_corriendo(clientID)

        if corriendo:
            break

        print(f"  not running yet (err {codigo}), "
              f"retry {intento}/{INTENTOS_ARRANQUE}", flush=True)

        time.sleep(ESPERA_ARRANQUE_S)

    print(f"Simulation running: {corriendo}")
    todo_bien = verificar(clientID) and corriendo

    sim.simxFinish(clientID)

    print()
    print("Scene ready." if todo_bien else "WARNING: the scene is not ready.")
    raise SystemExit(0 if todo_bien else 1)
