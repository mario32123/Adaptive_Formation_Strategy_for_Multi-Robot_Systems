"""
@file restart_scene.py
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
    python restart_scene.py [escena.ttt]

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


PORT = 19999
EXECUTABLE = r"C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe"
SCENE_PER_DEFAULT = os.path.join("scenarios", "Scenario_Factory_1.ttt")

### Start pose of Scenario_Factory_1, used only to verify the relaunch ###

### Updated on 2026-09-13: the swarm now starts inside the left aisle, as set in
### main_coppeliasim.py (x_init, y_init) and saved in the scene. Starting where
### the old pose was left the leader planner unable to enter the corridor.

### Robots 0 and 1 swapped the same day, in main_coppeliasim.py and in the saved
### scene: with robot 0 above and robot 1 below, forming Line_y under the leader
### made their paths cross at the start.

POSE_EXPECTED = [("EVA_0", 0.300, 1.500),
                 ("EVA_0#0", 0.250, 2.000),
                 ("EVA_0#1", 0.600, 2.000)]

### The other scenes start from the pose set for them in main_coppeliasim.py
### (x_init, y_init of scenes 6, 8 and 9) and saved in their .ttt files. Verifying
### every scene against the pose of Scenario_Factory_1 aborted every repetition of
### a campaign on another scene as "scene not ready".

POSE_OTHER_SCENES = [("EVA_0", 1.000, 1.500),
                      ("EVA_0#0", 1.500, 1.000),
                      ("EVA_0#1", 2.000, 1.500)]

### Four-robot copy of Scenario_Factory_1 for the adaptability experiments: the
### three robots keep their pose and EVA_0#2 waits in the lower corridor.

POSE_SCENE_1_FOUR_ROBOTS = POSE_EXPECTED + [("EVA_0#2", 5.000, 1.000)]


def pose_of_scene(scene):
    """Start pose to verify for a scene file; Scenario_Factory_1 has its own."""

    if os.path.basename(scene) == "Scenario_Factory_1.ttt":
        return POSE_EXPECTED

    if os.path.basename(scene) == "Scenario_Factory_1_4robots.ttt":
        return POSE_SCENE_1_FOUR_ROBOTS

    return POSE_OTHER_SCENES

TOLERANCE_M = 0.05
ATTEMPTS_CONNECTION = 25
ATTEMPTS_STARTUP = 15
WAIT_STARTUP_S = 6.0
WAIT_BETWEEN_ATTEMPTS_S = 8.0


def close_simulator():
    """Closes any running CoppeliaSim, ignoring the case where none is open."""

    subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Stop-Process -Name coppeliaSim -Force -ErrorAction SilentlyContinue"],
        capture_output=True)

    time.sleep(4.0)


def open_file_simulator(scene):
    """Launches CoppeliaSim on the given scene."""

    ### -s makes CoppeliaSim open the scene ready to run. Without it the remote
    ### API server never comes up on this build and the port stays silent.
    ###
    ### The pipes matter as much as the flag. A caller that runs this script with
    ### capture_output=True waits for its pipes to close, and a child launched
    ### without redirection INHERITS them: CoppeliaSim then holds them open for as
    ### long as it lives, so the caller blocks forever even though this script has
    ### already exited. Handing the simulator its own null streams breaks that.

    subprocess.Popen([EXECUTABLE, "-s", os.path.abspath(scene)],
                     stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)

    time.sleep(15.0)


def wait_connection():
    """Returns a clientID once the remote API answers, or -1 after giving up."""

    for attempt in range(1, ATTEMPTS_CONNECTION + 1):

        if attempt % 5 == 0:
            print(f"  waiting for the simulator ({attempt}/{ATTEMPTS_CONNECTION})...",
                  flush=True)

        sim.simxFinish(-1)
        clientID = sim.simxStart("127.0.0.1", PORT, True, True, 3000, 5)

        if clientID != -1:

            returnCode, handle = sim.simxGetObjectHandle(
                clientID, POSE_EXPECTED[0][0], sim.simx_opmode_blocking)

            if returnCode == 0:
                return clientID

            sim.simxFinish(clientID)

        time.sleep(WAIT_BETWEEN_ATTEMPTS_S)

    return -1


def check(clientID):
    """Checks the swarm really is at its start pose, and reports each robot."""

    correct = 0

    for name, x, y in POSE_EXPECTED:

        returnCode, handle = sim.simxGetObjectHandle(
            clientID, name, sim.simx_opmode_blocking)
        returnCode, position = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)

        deviation = math.hypot(position[0] - x, position[1] - y)

        if deviation < TOLERANCE_M:
            correct += 1
            state = "OK"
        else:
            state = f"OFF BY {deviation:.3f} m"

        print(f"  {name:<9} ({position[0]:+.3f}, {position[1]:+.3f})  {state}")

    return correct == len(POSE_EXPECTED)


if __name__ == "__main__":

    scene = sys.argv[1] if len(sys.argv) > 1 else SCENE_PER_DEFAULT

    ### Module level: wait_connection() and check() read this name ###

    POSE_EXPECTED = pose_of_scene(scene)

    if not os.path.exists(scene):
        print(f"Scene not found: {scene}")
        raise SystemExit(1)

    print(f"Relaunching CoppeliaSim on {scene} ...")

    close_simulator()
    open_file_simulator(scene)

    clientID = wait_connection()

    if clientID == -1:
        print("The simulator did not answer on port "
              f"{PORT} after the relaunch.")
        raise SystemExit(1)

    ### The scene opens stopped even with -s, so the run is started here.
    ###
    ### One start command and a fixed sleep is not enough: right after a cold load
    ### the scene can accept the command and still not be running when the state is
    ### read. So the start is retried until the server actually reports it, which
    ### is the only evidence that matters.

    running = False

    ### Accepting connections and resolving handles does not mean the scene will
    ### accept a start command yet: measured on a cold load, the port answers and
    ### handles resolve while starting still does nothing for another minute. So
    ### the retries are spaced generously rather than tightly.

    for attempt in range(1, ATTEMPTS_STARTUP + 1):

        code = sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)
        time.sleep(2.0)

        running = SW.simulation_running(clientID)

        if running:
            break

        print(f"  not running yet (err {code}), "
              f"retry {attempt}/{ATTEMPTS_STARTUP}", flush=True)

        time.sleep(WAIT_STARTUP_S)

    print(f"Simulation running: {running}")
    all_bien = check(clientID) and running

    sim.simxFinish(clientID)

    print()
    print("Scene ready." if all_bien else "WARNING: the scene is not ready.")
    raise SystemExit(0 if all_bien else 1)
