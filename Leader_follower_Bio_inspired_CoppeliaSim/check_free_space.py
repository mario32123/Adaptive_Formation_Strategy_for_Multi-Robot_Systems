"""
@file check_free_space.py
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
    python check_free_space.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import time

import Libraries.sim as sim
import Libraries.Scenery as sc
import Libraries.Swarm_controller_coppeliasim as SW


SCENE = "scenario_test_factory_1"
PORT = 19999

### A ray is marched in small steps; finer than the smallest obstacle feature ###

STEP_RAY_M = 0.005
REACH_RAY_M = 1.0

TOLERANCE_M = 0.05


def read_obstacles_of_the_scene(clientID):
    """
    Obstacle rectangles as the simulator holds them, with the time it took.

    Return:

        (List, Float) = rectangles as (x0, x1, y0, y1), and the elapsed seconds
    """
    start = time.time()

    returnCode, handles, _, _, names = sim.simxGetObjectGroupData(
        clientID, sim.sim_appobj_object_type, 0, sim.simx_opmode_blocking)

    if returnCode != 0:
        return [], time.time() - start

    rectangles = []

    for handle, name in zip(handles, names):

        if not name.startswith("Cuboid"):
            continue

        returnCode, position = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)

        if returnCode != 0:
            continue

        limits = {}

        for parameter, key in [(21, "min_x"), (22, "min_y"),
                                 (24, "max_x"), (25, "max_y")]:
            _, value = sim.simxGetObjectFloatParameter(
                clientID, handle, parameter, sim.simx_opmode_blocking)
            limits[key] = value

        rectangles.append((position[0] + limits["min_x"],
                            position[0] + limits["max_x"],
                            position[1] + limits["min_y"],
                            position[1] + limits["max_y"]))

    return rectangles, time.time() - start


def point_occupied(x, y, rectangles):
    """Whether a point falls inside any rectangle."""

    for x0, x1, y0, y1 in rectangles:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True

    return False


def distance_per_ray(x, y, theta, rectangles, reach=REACH_RAY_M):
    """
    Distance to the first obstacle along a ray, or None when nothing is hit.

    Marching beats solving each rectangle analytically here: the cost is trivial
    at this resolution and it cannot disagree with point_occupied, which is what
    the rest of the pipeline uses.
    """
    steps = int(reach / STEP_RAY_M)

    for i in range(1, steps + 1):

        distance = i * STEP_RAY_M
        px = x + distance * math.cos(theta)
        py = y + distance * math.sin(theta)

        if point_occupied(px, py, rectangles):
            return distance

    return None


def read_infrared(clientID, handles):
    """Distance reported by each sensor of one robot, None where nothing is seen."""

    readings = []

    for handle in handles:

        returnCode, detects, point, _, _ = sim.simxReadProximitySensor(
            clientID, handle, sim.simx_opmode_buffer)

        if returnCode != 0 or not detects:
            readings.append(None)
            continue

        readings.append(math.sqrt(point[0] ** 2 + point[1] ** 2 + point[2] ** 2))

    return readings


if __name__ == "__main__":

    sim.simxFinish(-1)
    clientID = sim.simxStart("127.0.0.1", PORT, True, True, 5000, 5)

    if clientID == -1:
        print("No connection to CoppeliaSim.")
        raise SystemExit(1)

    print("TEST 1 - read the geometry of the scene live")
    print()

    rectangles, seconds = read_obstacles_of_the_scene(clientID)

    print(f"  obstaculos leidos : {len(rectangles)}")
    print(f"  tiempo            : {seconds:.2f} s")
    print(f"  veredicto         : "
          f"{'workable, it is read once at the start' if seconds < 30 else 'too slow'}")

    ### The same rectangles, taken from the static definition, for comparison ###

    scenario = sc.select_scene_class()
    _, _, sx, sy = scenario.select_ends_square(SCENE)

    static = [(min(px), max(px), min(py), max(py)) for px, py in zip(sx, sy)]

    print()
    print(f"  definicion estatica de {SCENE}: {len(static)} rectangulos")

    print()
    print("TEST 2 - the computed geometry against what the infrared sensors measure")
    print()

    ### Prime the sensors so that buffered reads return real values ###

    handles_ir = []

    for row in SW.NAMES_SENSORS_IR:

        handles_robot = []

        for name in row:
            returnCode, handle = sim.simxGetObjectHandle(
                clientID, name, sim.simx_opmode_blocking)
            handles_robot.append(handle if returnCode == 0 else None)
            if returnCode == 0:
                sim.simxReadProximitySensor(clientID, handle,
                                            sim.simx_opmode_streaming)

        handles_ir.append(handles_robot)

    time.sleep(0.6)

    angles = [math.radians(a) for a in SW.ANGLES_IR_DEG]

    comparisons = []

    for index, name_robot in enumerate(["EVA_0", "EVA_0#0", "EVA_0#1"]):

        returnCode, handle = sim.simxGetObjectHandle(
            clientID, name_robot, sim.simx_opmode_blocking)
        returnCode, position = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)
        returnCode, orientation = sim.simxGetObjectOrientation(
            clientID, handle, -1, sim.simx_opmode_blocking)

        ### EVA() adds pi to the chassis yaw to obtain the direction of travel ###

        heading = orientation[2] + math.pi

        measures = read_infrared(clientID, handles_ir[index])

        for sensor, (measured, angle) in enumerate(zip(measures, angles), start=1):

            theta = heading + SW.SIGN_ANGLE_IR * angle

            predicho = distance_per_ray(position[0], position[1], theta,
                                          static)

            comparisons.append((name_robot, sensor, measured, predicho))

    print("%-9s %7s %12s %12s %10s" % ("robot", "sensor", "measured", "predicho",
                                       "difference"))
    print("-" * 56)

    agreements = 0
    comparable = 0

    for name_robot, sensor, measured, predicho in comparisons:

        if measured is None and predicho is None:
            state = "ambos free"
            agreements += 1
            comparable += 1
            text_measured = text_predicho = "  --  "
            text_difference = "     -"

        elif measured is None or predicho is None:
            state = "DISCREPA"
            comparable += 1
            text_measured = f"{measured:.3f}" if measured is not None else "  --  "
            text_predicho = f"{predicho:.3f}" if predicho is not None else "  --  "
            text_difference = "     -"

        else:
            difference = abs(measured - predicho)
            inside = difference <= TOLERANCE_M
            agreements += inside
            comparable += 1
            state = "ok" if inside else "DISCREPA"
            text_measured = f"{measured:.3f}"
            text_predicho = f"{predicho:.3f}"
            text_difference = f"{difference:.3f}"

        print("%-9s %7d %12s %12s %10s  %s"
              % (name_robot, sensor, text_measured, text_predicho,
                 text_difference, state))

    print()
    print(f"  acuerdo: {agreements} de {comparable} "
          f"(tolerancia {TOLERANCE_M} m)")

    sim.simxFinish(clientID)

    print()

    if comparable and agreements == comparable:
        print("VERDICT, the static geometry reproduces what the sensors")
        print("measure. The descriptors can be computed from it.")
    else:
        print("VERDICT, there are discrepancies. Look into them first, because")
        print("the whole dataset would rest on this geometry.")
