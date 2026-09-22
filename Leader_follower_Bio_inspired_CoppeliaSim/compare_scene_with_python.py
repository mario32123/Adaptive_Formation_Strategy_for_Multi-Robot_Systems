"""
@file compare_scene_with_python.py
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
    python compare_scene_with_python.py scenario_test_factory_1

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import sys

import Libraries.sim as sim
import Libraries.Scenery as sc


PORT = 19999

### Below this, the difference is not worth a manual edit ###

THRESHOLD_M = 0.02


### The scenes name the three families differently, and the Python drawing code
### colours them: walls in red, obstacles in blue, machines in cyan. Matching on
### "Cuboid" alone missed obstacles created later as Obstaculo_N and reported them
### as absent from a scene where they were present.

FAMILIES_OBSTACLE = ("cuboid", "wall", "obstaculo", "obstacle", "object", "machine")


def es_obstacle(name):
    """Whether a scene object is one of the obstacles the planner models."""

    lowercase = name.lower()

    return any(family in lowercase for family in FAMILIES_OBSTACLE)


def read_obstacles(clientID):
    """
    Every obstacle with its pose and its world-aligned extent.

    Return:

        (List Dict) = name, centre, world extent, local size and yaw
    """
    returnCode, handles, _, _, names = sim.simxGetObjectGroupData(
        clientID, sim.sim_appobj_object_type, 0, sim.simx_opmode_blocking)

    if returnCode != 0:
        return []

    objects = []

    for handle, name in zip(handles, names):

        if not es_obstacle(name):
            continue

        _, position = sim.simxGetObjectPosition(
            clientID, handle, -1, sim.simx_opmode_blocking)
        _, orientation = sim.simxGetObjectOrientation(
            clientID, handle, -1, sim.simx_opmode_blocking)

        limits = {}

        for parameter, key in [(21, "min_x"), (22, "min_y"),
                                 (24, "max_x"), (25, "max_y")]:
            _, value = sim.simxGetObjectFloatParameter(
                clientID, handle, parameter, sim.simx_opmode_blocking)
            limits[key] = value

        side_own_x = limits["max_x"] - limits["min_x"]
        side_own_y = limits["max_y"] - limits["min_y"]

        ### A quarter turn swaps the two horizontal sides as the world sees them ###

        turn = abs(math.degrees(orientation[2])) % 180.0
        rotated = 45.0 < turn < 135.0

        side_world_x = side_own_y if rotated else side_own_x
        side_world_y = side_own_x if rotated else side_own_y

        objects.append({
            "name": name,
            "cx": position[0],
            "cy": position[1],
            "mundo_x": side_world_x,
            "mundo_y": side_world_y,
            "propio_x": side_own_x,
            "propio_y": side_own_y,
            "rotated": rotated,
        })

    return objects


def match(objects, rectangles):
    """
    One-to-one assignment between scene objects and Python rectangles.

    Nearest-neighbour alone would let two objects claim the same rectangle and
    leave another unmatched, which would then be reported as a huge correction.
    Pairs are therefore taken in order of increasing distance, each rectangle
    being consumed once.
    """
    candidates = []

    for index_object, object in enumerate(objects):
        for index_rect, (x0, x1, y0, y1) in enumerate(rectangles):

            center_x = (x0 + x1) / 2.0
            center_y = (y0 + y1) / 2.0

            cost = (abs(object["cx"] - center_x)
                     + abs(object["cy"] - center_y)
                     + abs(object["mundo_x"] - (x1 - x0))
                     + abs(object["mundo_y"] - (y1 - y0)))

            candidates.append((cost, index_object, index_rect))

    candidates.sort()

    assigned_object = {}
    used_rect = set()

    for cost, index_object, index_rect in candidates:

        if index_object in assigned_object or index_rect in used_rect:
            continue

        assigned_object[index_object] = index_rect
        used_rect.add(index_rect)

    return assigned_object


if __name__ == "__main__":

    scene = sys.argv[1] if len(sys.argv) > 1 else "scenario_test_factory_1"

    scenario = sc.select_scene_class()

    try:
        _, _, sx, sy = scenario.select_ends_square(scene)
    except Exception as exception:
        print(f"No se pudo leer {scene} de Scenery.py: {exception}")
        raise SystemExit(1)

    rectangles = [(min(px), max(px), min(py), max(py))
                   for px, py in zip(sx, sy)]

    sim.simxFinish(-1)
    clientID = sim.simxStart("127.0.0.1", PORT, True, True, 5000, 5)

    if clientID == -1:
        print("No connection to CoppeliaSim.")
        raise SystemExit(1)

    objects = read_obstacles(clientID)
    sim.simxFinish(clientID)

    print(f"ESCENA: {scene}")
    print(f"objetos en la escena: {len(objects)}   "
          f"rectangulos en Python: {len(rectangles)}")
    print()

    if len(objects) != len(rectangles):
        print("WARNING, the counts differ, so some object will be left unmatched.")
        print()

    assignment = match(objects, rectangles)

    rows = []

    for index, object in enumerate(objects):

        index_rect = assignment.get(index)

        if index_rect is None:
            rows.append((None, object["name"], None, None))
            continue

        x0, x1, y0, y1 = rectangles[index_rect]

        target_cx = (x0 + x1) / 2.0
        target_cy = (y0 + y1) / 2.0

        ### Sides in the frame the dialogue edits: a quarter turn swaps them ###

        if object["rotated"]:
            target_width = y1 - y0
            target_length = x1 - x0
        else:
            target_width = x1 - x0
            target_length = y1 - y0

        worst = max(abs(object["cx"] - target_cx),
                   abs(object["cy"] - target_cy),
                   abs(object["propio_x"] - target_width),
                   abs(object["propio_y"] - target_length))

        rows.append((worst, object["name"],
                      (target_cx, target_cy, target_width, target_length),
                      object))

    rows.sort(key=lambda f: f[1])

    print("VALUES EVERY OBJECT SHOULD HAVE")
    print()
    print("%-13s %8s %8s %8s %8s   %s"
          % ("object", "x", "y", "width", "length", "state"))
    print("-" * 66)

    pending = 0

    for worst, name, target, object in rows:

        if target is None:
            print(f"{name:<13}  sin pareja en la definicion de Python")
            continue

        cx, cy, width, length = target

        if worst < THRESHOLD_M:
            state = "ya correcto"
        else:
            state = f"cambiar ({worst:.2f} m)"
            pending += 1

        print("%-13s %8.2f %8.2f %8.2f %8.2f   %s"
              % (name, cx, cy, width, length, state))

    ### Rectangles with no object at all: these have to be created, not moved ###

    without_object = [i for i in range(len(rectangles))
                  if i not in set(assignment.values())]

    if without_object:
        print()
        print("MISSING FROM THE SCENE, they have to be created")
        for i in without_object:
            x0, x1, y0, y1 = rectangles[i]
            print("   center (%5.2f,%5.2f)   tamano %4.2f x %4.2f"
                  % ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))

    print()
    print(f"objetos que requieren ajuste: {pending} de {len(objects)}")
    print()
    print("The sides are given in the frame of the object, which is the one the")
    print("CoppeliaSim dialog edits. On those marked (rotated) it already carries the")
    print("swap of sides with respect to the world.")
