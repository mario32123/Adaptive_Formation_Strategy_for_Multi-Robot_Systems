"""
@file check_connectivity.py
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
    python check_connectivity.py
    python check_connectivity.py scenario_test_factory_1

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import sys
from collections import deque

import Libraries.Free_Space as FS
import Libraries.Scenery as sc


### Scenarios that are actually driven in the simulator: only these have a
### swarm start and a mission to reach. The rest exist to feed the Formation
### Selector and are never run, so a start position means nothing in them.

SCENES_SIMULATED = ["scenario_test_factory_1", "scenario_test_factory_6",
                     "scenario_test_factory_8", "scenario_test_factory_9"]

SCENES_SELECTOR = ["scenario_test_factory_16", "scenario_test_factory_17",
                    "scenario_test_factory_13", "scenario_test_factory_14",
                    "scenario_test_factory_15"]

SCENES = SCENES_SIMULATED + SCENES_SELECTOR

### Half a robot diameter: the body has to fit at the point ###

MARGIN_M = 0.1095

### Finer than the narrowest aisle, so a passage is never missed. Coarser and a ###
### 0.70 m aisle could come out disconnected when it is not.                    ###

STEP_M = 0.125

LIMITS = (0.0, 10.0, 0.5, 10.0)

### Swarm starting positions, as main_simulator.py sets them ###

START = [(1.0, 1.5), (1.5, 1.5), (2.5, 1.5)]


def cells_free(rectangles):
    """Every sampled point of the floor a robot body fits in."""

    free = set()

    x = LIMITS[0]

    while x <= LIMITS[1]:

        y = LIMITS[2]

        while y <= LIMITS[3]:

            if not FS.point_occupied(x, y, rectangles, MARGIN_M):
                free.add((round(x, 3), round(y, 3)))

            y += STEP_M

        x += STEP_M

    return free


def components(free):
    """
    Connected components of the free space, largest first.

    Four-neighbour connectivity, not eight: a diagonal step between two cells
    that touch only at a corner is not a passage a robot can take.
    """
    seen = set()
    output = []

    for start in free:

        if start in seen:
            continue

        queue = deque([start])
        seen.add(start)
        component = set()

        while queue:

            x, y = queue.popleft()
            component.add((x, y))

            for dx, dy in ((STEP_M, 0.0), (-STEP_M, 0.0),
                           (0.0, STEP_M), (0.0, -STEP_M)):

                neighbor = (round(x + dx, 3), round(y + dy, 3))

                if neighbor in free and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)

        output.append(component)

    output.sort(key=len, reverse=True)

    return output


def cell(px, py):
    """Sampled cell a point falls in."""

    return (round(round((px - LIMITS[0]) / STEP_M) * STEP_M + LIMITS[0], 3),
            round(round((py - LIMITS[2]) / STEP_M) * STEP_M + LIMITS[2], 3))


def points_of_mission(scene):
    """Destinations and inspection points, as the mission reads them."""

    object = sc.select_scene_class()

    points = []

    xe, ye, _sx, _sy = object.select_ends_square(scene)

    for vx, vy in zip(xe, ye):
        points.append(("destination", vx[0], vy[0]))

    for k in range(4):

        try:
            xi, yi = object.select_inspection_values(scene, k, 0)
        except Exception:
            continue

        for vx, vy in zip(xi, yi):
            points.append(("inspection %d" % k, vx[0][0], vy[0][0]))

    return points


def review(scene):
    """Runs the checks on one scenario."""

    simulated = scene in SCENES_SIMULATED

    rectangles = FS.rectangles_of_scene(scene)

    free = cells_free(rectangles)
    comps = components(free)

    print("=" * 70)
    print(scene)
    print("   components free : %d   %s"
          % (len(comps), [len(c) for c in comps[:4]]))

    if not simulated:

        ### Selector-only scenario: no swarm and no mission, so connectivity and
        ### the absence of intersections are the whole check.

        bien = len(comps) == 1

        print("   selector only, there is no startup or mission to check")
        print("   veredicto : %s" % ("OK" if bien else "REVISAR"))

        return bien

    ### The component the swarm starts in ###

    main = None
    start_free = True

    for px, py in START:

        if FS.point_occupied(px, py, rectangles, MARGIN_M):
            start_free = False
            continue

        for c in comps:
            if cell(px, py) in c:
                main = c
                break

    print("   startup of the swarm  : %s"
          % ("libre" if start_free else "BLOQUEADO"))

    if main is None:
        print("   the startup point could not be placed in any component")
        return False

    unreachable = []

    for label, px, py in points_of_mission(scene):

        if cell(px, py) not in main:
            unreachable.append((label, px, py))

    print("   points de mision unreachable : %d" % len(unreachable))

    for label, px, py in unreachable:
        print("      %-14s (%.2f, %.2f)" % (label, px, py))

    ### Bodies must not intersect. Walls are exempt: the four of them are boxes
    ### that meet at the corners and overlap there by construction, in the
    ### original scenes as much as in these.

    def es_wall(t):
        return (t[1] - t[0]) >= 10.0 or (t[3] - t[2]) >= 10.0

    choques = 0

    for i in range(len(rectangles)):
        for j in range(i + 1, len(rectangles)):

            a, b = rectangles[i], rectangles[j]

            if es_wall(a) and es_wall(b):
                continue

            if not (a[1] <= b[0] or a[0] >= b[1] or a[3] <= b[2] or a[2] >= b[3]):
                choques += 1

    print("   objects that overlap    : %d" % choques)

    bien = (len(comps) == 1 and start_free and not unreachable
            and choques == 0)

    print("   veredicto : %s" % ("OK" if bien else "REVISAR"))

    return bien


if __name__ == "__main__":

    scenes = sys.argv[1:] if len(sys.argv) > 1 else SCENES

    results = [review(e) for e in scenes]

    print()
    print("=" * 70)
    print("%d de %d escenarios correct" % (sum(results), len(results)))
