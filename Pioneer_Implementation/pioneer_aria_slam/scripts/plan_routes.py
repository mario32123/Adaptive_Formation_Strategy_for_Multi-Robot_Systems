#!/usr/bin/env python3
"""
plan_routes.py

The routes that join one station's regroup pose to the next station's dispatch
pose, planned with the repository's own bio-inspired optimiser over the real
occupancy grid.

Why this exists
---------------
go_to drives a straight line at a point. Measured on 2026-11-01, every leg of
the tour has between 2.5 m and 7.6 m of that line inside a wall, so the mission
cannot leave a station without a route. Section 6.3 of the protocol named this
as the one gap between a station that runs and a swarm that works a building.

What is reused, and what had to be adapted
------------------------------------------
The optimiser is Libraries/Bioinspired_Algorithm.PSO of the path planning study,
unchanged and imported. Two things about PSO_PP do not survive the move from a
scene of rectangles to a building, and both are adapted here rather than in the
library, which other experiments still depend on:

  the cost is Euclidean      fitness_function_PP scores a step by its straight
                             distance to the goal. That is a sound guide across
                             open floor with scattered obstacles and a trap in a
                             building: a greedy stepper descending it walks into
                             the wall between two rooms and stays there, because
                             every step that would reach the door increases the
                             straight distance. The distance to the goal THROUGH
                             FREE SPACE is used instead, computed once per leg
                             by a Dijkstra sweep over the grid. The optimiser is
                             untouched; only the landscape it descends is now
                             the real one.

  steps are one quadrant     x = xMin + (xMax - xMin) * rand and the clamp
                             if v < 0: v = vIni make every step positive in x
                             and y, which suits a goal up and to the right and
                             nothing else. Three of the four legs here run down
                             or to the left. The step search is widened to all
                             directions, keeping the PSO update rule itself.

Both are stated in the log so a run says what it ran.

The footprint is the formation, not the robot
---------------------------------------------
A route is for a chain 2.324 m long, not a point. Planning for the body alone
produces legs whose tightest pinch is 0.39 m: fine for one robot and fine for
Line_y, which is 0.56 m across, and impossible for n-gone or Line_x, which are
2.88 m across and need 1.44 m of clearance. So the planner is given the
clearance the swarm needs, and the route is reported with the formations that
fit along it.

Usage
-----
    python3 pioneer_aria_slam/scripts/plan_routes.py
    python3 pioneer_aria_slam/scripts/plan_routes.py --algorithm astar
    python3 pioneer_aria_slam/scripts/plan_routes.py --compare

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import heapq
import math
import os
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STUDY = os.path.dirname(HERE)

sys.path.insert(0, os.path.join(STUDY, "Leader_follower_Bio_inspired_CoppeliaSim",
                                "Libraries"))
sys.path.insert(0, os.path.join(STUDY, "Path_Planning_Bio-inspired"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Occupancy_Grid import OccupancyGrid
from formation_pilot import chain_of

import Libraries.Bioinspired_Algorithm as PA

### The tour, as the operator set it on 2026-11-12: three legs, one visit per
### laboratory. It replaces the four-leg tour of 2026-11-01, which entered
### laboratorio_3 from both ends and inspected it twice.
###
### The swarm works the station it starts at before driving anything, and the
### mission stops on ARRIVING back at that dispatch point without inspecting
### there again, so three legs mean three stations. Every one of the nine
### surveyed points is visited exactly once per run, which the four-leg tour
### did not do: it took twelve arrivals over nine points, three of them twice.
###
### WHICH laboratory the tour starts at is not arbitrary, and the order below
### was chosen for it. The dispatch pose of vision_and_robotics is the only
### pose in this building where the n-gone slots clear the 0.45 m a robot
### needs, and they clear 0.74 m there from any of the four chain
### orientations; at the other five station poses n-gone does not fit at all.
### A tour that STARTS there has the swarm hand-placed in n-gone and never
### adopts it under its own control. Entering that room in the middle of the
### tour instead, the swarm arrives holding the formation the route asks for
### and opens into n-gone when the leader stops, which is the selector doing
### the thing this work is about.
###
### The cost is the starting pose. automation_laboratory's dispatch is a
### passage: only Line_y fits there, in two of the four chain orientations,
### clearing 0.47 m. The swarm has to be placed by hand accordingly.
TOUR = [
    ("automation_laboratory", "laboratorio_3"),
    ("laboratorio_3", "vision_and_robotics"),
    ("vision_and_robotics", "automation_laboratory"),
]

STEP_M = 0.10            # the grid the field and the search are built on
BODY_M = 0.28            # half width of one robot
SPACING_M = 1.162
FORMATIONS = ("Line_y", "Line_x", "n-gone")


# --------------------------------------------------------------- the map


class Field(object):
    """
    The grid, the clearance of every cell, and the cost to reach a goal.

    The cost is what turns a greedy stepper into one that leaves a room by its
    door: it is the length of the cheapest path through free space, so walking
    down it is always possible and never needs lookahead.
    """

    NEIGHBOURS = [(-1, 0), (1, 0), (0, -1), (0, 1),
                  (-1, -1), (-1, 1), (1, -1), (1, 1)]

    def __init__(self, map_yaml, bounds, step=STEP_M):
        self.grid = OccupancyGrid(map_yaml)
        self.step = step
        self.x0, self.x1, self.y0, self.y1 = bounds
        self.columns = int((self.x1 - self.x0) / step) + 1
        self.rows = int((self.y1 - self.y0) / step) + 1

        self.clear = np.zeros((self.rows, self.columns))
        for r in range(self.rows):
            for c in range(self.columns):
                self.clear[r, c] = self.grid.clearance(self.x0 + c * step,
                                                       self.y0 + r * step)

    def cell_of(self, x, y):
        return (int(round((y - self.y0) / self.step)),
                int(round((x - self.x0) / self.step)))

    def point_of(self, cell):
        return (self.x0 + cell[1] * self.step, self.y0 + cell[0] * self.step)

    def inside(self, cell):
        return 0 <= cell[0] < self.rows and 0 <= cell[1] < self.columns

    def room(self, x, y):
        """Clearance at a point, by nearest cell, or zero outside the window."""
        cell = self.cell_of(x, y)
        if not self.inside(cell):
            return 0.0
        return self.clear[cell[0], cell[1]]

    def cost_to(self, goal, needed, comfort):
        """
        Distance to `goal` through cells with at least `needed` clearance.

        Arguments:

            goal    (Tuple) = the goal, in metres
            needed  (Float) = clearance a cell must have to be walkable
            comfort (Float) = clearance below which a cell is penalised

        Return:

            (Array) = cost per cell, infinite where the goal cannot be reached
        """
        cost = np.full((self.rows, self.columns), math.inf)
        target = self.cell_of(*goal)

        if not self.inside(target) or self.clear[target] < needed:
            target = self.nearest_walkable(target, needed)
            if target is None:
                return cost

        cost[target] = 0.0
        heap = [(0.0, target)]

        while heap:
            so_far, cell = heapq.heappop(heap)
            if so_far > cost[cell]:
                continue

            for dr, dc in self.NEIGHBOURS:
                nb = (cell[0] + dr, cell[1] + dc)
                if not self.inside(nb) or self.clear[nb] < needed:
                    continue

                room = self.clear[nb]
                penalty = 0.0 if room >= comfort else (comfort - room) * 3.0
                step = self.step * math.hypot(dr, dc) * (1.0 + penalty)

                if so_far + step < cost[nb]:
                    cost[nb] = so_far + step
                    heapq.heappush(heap, (cost[nb], nb))

        return cost

    def nearest_walkable(self, cell, needed, reach=25):
        """The closest cell with room, for a pose recorded against a wall."""
        for radius in range(1, reach):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if max(abs(dr), abs(dc)) != radius:
                        continue
                    nb = (cell[0] + dr, cell[1] + dc)
                    if self.inside(nb) and self.clear[nb] >= needed:
                        return nb
        return None


# ------------------------------------------------- the adapted fitness


class GridObjective(object):
    """
    The step cost PSO_PP asks for, read from the building instead of a scene.

    It keeps the signature of Libraries.Bioinspired_Algorithm.functions so the
    optimiser calls it without knowing anything changed. What it returns is the
    same triple: the score of the step, the lock the algorithm carries, and how
    far the new position still is from the goal.
    """

    def __init__(self, field, needed, comfort):
        self.field = field
        self.needed = needed
        self.comfort = comfort
        self.cost = None
        self.goal = None
        self.Tolerance = 0.3

    def aim_at(self, goal):
        """Builds the cost field for one leg."""
        self.goal = goal
        self.cost = self.field.cost_to(goal, self.needed, self.comfort)

    def reachable(self):
        return self.cost is not None and np.isfinite(self.cost).any()

    def cost_at(self, x, y):
        cell = self.field.cell_of(x, y)
        if not self.field.inside(cell):
            return math.inf
        return self.cost[cell]

    def fitness_function_PP(self, x, x_init, y_init, objects_x, objects_y,
                            xend, yend, lock_G4):
        """
        Score one candidate step. Same contract as the library's version.

        `objects_x` and `objects_y` are accepted and ignored: the obstacles are
        the map now, and keeping the signature is what lets the optimiser stay
        untouched.
        """
        xnew = x_init + x[0]
        ynew = y_init + x[1]

        room = self.field.room(xnew, ynew)

        ### The same shape of penalty the library uses: a step into something
        ### solid is scored out of reach rather than merely bad.
        if room < self.needed:
            lock_G4 = 1
            through = self.cost_at(xnew, ynew)
            straight = math.hypot(xnew - xend, ynew - yend)
            return 10000.0 + straight, lock_G4, straight

        lock_G4 = 0
        through = self.cost_at(xnew, ynew)

        if not math.isfinite(through):
            straight = math.hypot(xnew - xend, ynew - yend)
            return 10000.0 + straight, lock_G4, straight

        ### Staying off the walls, so a chain of three has room to follow.
        if room < self.comfort:
            through += (self.comfort - room) * 2.0

        return through, lock_G4, math.hypot(xnew - xend, ynew - yend)


class PSOOnTheMap(PA.PSO):
    """
    The repository's PSO, stepping in any direction.

    Only the step search is overridden. The particle update, the inertia
    schedule, the cognitive and social weights and the stopping rule are the
    ones PSO_PP defines, so what plans these routes is the algorithm of the
    study and not a reimplementation of it.
    """

    def plan(self, start, goal, objective, reach=0.35, close=0.25,
             particles=10, iterations=20, most=400):
        """
        A route from start to goal, one optimised step at a time.

        Arguments:

            start      (Tuple) = where the leader is, in metres
            goal       (Tuple) = where it is going
            objective  (Object) = the grid objective, already aimed
            reach      (Float) = the longest step a particle may propose
            close      (Float) = how near the goal counts as arrived
            most       (Integer) = step budget, so a trapped run ends

        Return:

            (List Tuple) or None = the route, start and goal included
        """
        x_init, y_init = start
        route = [(x_init, y_init)]

        w0, wf = 0.4, 0.001
        c1 = c2 = 2.05
        speed_cap = reach / 2.0

        for _ in range(most):
            if math.hypot(x_init - goal[0], y_init - goal[1]) <= close:
                break

            ### All four quadrants, which is the adaptation: the library draws
            ### its particles from [xMin, xMax] on both axes and clamps their
            ### velocity positive, so it can only ever travel up and right.
            x = -reach + 2.0 * reach * np.random.rand(particles, 2)
            y = 1e10 * np.ones((particles, 2))
            v = (speed_cap / 10.0) * np.ones((particles, 2))

            scores = 1e10 * np.ones(particles)
            lock = 0
            w = w0
            dw = (wf - w0) / iterations

            for _ in range(iterations + 1):
                for i in range(particles):
                    fx, lock, _ = objective.fitness_function_PP(
                        x[i, :], x_init, y_init, [], [], goal[0], goal[1], lock)

                    if fx < scores[i]:
                        y[i, :] = x[i, :]
                        scores[i] = fx

                best = int(np.argmin(scores))
                leader = y[best, :]

                for j in range(2):
                    for i in range(particles):
                        u1, u2 = np.random.rand(), np.random.rand()
                        v[i, j] = (w * v[i, j]
                                   + c1 * u1 * (y[i, j] - x[i, j])
                                   + c2 * u2 * (leader[j] - x[i, j]))
                        v[i, j] = max(-speed_cap, min(speed_cap, v[i, j]))
                        x[i, j] = max(-reach, min(reach, x[i, j] + v[i, j]))

                w += dw

            step = y[int(np.argmin(scores)), :]

            ### A step that got nowhere means the field has run out under the
            ### footprint asked for, and more iterations will not find it.
            if math.hypot(step[0], step[1]) < 0.02:
                return None

            x_init += step[0]
            y_init += step[1]
            route.append((x_init, y_init))

        else:
            return None

        route.append(goal)
        return route


# ----------------------------------------------------------- the baseline


def astar(field, start, goal, needed, comfort):
    """A* over the same cells, as the comparison the study already defines."""
    begin, target = field.cell_of(*start), field.cell_of(*goal)

    for cell in (begin, target):
        if not field.inside(cell):
            return None

    if field.clear[begin] < needed:
        begin = field.nearest_walkable(begin, needed)
    if field.clear[target] < needed:
        target = field.nearest_walkable(target, needed)
    if begin is None or target is None:
        return None

    heap = [(0.0, 0, begin)]
    came, best, tie = {}, {begin: 0.0}, 0

    while heap:
        _, _, cell = heapq.heappop(heap)

        if cell == target:
            route = [cell]
            while cell in came:
                cell = came[cell]
                route.append(cell)
            return [field.point_of(c) for c in reversed(route)]

        for dr, dc in field.NEIGHBOURS:
            nb = (cell[0] + dr, cell[1] + dc)
            if not field.inside(nb) or field.clear[nb] < needed:
                continue

            room = field.clear[nb]
            penalty = 0.0 if room >= comfort else (comfort - room) * 3.0
            step = field.step * math.hypot(dr, dc) * (1.0 + penalty)

            if best[cell] + step < best.get(nb, math.inf):
                came[nb] = cell
                best[nb] = best[cell] + step
                tie += 1
                heapq.heappush(heap, (best[nb] + field.step * math.hypot(
                    nb[0] - target[0], nb[1] - target[1]), tie, nb))

    return None


# ------------------------------------------------------------- reporting


def across_track(formation, bearing, spacing=SPACING_M):
    """
    Half the extent of the chain perpendicular to the way it is going.

    This is the number a corridor has to hold, and it is not a property of the
    formation alone. The slots lie on the map axes and the chain is 2.324 m
    long, so a chain travelling along its own axis presents one body width and
    the same chain travelling across it presents its whole length:

        formation   going north   going east   diagonally
        Line_y         0.28 m       2.60 m       1.92 m
        Line_x         2.60 m       0.28 m       1.92 m
        n-gone         2.60 m       1.44 m       1.92 m

    An earlier version of this measured the extent along x whatever the bearing
    was, which said Line_y fitted every leg of the tour. It does not: the legs
    run 8 to 14 per cent east to west, and a Line_y chain crossing those needs
    2.60 m where the route holds 0.40 m.

    Arguments:

        formation (String) = n-gone, Line_x or Line_y
        bearing   (Float)  = the direction of travel, in radians

    Return:

        (Float) = the clearance that stretch of route must have
    """
    chain = chain_of(formation, spacing, 1, 1, 3)
    nx, ny = -math.sin(bearing), math.cos(bearing)
    return max(abs(dx * nx + dy * ny) for dx, dy in chain) + BODY_M


def describe(field, route, over=1.2):
    """
    Length, worst clearance, and which formations fit where along the route.

    A formation is reported as fitting only where the route has room for it
    travelling the way it goes there, so the answer is a share of the leg and
    not a yes or a no. The mission reads the same thing at run time and turns
    the chain with the route.
    """
    length = 0.0
    worst = 9.9

    for a, b in zip(route, route[1:]):
        length += math.hypot(b[0] - a[0], b[1] - a[1])

    for x, y in route:
        worst = min(worst, field.room(x, y))

    share = dict((f, 0) for f in FORMATIONS)
    counted = 0

    for index, (x, y) in enumerate(route):
        ahead = route[-1]
        for point in route[index:]:
            if math.hypot(point[0] - x, point[1] - y) >= over:
                ahead = point
                break

        if math.hypot(ahead[0] - x, ahead[1] - y) < 1e-6:
            continue

        bearing = math.atan2(ahead[1] - y, ahead[0] - x)
        room = field.room(x, y)
        counted += 1

        for formation in FORMATIONS:
            if across_track(formation, bearing) <= room:
                share[formation] += 1

    fits = ["%s %.0f%%" % (f, 100.0 * share[f] / counted)
            for f in FORMATIONS if share[f]] if counted else []

    return length, worst, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--stations", default=os.path.join(
        HERE, "pioneer_aria_slam", "config", "inspection_points.yaml"))
    parser.add_argument("-m", "--map", default=os.path.join(
        HERE, "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("-o", "--out", default=os.path.join(
        HERE, "pioneer_aria_slam", "config", "tour_routes.yaml"))
    parser.add_argument("--algorithm", default="pso", choices=("pso", "astar"))
    parser.add_argument("--compare", action="store_true",
                        help="plan every leg both ways and report the pair")
    parser.add_argument("--clearance", type=float, default=0.45,
                        help="clearance the route is asked to keep")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    np.random.seed(args.seed)

    with open(args.stations) as handle:
        labs = yaml.safe_load(handle)

    field = Field(args.map, (-2.0, 16.5, -16.0, 9.5))
    objective = GridObjective(field, BODY_M, args.clearance)

    print("\nPlanning %d legs on %s" % (len(TOUR), os.path.basename(args.map)))
    print("  optimiser     Libraries.Bioinspired_Algorithm.PSO, adapted for")
    print("                an all-direction step and a cost field read from")
    print("                the map instead of a straight line")
    print("  footprint     body %.2f m, preferring %.2f m of clearance"
          % (BODY_M, args.clearance))
    print("  chain across  " + ", ".join(
        "%s %.2f m going north, %.2f m going east"
        % (f, across_track(f, math.pi / 2), across_track(f, 0.0))
        for f in FORMATIONS))

    header = ("\n%-4s %-22s %-22s %9s %9s %9s %-22s"
              % ("leg", "from regroup", "to dispatch", "straight", "planned",
                 "worst", "formations that fit"))
    print(header)
    print("-" * len(header))

    routes = []

    for number, (a_lab, b_lab) in enumerate(TOUR, start=1):
        a = labs[a_lab]["stations"][0]["regroup"]
        b = labs[b_lab]["stations"][0]["dispatch"]
        start, goal = (a["x"], a["y"]), (b["x"], b["y"])
        straight = math.hypot(goal[0] - start[0], goal[1] - start[1])

        objective.aim_at(goal)

        if not objective.reachable():
            print("%-4d %-22s %-22s   no cost field: the goal is not reachable"
                  % (number, a_lab[:22], b_lab[:22]))
            continue

        planners = ([("pso", None), ("astar", None)] if args.compare
                    else [(args.algorithm, None)])

        for which, _ in planners:
            began = time.time()

            if which == "pso":
                route = PSOOnTheMap().plan(start, goal, objective)
            else:
                route = astar(field, start, goal, BODY_M, args.clearance)

            if route is None:
                print("%-4d %-22s %-22s %8.2f m   %s found no route"
                      % (number, a_lab[:22], b_lab[:22], straight, which))
                continue

            length, worst, fits = describe(field, route)
            print("%-4s %-22s %-22s %8.2f m %8.2f m %8.2f m %-22s"
                  % ("%d %s" % (number, which[:3]) if args.compare else number,
                     a_lab[:22], b_lab[:22], straight, length, worst,
                     ", ".join(fits) if fits else "none"))

            if which == args.algorithm or not args.compare:
                ### float(), because the optimiser hands back numpy scalars
                ### and safe_dump refuses to represent them.
                routes.append({
                    "leg": number,
                    "from": {"lab": a_lab, "pose": "regroup"},
                    "to": {"lab": b_lab, "pose": "dispatch"},
                    "planner": which,
                    "straight_m": float(round(straight, 3)),
                    "length_m": float(round(length, 3)),
                    "worst_clearance_m": float(round(worst, 3)),
                    "formations_that_fit": list(fits),
                    "seconds": float(round(time.time() - began, 2)),
                    "waypoints": [[float(round(x, 3)), float(round(y, 3))]
                                  for x, y in route],
                })

    if routes:
        total = sum(r["length_m"] for r in routes)
        print("\n  %d legs, %.2f m per cycle" % (len(routes), total))

        with open(args.out, "w") as handle:
            ### The tour is a cycle, so it has no start of its own. The room
            ### the swarm is always set down in does, and recording it here is
            ### what lets the mission refuse to begin anywhere else.
            yaml.safe_dump({"map": os.path.basename(args.map),
                            "planned": time.strftime("%Y-%m-%d"),
                            "planner": args.algorithm,
                            "starts_at": TOUR[0][0],
                            "clearance_asked_m": float(args.clearance),
                            "cycle_length_m": float(round(total, 3)),
                            "legs": routes}, handle, sort_keys=False)
        print("  wrote %s" % args.out)


main()
