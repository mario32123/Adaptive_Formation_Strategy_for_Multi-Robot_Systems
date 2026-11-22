#!/usr/bin/env python3
"""
check_avoidance_on_map.py

Drives a Pioneer-sized robot through the real SLAM map with the avoidance law,
so the law can be judged before a battery is spent on it.

Why this exists
---------------
The law was written for the EVA, a disc of 0.11 m, among isolated rectangles in
open factory scenes. A Pioneer is 0.280 m and the building it has to work in is
tight: measured on this map, a reaction distance of 0.76 m, which is what simply
scaling the EVA value by the radius gives, puts the law inside its reaction
distance over 84 % of the space a Pioneer can reach. Even the unscaled 0.30 m
reaches 52 %. The law will therefore be firing almost always, which is not the
regime it was tuned in, and the question is whether it degrades gracefully.

The two things this is built to answer
--------------------------------------
Which reaction distance behaves in this building, and whether the side rule
survives a symmetric corridor. In a corridor the repulsive terms of the two
walls cancel on their own; the tangential terms cancel only when both walls are
given the same side, and turn into a constant unexplained rotation when they are
not. Without rectangles there are no faces to pick a side from, so that rule had
to be replaced, and this is where the replacement is judged.

What an obstacle is here
------------------------
Not a rectangle. A contiguous group of laser returns, which is what a lidar
actually delivers and what the real implementation will cluster. The nearest
point of each group is the q_o the equations need. Keying the remembered side on
the group's nearest point, rounded to half a metre, keeps the commitment stable
while the robot slides along one wall and lets it change at a genuinely
different part of the building.

What this is not
----------------
Kinematics only: velocities are integrated, nothing is simulated about mass,
slip or the skid-steer asymmetry both robots were measured to have. A route
that fails here fails on the floor too; one that works here still has to be
driven.

Usage:
    python check_avoidance_on_map.py
    python check_avoidance_on_map.py --sweep
    python check_avoidance_on_map.py --react 0.40 --trace trace.csv

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import Libraries.Occupancy_Grid as OG


### ------------------------------------------------------------- the robot

RADIUS_BODY_M = 0.280
SPEED_MAX_MS = 0.25
TURN_MAX_RADS = 0.6
PERIOD_S = 0.05                     # the 50 ms the protocol fixes as a criterion

### ------------------------------------------------------------- the laser

### The real RPLIDAR gives 720 returns. Half of them is 2 degrees apart, which
### at a metre is 3.5 cm between neighbours, well inside GAP_CLUSTER_M, and it
### halves the cost of a sweep that raycasts several hundred thousand times.

BEAMS = 180
RANGE_MAX_M = 12.0
GAP_CLUSTER_M = 0.25                # a jump in range this big starts a new group

### --------------------------------------------------------------- the law

GAIN_AVOIDANCE = 3.0                # G
WEIGHT_REPULSION = 0.5              # lambda
SATURATION = 1.5                    # the min(1.5, .) of the weight
FACTOR_SPEED_MIN = 0.30             # the 0.3 floor of kappa
COS_AHEAD = 0.5                     # 60 degrees, what counts as ahead for kappa
COS_BEHIND = 0.3                    # what counts as already left behind
MARGIN_HARD_M = 0.15                # hard margin, scaled from the EVA's 0.10
KEY_ROUNDING_M = 0.5                # how coarsely the remembered side is keyed

### A teammate is not a wall. It has a body of its own, so contact is two radii
### rather than one, and it is approached much closer on purpose: a formation
### slot one spacing away is meant to be close, and treating the neighbour as an
### obstacle at that range would fight the formation it is trying to hold.
###
### The EVA values are 0.22 contact, 0.15 and 0.10 influence, 0.05 and 0.03
### margin. Scaled by the ratio of the radii, 2.55.

CONTACT_TEAMMATE_M = 2.0 * RADIUS_BODY_M          # 0.560
INFLUENCE_TEAMMATE_FORMATION_M = 0.38
INFLUENCE_TEAMMATE_RUNNING_M = 0.26
MARGIN_TEAMMATE_FORMATION_M = 0.13
MARGIN_TEAMMATE_RUNNING_M = 0.08
COS_SAME_DIRECTION = 0.7            # about 45 degrees

ARRIVAL_M = 0.15

### Heading errors below this are not worth turning for. Without it the
### follower reverses its turn every few tenths of a second while tracking a
### slot that is itself moving, which costs nothing in a kinematic model and
### costs slip on a skid-steer. Measured on the real pair, 46 % of the control
### steps of the second pilot run were spent turning rather than closing.

TURN_DEADBAND_RAD = 0.0


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Laser:
    """A 360 degree scan raycast on the occupancy grid."""

    def __init__(self, grid):
        self.grid = grid
        self.step = grid.resolution

    def scan(self, px, py, heading):
        """
        Ranges at BEAMS angles, RANGE_MAX_M where nothing is hit.

        Return:

            (List Float) = range per beam, beam k at heading + 2*pi*k/BEAMS
        """
        ### Sphere tracing: the clearance at a point is a safe distance to jump
        ### along any ray from it, so open space is crossed in a few iterations
        ### instead of one per cell. Exact to the resolution either way.

        ranges = []

        for k in range(BEAMS):
            angle = heading + 2.0 * math.pi * k / BEAMS
            cx, cy = math.cos(angle), math.sin(angle)

            reach = 0.0
            while reach < RANGE_MAX_M:
                clear = self.grid.clearance(px + cx * reach, py + cy * reach)
                if clear <= self.step:
                    break
                reach += max(clear, self.step)

            ranges.append(min(reach, RANGE_MAX_M))

        return ranges


def obstacles_from_scan(ranges, px, py, heading):
    """
    One obstacle per contiguous group of returns, at its nearest point.

    A group ends where the range jumps by more than GAP_CLUSTER_M, which is how
    a doorway separates the wall on one side from the wall on the other. The
    first and last beams belong to the same group when the scan wraps.

    Return:

        (List Tuple) = (key, qx, qy, distance) per obstacle, nearest first
    """
    points = []
    for k, r in enumerate(ranges):
        if r >= RANGE_MAX_M:
            points.append(None)
            continue
        angle = heading + 2.0 * math.pi * k / BEAMS
        points.append((px + r * math.cos(angle), py + r * math.sin(angle), r))

    groups, current = [], []
    for k in range(BEAMS):
        here = points[k]
        if here is None:
            if current:
                groups.append(current)
                current = []
            continue
        if current and abs(here[2] - current[-1][2]) > GAP_CLUSTER_M:
            groups.append(current)
            current = []
        current.append(here)
    if current:
        groups.append(current)

    ### The scan wraps, so a group touching both ends is one obstacle
    if len(groups) > 1 and points[0] is not None and points[-1] is not None:
        if abs(points[0][2] - points[-1][2]) <= GAP_CLUSTER_M:
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    found = []
    for group in groups:
        qx, qy, distance = min(group, key=lambda p: p[2])
        key = ("scan", round(qx / KEY_ROUNDING_M), round(qy / KEY_ROUNDING_M))
        found.append({"key": key, "qx": qx, "qy": qy, "distance": distance,
                      "contact": RADIUS_BODY_M, "influence": None,
                      "margin": MARGIN_HARD_M, "robot": False})

    found.sort(key=lambda o: o["distance"])
    return found


def teammate_obstacle(px, py, tx, ty, ux, uy, goal_of_teammate):
    """
    The neighbour, as the law sees it.

    Its reaction distance drops when it is travelling the same way, because a
    robot keeping station ahead of you is not something to steer around. With
    the formation spacing of 1.162 m and a contact of two radii, the clearance
    to a neighbour in formation is 0.60 m, comfortably outside even the larger
    reaction distance, so the term is silent while the formation holds and wakes
    up only during the transitions, which is where the pair actually gets close.

    Arguments:

        px, py (Float) = the robot
        tx, ty (Float) = the teammate
        ux, uy (Float) = unit vector from the robot to its own goal
        goal_of_teammate (Tuple or None) = where the teammate is heading

    Return:

        (Dict) = the obstacle entry
    """
    distance = math.hypot(px - tx, py - ty)

    influence = INFLUENCE_TEAMMATE_FORMATION_M
    margin = MARGIN_TEAMMATE_FORMATION_M

    if goal_of_teammate is not None:
        mx, my = goal_of_teammate[0] - tx, goal_of_teammate[1] - ty
        reach = math.hypot(mx, my)
        if reach > ARRIVAL_M and (mx * ux + my * uy) / reach > COS_SAME_DIRECTION:
            influence = INFLUENCE_TEAMMATE_RUNNING_M
            margin = MARGIN_TEAMMATE_RUNNING_M

    return {"key": ("robot", 0), "qx": tx, "qy": ty, "distance": distance,
            "contact": CONTACT_TEAMMATE_M, "influence": influence,
            "margin": margin, "robot": True}


class Avoidance:
    """The three equations, with the side remembered between steps."""

    def __init__(self, react_m):
        self.react = react_m
        self.side = {}

    def heading_and_speed(self, px, py, theta, gx, gy, obstacles):
        """
        Commanded heading and speed factor at one step.

        Return:

            (Float, Float, Integer) = heading, kappa, obstacles that fired
        """
        to_goal = math.hypot(gx - px, gy - py)
        ux, uy = (gx - px) / to_goal, (gy - py) / to_goal

        vx, vy = ux, uy
        share_minimum = 1.0
        too_near = []
        firing = 0
        seen = set()

        for item in obstacles:

            key, qx, qy = item["key"], item["qx"], item["qy"]
            distance = item["distance"]
            react = item["influence"] if item["influence"] is not None else self.react

            h = distance - item["contact"]

            if distance > 1e-9 and h < item["margin"]:
                too_near.append(((px - qx) / distance, (py - qy) / distance))

            if h >= react or distance < 1e-9 or distance > to_goal:
                continue

            nx, ny = (px - qx) / distance, (py - qy) / distance

            ### Already behind: the robot is moving away from it
            if nx * ux + ny * uy > COS_BEHIND:
                continue

            seen.add(key)
            firing += 1

            tx, ty = -ny, nx

            ### No faces to compare, so the side is the one whose tangent leads
            ### toward the goal, chosen once and held while the group is in range.
            side = self.side.get(key)
            if side is None:
                if item["robot"]:
                    ### The code gives a teammate a fixed side. There is no face
                    ### to read, and two robots that each picked the side their
                    ### goal lay on would choose mirrored sides and walk into
                    ### each other.
                    side = 1.0
                else:
                    along = tx * ux + ty * uy
                    side = 1.0 if along >= 0.0 else -1.0
                self.side[key] = side

            weight = GAIN_AVOIDANCE * min(SATURATION, (react - h) / react) ** 2

            vx += weight * (WEIGHT_REPULSION * nx + side * tx)
            vy += weight * (WEIGHT_REPULSION * ny + side * ty)

            ### Only what lies ahead slows the robot down
            if -(nx * ux + ny * uy) >= COS_AHEAD:
                share_minimum = min(share_minimum, max(h, 0.0) / react)

        ### Hard margin: remove any velocity going into an obstacle
        for nx, ny in too_near:
            into = -(vx * nx + vy * ny)
            if into > 0.0:
                vx += into * nx
                vy += into * ny

        for key in list(self.side):
            if key not in seen:
                del self.side[key]

        if math.hypot(vx, vy) < 1e-9:
            vx, vy = -uy, ux

        commanded = math.atan2(vy, vx)

        kappa = max(FACTOR_SPEED_MIN, share_minimum)
        if share_minimum < 1.0:
            kappa *= max(0.0, math.cos(wrap(commanded - theta)))

        return commanded, kappa, firing


def run(grid, start, goal, react_m, limit_s=240.0, trace=None,
        teammate=None, teammate_goal=None, teammate_speed=0.0,
        goal_offset=None):
    """
    Drives from start to goal and reports what happened.

    Return:

        (Dict) = outcome and the numbers worth comparing between settings
    """
    laser = Laser(grid)
    law = Avoidance(react_m)

    px, py, theta = start[0], start[1], start[2]
    rows = []
    contacts = 0
    turn_total = 0.0
    turn_reversals = 0
    previous_turn = 0.0
    least_clearance = 99.0
    least_to_teammate = 99.0
    travelled = 0.0

    steps = int(limit_s / PERIOD_S)

    for step in range(steps):

        ### Formation following: the goal is not a place, it is wherever the
        ### slot is now. This is the case the pair actually spends its time in,
        ### and the one a fixed goal behind the leader does not reproduce.

        if goal_offset is not None and teammate is not None:
            goal = (teammate[0] + goal_offset[0], teammate[1] + goal_offset[1])

        if goal_offset is not None:
            arrived = (teammate_goal is not None
                       and math.hypot(teammate_goal[0] - teammate[0],
                                      teammate_goal[1] - teammate[1]) < ARRIVAL_M
                       and math.hypot(goal[0] - px, goal[1] - py) < ARRIVAL_M)
            if arrived:
                return summary("held station", step, contacts, turn_total,
                                turn_reversals, least_clearance, travelled,
                                react_m, rows, trace, least_to_teammate)
        elif math.hypot(goal[0] - px, goal[1] - py) < ARRIVAL_M:
            return summary("arrived", step, contacts, turn_total, turn_reversals,
                            least_clearance, travelled, react_m, rows, trace,
                            least_to_teammate)

        clearance = grid.clearance(px, py)
        least_clearance = min(least_clearance, clearance)

        ranges = laser.scan(px, py, theta)
        obstacles = obstacles_from_scan(ranges, px, py, theta)

        ### The teammate is added on its own terms, not read off the scan.
        ### A real lidar does see it, as a 20 cm arc, and those returns have to
        ### be cut out before clustering: left in, the neighbour would be
        ### counted twice and with the constants of a wall, which reacts at
        ### 0.40 m instead of the 0.38 m of a teammate and never relaxes to
        ### 0.26 m when the two are travelling together.

        ### A leader that stands still while the follower tries to get past it
        ### is a different experiment from one that is driving away. Both are
        ### worth running, so the teammate moves only when asked to.

        if teammate is not None and teammate_speed > 0.0 and teammate_goal is not None:
            reach = math.hypot(teammate_goal[0] - teammate[0],
                               teammate_goal[1] - teammate[1])
            if reach > ARRIVAL_M:
                teammate = (teammate[0] + teammate_speed * PERIOD_S * (teammate_goal[0] - teammate[0]) / reach,
                            teammate[1] + teammate_speed * PERIOD_S * (teammate_goal[1] - teammate[1]) / reach)

        if teammate is not None:
            to_goal = math.hypot(goal[0] - px, goal[1] - py)
            ux, uy = (goal[0] - px) / to_goal, (goal[1] - py) / to_goal
            obstacles.append(teammate_obstacle(px, py, teammate[0], teammate[1],
                                                ux, uy, teammate_goal))
            least_to_teammate = min(least_to_teammate,
                                     math.hypot(px - teammate[0], py - teammate[1]))

        commanded, kappa, firing = law.heading_and_speed(px, py, theta,
                                                          goal[0], goal[1], obstacles)

        error = wrap(commanded - theta)
        turn = (0.0 if abs(error) < TURN_DEADBAND_RAD
                else max(-TURN_MAX_RADS, min(TURN_MAX_RADS, 1.5 * error)))
        speed = SPEED_MAX_MS * kappa * max(0.0, math.cos(error))

        if turn * previous_turn < 0 and abs(turn) > 0.1:
            turn_reversals += 1
        previous_turn = turn
        turn_total += abs(turn) * PERIOD_S

        theta = wrap(theta + turn * PERIOD_S)

        ### A body cannot pass through a wall. Counting the contact and driving
        ### on made a run that bulldozed through the building report "arrived",
        ### which is worse than useless. The step is refused instead, and a robot
        ### that keeps refusing is stuck, which is the honest outcome.

        next_x = px + speed * math.cos(theta) * PERIOD_S
        next_y = py + speed * math.sin(theta) * PERIOD_S

        if grid.clearance(next_x, next_y) < RADIUS_BODY_M:
            contacts += 1
            if contacts > 40:
                return summary("stuck on a wall", step, contacts, turn_total,
                                turn_reversals, least_clearance, travelled,
                                react_m, rows, trace, least_to_teammate)
        else:
            px, py = next_x, next_y
            travelled += speed * PERIOD_S

        if trace is not None:
            rows.append({"t": round(step * PERIOD_S, 2),
                         "x": round(px, 4), "y": round(py, 4),
                         "theta": round(theta, 4),
                         "clearance": round(clearance, 4),
                         "kappa": round(kappa, 4),
                         "firing": firing,
                         "v": round(speed, 4), "w": round(turn, 4)})

    return summary("timed out", steps, contacts, turn_total, turn_reversals,
                    least_clearance, travelled, react_m, rows, trace,
                    least_to_teammate)


def summary(outcome, steps, contacts, turn_total, reversals, least, travelled,
            react_m, rows, trace, least_to_teammate=99.0):
    if trace and rows:
        with open(trace, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return {"react_m": react_m, "outcome": outcome,
            "seconds": round(steps * PERIOD_S, 1),
            "travelled_m": round(travelled, 2),
            "contacts": contacts,
            "least_clearance_m": round(least, 3),
            "turning_rad": round(turn_total, 1),
            "turn_reversals": reversals,
            "closest_to_teammate_m": round(least_to_teammate, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..",
        "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("--react", type=float, default=0.40)
    parser.add_argument("--sweep", action="store_true",
                        help="try a range of reaction distances instead of one")
    parser.add_argument("--trace", default=None)
    arguments = parser.parse_args()

    grid = OG.OccupancyGrid(arguments.map)

    ### A potential field is local avoidance, not planning: given a goal whose
    ### straight line crosses a wall it presses against the wall and stays
    ### there, because the doorway is not in the direction of the goal. That is
    ### the path planner's job. These routes are the ones avoidance is meant to
    ### answer: a goal it can see, with something in the way.

    runs = [
        ### The symmetric corridor, where the two walls fire at once and the
        ### tangential terms must cancel or the robot turns for no reason.
        ("down the corridor, walls both sides", (8.32, 1.50, -math.pi / 2), (8.32, -6.00)),

        ### Straight at the doorway, which is on the way to the goal.
        ("through the 0.80 m doorway", (8.40, 2.08, math.pi), (6.40, 1.95)),

        ### Across the open room, where the law should barely fire.
        ("across the open room", (1.20, -0.01, 0.0), (5.60, -0.01)),

        ### Leaving the corridor into the room, a corner rather than a wall.
        ("corner out of the corridor", (8.32, 0.60, math.pi / 2), (8.60, 3.20)),
    ]

    distances = ([0.30, 0.35, 0.40, 0.50, 0.60, 0.76] if arguments.sweep
                 else [arguments.react])

    ### The pair. The leader stands where the pilot left it and the follower has
    ### to reach a slot, including the n-gone slot that falls on the far side of
    ### the leader, which is the one case where the follower has to get past its
    ### own neighbour rather than around a wall.

    SPACING = 1.162
    LEADER_CORRIDOR = (8.40, 0.60)
    LEADER_ROOM = (3.02, -0.01)

    ### (label, start, goal, teammate, teammate goal, teammate speed)
    pairs = [
        ("follower -> Line_y slot behind a parked leader",
         (8.40, -1.60, math.pi / 2),
         (LEADER_CORRIDOR[0], LEADER_CORRIDOR[1] - SPACING),
         LEADER_CORRIDOR, None, 0.0),

        ("follower -> n-gone slot, in the room where it fits",
         (4.20, -0.01, math.pi),
         (LEADER_ROOM[0] - SPACING, LEADER_ROOM[1] + SPACING),
         LEADER_ROOM, None, 0.0),

        ("follower trailing a leader driving away",
         (8.40, -1.00, math.pi / 2), (8.40, 2.40),
         LEADER_CORRIDOR, (8.40, 4.00), 0.15),

        ("follower told to pass a leader stopped in the corridor",
         (8.40, -1.00, math.pi / 2), (8.40, 2.40),
         LEADER_CORRIDOR, None, 0.0),
    ]

    ### The one the pair actually lives in: hold the Line_y slot while the
    ### leader drives up the corridor.
    following = ("holding the Line_y slot up the corridor",
                 (8.40, -0.60, math.pi / 2), None,
                 LEADER_CORRIDOR, (8.40, 5.00), 0.15, (0.0, -SPACING))

    def show(label, start, goal, teammate, teammate_goal, teammate_speed=0.0):
        print("\n%s" % label)
        header = ("  %-9s %-16s %7s %8s %9s %12s %9s %10s"
                  % ("d_react", "outcome", "s", "m", "contacts", "least clear",
                     "turning", "reversals"))
        if teammate is not None:
            header += " %12s" % "to teammate"
        print(header)

        for react in distances:
            result = run(grid, start, goal, react, teammate=teammate,
                         teammate_goal=teammate_goal,
                         teammate_speed=teammate_speed,
                         trace=arguments.trace if len(distances) == 1 else None)
            line = ("  %7.2f m %-16s %7.1f %8.2f %9d %10.3f m %8.1f %10d"
                    % (result["react_m"], result["outcome"], result["seconds"],
                       result["travelled_m"], result["contacts"],
                       result["least_clearance_m"], result["turning_rad"],
                       result["turn_reversals"]))
            if teammate is not None:
                line += " %10.3f m" % result["closest_to_teammate_m"]
            print(line)

    for label, start, goal in runs:
        show(label, start, goal, None, None)

    print("\n" + "=" * 78)
    print("WITH A TEAMMATE   (contact %.2f m, reaction %.2f m in formation, "
          "%.2f m travelling together)" % (CONTACT_TEAMMATE_M,
                                            INFLUENCE_TEAMMATE_FORMATION_M,
                                            INFLUENCE_TEAMMATE_RUNNING_M))
    print("=" * 78)

    for label, start, goal, teammate, teammate_goal, teammate_speed in pairs:
        show(label, start, goal, teammate, teammate_goal, teammate_speed)

    label, start, _, teammate, teammate_goal, teammate_speed, offset = following
    print("\n%s" % label)
    print("  %-9s %-16s %7s %8s %9s %12s %9s %10s %12s" % (
        "d_react", "outcome", "s", "m", "contacts", "least clear", "turning",
        "reversals", "to teammate"))
    for react in distances:
        result = run(grid, start, (0.0, 0.0), react, teammate=teammate,
                     teammate_goal=teammate_goal, teammate_speed=teammate_speed,
                     goal_offset=offset)
        print("  %7.2f m %-16s %7.1f %8.2f %9d %10.3f m %8.1f %10d %10.3f m" % (
            result["react_m"], result["outcome"], result["seconds"],
            result["travelled_m"], result["contacts"],
            result["least_clearance_m"], result["turning_rad"],
            result["turn_reversals"], result["closest_to_teammate_m"]))


if __name__ == "__main__":
    main()
