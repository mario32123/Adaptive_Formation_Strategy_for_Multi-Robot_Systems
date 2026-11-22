"""
Obstacle_Field.py

Obstacles as a laser delivers them: groups of returns, not rectangles.

Why this exists
---------------
The avoidance law was written against the analytic rectangles of Scenery.py,
where every obstacle is an object with faces and a stable index. A real building
has neither. Measured on the SLAM map of the pilot, 98.5 % of the occupied cells
belong to a single connected region whose bounding box is the whole map, so
there is no "object k" to index and no face to pick a side from.

What a laser does give is a set of contiguous groups of returns, and the nearest
point of each group is exactly the q_o the equations need:

    obstacles.append((key, min(max(px, x0), x1), min(max(py, y0), y1), ...))

is "the point of the obstacle nearest the robot", which a scan answers directly.

The same code serves both sources. Ranges raycast on the occupancy grid are used
where the map is the only thing available, and ranges from the robot's own lidar
are used where there is one, which is the better signal: it is in the robot
frame, so it does not carry the localisation error, and it sees what is actually
there rather than what was there when the map was made.

Keying the remembered side
--------------------------
The law holds the side it chose while an obstacle stays in range, and a key that
changes every step would defeat that. Groups are therefore keyed on their
nearest point rounded to KEY_ROUNDING_M, which holds while the robot slides
along one wall and changes at a genuinely different part of the building.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math


### The RPLIDAR A1 of the pilot returns 720 ranges per revolution. Half of them
### is 2 degrees apart, 3.5 cm between neighbours at a metre, well inside the
### gap that separates two groups, and it halves the cost of raycasting.

BEAMS = 180
RANGE_MAX_M = 12.0

### A jump in range larger than this starts a new group. It is what separates
### the wall on one side of a doorway from the wall on the other.

GAP_CLUSTER_M = 0.25

KEY_ROUNDING_M = 0.5


def scan_from_grid(grid, x, y, heading, beams=BEAMS, range_max=RANGE_MAX_M):
    """
    Ranges raycast on an occupancy grid, as a laser standing there would read.

    Sphere tracing: the clearance at a point is a safe distance to jump along
    any ray leaving it, so open space is crossed in a few steps instead of one
    per cell, and the answer is the same to within the map resolution.

    Arguments:

        grid      (OccupancyGrid) = the map
        x, y      (Float)         = where the laser stands, in the map frame
        heading   (Float)         = where beam zero points, in radians
        beams     (Integer)       = returns per revolution
        range_max (Float)         = reading reported when nothing is hit

    Return:

        (List Float) = one range per beam
    """
    step = grid.resolution
    ranges = []

    for k in range(beams):
        angle = heading + 2.0 * math.pi * k / beams
        dx, dy = math.cos(angle), math.sin(angle)

        reach = 0.0
        while reach < range_max:
            clear = grid.clearance(x + dx * reach, y + dy * reach)
            if clear <= step:
                break
            reach += max(clear, step)

        ranges.append(min(reach, range_max))

    return ranges


def drop_teammates(ranges, x, y, heading, teammates, radius,
                   range_max=RANGE_MAX_M):
    """
    Blanks the returns that belong to another robot of the swarm.

    A follower's laser sees its leader as an arc about 20 cm across. Left in the
    scan it becomes an ordinary group and is avoided with the distances of a
    wall, which react sooner than a teammate's and never relax when the two are
    travelling together. The swarm knows where its own robots are, so those
    returns are removed here and the teammate is added by the caller on its own
    terms.

    Arguments:

        ranges    (List Float) = the scan, modified in place is avoided
        x, y      (Float)      = where the laser stands
        heading   (Float)      = where beam zero points
        teammates (List Tuple) = positions of the other robots
        radius    (Float)      = how far around a teammate a return is its own
        range_max (Float)      = value written where a return is dropped

    Return:

        (List Float) = the scan with those returns set to range_max
    """
    if not teammates:
        return list(ranges)

    cleaned = list(ranges)
    beams = len(ranges)

    for k, r in enumerate(cleaned):
        if r >= range_max:
            continue

        angle = heading + 2.0 * math.pi * k / beams
        hx, hy = x + r * math.cos(angle), y + r * math.sin(angle)

        for tx, ty in teammates:
            if math.hypot(hx - tx, hy - ty) <= radius:
                cleaned[k] = range_max
                break

    return cleaned


def cluster(ranges, x, y, heading, range_max=RANGE_MAX_M,
            gap=GAP_CLUSTER_M, rounding=KEY_ROUNDING_M):
    """
    One obstacle per contiguous group of returns, at its nearest point.

    A group ends where the range jumps by more than `gap`. The scan wraps, so a
    group touching both ends of the list is one obstacle, not two.

    Arguments:

        ranges    (List Float) = the scan
        x, y      (Float)      = where the laser stands
        heading   (Float)      = where beam zero points
        range_max (Float)      = reading that means nothing was hit
        gap       (Float)      = jump in range that starts a new group
        rounding  (Float)      = how coarsely the key is quantised

    Return:

        (List Tuple) = (key, qx, qy, distance) per obstacle, nearest first
    """
    beams = len(ranges)
    points = []

    for k, r in enumerate(ranges):
        if r >= range_max:
            points.append(None)
            continue
        angle = heading + 2.0 * math.pi * k / beams
        points.append((x + r * math.cos(angle), y + r * math.sin(angle), r))

    groups, current = [], []

    for k in range(beams):
        here = points[k]
        if here is None:
            if current:
                groups.append(current)
                current = []
            continue
        if current and abs(here[2] - current[-1][2]) > gap:
            groups.append(current)
            current = []
        current.append(here)

    if current:
        groups.append(current)

    if len(groups) > 1 and points[0] is not None and points[-1] is not None:
        if abs(points[0][2] - points[-1][2]) <= gap:
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    found = []

    for group in groups:
        qx, qy, distance = min(group, key=lambda p: p[2])
        key = ("object", round(qx / rounding), round(qy / rounding))
        found.append((key, qx, qy, distance))

    found.sort(key=lambda o: o[3])

    return found


def obstacles_around(grid, x, y, heading, teammates=None, teammate_radius=0.35):
    """
    The obstacles a robot standing at a point would see on the map.

    Arguments:

        grid            (OccupancyGrid) = the map
        x, y            (Float)         = where the robot is
        heading         (Float)         = where it faces
        teammates       (List Tuple)    = other robots, whose returns are dropped
        teammate_radius (Float)         = how far around one a return is its own

    Return:

        (List Tuple) = (key, qx, qy, distance) per obstacle, nearest first
    """
    ranges = scan_from_grid(grid, x, y, heading)

    if teammates:
        ranges = drop_teammates(ranges, x, y, heading, teammates, teammate_radius)

    return cluster(ranges, x, y, heading)


def side_toward_goal(qx, qy, px, py, ux, uy):
    """
    Which way round an obstacle, when there is no face to read.

    side_most_short compares the two ends of the face of a rectangle by the
    length of robot -> end -> goal. A group of laser returns has no ends worth
    comparing, so the side is the one whose tangent already leads toward the
    goal. Simulated over the pilot's map this cancelled exactly between the two
    walls of a symmetric corridor, which is the case that matters: a side chosen
    inconsistently there turns a straight run into a constant rotation.

    Arguments:

        qx, qy (Float) = nearest point of the obstacle
        px, py (Float) = the robot
        ux, uy (Float) = unit vector from the robot toward its goal

    Return:

        (Float) = +1.0 or -1.0
    """
    distance = math.hypot(px - qx, py - qy)

    if distance < 1e-9:
        return 1.0

    nx, ny = (px - qx) / distance, (py - qy) / distance
    tx, ty = -ny, nx

    return 1.0 if (tx * ux + ty * uy) >= 0.0 else -1.0
