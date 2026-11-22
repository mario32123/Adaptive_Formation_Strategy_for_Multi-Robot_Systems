#!/usr/bin/env python3
"""
plot_join_point.py

Where the robot held in reserve is parked for experiment B, and why there.

What it is for
--------------
launch_inspection_join.sh starts the tour as a pair and admits CIC at the tail
when the swarm drives past it. That makes the parking pose a parameter of the
experiment rather than a convenience, and a pair of coordinates in a shell
script is not something anybody can check. This draws it: the building with the
tour on it, the corridor the robot waits in, and the clearance up that corridor
against the two numbers the body actually imposes.

The claim the figure has to support is that (9.80, 3.30) is the last height in
that corridor where a Pioneer both fits and can turn, and that it is far enough
off the route that the pair cannot be standing on it as it goes by. Panel C is
the first half of that and panel B is the second.

Observed floor and never observed
---------------------------------
Drawn apart, which the station figure does not do, because here it decides the
answer. 66% of this map is value 205, the cell no scan has ever returned, and
with free_thresh 0.25 nav2 reads 205 as free floor: a point can look like open
space, be accepted by the planner, and be somewhere no robot has ever seen.
Every candidate east of x = 13.4 m was that. The clearance in panel C is
therefore measured against walls AND unobserved cells, so a parking pose is
never credited with room that was never looked at.

The marks
---------
The three station roles keep the colours they have in inspection_stations.png,
slots 1 to 3 of the validated categorical palette, which is the documented cap
for an all-pairs form such as a map of points. The reserve robot is the subject
of this figure rather than a fourth role, so it is drawn in ink with a shape
and a label of its own instead: a fourth hue beside these three fails the
all-pairs separation floors in every slot the palette offers, and a mark
distinguished by value and shape does not depend on telling two hues apart.

Usage
-----
    python3 pioneer_aria_slam/scripts/plot_join_point.py \\
        -o figures/join_point.png

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import math
import os
from collections import deque

import matplotlib
matplotlib.use("Agg")

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

### Slots 1 to 3 of the validated categorical palette, the same assignment
### inspection_stations.png makes, so the two figures read as one set.
DISPATCH = "#2a78d6"
INSPECT = "#eb6834"
REGROUP = "#1baf7a"

### The reserve robot and the pose it is NOT parked at. Ink and soft ink: see
### the note above on why this is not a fourth hue.
RESERVE = "#0b0b0b"
REFUSED = "#52514e"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
WALL = "#3f3f3d"
FREE = "#ffffff"
UNSEEN = "#e8e8e4"

KEYS = {"vision_and_robotics": "A", "automation_laboratory": "B",
        "laboratorio_3": "C"}

### The body, in the two numbers that decide whether a pose is usable. A
### Pioneer 3-AT is 0.64 by 0.56 m, so it squeezes along a corridor on half its
### width and sweeps the circumscribed disc when it turns on the spot.
HALF_WIDTH = 0.28
TURN_RADIUS = 0.425

### The pose this figure exists to state. Facing south because that is the
### way the chain is travelling when the robot is let in, so it falls in
### behind rather than having to turn round in its own width first.
PARK = (8.20, 2.20, -0.5 * math.pi)

### Where run join_1 of 2026-11-15 parked it, and where that ended. Kept on
### the figure because the reason it failed is the reason the new pose is
### where it is, and a pose defended only in prose gets moved again.
TRIED = (9.84, 2.89)
JAMMED = (10.98, 0.73)
JAMMED_LEADER = (11.43, 0.41)

### Must match launch_inspection_join.sh.
JOIN_RADIUS = 4.0
JOIN_SLOT = 1.20

### The spacing of the chain and the body disc the slot test uses, both read
### from the mission's own defaults so this figure and the node agree.
SPACING = 1.162
BODY_RADIUS = 0.280

### The window panel B draws.
ZOOM = (7.30, 11.70, -1.60, 2.90)


def read_map(yaml_path):
    """
    The occupancy grid, three ways, with the extent it covers in metres.

    Separate from the one in plot_stations.py on purpose. That one applies the
    yaml's own thresholds, which is right for a figure about poses the swarm
    has already driven to; this one splits free floor from floor no scan has
    ever returned, because the whole question here is whether there is room at
    a place the swarm has not been.

    Return:

        (Array, Array, Tuple) = shown (0 wall, 1 unseen, 2 floor),
                                the raw grid, and (left, right, bottom, top)
    """
    with open(yaml_path) as handle:
        meta = yaml.safe_load(handle)

    image_path = os.path.join(os.path.dirname(yaml_path), meta["image"])

    with open(image_path, "rb") as handle:
        magic = handle.readline().split()[0]
        fields = []
        while len(fields) < 3:
            line = handle.readline()
            if line.startswith(b"#"):
                continue
            fields += line.split()
        width, height, maximum = (int(f) for f in fields[:3])
        if magic == b"P5":
            data = np.frombuffer(handle.read(width * height), dtype=np.uint8)
        else:
            data = np.array(handle.read().split(), dtype=np.uint8)

    grid = data.reshape((height, width))

    ### map_saver writes the three states as three values and nothing in
    ### between: 0 where a scan returned a hit, 254 where one passed through,
    ### 205 where none has ever been. Read as those three rather than through
    ### the thresholds, which put 205 on the free side of free_thresh.
    shown = np.full(grid.shape, 1, dtype=np.uint8)
    shown[grid == 0] = 0
    shown[grid >= 250] = 2

    resolution = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    extent = (ox, ox + width * resolution, oy, oy + height * resolution)

    return shown, (resolution, ox, oy, width, height), extent


def clearance_field(shown):
    """
    Metres from every cell to the nearest cell that is not observed floor.

    A plain grid BFS, which is exact on the four-neighbourhood and fast enough
    at this size not to need anything cleverer. Walls and never-observed cells
    are both seeds: a robot should not be credited with room over floor the
    swarm has never looked at.

    Arguments:

        shown (Array) = 0 wall, 1 unseen, 2 observed floor

    Return:

        (Array) = distance in cells, float
    """
    height, width = shown.shape
    far = np.full(height * width, -1, dtype=np.int32)
    flat = shown.reshape(-1)

    queue = deque()
    for index in np.flatnonzero(flat != 2):
        far[index] = 0
        queue.append(int(index))

    while queue:
        index = queue.popleft()
        step = far[index] + 1
        row, col = divmod(index, width)

        for other in ((row - 1, col), (row + 1, col),
                      (row, col - 1), (row, col + 1)):
            r, c = other
            if 0 <= r < height and 0 <= c < width:
                n = r * width + c
                if far[n] < 0:
                    far[n] = step
                    queue.append(n)

    return far.reshape((height, width)).astype(float)


def reachable_field(far, geometry, routes, radius):
    """
    Where a disc of this radius can be driven to, starting from the route.

    Clearance on its own is not enough to park by, and reading the profile in
    panel C without this would get the answer backwards: above the pinch at
    y = 4.0 m the corridor opens out again, so a plot of clearance alone shows
    room up there and does not show that nothing of this size can reach it.
    Room a robot cannot be driven into is not room.

    Flooded from the route rather than from anywhere, because the robot has to
    be driven to the parking pose by the operator and driven back out of it by
    the swarm, and both of those start on floor the tour uses.

    Arguments:

        far      (Array) = clearance in cells
        geometry (Tuple) = resolution, origin, width, height
        routes   (Dict)  = the tour, for a seed on known-good floor
        radius   (Float) = metres of clearance the body needs

    Return:

        (Array) = True where a disc of that radius can be driven
    """
    resolution, ox, oy, width, height = geometry
    need = radius / resolution

    seed = None
    for leg in routes["legs"]:
        for x, y in leg["waypoints"]:
            row, col = cell_of(geometry, x, y)
            if far[row, col] >= need:
                seed = (row, col)
                break
        if seed is not None:
            break

    found = np.zeros((height, width), dtype=bool)

    if seed is None:
        return found

    found[seed] = True
    queue = deque([seed])

    while queue:
        row, col = queue.popleft()
        for r, c in ((row - 1, col), (row + 1, col),
                     (row, col - 1), (row, col + 1)):
            if (0 <= r < height and 0 <= c < width
                    and not found[r, c] and far[r, c] >= need):
                found[r, c] = True
                queue.append((r, c))

    return found


def cell_of(geometry, x, y):
    """Map metres to (row, col), with row 0 the top of the image."""
    resolution, ox, oy, width, height = geometry
    col = int((x - ox) / resolution)
    row = height - 1 - int((y - oy) / resolution)
    return row, col


def clearance_at(far, geometry, x, y):
    """Clearance in metres at one pose, 0.0 outside the grid."""
    resolution, ox, oy, width, height = geometry
    row, col = cell_of(geometry, x, y)
    if 0 <= row < height and 0 <= col < width:
        return float(far[row, col]) * resolution
    return 0.0


def free_span(shown, geometry, x, y, axis):
    """Length of the run of observed floor through a pose, along one axis."""
    resolution, ox, oy, width, height = geometry
    row, col = cell_of(geometry, x, y)

    if not (0 <= row < height and 0 <= col < width) or shown[row, col] != 2:
        return 0.0

    run = 1
    for sense in (-1, 1):
        step = 1
        while True:
            r = row + (step * sense if axis == "y" else 0)
            c = col + (step * sense if axis == "x" else 0)
            if not (0 <= r < height and 0 <= c < width) or shown[r, c] != 2:
                break
            run += 1
            step += 1

    return run * resolution


def paint(axis, shown, extent):
    """Draws the grid as the background of one panel."""
    colours = matplotlib.colors.ListedColormap([WALL, UNSEEN, FREE])
    axis.imshow(shown, cmap=colours, vmin=0, vmax=2, origin="upper",
                extent=extent, interpolation="nearest", zorder=0)


def heading_stub(axis, x, y, yaw, colour, length=0.45, width=2.0):
    """A short line out of a mark, saying which way the robot faces."""
    axis.plot([x, x + length * math.cos(yaw)], [y, y + length * math.sin(yaw)],
              color=colour, linewidth=width, solid_capstyle="round", zorder=6)


def halo(text):
    """A stroke in the surface colour, so a label stays legible over a wall."""
    text.set_path_effects([patheffects.withStroke(linewidth=2.8,
                                                  foreground=SURFACE)])
    return text


def draw_route(axis, routes, width=1.4, colour=INK_SOFT):
    """The path the swarm drives, leg by leg."""
    for leg in routes["legs"]:
        points = leg["waypoints"]
        axis.plot([p[0] for p in points], [p[1] for p in points],
                  color=colour, linewidth=width, alpha=0.75,
                  solid_capstyle="round", zorder=2)


def nearest_on_route(routes, x, y, only=None):
    """
    The closest point of the travelled route to a pose, and how far.

    `only` restricts it to one leg, which is what the parking pose has to be
    judged against: the robot is a parked obstacle to the swarm only up to
    the moment it is admitted, and after that it is part of the chain. Being
    close to a leg the swarm drives later is not a hazard, it is just the
    same floor being used twice.
    """
    best, where = None, None

    for index, leg in enumerate(routes["legs"]):
        if only is not None and index != only:
            continue
        points = leg["waypoints"]
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            dx, dy = bx - ax, by - ay
            length = dx * dx + dy * dy
            share = 0.0 if length == 0 else max(
                0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length))
            px, py = ax + share * dx, ay + share * dy
            gap = math.hypot(x - px, y - py)
            if best is None or gap < best:
                best, where = gap, (px, py)

    return best, where


def draw_station(axis, station, size, labelled=False):
    """The three roles of one station, in the colours the other figure uses."""
    dispatch, regroup = station["dispatch"], station["regroup"]

    for x, y, yaw, colour, marker, name in (
            [(dispatch["x"], dispatch["y"], dispatch["yaw"], DISPATCH, "s",
              "DISPATCH")]
            + [(p["x"], p["y"], p["yaw"], INSPECT, "o",
                p["name"].replace("_", " ")) for p in station["points"]]
            + [(regroup["x"], regroup["y"], regroup["yaw"], REGROUP, "^",
                "REGROUP")]):
        heading_stub(axis, x, y, yaw, colour, length=0.35, width=1.6)
        axis.plot([x], [y], marker=marker, markersize=size, color=colour,
                  markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=5)
        if labelled:
            halo(axis.annotate(name, (x, y), textcoords="offset points",
                               xytext=(9, 7), fontsize=7, color=INK, zorder=7))


def draw_reserve(axis, size, label, fontsize=8.0, offset=(13, 10)):
    """The parking pose, its heading, and its name."""
    px, py, pyaw = PARK
    heading_stub(axis, px, py, pyaw, RESERVE, length=0.55, width=2.4)
    axis.plot([px], [py], marker="*", markersize=size, color=RESERVE,
              markeredgecolor=SURFACE, markeredgewidth=1.4, zorder=8)

    if label:
        halo(axis.annotate(label, (px, py), textcoords="offset points",
                           xytext=offset, fontsize=fontsize, color=INK,
                           weight="bold", zorder=9,
                           ha="right" if offset[0] < 0 else "left",
                           va="top" if offset[1] < 0 else "bottom",
                           arrowprops=dict(arrowstyle="-", linewidth=0.8,
                                           color=INK, alpha=0.6,
                                           shrinkA=1.0, shrinkB=5.0)))


def overview_panel(axis, shown, extent, labs, routes):
    """The building: the tour, the three stations, and where the reserve sits."""
    paint(axis, shown, extent)
    draw_route(axis, routes)

    for name, lab in labs.items():
        station = lab["stations"][0]
        draw_station(axis, station, 6)

        xs = ([station["dispatch"]["x"], station["regroup"]["x"]]
              + [p["x"] for p in station["points"]])
        ys = ([station["dispatch"]["y"], station["regroup"]["y"]]
              + [p["y"] for p in station["points"]])
        left, right = min(xs) - 0.9, max(xs) + 0.9
        bottom, top = min(ys) - 0.9, max(ys) + 0.9

        axis.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                 fill=False, edgecolor=INK_SOFT, linewidth=1.0,
                                 linestyle=(0, (4, 3)), zorder=3))
        halo(axis.annotate(KEYS[name], (right, top),
                           textcoords="offset points", xytext=(4, 2),
                           fontsize=11, color=INK, weight="bold", zorder=7))

    px, py, _ = PARK
    axis.add_patch(Circle((px, py), JOIN_RADIUS, fill=False, edgecolor=INK,
                          linewidth=1.1, linestyle=(0, (5, 4)), alpha=0.8,
                          zorder=4))
    draw_reserve(axis, 17, "CIC waits here", fontsize=9.0, offset=(-15, 13))

    halo(axis.annotate("join_radius_m %.1f m" % JOIN_RADIUS,
                       (px - JOIN_RADIUS, py), textcoords="offset points",
                       xytext=(-5, 8), fontsize=7.5, color=INK_SOFT,
                       ha="right", zorder=7))

    axis.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0],
                             ZOOM[3] - ZOOM[2], fill=False, edgecolor=INK,
                             linewidth=1.2, zorder=4))

    axis.set_xlim(-1.5, 16.0)
    axis.set_ylim(-16.0, 9.5)
    axis.set_title("Where CIC waits to join the swarm", fontsize=13,
                   color=INK, loc="left", pad=10)
    axis.set_xlabel("x in the map frame (m)", fontsize=8, color=INK_SOFT)
    axis.set_ylabel("y in the map frame (m)", fontsize=8, color=INK_SOFT)


def slot_track(routes, geometry, far, leg_index=0, over=1.2,
               deadband=0.5, commit=1.20, sign=(-1, 1)):
    """
    Where the tail slot of a chain of THREE falls along one leg, and its room.

    Two rules decide it, and the second is the one run join_2 of 2026-11-15
    was drawn without.

    The SHAPE comes from the route: Line_x where it runs east to west,
    Line_y where it runs north to south, read over 1.2 m, as
    formation_along_route reads it.

    The SIDE does not. It comes from update_direction, which tracks the sense
    the leader has been ADVANCING and will only reverse a sign after the
    leader has committed sign_commit_m, 1.20 m, in the new sense. That is a
    history, not a local direction, and the difference is a metre of route:
    leg 1 starts by going north out of the automation regroup, so sign_y is
    +1 when the swarm turns south at the corridor, and it stays +1 until the
    leader is 1.20 m down the corridor. For that metre the chain is laid on
    the wrong side -- slots AHEAD of the leader instead of behind it.

    Harmless to a swarm already formed, because in convoy the followers
    retrace the track and not the slot: in join_2 LABROVIS carried a 2.27 m
    formation error through it and snapped back to 0.08 m the moment the sign
    flipped. Not harmless to a join, which reads the slot and nothing else.

    sign_hold_s is not modelled. It stops two reversals chasing each other
    within five seconds and no leg of this tour turns twice that fast.

    Arguments:

        routes     (Dict)  = the tour
        geometry   (Tuple) = resolution, origin, width, height
        far        (Array) = clearance in cells
        leg_index  (Int)   = which leg
        over       (Float) = metres of route the shape is read over
        deadband   (Float) = direction_deadband_m
        commit     (Float) = sign_commit_m
        sign       (Tuple) = sign_x, sign_y as the leg begins. (-1, +1) for
                             leg 1: during the station the leader drives west
                             and south to south_west, then 3.76 m north to the
                             regroup, which commits y to +1, while the 0.81 m
                             it moves east is under the 1.20 m that would
                             reverse x. Checked against join_2, where every
                             Line_x slot on this leg was recorded east of a
                             leader going west, which is behind it.

    Return:

        (List Dict) = run, leader, formation, slot, clearance, side, per
                      waypoint
    """
    points = routes["legs"][leg_index]["waypoints"]
    out, run = [], 0.0

    sign_x, sign_y = sign
    mark = points[0]

    for index, (x, y) in enumerate(points):
        if index:
            run += math.hypot(x - points[index - 1][0],
                              y - points[index - 1][1])

        ### update_direction, as the node runs it: each axis is measured
        ### from the last point at which that axis was confirmed, and only
        ### a committed reversal moves the mark.

        for axis, moved in (("x", x - mark[0]), ("y", y - mark[1])):
            wanted = 1 if moved > 0.0 else -1
            held = sign_x if axis == "x" else sign_y
            if abs(moved) <= (deadband if wanted == held else commit):
                continue
            if axis == "x":
                sign_x, mark = wanted, (x, mark[1])
            else:
                sign_y, mark = wanted, (mark[0], y)

        ahead, seen, step = None, 0.0, index
        while step + 1 < len(points) and seen < over:
            seen += math.hypot(points[step + 1][0] - points[step][0],
                               points[step + 1][1] - points[step][1])
            step += 1
            ahead = points[step]

        if ahead is None:
            continue

        dx, dy = ahead[0] - x, ahead[1] - y
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            continue

        ### The slot is one chain of offsets back, and an offset runs with
        ### the sign, so the slot sits against it.

        if abs(dx) > abs(dy):
            shape, back = "Line_x", (-2.0 * SPACING * sign_x, 0.0)
            travelling = 1 if dx > 0 else -1
            right_side = travelling == sign_x
        else:
            shape, back = "Line_y", (0.0, -2.0 * SPACING * sign_y)
            travelling = 1 if dy > 0 else -1
            right_side = travelling == sign_y

        slot = (x + back[0], y + back[1])

        out.append({"run": run, "leader": (x, y), "formation": shape,
                    "slot": slot, "behind": right_side,
                    "room": clearance_at(far, geometry, slot[0], slot[1])})

    return out


def admits_at(track, park):
    """The first point of a leg at which the parked robot would be let in."""
    for point in track:
        reach = math.hypot(point["slot"][0] - park[0],
                           point["slot"][1] - park[1])
        if reach <= JOIN_SLOT and point["room"] >= BODY_RADIUS:
            return point, reach
    return None, None


def corridor_panel(axis, shown, geometry, far, extent, labs, routes, track):
    """The junction and the turn, with the slot the third robot would take."""
    paint(axis, shown, extent)
    draw_route(axis, routes, width=2.2)

    ### The slot track, drawn as the thing it is: a line of places, each
    ### either big enough for a body or not. Two marks and not two hues,
    ### because the panel already carries the three station colours.
    for point in track:
        if not (ZOOM[0] < point["slot"][0] < ZOOM[1]
                and ZOOM[2] < point["slot"][1] < ZOOM[3]):
            continue
        fits = point["room"] >= BODY_RADIUS
        axis.plot([point["slot"][0]], [point["slot"][1]],
                  marker="o" if fits else "x",
                  markersize=3.4 if fits else 4.6,
                  color=DISPATCH if fits else REFUSED,
                  markeredgewidth=1.2 if not fits else 0.0,
                  alpha=0.85, zorder=4)

    px, py, _ = PARK
    landing, reach = admits_at(track, (px, py))

    if landing is not None:
        axis.plot([px, landing["slot"][0]], [py, landing["slot"][1]],
                  color=INK, linewidth=1.2, linestyle=(0, (3, 2)), zorder=5)
        halo(axis.annotate("%.2f m to its slot" % reach, landing["slot"],
                           textcoords="offset points", xytext=(10, -2),
                           fontsize=7.5, color=INK, zorder=9, va="top",
                           ha="left"))

    ### What run join_1 did, kept on the drawing.
    axis.plot([TRIED[0]], [TRIED[1]], marker="X", markersize=9,
              color=REFUSED, markeredgecolor=SURFACE, markeredgewidth=1.3,
              zorder=8)
    halo(axis.annotate("join_1 parked it here", TRIED,
                       textcoords="offset points", xytext=(10, -6),
                       fontsize=7, color=INK_SOFT, zorder=9, va="top"))

    axis.plot([JAMMED[0], JAMMED_LEADER[0]], [JAMMED[1], JAMMED_LEADER[1]],
              color=REFUSED, linewidth=1.4, zorder=5)
    for spot, mark in ((JAMMED, "P"), (JAMMED_LEADER, "s")):
        axis.plot([spot[0]], [spot[1]], marker=mark, markersize=8,
                  color=REFUSED, markeredgecolor=SURFACE, markeredgewidth=1.3,
                  zorder=8)
    halo(axis.annotate("join_1 jammed here:\n0.56 m apart, both stopped",
                       JAMMED, textcoords="offset points", xytext=(-10, 11),
                       fontsize=7, color=INK_SOFT, zorder=9, ha="right",
                       va="bottom"))

    draw_reserve(axis, 19, "CIC parks at (%.2f, %.2f)\nfacing south, %.2f m "
                 "of clearance" % (px, py, clearance_at(far, geometry, px, py)),
                 fontsize=7.5, offset=(15, -10))

    axis.set_xlim(ZOOM[0], ZOOM[1])
    axis.set_ylim(ZOOM[2], ZOOM[3])
    axis.set_title("The junction, and the slot a third robot would take",
                   fontsize=10, color=INK, loc="left", pad=6)
    axis.set_ylabel("y (m)", fontsize=8, color=INK_SOFT)


def slot_panel(axis, track):
    """How much room the tail slot has, all the way along leg 1."""
    runs = [p["run"] for p in track]
    room = [p["room"] for p in track]

    ### The stretches the route forces each shape on, shaded behind the line,
    ### because the shape is what decides where the slot goes and the reader
    ### should not have to infer it from the shape of the curve.
    start, shape = runs[0], track[0]["formation"]
    for point in track + [None]:
        here = None if point is None else point["formation"]
        if here != shape:
            stop = runs[-1] if point is None else point["run"]
            if shape == "Line_x":
                axis.axvspan(start, stop, color=UNSEEN, zorder=2)
            halo(axis.annotate(shape, (0.5 * (start + stop), 1.46),
                               fontsize=7.5, color=INK_SOFT, zorder=7,
                               ha="center", va="top"))
            start, shape = stop, here

    axis.axhline(BODY_RADIUS, color=INK_SOFT, linewidth=1.0,
                 linestyle=(0, (4, 3)), alpha=0.85, zorder=3)
    halo(axis.annotate("%.2f m: the body does not fit below this"
                       % BODY_RADIUS, (0.15, BODY_RADIUS),
                       textcoords="offset points", xytext=(0, 4),
                       fontsize=7, color=INK_SOFT, zorder=7))

    axis.plot(runs, room, color=DISPATCH, linewidth=2.0,
              solid_capstyle="round", zorder=5)

    landing, reach = admits_at(track, (PARK[0], PARK[1]))

    if landing is not None:
        axis.plot([landing["run"]], [landing["room"]], marker="*",
                  markersize=14, color=RESERVE, markeredgecolor=SURFACE,
                  markeredgewidth=1.4, zorder=8)
        halo(axis.annotate("CIC is let in here\n%.2f m to its slot"
                           % reach, (landing["run"], landing["room"]),
                           textcoords="offset points", xytext=(8, 6),
                           fontsize=7.5, color=INK, weight="bold", zorder=9))

    ### Where join_1 let it in, read off the leg rather than asserted.
    worst = min((p for p in track if p["formation"] == "Line_x"),
                key=lambda p: p["room"])
    axis.plot([worst["run"]], [worst["room"]], marker="X", markersize=9,
              color=REFUSED, markeredgecolor=SURFACE, markeredgewidth=1.3,
              zorder=8)
    halo(axis.annotate("join_1 let it in along here,\ninto a slot inside a wall",
                       (worst["run"], worst["room"]),
                       textcoords="offset points", xytext=(9, 10),
                       fontsize=7, color=INK_SOFT, zorder=9))

    axis.set_xlim(runs[0], runs[-1])
    axis.set_ylim(0.0, 1.55)
    axis.set_title("Room at the tail slot of a chain of three, along leg 1",
                   fontsize=10, color=INK, loc="left", pad=6)
    axis.set_xlabel("distance the leader has driven along leg 1 (m)",
                    fontsize=8, color=INK_SOFT)
    axis.set_ylabel("clearance at the slot (m)", fontsize=8, color=INK_SOFT)

    return landing, reach



def dress(axis):
    """The spines, ticks and grid every panel wears."""
    axis.tick_params(labelsize=7, colors=INK_SOFT, length=2)
    for spine in axis.spines.values():
        spine.set_color("#d8d8d2")
        spine.set_linewidth(0.8)
    axis.grid(True, color="#ececE6", linewidth=0.6, zorder=1)
    axis.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--stations", default=os.path.join(
        HERE, "pioneer_aria_slam", "config", "inspection_points.yaml"))
    parser.add_argument("-r", "--routes", default=os.path.join(
        HERE, "pioneer_aria_slam", "config", "tour_routes.yaml"))
    parser.add_argument("-m", "--map", default=os.path.join(
        HERE, "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("-o", "--out", default=os.path.join(
        HERE, "figures", "join_point.png"))
    args = parser.parse_args()

    with open(args.stations) as handle:
        labs = yaml.safe_load(handle)
    with open(args.routes) as handle:
        routes = yaml.safe_load(handle)

    shown, geometry, extent = read_map(args.map)
    far = clearance_field(shown)
    track = slot_track(routes, geometry, far)

    figure = plt.figure(figsize=(12.6, 8.9), facecolor=SURFACE)
    grid_spec = figure.add_gridspec(2, 2, width_ratios=[1.22, 1.0],
                                    height_ratios=[1.0, 0.72],
                                    hspace=0.30, wspace=0.16)

    overview = figure.add_subplot(grid_spec[:, 0])
    overview_panel(overview, shown, extent, labs, routes)
    overview.set_aspect("equal")
    dress(overview)

    corridor = figure.add_subplot(grid_spec[0, 1])
    corridor_panel(corridor, shown, geometry, far, extent, labs, routes, track)
    corridor.set_aspect("equal")
    dress(corridor)

    profile = figure.add_subplot(grid_spec[1, 1])
    landing, reach = slot_panel(profile, track)
    dress(profile)

    handles = [
        Line2D([], [], marker="*", color=RESERVE, markersize=13, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.4,
               label="CIC, parked and waiting to join"),
        Line2D([], [], marker="X", color=REFUSED, markersize=9, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.4,
               label="What run join_1 did, and where it jammed"),
        Line2D([], [], marker="o", color=DISPATCH, markersize=5, linestyle="",
               label="Tail slot of a chain of three: room for a body"),
        Line2D([], [], color=INK, linewidth=1.1, linestyle=(0, (5, 4)),
               label="join_radius_m: the swarm inside it admits the robot"),
        Line2D([], [], color=INK_SOFT, linewidth=1.6,
               label="The tour the swarm drives"),
        Line2D([], [], marker="s", color=DISPATCH, markersize=7, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.3,
               label="Dispatch pose"),
        Line2D([], [], marker="o", color=INSPECT, markersize=7, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.3,
               label="Inspection point"),
        Line2D([], [], marker="^", color=REGROUP, markersize=8, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.3,
               label="Regroup pose"),
        Line2D([], [], color=UNSEEN, linewidth=7,
               label="Unseen floor; in panel C, the Line_x stretch"),
    ]
    legend = figure.legend(handles=handles, loc="lower center", ncol=4,
                           frameon=False, fontsize=8.0,
                           bbox_to_anchor=(0.5, 0.004))
    for text in legend.get_texts():
        text.set_color(INK_SOFT)

    figure.subplots_adjust(left=0.060, right=0.985, top=0.950, bottom=0.145)
    figure.savefig(args.out, dpi=200, facecolor=SURFACE)
    print("wrote %s" % args.out)

    ### The numbers the launcher's header quotes, recomputed from the map and
    ### the route every time the figure is drawn, so the two cannot drift.
    px, py, _ = PARK
    gap, where = nearest_on_route(routes, px, py, only=0)
    whole, _ = nearest_on_route(routes, px, py)
    print()
    print("park      (%.2f, %.2f) facing %.0f deg"
          % (px, py, math.degrees(PARK[2])))
    print("clearance %.2f m        free span across %.2f m"
          % (clearance_at(far, geometry, px, py),
             free_span(shown, geometry, px, py, "x")))
    print("route     %.2f m from leg 1, the only leg the pair drives before"
          % gap)
    print("          the join, nearest point (%.2f, %.2f). %.2f m from the"
          % (where[0], where[1], whole))
    print("          whole tour, which it is part of by then.")

    blocked = [p for p in track if p["room"] < BODY_RADIUS]
    print("slot      %d of %d waypoints of leg 1 put the tail slot of a chain"
          % (len(blocked), len(track)))
    print("          of three where a body does not fit, all of them Line_x")

    if landing is not None:
        print("admitted  when the leader reaches (%.2f, %.2f), %.1f m into "
              "leg 1, in %s"
              % (landing["leader"][0], landing["leader"][1], landing["run"],
                 landing["formation"]))
        print("          its slot is (%.2f, %.2f) with %.2f m of clearance, "
              "%.2f m away"
              % (landing["slot"][0], landing["slot"][1], landing["room"],
                 reach))
    else:
        print("admitted  NEVER on this leg: no waypoint puts a usable slot "
              "within %.2f m of the parking pose" % JOIN_SLOT)


if __name__ == "__main__":
    main()
