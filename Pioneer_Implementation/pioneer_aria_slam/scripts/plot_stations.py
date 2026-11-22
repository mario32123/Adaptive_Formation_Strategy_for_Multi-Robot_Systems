#!/usr/bin/env python3
"""
plot_stations.py

The recorded inspection stations, drawn on the map they were measured against.

What it is for
--------------
inspection_points.yaml holds fifteen poses as numbers, which is the right form
for the controller and the wrong one for deciding whether a station makes sense.
This draws them: one overview of the building and one panel per station, so a
point that sits against a wall or two points that crowd each other are visible
rather than inferred.

The marks
---------
Three roles, three colours and three shapes, so identity never rests on colour
alone: a square for the dispatch pose, a circle for each inspection point, a
triangle for the regroup pose. Dispatch and regroup carry a stub for their
heading, because theirs is meaningful: the chain is laid out from it. The
inspection points carry one too, since a robot is asked to face that way while
it inspects.

Every point is labelled directly. That is not decoration: the aqua of the
regroup slot sits below 3:1 against the chart surface, and a visible label is
what makes it legible anyway.

Usage
-----
    python3 pioneer_aria_slam/scripts/plot_stations.py \\
        -o figures/inspection_stations.png

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

### Slots 1 to 3 of the validated categorical palette, unchanged. Three is the
### documented cap for an all-pairs form such as a map of points.
DISPATCH = "#2a78d6"
INSPECT = "#eb6834"
REGROUP = "#1baf7a"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
WALL = "#3f3f3d"
FREE = "#ffffff"
UNKNOWN = "#e8e8e4"

TITLES = {
    "vision_and_robotics": "Vision and Robotics",
    "automation_laboratory": "Automation Laboratory",
    "laboratorio_3": "Laboratory 3",
}

### The overview is crowded, so its boxes carry a letter and the panels carry
### the name. Long text inside the overview collided with the walls.
KEYS = {"vision_and_robotics": "A", "automation_laboratory": "B",
        "laboratorio_3": "C"}


def read_map(yaml_path):
    """
    The occupancy grid as an array, with the extent it covers in metres.

    Return:

        (Array, Tuple) = the image, and (left, right, bottom, top) in map metres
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

    grid = data.reshape((height, width)).astype(float) / maximum

    ### The PGM is stored top row first and the map frame counts y upwards, so
    ### the extent carries the flip rather than the array.
    resolution = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    extent = (ox, ox + width * resolution, oy, oy + height * resolution)

    ### trinary: dark is occupied, light is free, the middle is unknown.
    shown = np.full(grid.shape, 1.0)
    shown[grid <= 1.0 - float(meta["occupied_thresh"])] = 0.0
    shown[(grid > 1.0 - float(meta["occupied_thresh"]))
          & (grid < 1.0 - float(meta["free_thresh"]))] = 0.5
    return shown, extent


def paint(axis, shown, extent):
    """Draws the grid as the background of one panel."""
    colours = matplotlib.colors.ListedColormap([WALL, UNKNOWN, FREE])
    axis.imshow(shown, cmap=colours, vmin=0.0, vmax=1.0, origin="upper",
                extent=extent, interpolation="nearest", zorder=0)


def heading_stub(axis, x, y, yaw, colour, length=0.45):
    """A short line out of a mark, saying which way the robot faces."""
    axis.plot([x, x + length * math.cos(yaw)], [y, y + length * math.sin(yaw)],
              color=colour, linewidth=2.0, solid_capstyle="round", zorder=4)


def arrange_labels(figure, axis, texts):
    """
    Puts each label somewhere it is both inside the panel and not on another.

    Choosing a side from the data alone cannot work: it does not know how wide a
    word will be drawn, and two rules that each look right separately collide.
    Flipping the ones that hang outside is no better, because the flip lands
    them on their neighbour, which is what `south west` and `south east` did.

    So the sides are measured rather than reasoned about. Each label is tried in
    eight positions around its mark, nearest first, and keeps the first that is
    inside the frame and clear of every label already settled. If none is clear,
    it keeps the one that overlaps least, so a crowded panel degrades instead of
    breaking.

    Arguments:

        figure (Figure) = the figure, for its renderer
        axis   (Axes)   = the panel
        texts  (List)   = its annotations, in drawing order
    """
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    frame = axis.get_window_extent(renderer)

    ### Diagonals first: they sit clear of the mark and of the heading stub.
    candidates = [(11, 9), (-11, 9), (11, -9), (-11, -9),
                  (14, 0), (-14, 0), (0, 11), (0, -12)]

    settled = []

    for text in texts:
        if text is None:
            continue

        best, best_cost = None, None

        for dx, dy in candidates:
            text.xyann = (dx, dy)
            text.set_ha("left" if dx > 0 else ("right" if dx < 0 else "center"))
            text.set_va("bottom" if dy > 0 else ("top" if dy < 0 else "center"))
            figure.canvas.draw()
            box = text.get_window_extent(renderer)

            outside = (max(0.0, frame.x0 - box.x0) + max(0.0, box.x1 - frame.x1)
                       + max(0.0, frame.y0 - box.y0) + max(0.0, box.y1 - frame.y1))

            overlap = 0.0
            for other in settled:
                wide = min(box.x1, other.x1) - max(box.x0, other.x0)
                tall = min(box.y1, other.y1) - max(box.y0, other.y0)
                if wide > 0 and tall > 0:
                    overlap += wide * tall

            ### Leaving the panel is worse than touching a neighbour: a label
            ### half off the frame cannot be read at all.
            cost = 12.0 * outside + overlap

            if best_cost is None or cost < best_cost:
                best, best_cost = (dx, dy), cost

            if cost == 0.0:
                break

        dx, dy = best
        text.xyann = (dx, dy)
        text.set_ha("left" if dx > 0 else ("right" if dx < 0 else "center"))
        text.set_va("bottom" if dy > 0 else ("top" if dy < 0 else "center"))
        figure.canvas.draw()
        settled.append(text.get_window_extent(renderer))


def label_sides(poses, apart=1.15):
    """
    Which way each label goes, so two close poses do not write on each other.

    The default is radially out from the middle of the panel, which separates
    opposite corners. It does not separate neighbours: at laboratorio_3 two
    inspection points are 0.71 m apart and on the same side, so both labels went
    to the same place. Those are given opposite vertical senses instead.

    Arguments:

        poses (List Tuple) = (x, y) of each labelled pose, in drawing order
        apart (Float)      = closer than this and a pair is a collision

    Return:

        (List Tuple) = (dx, dy) sense per pose
    """
    sides, taken = [], []

    for x, y in poses:
        dx = 1.0 if x >= 0.0 else -1.0
        dy = 1.0 if y >= 0.0 else -1.0

        for (ox, oy), (odx, ody) in zip(taken, sides):
            if math.hypot(x - ox, y - oy) < apart and (dx, dy) == (odx, ody):
                dy = -dy
                break

        sides.append((dx, dy))
        taken.append((x, y))

    return sides


def place(axis, x, y, yaw, colour, marker, size, label=None, side=None,
          fontsize=7.5):
    """
    One pose: its heading stub, its mark with a surface ring, and its name.

    The label is pushed away from the middle of the panel rather than always up
    and to the right, which is what made `south west` and `south east` land on
    top of each other, and it carries a halo in the surface colour so it stays
    readable over a wall.
    """
    if yaw is not None:
        heading_stub(axis, x, y, yaw, colour)

    axis.plot([x], [y], marker=marker, markersize=size, color=colour,
              markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=5)

    if not label:
        return

    dx, dy = side if side is not None else (1.0, 1.0)
    align = "left" if dx > 0 else "right"
    valign = "bottom" if dy > 0 else "top"

    ### A leader line, because the label is moved off its mark to keep clear
    ### of its neighbours and the offset can carry it nearer somebody else's
    ### point than its own. On 2026-11-12 `south east` was read off the west
    ### point of the automation laboratory for exactly that reason. The line
    ### costs nothing and removes the question.
    text = axis.annotate(label, (x, y), textcoords="offset points",
                         xytext=(dx * 11, dy * 9), fontsize=fontsize,
                         color=INK, zorder=7, ha=align, va=valign,
                         arrowprops=dict(arrowstyle="-", linewidth=0.7,
                                         color=INK, alpha=0.55,
                                         shrinkA=1.0, shrinkB=3.0))
    text.set_path_effects([patheffects.withStroke(linewidth=2.6,
                                                  foreground=SURFACE)])
    return text


def station_bounds(station, pad=1.4, least=4.2):
    """
    The window one station needs, in map metres.

    A corridor station is metres long and barely wider than a robot, so its
    window comes out a sliver and every label lands on the frame. The window is
    grown about its centre to a minimum width, which costs some empty floor and
    buys room to write in.
    """
    xs = [station["dispatch"]["x"], station["regroup"]["x"]]
    ys = [station["dispatch"]["y"], station["regroup"]["y"]]
    for point in station["points"]:
        xs.append(point["x"])
        ys.append(point["y"])

    left, right = min(xs) - pad, max(xs) + pad
    bottom, top = min(ys) - pad, max(ys) + pad

    if right - left < least:
        middle = 0.5 * (left + right)
        left, right = middle - 0.5 * least, middle + 0.5 * least
    if top - bottom < least:
        middle = 0.5 * (bottom + top)
        bottom, top = middle - 0.5 * least, middle + 0.5 * least

    return (left, right, bottom, top)


def draw_station(axis, station, shown, extent, title, zoom=True):
    """One panel: the grid, then the fifteen-pose subset of this station."""
    paint(axis, shown, extent)

    left, right, bottom, top = station_bounds(station)
    cx, cy = 0.5 * (left + right), 0.5 * (bottom + top)

    dispatch = station["dispatch"]
    regroup = station["regroup"]
    ordered = ([(dispatch["x"], dispatch["y"])]
               + [(p["x"], p["y"]) for p in station["points"]]
               + [(regroup["x"], regroup["y"])])
    sides = label_sides([(x - cx, y - cy) for x, y in ordered])

    texts = [place(axis, dispatch["x"], dispatch["y"], dispatch["yaw"],
                   DISPATCH, "s", 9 if zoom else 6,
                   "DISPATCH" if zoom else None, sides[0])]

    for n, point in enumerate(station["points"], start=1):
        texts.append(place(axis, point["x"], point["y"], point["yaw"], INSPECT,
                           "o", 9 if zoom else 6,
                           point["name"].replace("_", " ") if zoom else None,
                           sides[n]))

    texts.append(place(axis, regroup["x"], regroup["y"], regroup["yaw"],
                       REGROUP, "^", 10 if zoom else 7,
                       "REGROUP" if zoom else None, sides[-1]))

    if zoom:
        axis.set_xlim(left, right)
        axis.set_ylim(bottom, top)

    axis.set_title(title, fontsize=10, color=INK, pad=6, loc="left")
    axis.set_aspect("equal")
    axis.tick_params(labelsize=7, colors=INK_SOFT, length=2)
    for spine in axis.spines.values():
        spine.set_color("#d8d8d2")
        spine.set_linewidth(0.8)
    axis.grid(True, color="#ececE6", linewidth=0.6, zorder=1)
    axis.set_axisbelow(True)

    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--stations", default=os.path.join(
        HERE, "pioneer_aria_slam", "config", "inspection_points.yaml"))
    parser.add_argument("-m", "--map", default=os.path.join(
        HERE, "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("-o", "--out", default=os.path.join(
        HERE, "figures", "inspection_stations.png"))
    args = parser.parse_args()

    with open(args.stations) as handle:
        labs = yaml.safe_load(handle)

    shown, extent = read_map(args.map)

    ### The building is 18 m by 25 m, so an overview forced to equal aspect in a
    ### wide slot is mostly margin. It gets a tall column of its own instead,
    ### with the three panels stacked beside it.

    figure = plt.figure(figsize=(12.4, 9.6), facecolor=SURFACE)
    grid_spec = figure.add_gridspec(3, 2, width_ratios=[1.32, 1.0],
                                    hspace=0.34, wspace=0.14)

    overview = figure.add_subplot(grid_spec[:, 0])
    paint(overview, shown, extent)

    for name, lab in labs.items():
        station = lab["stations"][0]
        draw_station(overview, station, shown, extent, "", zoom=False)

        left, right, bottom, top = station_bounds(station, pad=0.9)
        overview.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                     fill=False, edgecolor=INK_SOFT,
                                     linewidth=1.0, linestyle=(0, (4, 3)),
                                     zorder=3))

        ### A letter, not the name: the name collided with the walls, and the
        ### panel beside it carries the name anyway.
        key = overview.annotate(KEYS[name], (right, top), textcoords="offset points",
                                xytext=(4, 2), fontsize=11, color=INK,
                                weight="bold", zorder=7)
        key.set_path_effects([patheffects.withStroke(linewidth=3.0,
                                                     foreground=SURFACE)])

    overview.set_xlim(-1.5, 16.0)
    overview.set_ylim(-16.0, 9.5)
    overview.set_title("Recorded inspection stations", fontsize=13, color=INK,
                       loc="left", pad=10)
    overview.set_xlabel("x in the map frame (m)", fontsize=8, color=INK_SOFT)
    overview.set_ylabel("y in the map frame (m)", fontsize=8, color=INK_SOFT)

    for row, (name, lab) in enumerate(labs.items()):
        axis = figure.add_subplot(grid_spec[row, 1])
        texts = draw_station(axis, lab["stations"][0], shown, extent,
                             "%s  %s" % (KEYS[name], TITLES[name]))
        arrange_labels(figure, axis, texts)
        axis.set_ylabel("y (m)", fontsize=8, color=INK_SOFT)
        if row == 2:
            axis.set_xlabel("x (m)", fontsize=8, color=INK_SOFT)

    handles = [
        Line2D([], [], marker="s", color=DISPATCH, markersize=8, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.4,
               label="Dispatch pose, where the swarm is sent from"),
        Line2D([], [], marker="o", color=INSPECT, markersize=8, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.4,
               label="Inspection point, one per robot"),
        Line2D([], [], marker="^", color=REGROUP, markersize=9, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.4,
               label="Regroup pose, where the leader re-forms the chain"),
        Line2D([], [], color=INK_SOFT, linewidth=2.0,
               label="Stub: the heading recorded with the pose"),
    ]
    legend = figure.legend(handles=handles, loc="lower center", ncol=2,
                           frameon=False, fontsize=8.5,
                           bbox_to_anchor=(0.5, 0.004))
    for text in legend.get_texts():
        text.set_color(INK_SOFT)

    figure.subplots_adjust(left=0.065, right=0.985, top=0.945, bottom=0.095)
    figure.savefig(args.out, dpi=200, facecolor=SURFACE)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
