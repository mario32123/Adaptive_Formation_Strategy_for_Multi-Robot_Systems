#!/usr/bin/env python3
"""
plot_routes.py

The four planned legs of the tour, one panel each, on the map they cross.

Why one panel per leg rather than all four on one map
-----------------------------------------------------
Legs 1 and 4 join the same two rooms in opposite directions, and so do 2 and 3,
so drawn together they lie on top of each other and the figure says less than
the table does. Four colours would not fix that and would break the palette:
three categorical slots is the documented cap for a form whose marks can land
anywhere near each other. Facetting is the answer the method gives, and it also
leaves room to label each leg with what it costs.

Usage
-----
    python3 pioneer_aria_slam/scripts/plot_routes.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import yaml
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from plot_stations import (read_map, paint, SURFACE, INK, INK_SOFT,
                           DISPATCH, INSPECT, REGROUP, TITLES)

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROUTE = "#52514e"          # the path is not a category, so it wears ink
STRAIGHT = "#c9c8c2"       # what the mission used to drive, for contrast


def draw_leg(axis, leg, shown, extent, labs):
    """One panel: the building, the straight line it could not use, the route."""
    paint(axis, shown, extent)

    waypoints = leg["waypoints"]
    xs = [p[0] for p in waypoints]
    ys = [p[1] for p in waypoints]

    ### The straight line first and underneath, so the detour reads as the
    ### correction to it rather than as a shape of its own.
    axis.plot([xs[0], xs[-1]], [ys[0], ys[-1]], color=STRAIGHT, linewidth=2.0,
              linestyle=(0, (5, 3)), zorder=2)

    axis.plot(xs, ys, color=ROUTE, linewidth=2.0, solid_capstyle="round",
              solid_joinstyle="round", zorder=4)

    ### An arrow at the middle, because a tour has a direction and two of these
    ### legs are the reverse of two others.
    middle = len(waypoints) // 2
    ahead = min(middle + 3, len(waypoints) - 1)
    axis.annotate("", xy=(xs[ahead], ys[ahead]), xytext=(xs[middle], ys[middle]),
                  arrowprops=dict(arrowstyle="-|>", color=ROUTE, linewidth=0,
                                  mutation_scale=16), zorder=5)

    axis.plot([xs[0]], [ys[0]], marker="^", markersize=10, color=REGROUP,
              markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=6)
    axis.plot([xs[-1]], [ys[-1]], marker="s", markersize=9, color=DISPATCH,
              markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=6)

    title = "%d.  %s  to  %s" % (leg["leg"],
                                 TITLES[leg["from"]["lab"]],
                                 TITLES[leg["to"]["lab"]])
    axis.set_title(title, fontsize=9.5, color=INK, loc="left", pad=6)

    ### The south east of the window is empty floor in all four panels, which
    ### is the only corner that is. Written over the walls it was unreadable
    ### even with a halo.
    note = ("%.2f m planned\n%.2f m straight\nworst %.2f m\nfits %s"
            % (leg["length_m"], leg["straight_m"], leg["worst_clearance_m"],
               ", ".join(leg["formations_that_fit"]) or "nothing"))
    text = axis.annotate(note, (0.985, 0.02), xycoords="axes fraction",
                         fontsize=7.5, color=INK_SOFT, va="bottom", ha="right",
                         linespacing=1.5, zorder=8)
    text.set_path_effects([patheffects.withStroke(linewidth=2.6,
                                                  foreground=SURFACE)])

    axis.set_xlim(-1.5, 16.0)
    axis.set_ylim(-16.0, 9.5)
    axis.set_aspect("equal")
    axis.tick_params(labelsize=7, colors=INK_SOFT, length=2)
    for spine in axis.spines.values():
        spine.set_color("#d8d8d2")
        spine.set_linewidth(0.8)
    axis.grid(True, color="#ececE6", linewidth=0.6, zorder=1)
    axis.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-r", "--routes", default=os.path.join(
        HERE, "pioneer_aria_slam", "config", "tour_routes.yaml"))
    parser.add_argument("-s", "--stations", default=os.path.join(
        HERE, "pioneer_aria_slam", "config", "inspection_points.yaml"))
    parser.add_argument("-m", "--map", default=os.path.join(
        HERE, "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("-o", "--out", default=os.path.join(
        HERE, "figures", "tour_routes.png"))
    args = parser.parse_args()

    with open(args.routes) as handle:
        plan = yaml.safe_load(handle)
    with open(args.stations) as handle:
        labs = yaml.safe_load(handle)

    shown, extent = read_map(args.map)

    figure, axes = plt.subplots(2, 2, figsize=(10.6, 11.4), facecolor=SURFACE)

    for axis, leg in zip(axes.ravel(), plan["legs"]):
        draw_leg(axis, leg, shown, extent, labs)

    figure.suptitle("Tour of the three stations, %.1f m per cycle"
                    % plan["cycle_length_m"], fontsize=13, color=INK, x=0.065,
                    ha="left", y=0.975)

    handles = [
        Line2D([], [], color=ROUTE, linewidth=2.0,
               label="Planned route, bio-inspired PSO over the occupancy grid"),
        Line2D([], [], color=STRAIGHT, linewidth=2.0, linestyle=(0, (5, 3)),
               label="The straight line the mission drove before"),
        Line2D([], [], marker="^", color=REGROUP, markersize=9, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.4,
               label="Start: the regroup pose it leaves from"),
        Line2D([], [], marker="s", color=DISPATCH, markersize=8, linestyle="",
               markeredgecolor=SURFACE, markeredgewidth=1.4,
               label="End: the dispatch pose of the next station"),
    ]
    legend = figure.legend(handles=handles, loc="lower center", ncol=2,
                           frameon=False, fontsize=8.5,
                           bbox_to_anchor=(0.5, 0.005))
    for text in legend.get_texts():
        text.set_color(INK_SOFT)

    figure.subplots_adjust(left=0.065, right=0.985, top=0.935, bottom=0.075,
                           hspace=0.14, wspace=0.10)
    figure.savefig(args.out, dpi=200, facecolor=SURFACE)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
