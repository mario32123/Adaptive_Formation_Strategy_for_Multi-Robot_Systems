#!/usr/bin/env python3
"""
Formation adopted along the route of the Pioneer swarm.

One panel per tour, in the shape of the B2 figure of the IEEE Access paper:
the band at the top of a panel is the formation the selector is holding, the
curves below are the two free spans it reads, and the admissibility thresholds
of a swarm of three Pioneer 3-AT are drawn across them. The band changes where
a span crosses a threshold, which is what the labelling rule prescribes.

A second figure averages the five tours. The spans are averaged properly, on a
common distance axis; the formation is NOT, because the mean of Line-x and
Line-y is not a formation. What is drawn instead is the fraction of the five
tours holding each formation at that distance, which is the question five runs
were made to answer: whether the selector decides the same thing twice.

Usage:

    python3 figure_formation_along_route.py tour_22.csv ... tour_26.csv

Written for the thesis and the paper, so the output is PDF and every label is
in English.
"""

import argparse
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


### The admissibility thresholds of a swarm of three Pioneer 3-AT, read off
### the selector's own training set rather than rebuilt here:
### entrenamiento_sintetico_pioneer_3robots.csv, by bracketing the highest
### rejected and the lowest accepted descriptor on each axis.
###
###   n-gon    x_max >= 3.60 m  AND  y_max >= 2.44 m
###   Line-x   x_max >= 3.60 m
###   Line-y   y_max >= 3.60 m
###
### Each shape also carries a requirement on its minor axis, but both sit at
### or below 0.57 m, under every descriptor these tours ever measured
### (x_max >= 1.35 m, y_max >= 0.75 m), so neither ever binds and drawing them
### would only add two lines nothing crosses.

SPAN_MAJOR_M = 3.60
SPAN_NGON_MINOR_M = 2.44

FORMATIONS = ("n-gone", "Line_x", "Line_y")

### The phases in which the swarm travels as a formation, named as
### compute_metrics.py names them so the two agree by construction.

NAVIGATION_PHASES = ("route", "formation", "reform")

PRETTY = {"n-gone": "n-gon", "Line_x": "Line-x", "Line_y": "Line-y"}

### The palette of the quadruped figures, copied rather than reinvented:
### make_figures_b2_adaptive.py line 32. Red, green and blue for n-gon,
### Line-x and Line-y, so a reader moving between the B2 paper and this one
### does not have to relearn which colour is which formation.

COLOUR = {"n-gone": "#d62728", "Line_x": "#2ca02c", "Line_y": "#1f77b4"}

### Each span is drawn in the colour of the formation that needs it: Line-x
### is admissible when x_max clears its threshold and Line-y when y_max does,
### so a green curve crossing a line explains a green band appearing above it
### without the reader having to hold a second key in their head.

COLOUR_X = COLOUR["Line_x"]
COLOUR_Y = COLOUR["Line_y"]

### The spans run to 23.3 m where a room opens up, while the highest threshold
### is 3.60 m. Everything above the top of this axis is comfortably admissible
### and carries no decision, so the axis stops just above the thresholds and
### the curves are clipped there, with the ceiling said on the panel.

SPAN_CEILING_M = 6.0

### Clear air between the top of the axis and the formation band.

BAND_GAP_M = 0.45

### A pose jump larger than this is AMCL relocalising, not the robot moving,
### and must not be added to the distance travelled.

JUMP_M = 0.5


def number(row, key):
    """A float, or None where the row did not carry that column."""
    value = row.get(key, "")

    if value in (None, ""):
        return None

    try:
        return float(value)
    except ValueError:
        return None


def read_run(path):
    """
    One tour, as the selector saw it along the leader's route.

    The descriptors are written only while the swarm travels as a formation,
    which is the `route` and `formation` phases; at a station each robot drives
    to a point of its own and there is no formation to report. The distance,
    though, accumulates over every row, so the stations appear as the gaps they
    are rather than being closed up.

    Arguments:

        path (String) = a tour_N.csv

    Return:

        (Dict) = distance, x_max, y_max, formation, band_along,
                 band_formation, stations, total
    """
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r.get("follower")]

    travelled, last, last_step = 0.0, None, None
    along, spans_x, spans_y, shapes = [], [], [], []
    band_along, band_shape, last_band = [], [], None
    stations, seen = [], set()

    ### The usage percentages printed on the panel are counted exactly as
    ### compute_metrics.py counts them: one vote per control step that has a
    ### formation while the swarm is travelling, whether or not that step also
    ### logged the selector's descriptors. The mission writes the formation on
    ### every row it drives and the pilot writes the descriptors, so counting
    ### only the rows that carry both gave tour_23 26.7 % of Line-x against
    ### the table's 24.6 %. One quantity, one definition.

    held = {}

    for row in rows:
        lx, ly = number(row, "leader_x"), number(row, "leader_y")

        if None not in (lx, ly):
            if last is not None:
                step = math.hypot(lx - last[0], ly - last[1])

                if step < JUMP_M:
                    travelled += step

            last = (lx, ly)

        ### Where the leader was when each station's dispatch began. The same
        ### station is reached twice in a tour, which is the point of marking
        ### it rather than assuming the route passes it once.

        name = row.get("target_name") or ""

        if row.get("phase") == "dispatch" and name:
            key = (name, len(stations))

            if not seen or seen != {name}:
                if name not in [s[1] for s in stations[-2:]]:
                    stations.append((travelled, name))

            seen = {name}
        elif row.get("phase") != "dispatch":
            seen = set()

        shape = row.get("formation") or ""
        step_all = row.get("cycle") or ""

        if (shape in FORMATIONS and step_all
                and row.get("phase") in NAVIGATION_PHASES):
            held.setdefault(step_all, shape)

        ### The band is what the chain HELD and the curves are what the
        ### selector READ, and they are not logged on the same rows. The
        ### mission writes the formation on every row it drives; the pilot
        ### writes the descriptors only while the swarm travels as a
        ### formation, so no dispatch, return or regroup row carries them.
        ###
        ### Both series were gated together on the descriptors until
        ### 2026-11-14, which silently dropped every station row from the
        ### band. The n-gon is held almost entirely at a station: the leader
        ### covers 5.1 to 5.7 m of each tour in it, some 8 % of the route, and
        ### all of it in the dispatch and return phases. The one shape a swarm
        ### of three can hold and a pair cannot therefore did not appear in
        ### the figure at all. Two series, gated separately.

        if shape in FORMATIONS and step_all and step_all != last_band:
            last_band = step_all
            band_along.append(travelled)
            band_shape.append(shape)

        x_max, y_max = number(row, "x_max"), number(row, "y_max")

        if None in (x_max, y_max) or shape not in FORMATIONS:
            continue

        ### One point per CONTROL STEP, not per logged row. A step writes a
        ### row for each robot it drove, all carrying the same descriptors, so
        ### counting rows weights a step by how many robots moved in it and
        ### the usage percentages stop matching the ones compute_metrics.py
        ### publishes, which count steps. Two numbers for one quantity in one
        ### document is worse than either of them being slightly off.

        step_id = row.get("cycle") or ""

        if step_id and step_id == last_step:
            continue

        last_step = step_id

        along.append(travelled)
        spans_x.append(x_max)
        spans_y.append(y_max)
        shapes.append(shape)

    return {"name": os.path.splitext(os.path.basename(path))[0],
            "along": np.array(along),
            "x_max": np.array(spans_x),
            "y_max": np.array(spans_y),
            "formation": shapes,
            "band_along": np.array(band_along),
            "band_formation": band_shape,
            "stations": stations,
            "usage": list(held.values()),
            "total": travelled}


def draw_band(axes, along, shapes, top, height):
    """
    The formation held along the route, as a colour band above the curves.

    Drawn as one bar per contiguous stretch rather than one per sample: a bar
    per sample at this density leaves hairline gaps that read as changes of
    formation which never happened.
    """
    if not shapes:
        return

    start, held = along[0], shapes[0]

    for i in range(1, len(shapes) + 1):
        ended = i == len(shapes) or shapes[i] != held

        if not ended:
            continue

        finish = along[i - 1] if i <= len(along) else along[-1]
        axes.add_patch(plt.Rectangle(
            (start, top), max(finish - start, 1e-6), height,
            facecolor=COLOUR[held], edgecolor="none", zorder=5,
            clip_on=False))

        if i < len(shapes):
            start, held = along[i], shapes[i]


def panel(axes, run, limit, show_x_label):
    """One tour: the two spans, the thresholds, and the formation band."""
    ### The band sits ABOVE the axis with a gap, not on its top edge. A span
    ### that saturates runs along y = SPAN_CEILING_M, and a band starting
    ### there covered it exactly where the reader most needs to see that it
    ### is pinned at the ceiling rather than merely high.

    top = SPAN_CEILING_M + BAND_GAP_M
    height = SPAN_CEILING_M * 0.10

    axes.axhline(SPAN_MAJOR_M, color="0.35", lw=1.1, ls="--", zorder=2)
    axes.axhline(SPAN_NGON_MINOR_M, color="0.55", lw=1.1, ls=":", zorder=2)

    axes.plot(run["along"], np.clip(run["x_max"], 0, SPAN_CEILING_M),
              color=COLOUR_X, lw=1.3, zorder=4, label=r"$x_{\max}$")
    axes.plot(run["along"], np.clip(run["y_max"], 0, SPAN_CEILING_M),
              color=COLOUR_Y, lw=1.3, zorder=3, label=r"$y_{\max}$")

    draw_band(axes, run["band_along"], run["band_formation"], top, height)

    for where, name in run["stations"]:
        axes.axvline(where, color="0.75", lw=0.8, zorder=1)

    axes.set_ylim(0.0, SPAN_CEILING_M)
    axes.set_xlim(0.0, limit)
    axes.set_ylabel("free span (m)")
    axes.grid(alpha=0.22, zorder=0)


    counted = run["usage"] or run["formation"]
    share = ({f: 100.0 * counted.count(f) / len(counted) for f in FORMATIONS}
             if counted else {f: 0.0 for f in FORMATIONS})
    ### Name and usage in one box, on the left. On the right they sat on top
    ### of the y_max curve, which climbs at the end of every tour.

    axes.text(0.008, 0.92,
              "%s    %s" % (run["name"].replace("_", " "),
                            "  ".join("%s %.1f%%" % (PRETTY[f], share[f])
                                      for f in FORMATIONS)),
              transform=axes.transAxes, fontsize=8.5, va="top", ha="left",
              zorder=10,
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7",
                        alpha=0.97))

    if show_x_label:
        axes.set_xlabel("distance along the route of the leader (m)")



def thresholds_note():
    """The caption line that says what the dashed lines are."""
    return (r"thresholds: $3.60\,$m (Line-x and n-gon need $x_{\max}$, "
            r"Line-y needs $y_{\max}$);  $2.44\,$m (n-gon needs $y_{\max}$)")


def figure_per_tour(runs, out):
    """One panel per tour, stacked."""
    fig, axs = plt.subplots(len(runs), 1, figsize=(12.0, 2.35 * len(runs)),
                            sharex=False)
    fig.subplots_adjust(hspace=0.55)

    if len(runs) == 1:
        axs = [axs]

    ### One x range for all of them. The tours differ by 3.6 m in length and
    ### panels on their own scales put the same corner of the building at
    ### different places on the page, which is the one thing a stack of five
    ### is for comparing.

    limit = max(max(run["along"][-1], run["band_along"][-1]) for run in runs)

    for i, run in enumerate(runs):
        panel(axs[i], run, limit, show_x_label=(i == len(runs) - 1))

    handles = [Patch(facecolor=COLOUR[f], label="%s (band)" % PRETTY[f])
               for f in FORMATIONS]
    handles += [Line2D([0], [0], color=COLOUR_X, lw=1.6, label=r"$x_{\max}$"),
                Line2D([0], [0], color=COLOUR_Y, lw=1.6, label=r"$y_{\max}$")]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 1.015))
    fig.text(0.5, 0.975, thresholds_note(), ha="center", fontsize=8,
             color="0.3")
    fig.text(0.5, 0.958,
             r"spans clipped at $%.0f\,$m; both reach $23.3\,$m where a room "
             r"opens and no threshold lies above $3.60\,$m"
             % SPAN_CEILING_M, ha="center", fontsize=7.5, color="0.45")

    fig.tight_layout(rect=[0, 0, 1, 0.935], h_pad=2.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("  wrote %s" % out)


def figure_mean(runs, out, grid=600):
    """
    The five tours together.

    The spans are resampled onto a common distance axis and averaged with
    their spread. The formation is not averaged: what is drawn is the share of
    the five tours holding each shape at that distance, stacked to 100 %, so a
    place where the five agree is a solid colour and a place where they do not
    is striped. That is the repeatability the five runs were made to measure.
    """
    ### The common axis stops at the shortest tour: past it the mean would be
    ### taken over fewer runs than the ones before it and the curve would step
    ### without anything having happened.

    finish = min(run["along"][-1] for run in runs)
    axis = np.linspace(0.0, finish, grid)

    ### Clipped BEFORE averaging, not after. Averaging the raw spans and then
    ### clipping the result draws a mean of 6 m with a standard deviation of
    ### eight, because y_max saturates at 23.3 m in the rooms and at 1 m in the
    ### corridor; the band then fills the whole axis and reads as wild
    ### variability where there is almost none. Clipping first answers the
    ### question the axis actually asks, which is how far each span sits from
    ### a threshold, and all five runs sitting above the ceiling then show as
    ### a flat line with no spread, which is what they are.

    def clipped(key):
        return np.vstack([
            np.clip(np.interp(axis, r["along"], r[key]), 0.0, SPAN_CEILING_M)
            for r in runs])

    xs, ys = clipped("x_max"), clipped("y_max")

    ### The formation is categorical, so it is carried to the common axis by
    ### nearest sample rather than interpolated between two shapes.

    share = {f: np.zeros(grid) for f in FORMATIONS}

    for run in runs:
        index = np.clip(np.searchsorted(run["band_along"], axis), 0,
                        len(run["band_formation"]) - 1)

        for f in FORMATIONS:
            share[f] += np.array([run["band_formation"][k] == f
                                  for k in index], dtype=float)

    for f in FORMATIONS:
        share[f] *= 100.0 / len(runs)

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(12.0, 5.6), sharex=True,
        gridspec_kw={"height_ratios": [2.6, 1.0]})

    top.axhline(SPAN_MAJOR_M, color="0.35", lw=1.1, ls="--", zorder=2)
    top.axhline(SPAN_NGON_MINOR_M, color="0.55", lw=1.1, ls=":", zorder=2)

    for values, colour, label in ((xs, COLOUR_X, r"$x_{\max}$"),
                                  (ys, COLOUR_Y, r"$y_{\max}$")):
        mean = values.mean(axis=0)
        spread = values.std(axis=0, ddof=1)
        top.fill_between(axis, np.clip(mean - spread, 0, SPAN_CEILING_M),
                         np.clip(mean + spread, 0, SPAN_CEILING_M),
                         color=colour, alpha=0.22, lw=0, zorder=3)
        top.plot(axis, mean, color=colour, lw=1.6, zorder=4,
                 label=r"%s, mean $\pm$ sd of %d tours" % (label, len(runs)))

    top.set_ylim(0.0, SPAN_CEILING_M)
    top.set_ylabel("free span (m)")
    top.grid(alpha=0.22, zorder=0)
    top.legend(loc="lower right", fontsize=9, ncol=2, framealpha=0.9)
    top.set_title("Formation adopted along the route of the Pioneer swarm, "
                  "%d tours" % len(runs), fontsize=11)

    floor = np.zeros(grid)

    for f in FORMATIONS:
        bottom.fill_between(axis, floor, floor + share[f], color=COLOUR[f],
                            lw=0, label=PRETTY[f])
        floor = floor + share[f]

    bottom.set_ylim(0, 100)
    bottom.set_xlim(0.0, finish)
    bottom.set_ylabel("tours holding it (%)")
    bottom.set_xlabel("distance along the route of the leader (m)")
    bottom.legend(loc="lower right", fontsize=8, ncol=3, framealpha=0.9)

    agreed = float(np.mean(np.max(np.vstack([share[f] for f in FORMATIONS]),
                                  axis=0) >= 99.9))
    bottom.text(0.008, 0.08,
                "all %d tours agree over %.1f %% of the route"
                % (len(runs), 100.0 * agreed),
                transform=bottom.transAxes, fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7",
                          alpha=0.9))

    fig.text(0.5, 0.005, thresholds_note(), ha="center", fontsize=8,
             color="0.3")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("  wrote %s" % out)
    print("  the five tours agree over %.1f %% of the common route"
          % (100.0 * agreed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="tour_N.csv files")
    parser.add_argument("-o", "--out", default=None,
                        help="directory for the PDFs; beside the runs by "
                             "default")
    args = parser.parse_args()

    runs = [read_run(path) for path in args.runs if os.path.isfile(path)]
    runs = [r for r in runs if len(r["along"])]

    if not runs:
        raise SystemExit("no run carried the selector descriptors")

    out = args.out or (os.path.dirname(args.runs[0]) or ".")

    for run in runs:
        print("  %s: %d descriptor samples over %.1f m"
              % (run["name"], len(run["along"]), run["total"]))

    figure_per_tour(runs, os.path.join(out, "pioneer_formation_along_route.pdf"))
    figure_mean(runs, os.path.join(out, "pioneer_formation_along_route_mean.pdf"))


if __name__ == "__main__":
    main()
