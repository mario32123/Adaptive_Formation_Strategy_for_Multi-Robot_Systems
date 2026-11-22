"""
@file build_selector_dataset_synthetic.py
@brief Balanced training set for the Formation Selector of the Pioneer swarm.

Why this exists
---------------
The real map yields 228 usable samples, of which 7 are Line_x. A network cannot
learn a class from seven examples, and the shortage is structural rather than a
matter of sampling harder: Line_x is labeled only in the band where x clears the
n-gone threshold while y stays below it, a band exactly one spacing wide, and
that band barely occurs in this building.

The same thing happened in simulation. The repository README records it:

    "the original open-floor layouts produced almost no Line_x samples [...]
     the aisle layout uses widths that fall in the same window"

and the answer there was to design training layouts that cover the window. This
file does the same with one difference: instead of designing rooms that produce
the descriptors, it samples the descriptors directly. The labelling rule is a
deterministic function of the two spans, so a sampled descriptor is as correctly
labeled as a measured one, and the real map is then free to be the test set in
its entirety, never seen during training.

What is sampled, and how
------------------------
The label depends only on x_max and y_max, so the two spans are sampled
stratified by class: equal counts in each of the three regions the rule carves
out, with a share of them drawn close to the boundaries so the network learns
where the classes actually separate rather than only their interiors.

The area is not a free variable. It is drawn as a fill ratio of the box the two
spans delimit, bootstrapped from the ratios measured on the real map (median
0.934, 5th percentile 0.717), so the third input has the distribution it will
have at execution time.

A note on what the area contributes
-----------------------------------
The labelling rule reads the spans and nothing else, so the area carries no
information about the label. Making it independent of x_max times y_max fixed
the redundancy the README describes, but it remains an input the network has to
learn to ignore. That is worth knowing when reading the trained weights.

Normalisation
-------------
Selector_Data.py divides by the arena: 10 m and 100 m squared for the simulated
floor. The arena is now the map, 23.65 by 26.45 m, so those constants become
26.45 m and 626 m squared. They are printed at the end of a run, and they must
be set in Selector_Data.py before training or the network will be trained on one
scale and deployed on another.

Usage:
    python build_selector_dataset_synthetic.py
    python build_selector_dataset_synthetic.py --per-class 400 --seed 0

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import os

import numpy as np

from Libraries.Occupancy_Grid import OccupancyGrid
from build_selector_dataset_pioneer import (FORMATIONS, THRESHOLDS, MAP_DEFAULT,
                                            FOLDER_OUTPUT, RADIUS_BODY_M,
                                            N_ROBOTS, admissible)


### Share of each class drawn within BAND_BOUNDARY_M of one of its thresholds, ###
### so the separating surfaces are represented and not only the interiors.     ###

SHARE_BOUNDARY = 0.35
BAND_BOUNDARY_M = 0.40

### Below this the swarm could not be there at all, so no sample is drawn.     ###

SPAN_MIN_M = 0.30


def fill_ratios(path_map, samples=4000):
    """
    Ratios of free area to the area of the box the two spans delimit, measured on
    the real map.

    Bootstrapping the synthetic areas from these keeps the third input in the
    distribution it will have at execution time instead of an invented one.

    Arguments:

        path_map (String)  = map yaml
        samples  (Integer) = how many free cells to measure

    Return:

        (ndarray) = ratios in (0, 1]
    """
    grid_body = OccupancyGrid(path_map, margin=RADIUS_BODY_M)
    grid_space = OccupancyGrid(path_map, margin=0.0)

    rows, cols = np.nonzero(grid_body.free)
    step = max(1, rows.size // samples)

    out = []

    for row, col in list(zip(rows, cols))[::step]:

        x, y = grid_space.point_of(col, row)

        span_x = grid_space.opening_free(x, y, "x")
        span_y = grid_space.opening_free(x, y, "y")

        if span_x > 0.0 and span_y > 0.0:
            out.append(grid_space.area_free(x, y) / (span_x * span_y))

    return np.array(out)


def regions(span_max):
    """
    The box of spans in which each class is the label, from the thresholds.

    Derived from the rule rather than written down, so a change of robot or of
    spacing moves these with it.

    Arguments:

        span_max (Float) = largest span the arena allows

    Return:

        (Dict) = formation -> (x low, x high, y low, y high)
    """
    tn_x, tn_y = THRESHOLDS["n-gone"]
    tx_x, tx_y = THRESHOLDS["Line_x"]
    ty_x, ty_y = THRESHOLDS["Line_y"]

    ### A line is only asked for room along itself, so its region is bounded on  ###
    ### the across-axis by the priority order alone, not by a clearance. The     ###
    ### floor there is the robot width: a span narrower than that holds no robot ###
    ### and the real map never produces one, because a point is only sampled     ###
    ### where the body fits.                                                     ###

    width_robot = 2 * RADIUS_BODY_M

    return {
        ### n-gone wins wherever it fits, being first in the priority order.    ###
        "n-gone": (tn_x, span_max, tn_y, span_max),

        ### Line_x: enough x for the file, and below n-gone's y or it would win. ###
        "Line_x": (tx_x, span_max, width_robot, tn_y),

        ### Line_y: enough y for the file, and below Line_x's x or it would win. ###
        "Line_y": (width_robot, tx_x, ty_y, span_max),
    }


def draw(formation, box, n, rng):
    """
    Spans of one class, part of them close to its boundaries.

    Arguments:

        formation (String)       = class being drawn
        box       (Tuple)        = (x low, x high, y low, y high) of its region
        n         (Integer)      = samples
        rng       (Generator)    = random source

    Return:

        (ndarray, ndarray) = x_max and y_max, shape (n,)
    """
    x_low, x_high, y_low, y_high = box

    n_edge = int(round(n * SHARE_BOUNDARY))
    n_bulk = n - n_edge

    x = rng.uniform(x_low, x_high, n_bulk)
    y = rng.uniform(y_low, y_high, n_bulk)

    ### Near a boundary: one coordinate is pinned to a narrow band just inside   ###
    ### one of its limits, the other is free within the region.                 ###

    xs_edge, ys_edge = [], []

    for i in range(n_edge):

        if rng.random() < 0.5:
            width = min(BAND_BOUNDARY_M, x_high - x_low)
            edge = x_low if rng.random() < 0.5 or x_high >= 1e3 else x_high - width
            xs_edge.append(rng.uniform(edge, edge + width))
            ys_edge.append(rng.uniform(y_low, y_high))
        else:
            width = min(BAND_BOUNDARY_M, y_high - y_low)
            edge = y_low if rng.random() < 0.5 or y_high >= 1e3 else y_high - width
            ys_edge.append(rng.uniform(edge, edge + width))
            xs_edge.append(rng.uniform(x_low, x_high))

    return (np.concatenate([x, np.array(xs_edge)]),
            np.concatenate([y, np.array(ys_edge)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default=MAP_DEFAULT, help="map yaml, for the fill ratios")
    parser.add_argument("--per-class", type=int, default=400, help="samples per class")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    grid = OccupancyGrid(args.map, margin=0.0)
    x_min, x_max, y_min, y_max = grid.extent()

    span_max = max(x_max - x_min, y_max - y_min)
    area_max = (x_max - x_min) * (y_max - y_min)

    print("Swarm of %d robots" % N_ROBOTS)
    print("Arena (the map): %.2f x %.2f m" % (x_max - x_min, y_max - y_min))
    print("Thresholds:")
    for f in FORMATIONS:
        print("  %-8s x >= %5.3f   y >= %5.3f" % (f, THRESHOLDS[f][0], THRESHOLDS[f][1]))

    ratios = fill_ratios(args.map)
    print("\nFill ratios measured on the map: %d samples, median %.3f, p5 %.3f"
          % (ratios.size, np.median(ratios), np.percentile(ratios, 5)))

    boxes = regions(span_max)
    rows = []

    for formation, box in boxes.items():

        xs, ys = draw(formation, box, args.per_class, rng)

        for span_x, span_y in zip(xs, ys):

            if span_x < SPAN_MIN_M or span_y < SPAN_MIN_M:
                continue

            candidates = admissible(span_x, span_y)

            ### The region boxes are derived from the rule, so this should never ###
            ### disagree. It is checked rather than trusted.                     ###

            if not candidates or candidates[0] != formation:
                raise AssertionError("region of %s produced %s at (%.3f, %.3f)"
                                     % (formation, candidates, span_x, span_y))

            area = float(rng.choice(ratios)) * span_x * span_y

            rows.append({
                "escena": "synthetic",
                "x": 0.0,
                "y": 0.0,
                "area": round(area, 4),
                "x_max": round(float(span_x), 4),
                "y_max": round(float(span_y), 4),
                "admisibles": "|".join(candidates),
                "formacion": formation,
                "etiqueta": FORMATIONS.index(formation),
            })

    rng.shuffle(rows)

    path = os.path.join(FOLDER_OUTPUT,
                        "entrenamiento_sintetico_pioneer_%drobots.csv" % N_ROBOTS)
    os.makedirs(FOLDER_OUTPUT, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nWritten %s: %d samples" % (os.path.basename(path), len(rows)))

    for i, formation in enumerate(FORMATIONS):
        n = sum(1 for r in rows if r["etiqueta"] == i)
        print("  %-8s %5d   %5.1f %%" % (formation, n, 100.0 * n / len(rows)))

    print("\nSet these in Selector_Controller_Bio-inspired/Selector_Data.py")
    print("before training, or the network trains on one scale and runs on another:")
    print("  OPENING_MAX_M = %.2f" % span_max)
    print("  AREA_MAX_M2   = %.1f" % area_max)


if __name__ == "__main__":
    main()
