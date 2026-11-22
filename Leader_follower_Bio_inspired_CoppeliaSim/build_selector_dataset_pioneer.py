"""
@file build_selector_dataset_pioneer.py
@brief Builds the Formation Selector datasets for the real Pioneer 3-AT swarm.

Why this exists
---------------
build_selector_dataset.py labels the simulated scenes of Scenery.py for the EVA
robot. The physical swarm differs in the only two numbers the labelling rule
depends on, and both are large changes rather than adjustments:

    robot diameter      0.219 m  ->  0.850 m   (3.87x)
    neighbour spacing   0.30 m   ->  1.162 m
    clearance           2 diam   ->  1.5 diam  (see FACTOR_MARGIN)

Everything else is kept identical on purpose: the same footprints taken from
Formation_Metrics.offsets_formation, the same clearance of two robot diameters,
the same priority order, the same CSV columns. The rule is the rule; only the
robot changed.

The environment is no longer a list of rectangles but the occupancy grid the
Pioneer built with SLAM, read through Libraries/Occupancy_Grid.py.

How a sample is labeled
-----------------------
Unchanged from the simulated version. A formation is admissible at a point when
its footprint fits inside the free spans through that point with a clearance of
two robot diameters. Among the admissible ones the label is the first in the
order 'n-gone' > 'Line_x' > 'Line_y'. Points where none fits are dropped: the
swarm cannot be there at all, so there is nothing to select.

Two different margins, as in the original
-----------------------------------------
The point itself is tested with the obstacles inflated by half a diameter, so
that a sample is a place the robot body actually fits. The spans are measured
with no inflation, because the clearance a formation needs is applied against
the threshold instead. Inflating both would count the clearance twice.

This map is the test set, whole
------------------------------
The simulated version held out whole scenes. Splitting the one real map was tried
and does not work: it yields 228 samples of which 7 are Line_x, and any split
leaves both halves unable to represent that class. The map is therefore kept
entire as the test set, never seen during training, and the network is trained on
build_selector_dataset_synthetic.py. That is the same structure the simulated
work used, with a real building in the place of the unseen layouts.

Usage:
    python build_selector_dataset_pioneer.py
    python build_selector_dataset_pioneer.py --map <path.yaml> --step 0.5

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import os

import numpy as np

import Libraries.Formation_Metrics as FM
from Libraries.Occupancy_Grid import OccupancyGrid


### Order fixed by the controller, whose argmax indexes its formation table    ###
### directly: 0 = n-gone, 1 = Line_x, 2 = Line_y.                             ###

FORMATIONS = ["n-gone", "Line_x", "Line_y"]

### Circumscribed diameter of the Pioneer 3-AT, from its 0.64 x 0.56 m         ###
### footprint. The EVA was 0.219 m.                                           ###

DIAMETER_ROBOT_M = 0.850

### Clearance a formation needs beyond its own footprint. The simulated rule    ###
### used two robot diameters, which was 0.438 m for the EVA and becomes 1.701 m ###
### for the Pioneer: scaled faithfully, but out of proportion indoors. At that  ###
### value 22.3 % of the navigable area admitted no formation at all, including  ###
### the whole lower corridor, whose narrowest row measures 1.45 m and which a   ###
### single file of robots plainly fits.                                        ###
###                                                                            ###
### 1.5 diameters admits every row of that corridor and leaves the robot 0.30 m ###
### per side at its narrowest point, which at 0.2 m/s indoors is clearance      ###
### enough. The area admitting no formation drops from 22.3 % to 2.9 %.         ###

FACTOR_MARGIN = 1.5
MARGIN_FEASIBILITY_M = FACTOR_MARGIN * DIAMETER_ROBOT_M

### Neighbour spacing, scaled from the 0.30 m of the EVA by the same 3.87x.    ###

DISTANCE_FORMATION_M = 1.162

### Size of the swarm, which decides the thresholds and therefore the labels.
### Read from the environment so that the two builders, the training and the
### figures cannot disagree: setting it once covers the whole chain.
###
###     SWARM_N_ROBOTS=2 python build_selector_dataset_pioneer.py
###
### Two robots need 2.44 m of span where three need 3.60, so weights trained for
### one size describe the wrong rule for the other. The outputs carry the size in
### their name for that reason.

N_ROBOTS = int(os.environ.get("SWARM_N_ROBOTS", "3"))

### Radius used to decide whether the robot body fits at a point.              ###
###                                                                            ###
### Not the circumscribed 0.425 m but the INSCRIBED radius, half the 0.56 m    ###
### width. The circumscribed radius models a robot free to rotate anywhere; at ###
### 0.425 m it closed the 0.70 m passage at x = 7.8 and cut the building into  ###
### 15 pieces, leaving 29.3 m2 reachable out of 83.4 m2. A Pioneer was driven  ###
### through that passage and fits, with 7 cm per side, which is exactly what   ###
### the inscribed radius predicts.                                            ###
###                                                                            ###
### The assumption this encodes: the robot does NOT rotate in the tightest     ###
### places. Its diagonal is 0.85 m, wider than the 0.70 m passage, so it goes  ###
### straight through or not at all. Any path through there must be straight.   ###

RADIUS_BODY_M = 0.280

### Half the narrowest span any formation needs (1.70 m), so no passage the    ###
### swarm could use is stepped over.                                          ###

STEP_GRID_M = 0.5

### The map the campaign used, as shipped with the implementation in this     ###
### repository. Any other map is passed on the command line.                   ###

MAP_DEFAULT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "Pioneer_Implementation",
    "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml"))

FOLDER_OUTPUT = os.path.join("..", "Selector_Controller_Bio-inspired",
                             "selector_data")


def footprint(formation):
    """
    Width and height the formation occupies, from the offsets the controller uses.

    Read from Formation_Metrics rather than written here, so that a change to the
    controller's geometry cannot leave the dataset describing a different shape.

    Arguments:

        formation (String) = 'n-gone', 'Line_x' or 'Line_y'

    Return:

        (Float, Float) = extent along x and along y, in metres
    """
    offsets_x, offsets_y = FM.offsets_formation(formation, N_ROBOTS, 1,
                                                value=DISTANCE_FORMATION_M)

    relative_x = [0.0] * N_ROBOTS
    relative_y = [0.0] * N_ROBOTS

    for i in range(N_ROBOTS - 2, -1, -1):
        relative_x[i] = relative_x[i + 1] - offsets_x[i]
        relative_y[i] = relative_y[i + 1] - offsets_y[i]

    return (max(relative_x) - min(relative_x),
            max(relative_y) - min(relative_y))


THRESHOLDS = {f: (footprint(f)[0] + MARGIN_FEASIBILITY_M,
                  footprint(f)[1] + MARGIN_FEASIBILITY_M) for f in FORMATIONS}


def admissible(opening_x, opening_y):
    """
    Formations whose footprint fits the spans with the agreed clearance.

    A line is only asked for room along itself
    -----------------------------------------
    n-gone occupies both axes, so it is tested on both. A line does not: Line_x
    strings the robots along x and has zero extent in y, Line_y the other way
    round. Requiring the full clearance across a line asked for room the
    formation never uses, and it closed every corridor in the building: a
    corridor 1 m wide and 20 m long was labelled "nothing fits" although a single
    file of robots runs down it comfortably.

    So each line is tested only on the span it runs along:

        Line_x   needs x_max >= its footprint plus clearance.  y_max is free.
        Line_y   needs y_max >= its footprint plus clearance.  x_max is free.

    The across-axis is still bounded in practice, by the sampling itself: a point
    only becomes a sample when the robot body fits there, so the across span is
    never narrower than the robot.

    Arguments:

        opening_x, opening_y (Float) = free spans through the point, in metres

    Return:

        (List String) = admissible formations, in priority order
    """
    out = []

    if opening_x >= THRESHOLDS["n-gone"][0] and opening_y >= THRESHOLDS["n-gone"][1]:
        out.append("n-gone")

    if opening_x >= THRESHOLDS["Line_x"][0]:
        out.append("Line_x")

    if opening_y >= THRESHOLDS["Line_y"][1]:
        out.append("Line_y")

    return out


def generate(path_map, step):
    """
    Labels every usable grid point of the map.

    Arguments:

        path_map (String) = path to the map .yaml
        step     (Float)  = lattice spacing, in metres

    Return:

        (List Dict) = one row per sample
    """
    ### Two readings of the same map: one inflated by half a diameter, to ask   ###
    ### whether the robot body fits at the point, and one not inflated at all,  ###
    ### to measure the spans. See the module docstring.                        ###

    grid_body = OccupancyGrid(path_map, margin=RADIUS_BODY_M)
    grid_space = OccupancyGrid(path_map, margin=0.0)

    x_min, x_max, y_min, y_max = grid_space.extent()
    name_map = os.path.splitext(os.path.basename(path_map))[0]

    rows = []

    y = y_min + step / 2.0

    while y < y_max:

        x = x_min + step / 2.0

        while x < x_max:

            if grid_body.point_occupied(x, y):
                x += step
                continue

            opening_x, opening_y, area = grid_space.descriptors(x, y)

            candidates = admissible(opening_x, opening_y)

            if not candidates:
                x += step
                continue

            rows.append({
                "escena": name_map,
                "x": round(x, 3),
                "y": round(y, 3),
                "area": round(area, 4),
                "x_max": round(opening_x, 4),
                "y_max": round(opening_y, 4),
                "admisibles": "|".join(candidates),
                "formacion": candidates[0],
                "etiqueta": FORMATIONS.index(candidates[0]),
            })

            x += step

        y += step

    return rows


def write(rows, path):
    """
    Writes the rows of one subset, keeping the column names of the simulated
    datasets so that train_selector.py reads them unchanged.

    Arguments:

        rows (List Dict) = samples to write
        path (String)    = destination csv
    """
    if not rows:
        print("  %s: no samples, not written" % os.path.basename(path))
        return

    fields = list(rows[0].keys())

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print("  %-34s %4d samples" % (os.path.basename(path), len(rows)))


def report(rows, title):
    """
    Class counts of a subset, which is what decides whether it can be trained on.

    Arguments:

        rows  (List Dict) = samples
        title (String)    = heading
    """
    print("\n%s: %d samples" % (title, len(rows)))

    for i, formation in enumerate(FORMATIONS):
        n = sum(1 for r in rows if r["etiqueta"] == i)
        share = 100.0 * n / len(rows) if rows else 0.0
        print("  %-8s %5d   %5.1f %%" % (formation, n, share))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default=MAP_DEFAULT, help="map yaml")
    parser.add_argument("--step", type=float, default=STEP_GRID_M,
                        help="lattice spacing in metres")
    args = parser.parse_args()

    print("Map:     %s" % args.map)
    print("Robot:   diameter %.3f m, spacing %.3f m, %d robots"
          % (DIAMETER_ROBOT_M, DISTANCE_FORMATION_M, N_ROBOTS))
    print("Thresholds (span the formation needs, clearance included):")

    for f in FORMATIONS:
        ### Printed the way admissible() actually reads them: a line is only
        ### asked for room along itself, so showing its other axis invited the
        ### reader to believe a condition that is never tested.
        if f == "n-gone":
            print("  %-8s x >= %5.3f   y >= %5.3f" % (f, THRESHOLDS[f][0], THRESHOLDS[f][1]))
        elif f == "Line_x":
            print("  %-8s x >= %5.3f   y free" % (f, THRESHOLDS[f][0]))
        else:
            print("  %-8s x free       y >= %5.3f" % (f, THRESHOLDS[f][1]))

    rows = generate(args.map, args.step)

    report(rows, "Test set: the whole map, never seen during training")

    print("\nWritten:")
    write(rows, os.path.join(FOLDER_OUTPUT,
                             "prueba_mapa_real_pioneer_%drobots.csv" % N_ROBOTS))


if __name__ == "__main__":
    main()
