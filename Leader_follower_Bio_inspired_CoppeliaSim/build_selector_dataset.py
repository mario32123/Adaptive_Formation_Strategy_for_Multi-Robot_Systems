"""
@file build_selector_dataset.py
@brief Builds the Formation Selector datasets from scenario geometry.

What replaces what
------------------
The original dataset was ten rows of three integers, read visually off four plots,
with the formation chosen by judgement. It had three defects that no amount of
training could repair:

    - the third input was exactly the product of the other two, so only two of the
      three carried information;
    - the labels were not consistent with any simple function of the inputs, which
      is why leave-one-out accuracy (60 %) matched the majority-class baseline
      (60 %) exactly;
    - training and execution used two different hand-written tables for the same
      scenarios, so the network was trained on one set of descriptors and deployed
      on another.

Here the inputs are computed from the scenario rectangles and the label follows a
rule fixed in advance, so the whole set is reproducible, training and execution
share one definition by construction, and a new scenario needs no human input.

How a sample is labeled
------------------------
A formation is admissible at a point when its footprint fits inside the free spans
through that point with a clearance of two robot diameters. Among the admissible
ones the label is the first in the order 'n-gone' > 'Line_x' > 'Line_y', which
prefers the formation that covers the most ground and falls back to a single file
only where the space demands it.

With a neighbour spacing of 0.30 m the three footprints and their requirements are:

    formation   footprint        needs x_max   needs y_max
    n-gone      0.60 x 0.30 m       1.038         0.738
    Line_x      0.60 x 0.00 m       1.038         0.438
    Line_y      0.00 x 0.60 m       0.438         1.038

Note that 'n-gone' is harder than 'Line_x' along y and identical along x, so
'Line_x' is selected only in the 0.30 m window between 0.438 and 0.738 m. That is
why the original open-floor layouts produced almost no 'Line_x' samples and why
the training scenarios were redesigned around aisles of 0.90 m and 0.70 m.

The three sets
--------------
    entrenamiento       the four redesigned training layouts, balanced by design
    prueba_inspeccion   the four inspection scenarios of figure 9, never seen
    prueba_pasillos     one unseen aisle layout whose aisles are 0.80 m and
                        0.65 m instead of 0.90 m and 0.70 m

The last one exists because the inspection scenarios are open floors: 96 % of
their samples are 'n-gone', so a network that answered 'n-gone' everywhere would
score 96 % on them. The aisle layout uses widths that fall in the same
admissibility windows but were never presented during training, which separates a
network that learnt the rule from one that memorised two numbers.

Usage:
    python build_selector_dataset.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import os
from collections import Counter

import Libraries.Free_Space as FS
import Libraries.Formation_Metrics as MF


### Order fixed by the deployed controller: argmax indexes this list directly,  ###
### so 0 = n-gone, 1 = Line_x, 2 = Line_y in Swarm_controller_coppeliasim.py.   ###

FORMATIONS = ["n-gone", "Line_x", "Line_y"]

### Robot diameter read from the scene model, 0.081 m by 0.204 m, so 0.219 m    ###
### across. The clearance is two of them, as agreed.                            ###

DIAMETER_ROBOT_M = 0.219
MARGIN_FEASIBILITY_M = 2 * DIAMETER_ROBOT_M

### 0.5 m is smaller than the narrowest aisle, so no passage is skipped         ###

STEP_GRID_M = 0.5

COLLECTIONS = {
    "entrenamiento": ["scenario_test_factory_13", "scenario_test_factory_16",
                      "scenario_test_factory_17", "scenario_test_factory_14"],
    ### scenario_test_factory_8 was the fourth test scenario; it was withdrawn from ###
    ### the article on 2026-09-14 and its panel now shows the unseen aisle layout.  ###
    "prueba_inspeccion": ["scenario_test_factory_1", "scenario_test_factory_6",
                          "scenario_test_factory_9"],
    "prueba_pasillos": ["scenario_test_factory_15"],
}

### Written straight into the folder that consumes them, so there is one copy   ###

FOLDER_OUTPUT = os.path.join("..", "Selector_Controller_Bio-inspired",
                              "selector_data")


def footprint(formation):
    """
    Width and height the formation occupies, from the offsets the controller uses.

    Arguments:

        formacion (String) = 'n-gone', 'Line_x' or 'Line_y'

    Return:

        (Float, Float) = extent along x and along y, in metres
    """
    offsets_x, offsets_y = MF.offsets_formation(formation, 3, 1)

    relative_x = [0.0] * 3
    relative_y = [0.0] * 3

    ### The offsets are applied as a chain, each robot relative to the previous ###

    for i in range(1, -1, -1):
        relative_x[i] = relative_x[i + 1] - offsets_x[i]
        relative_y[i] = relative_y[i + 1] - offsets_y[i]

    return (max(relative_x) - min(relative_x),
            max(relative_y) - min(relative_y))


THRESHOLDS = {f: (footprint(f)[0] + MARGIN_FEASIBILITY_M,
                footprint(f)[1] + MARGIN_FEASIBILITY_M) for f in FORMATIONS}


def admissible(opening_x, opening_y):
    """
    Formations whose footprint fits the spans with the agreed clearance.

    Arguments:

        opening_x, opening_y (Float) = free spans through the point, in metres

    Return:

        (List String) = admissible formations, in priority order
    """
    return [f for f in FORMATIONS
            if opening_x >= THRESHOLDS[f][0] and opening_y >= THRESHOLDS[f][1]]


def generate(scenes):
    """
    Labels every free grid point of the given scenarios.

    Arguments:

        scenes (List String) = scenario keys of Scenery.py

    Return:

        (List Dict) = one row per sample
    """
    rows = []

    for scene in scenes:

        rectangles = FS.rectangles_of_scene(scene)

        y = STEP_GRID_M / 2.0

        while y < 10.5:

            x = STEP_GRID_M / 2.0

            while x < 10.5:

                ### Half a diameter, so the robot body itself fits at the point ###

                if FS.point_occupied(x, y, rectangles, DIAMETER_ROBOT_M / 2.0):
                    x += STEP_GRID_M
                    continue

                area, opening_x, opening_y = FS.descriptors(x, y, rectangles)

                candidates = admissible(opening_x, opening_y)

                if not candidates:
                    x += STEP_GRID_M
                    continue

                rows.append({
                    "escena": scene,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "area": round(area, 4),
                    "x_max": round(opening_x, 4),
                    "y_max": round(opening_y, 4),
                    "admisibles": "|".join(candidates),
                    "formacion": candidates[0],
                    "etiqueta": FORMATIONS.index(candidates[0]),
                })

                x += STEP_GRID_M

            y += STEP_GRID_M

    return rows


def write(rows, path):
    """Writes one dataset to disc."""

    folder = os.path.dirname(path)

    if folder:
        if not os.path.isdir(folder):
            os.makedirs(folder)

    with open(path, "w", newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":

    print("THRESHOLDS (clearance of %.3f m, two robot diameters)"
          % MARGIN_FEASIBILITY_M)
    print()

    for f in FORMATIONS:
        width, height = footprint(f)
        print("   %-7s footprint %.3f x %.3f   exige x_max >= %.3f, y_max >= %.3f"
              % (f, width, height, THRESHOLDS[f][0], THRESHOLDS[f][1]))

    print()
    print("   prioridad: " + " > ".join(FORMATIONS))
    print()

    for name, scenes in COLLECTIONS.items():

        rows = generate(scenes)

        if not rows:
            print("%s, no sample was produced" % name)
            continue

        path = os.path.join(FOLDER_OUTPUT, "%s.csv" % name)
        write(rows, path)

        split = Counter(f["formacion"] for f in rows)

        print("=" * 68)
        print("%s: %d samples -> %s" % (name, len(rows), path))

        for f in FORMATIONS:
            count = split.get(f, 0)
            print("   %-7s %5d  (%4.1f %%)"
                  % (f, count, 100.0 * count / len(rows)))

        majority = max(split, key=split.get)

        print("   class_of majority: %s -> line base a superar = %.1f %%"
              % (majority, 100.0 * split[majority] / len(rows)))
        print()
