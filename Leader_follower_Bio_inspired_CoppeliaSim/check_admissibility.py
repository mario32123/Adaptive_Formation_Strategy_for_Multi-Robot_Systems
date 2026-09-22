"""
@file check_admissibility.py
@brief Checks which formations each scenario admits, point by point.

Why this exists
---------------
The Formation Selector dataset is only as good as the scenarios behind it. Two
earlier attempts failed for reasons that a sweep like this one exposes in seconds:

    - labelling by the formation the controller happened to hold produced a label
      that was not a function of the descriptors (44 % of the span pairs carried
      more than one label);

    - labelling by feasibility over the original four training layouts produced
      1 077 'n-gone' against 11 'Line_x', because every open factory floor admits
      every formation and the priority order then always picks the first.

So before generating any dataset, this sweep answers the only question that
matters: does the scenario set actually contain regions where the lines are the
only option? It prints the class balance and an ASCII map per scenario, which is
enough to see whether an aisle came out one grid row too wide.

The geometry behind the thresholds, with a neighbour spacing of 0.30 m and the
agreed clearance of two robot diameters (0.438 m):

    formation   footprint        needs opening_x   needs opening_y
    n-gone      0.60 x 0.30 m        1.038          0.738
    Line_x      0.60 x 0.00 m        1.038          0.438
    Line_y      0.00 x 0.60 m        0.438          1.038

Note that 'n-gone' is harder than 'Line_x' in y and identical in x. That is the
whole reason 'Line_x' is rare: it is selected only where the free vertical span
falls in the 0.30 m window between 0.438 and 0.738 m. A layout that wants to
teach 'Line_x' has to contain aisles inside that window.

Usage:
    python check_admissibility.py
    python check_admissibility.py scenario_test_factory_11

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import sys
from collections import Counter

import Libraries.Free_Space as FS
import Libraries.Formation_Metrics as MF


FORMATIONS = ["n-gone", "Line_x", "Line_y"]

DIAMETER_ROBOT_M = 0.219
MARGIN_FEASIBILITY_M = 2 * DIAMETER_ROBOT_M

STEP_GRID_M = 0.5

### Scenario set after the aisle redesign: two open layouts that teach 'n-gone' ###
### and two aisle layouts that teach the lines.                                  ###

TRAINING = ["scenario_test_factory_13", "scenario_test_factory_16",
                 "scenario_test_factory_17", "scenario_test_factory_14"]

TEST = ["scenario_test_factory_1", "scenario_test_factory_6",
          "scenario_test_factory_8", "scenario_test_factory_9"]

SYMBOL = {"n-gone": "o", "Line_x": "-", "Line_y": "|", None: ".", "ocupado": "#"}


def footprint(formation):
    """
    Width and height the formation occupies, from the offsets the controller uses.

    Return:

        (Float, Float) = extent along x and along y, in metres
    """
    offsets_x, offsets_y = MF.offsets_formation(formation, 3, 1)

    relative_x = [0.0] * 3
    relative_y = [0.0] * 3

    for i in range(1, -1, -1):
        relative_x[i] = relative_x[i + 1] - offsets_x[i]
        relative_y[i] = relative_y[i + 1] - offsets_y[i]

    return (max(relative_x) - min(relative_x),
            max(relative_y) - min(relative_y))


THRESHOLDS = {f: (footprint(f)[0] + MARGIN_FEASIBILITY_M,
                footprint(f)[1] + MARGIN_FEASIBILITY_M) for f in FORMATIONS}


def admissible(opening_x, opening_y):
    """Formations whose footprint fits the spans with the agreed margin."""

    return [f for f in FORMATIONS
            if opening_x >= THRESHOLDS[f][0] and opening_y >= THRESHOLDS[f][1]]


def traverse(scene):
    """
    Label every free grid point of one scenario.

    Return:

        (List Tuple) = (x, y, opening_x, opening_y, label or None)
    """
    rectangles = FS.rectangles_of_scene(scene)

    points = []

    y = STEP_GRID_M / 2.0

    while y < 10.5:

        x = STEP_GRID_M / 2.0

        while x < 10.5:

            if FS.point_occupied(x, y, rectangles, DIAMETER_ROBOT_M / 2.0):
                points.append((x, y, 0.0, 0.0, "ocupado"))
                x += STEP_GRID_M
                continue

            _, opening_x, opening_y = FS.descriptors(x, y, rectangles)

            candidates = admissible(opening_x, opening_y)

            points.append((x, y, opening_x, opening_y,
                           candidates[0] if candidates else None))

            x += STEP_GRID_M

        y += STEP_GRID_M

    return points


def map(points):
    """ASCII picture of the labels, y growing upwards as in the figures."""

    rows = {}

    for x, y, _vx, _vy, label in points:
        rows.setdefault(round(y, 3), []).append((x, label))

    lines = []

    for y in sorted(rows, reverse=True):
        cells = "".join(SYMBOL[e] for _x, e in sorted(rows[y]))
        lines.append("   %5.2f  %s" % (y, cells))

    return "\n".join(lines)


if __name__ == "__main__":

    print("THRESHOLDS (margin of %.3f m, two robot diameters)" % MARGIN_FEASIBILITY_M)
    print()

    for f in FORMATIONS:
        width, height = footprint(f)
        print("   %-7s footprint %.3f x %.3f   exige opening_x >= %.3f, opening_y >= %.3f"
              % (f, width, height, THRESHOLDS[f][0], THRESHOLDS[f][1]))

    print()
    print("   prioridad: " + " > ".join(FORMATIONS))
    print()

    if len(sys.argv) > 1:
        scenes = sys.argv[1:]
        detail = True
    else:
        scenes = TRAINING + TEST
        detail = False

    global_trains = Counter()
    global_test = Counter()

    for scene in scenes:

        points = traverse(scene)

        split = Counter(e for _x, _y, _vx, _vy, e in points
                          if e not in ("ocupado", None))

        without_formation = sum(1 for _x, _y, _vx, _vy, e in points if e is None)
        useful = sum(split.values())

        collection = ("entrenamiento" if scene in TRAINING
                    else "prueba" if scene in TEST else "-")

        print("=" * 72)
        print("%s   [%s]" % (scene, collection))
        print("   usable samples: %d    with no admissible formation: %d"
              % (useful, without_formation))

        for f in FORMATIONS:
            count = split.get(f, 0)
            percent = (100.0 * count / useful) if useful else 0.0
            print("   %-7s %5d  (%4.1f %%)" % (f, count, percent))

        if scene in TRAINING:
            global_trains.update(split)
        if scene in TEST:
            global_test.update(split)

        if detail:
            print()
            print("   map  ( o = n-gone, - = Line_x, | = Line_y, "
                  ". = ninguna, # = ocupado )")
            print()
            print(map(points))

        print()

    for name, total in [("TRAINING", global_trains),
                          ("TEST", global_test)]:

        accum = sum(total.values())

        if not accum:
            continue

        print("=" * 72)
        print("%s, collection completo: %d samples" % (name, accum))

        for f in FORMATIONS:
            count = total.get(f, 0)
            print("   %-7s %5d  (%4.1f %%)" % (f, count, 100.0 * count / accum))

        majority = max(total, key=total.get)

        print("   class_of majority: %s -> line base a superar = %.1f %%"
              % (majority, 100.0 * total[majority] / accum))
        print()
