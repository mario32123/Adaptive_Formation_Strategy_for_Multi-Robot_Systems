"""
@file analyze_selector_test.py
@brief Reads a simulation log and checks the formations the swarm actually adopted.

Why this exists
---------------
The confusion matrices say how the Formation Selector behaves on a grid of points
sampled from the floor plan. A simulation is a different question: the swarm only
visits the places its route crosses, the controller confirms a new formation only
after it has been proposed several steps in a row, and the position it evaluates
is a robot moving through the scene, not a grid node. This reads what happened in
one run and puts it next to what the geometry says should have happened.

For every control step logged it compares three things at the leader position:

    adoptada   the formation the log reports the swarm was holding
    red        what the trained network answers for the descriptors there
    regla      the label the dataset rule gives for the same place

'red' against 'regla' is the selector's accuracy along the route. 'adoptada'
against 'red' is how much the hysteresis delays it. The log prints the leader,
while the selector evaluates the central robot, so a disagreement right at the
edge of a corridor is expected and says nothing wrong about either.

Usage:
    python analyze_selector_test.py selector_test_logs/V3_factory1_rep91.log
    python analyze_selector_test.py <log> scenario_test_factory_6

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

import Libraries.Free_Space as FS
import Libraries.Swarm_controller_coppeliasim as SW
import build_selector_dataset as C


PATTERN = re.compile(
    r"\[(?:etapa|stage) (\d+)/(\d+)\]\s+(?:paso|step)\s+(\d+)/(\d+).*?(?:formacion|formation)=(\S+)\s+"
    r"lider=\(\s*([-\d.]+),\s*([-\d.]+)\).*?e_form=([-\d.]+)")

NAMES = {"n-gone": "n-gone", "n-gon": "n-gone", "Line_x": "Line_x",
           "Line_y": "Line_y"}


def read_log(path):
    """Every control step the log reports, in order."""

    steps = []

    with open(path, encoding="utf-8", errors="ignore") as fh:

        for line in fh:

            m = PATTERN.search(line)

            if not m:
                continue

            steps.append({
                "etapa": int(m.group(1)),
                "paso": int(m.group(3)),
                "formacion": NAMES.get(m.group(5), m.group(5)),
                "x": float(m.group(6)),
                "y": float(m.group(7)),
                "error": float(m.group(8)),
            })

    return steps


def red_in(weights, controller, scene, x, y):
    """What the deployed selector answers at a point."""

    controller.last_descriptors = None

    return C.FORMATIONS[controller.Formation_controller(weights, scene, x, y)]


def rule_in(rectangles, x, y):
    """Label the dataset rule gives at a point, or None where nothing fits."""

    if FS.point_occupied(x, y, rectangles, C.DIAMETER_ROBOT_M / 2.0):
        return None

    _a, vx, vy = FS.descriptors(x, y, rectangles)

    adm = C.admissible(vx, vy)

    return adm[0] if adm else None


if __name__ == "__main__":

    if len(sys.argv) < 2:
        raise SystemExit(__doc__)

    path = sys.argv[1]
    scene = sys.argv[2] if len(sys.argv) > 2 else "scenario_test_factory_1"

    steps = read_log(path)

    if not steps:
        raise SystemExit("The log holds no control steps, %s" % path)

    rectangles = FS.rectangles_of_scene(scene)
    weights = SW.weights_of_selector("PSO")
    controller = SW.Swarm_Controller()

    for p in steps:
        p["red"] = red_in(weights, controller, scene, p["x"], p["y"])
        p["regla"] = rule_in(rectangles, p["x"], p["y"])

    print("=" * 70)
    print("%s   (%s)" % (os.path.basename(path), scene))
    print("=" * 70)
    print("steps de control registrados: %d" % len(steps))
    print()

    ### Per stage ###

    per_stage = defaultdict(list)

    for p in steps:
        per_stage[p["etapa"]].append(p)

    print("%-6s %6s %8s  %-32s %s" % ("stage", "steps", "changes",
                                      "formaciones adoptadas", "error medio"))

    for stage in sorted(per_stage):

        items = per_stage[stage]

        changes = sum(1 for a, b in zip(items, items[1:])
                      if a["formacion"] != b["formacion"])

        split = Counter(p["formacion"] for p in items)

        print("%-6d %6d %8d  %-32s %.3f m"
              % (stage, len(items), changes,
                 ", ".join("%s %d" % (f, split[f]) for f in C.FORMATIONS
                           if split[f]),
                 float(np.mean([p["error"] for p in items]))))

    print()

    ### Every change of formation, with where it happened ###

    print("CAMBIOS DE FORMACION")

    there_was = False

    for a, b in zip(steps, steps[1:]):

        if a["formacion"] != b["formacion"]:

            there_was = True

            print("   stage %d step %3d   %-7s -> %-7s   leader (%.2f, %.2f)"
                  "   regla ahi: %s"
                  % (b["etapa"], b["paso"], a["formacion"], b["formacion"],
                     b["x"], b["y"], b["regla"]))

    if not there_was:
        print("   none, the swarm held the same formation for the whole run")

    print()

    ### Agreement ###

    with_rule = [p for p in steps if p["regla"] is not None]

    if with_rule:

        red_ok = sum(1 for p in with_rule if p["red"] == p["regla"])
        adop_ok = sum(1 for p in with_rule if p["formacion"] == p["regla"])

        print("AGREEMENT AT THE POSITION OF THE LEADER (%d labeled steps)"
              % len(with_rule))
        print("   red      == regla : %d  (%.1f %%)"
              % (red_ok, 100.0 * red_ok / len(with_rule)))
        print("   adoptada == regla : %d  (%.1f %%)"
              % (adop_ok, 100.0 * adop_ok / len(with_rule)))

    adop_red = sum(1 for p in steps if p["formacion"] == p["red"])

    print("   adopted == network: %d  (%.1f %%)   <- what the hysteresis delays"
          % (adop_red, 100.0 * adop_red / len(steps)))

    print()

    ### Error by formation held ###

    print("FORMATION ERROR BY THE FORMATION ADOPTED")

    for f in C.FORMATIONS:

        errors = [p["error"] for p in steps if p["formacion"] == f]

        if errors:
            print("   %-7s %4d steps   mean %.3f m   median %.3f m"
                  % (f, len(errors), float(np.mean(errors)),
                     float(np.median(errors))))
