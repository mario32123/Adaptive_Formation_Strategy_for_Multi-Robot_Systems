"""
@file coppeliasim_tuning_tables.py
@brief Work list to bring the CoppeliaSim scenes back in line with Scenery.py.

Why this is needed
------------------
Every test scenario exists twice: as rectangles in Scenery.py, which the path
planner and the Formation Selector read, and as bodies in the .ttt scene, where
the robots actually drive. When one is edited the other does not follow, and the
planner then reasons over a floor that is not the one the robots are on.

The corridors of the four test scenarios were narrowed by enlarging their blue
blocks, so the scenes are behind. The remote API can move and rotate a body but
cannot resize one, and these scenes expose no Lua function to call into, so the
correction has to be made by hand in the CoppeliaSim dialogue. This produces the
list: for every body that changed, what it measures now and what it should
measure.

The comparison is against a copy of Scenery.py taken before the change, not
against a description of what was intended, so a block that was edited twice or
by hand still shows up correctly.

Sizes are given world-aligned. For a body rotated a quarter turn the two
horizontal sides are swapped with respect to the dialogue, exactly as in
compare_scene_with_python.py.

Usage:
    python coppeliasim_tuning_tables.py
    python coppeliasim_tuning_tables.py Libraries/Scenery.py.bak_antes_pasillos_test

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import importlib.util
import os
import shutil
import sys
import tempfile

import Libraries.Free_Space as FS


SCENES = ["scenario_test_factory_1", "scenario_test_factory_6",
           "scenario_test_factory_8", "scenario_test_factory_9"]

### The copy taken before the corridors were narrowed ###

REFERENCE = os.path.join("Libraries", "Scenery.py.bak_antes_pasillos_test")

### Below this a difference is not worth a manual edit ###

THRESHOLD_M = 0.02

OUTPUT = "coppeliasim_tuning.txt"


def load_reference(path):
    """
    Imports a copy of Scenery.py under its own name.

    Arguments:

        path (String) = path of the backup

    Return:

        (Module) = the old Scenery
    """
    destination = os.path.join(tempfile.gettempdir(), "Scenery_referencia.py")

    shutil.copy(path, destination)

    spec = importlib.util.spec_from_file_location("Scenery_referencia", destination)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def rectangles_of(module, scene):
    """Obstacle rectangles of one scenario, from the given Scenery module."""

    object = module.select_scene_class()

    _xe, _ye, sx, sy = object.select_ends_square(scene)

    return [(min(px), max(px), min(py), max(py)) for px, py in zip(sx, sy)]


def box(t):
    """(centre x, centre y, width, length) of a rectangle."""

    return ((t[0] + t[1]) / 2.0, (t[2] + t[3]) / 2.0, t[1] - t[0], t[3] - t[2])


def match(old_items, new):
    """
    One-to-one assignment between the old bodies and the new ones.

    Nearest centre alone would let two old bodies claim the same new one and
    leave another unmatched, which would then be reported as a body to create.
    Pairs are taken in order of increasing cost, each consumed once.

    Return:

        (Dict) = index in viejos -> index in nuevos
    """
    candidates = []

    for i, v in enumerate(old_items):
        for j, n in enumerate(new):

            cv, cn = box(v), box(n)

            cost = (abs(cv[0] - cn[0]) + abs(cv[1] - cn[1])
                     + abs(cv[2] - cn[2]) + abs(cv[3] - cn[3]))

            candidates.append((cost, i, j))

    candidates.sort()

    assigned = {}
    used = set()

    for _cost, i, j in candidates:

        if i in assigned or j in used:
            continue

        assigned[i] = j
        used.add(j)

    return assigned


def report(scene, old_items, new, output):
    """Writes the work list of one scenario."""

    assignment = match(old_items, new)

    changes = []

    for i, v in enumerate(old_items):

        j = assignment.get(i)

        if j is None:
            continue

        cv, cn = box(v), box(new[j])

        worst = max(abs(a - b) for a, b in zip(cv, cn))

        if worst >= THRESHOLD_M:
            changes.append((cv, cn, worst))

    output.append("=" * 74)
    output.append("SCENE  %s" % scene)
    output.append("=" * 74)
    output.append("")

    if not changes:
        output.append("   Nothing to change, the scene already matches Scenery.py.")
        output.append("")
        return 0

    output.append("   %d object(s) to adjust. Find them by their current position and"
                  % len(changes))
    output.append("   size, and give them the NEW values.")
    output.append("")
    output.append("   %-30s   %-30s" % ("ACTUAL", "NUEVO"))
    output.append("   %-7s %-7s %-7s %-7s   %-7s %-7s %-7s %-7s"
                  % ("x", "y", "width", "length", "x", "y", "width", "length"))
    output.append("   " + "-" * 68)

    for cv, cn, _worst in changes:
        output.append("   %-7.3f %-7.3f %-7.3f %-7.3f   %-7.3f %-7.3f %-7.3f %-7.3f"
                      % (cv + cn))

    output.append("")

    return len(changes)


if __name__ == "__main__":

    reference = sys.argv[1] if len(sys.argv) > 1 else REFERENCE

    if not os.path.isfile(reference):
        raise SystemExit("The reference copy does not exist, %s" % reference)

    old = load_reference(reference)

    lines = []

    lines.append("AJUSTES A APLICAR EN COPPELIASIM")
    lines.append("")
    lines.append("Comparison between %s and the current Scenery.py." % reference)
    lines.append("")
    lines.append("Only the blue blocks changed. The machines and the walls keep")
    lines.append("the position and the size they always had, so they")
    lines.append("do not show up here. The sides are aligned with the world. In a")
    lines.append("object turned by a quarter, width and length swap")
    lines.append("with respect to the CoppeliaSim dialog.")
    lines.append("")

    total = 0

    for scene in SCENES:

        old_items = rectangles_of(old, scene)
        new = FS.rectangles_of_scene(scene)

        total += report(scene, old_items, new, lines)

    lines.append("=" * 74)
    lines.append("TOTAL, %d objects to adjust across the four scenarios." % total)
    lines.append("")
    lines.append("Once applied, check scene by scene with")
    lines.append("    python compare_scene_with_python.py scenario_test_factory_1")

    text = "\n".join(lines)

    with open(OUTPUT, "w") as fh:
        fh.write(text + "\n")

    print(text)
    print()
    print("escrito", OUTPUT)
