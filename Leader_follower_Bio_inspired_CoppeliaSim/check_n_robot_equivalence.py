"""
@file check_n_robot_equivalence.py
@brief Proves that generalising the controller to N robots leaves N = 3 unchanged.

Why this exists
---------------
The closed campaigns of scenes 1, 6 and 9 were run with three robots. Extending the
controller to four robots for the adaptability experiments touches the code that
produced them, so every offline-computable piece of the 3-robot controller is
captured BEFORE the change and compared AFTER it, value by value, with fixed seeds.

Captured with three robots:
    offsets        Formation_Metrics.offsets_formation
    targets      Swarm_controller_coppeliasim.targets_of_formation
    signos         Swarm_controller_coppeliasim.signs_per_direction
    selector       Swarm_Controller.red_selector over the three datasets
    formacion      Swarm_Controller.formation_at_point
    avoidance        EVA_robot.heading_with_avoidance
    meta_fuera     EVA_robot.goal_outside_of_obstacles
    inspection     select_scene_class.select_inspection_values
    reagrupamiento Swarm_Controller.plan_regrouping

Usage:
    python check_n_robot_equivalence.py capture reference.json
    python check_n_robot_equivalence.py compare reference.json

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import io
import json
import os
import random
import sys

import numpy as np

FOLDER = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDER)
sys.path.insert(0, FOLDER)

import build_selector_dataset as CDS                  # noqa: E402
import Libraries.Free_Space as FS                    # noqa: E402
import Libraries.EVA_Class_bioinspired as EVA           # noqa: E402
import Libraries.Formation_Metrics as MF               # noqa: E402
import Libraries.Scenery as SC                          # noqa: E402
import Libraries.Swarm_controller_coppeliasim as SWP    # noqa: E402

SEED = 20260917
N = 3
FORMATIONS = ["n-gone", "Line_x", "Line_y"]
SIGNS = [1, -1, (1, 1), (1, -1), (-1, 1), (-1, -1)]
SCENES = ["scenario_test_factory_1", "scenario_test_factory_9", "scenario_test_factory_6"]


def exact(v):
    """JSON-safe copy that keeps every float bit-exact through repr."""

    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (np.floating,)):
        return repr(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return [exact(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [exact(x) for x in v]
    if isinstance(v, dict):
        return {str(k): exact(x) for k, x in v.items()}
    return v


def section(name, function, snapshot):
    try:
        snapshot[name] = exact(function())
    except Exception as e:  # noqa: BLE001
        snapshot[name] = "ERROR %s: %s" % (type(e).__name__, e)
    print("  %-15s %s" % (name, "error" if isinstance(snapshot[name], str) else "ok"), flush=True)


def point_free(rng, rect, margin=0.15):
    while True:
        x, y = rng.uniform(0.3, 10.2), rng.uniform(0.6, 10.2)
        if not FS.point_occupied(x, y, rect, margin):
            return x, y


def c_offsets():
    return [[f, str(s), MF.offsets_formation(f, N, s)] for f in FORMATIONS for s in SIGNS]


def c_targets():
    rng = random.Random(SEED)
    output = []
    for _ in range(150):
        xs = [rng.uniform(0, 10) for _ in range(N)]
        ys = [rng.uniform(0, 10) for _ in range(N)]
        f = rng.choice(FORMATIONS)
        s = rng.choice(SIGNS)
        ox, oy = MF.offsets_formation(f, N, s)
        for k in range(N):
            for radius in (SWP.RADIUS_SWARM_M, 1.0):
                for first in (False, True):
                    output.append(SWP.targets_of_formation(xs, ys, k, ox, oy, radius=radius,
                                                             only_first_neighbor=first))
    return output


def c_signs():
    rng = random.Random(SEED + 1)
    output = []
    for _ in range(100):
        m = rng.randint(2, 30)
        path = [[rng.uniform(0, 10) for _ in range(m)], [rng.uniform(0, 10) for _ in range(m)]]
        output.append(SWP.signs_per_direction(path, rng.choice(SIGNS)))
    return output


def c_selector():
    control = SWP.Swarm_Controller()
    weights = SWP.weights_of_selector("PSO")
    output = []
    for scenes in CDS.COLLECTIONS.values():
        for row in CDS.generate(scenes):
            output.append(control.red_selector(weights, row["area"], row["x_max"], row["y_max"]))
    return output


def c_formation():
    control = SWP.Swarm_Controller()
    weights = SWP.weights_of_selector("PSO")
    rng = random.Random(SEED + 2)
    output = []
    for scene in SCENES:
        rect = FS.rectangles_of_scene(scene)
        for _ in range(60):
            x, y = point_free(rng, rect)
            output.append(control.formation_in_point(weights, scene, x, y))
    return output


def c_avoidance():
    rng = random.Random(SEED + 3)
    rect = FS.rectangles_of_scene("scenario_test_factory_1")
    output = []
    for _ in range(300):
        robot = EVA.EVA_robot()
        positions = [list(point_free(rng, rect)) for _ in range(N)]
        i = rng.randrange(N)
        target = list(point_free(rng, rect))
        heading = rng.choice([None, rng.uniform(-3.14, 3.14)])
        goals = rng.choice([None, [list(point_free(rng, rect)) for _ in range(N)]])
        formation = rng.choice([False, True])
        output.append(robot.heading_with_avoidance(i, positions, target, rect, heading_current=heading,
                                              goals_robots=goals, in_formation=formation))
    return output


def c_goal_outside():
    rng = random.Random(SEED + 4)
    rect = FS.rectangles_of_scene("scenario_test_factory_1")
    robot = EVA.EVA_robot()
    return [robot.goal_outside_of_obstacles(rng.uniform(0, 10.5), rng.uniform(0, 10.5), rect)
            for _ in range(200)]


def c_inspection():
    scene = SC.select_scene_class()
    output = []
    for name in SCENES:
        for stage in range(4):
            for n in (2, 3, 5):
                try:
                    output.append([name, stage, n, scene.select_inspection_values(name, stage, [0] * n)])
                except Exception as e:  # noqa: BLE001
                    output.append([name, stage, n, "error %s" % type(e).__name__])
    return output


def c_regrouping():
    """Regrouping plans from real end-of-stage poses of a closed scene 1 run."""

    import run_paths

    folder = run_paths.path("20260914_223312_V2D-cg-col-obs-h3-sal-reag-ev-evf-anc-rum-et4-rep1_scene_1")
    rows = list(csv.DictReader(io.open(os.path.join(folder, "trayectorias.csv"), encoding="utf-8")))
    scene_obj = SC.select_scene_class()
    _, _, sqx, sqy = scene_obj.select_ends_square("scenario_test_factory_1")
    control = SWP.Swarm_Controller()
    output = []
    for stage in (2, 3, 4):
        previous = [f for f in rows if int(f["etapa"]) == stage - 1]
        last = {}
        for f in previous:
            last[f["robot"]] = (float(f["x"]), float(f["y"]))
        x_med = [last[r][0] for r in ("EVA_0", "EVA_0#0", "EVA_0#1")]
        y_med = [last[r][1] for r in ("EVA_0", "EVA_0#0", "EVA_0#1")]
        form = [f for f in rows if int(f["etapa"]) == stage and f["fase"] == "formacion"
                and f["robot"] == "EVA_0#1"][::60]
        if len(form) < 4:
            continue
        path = [[float(f["x_meta"]) for f in form], [float(f["y_meta"]) for f in form]]
        random.seed(SEED + stage)
        np.random.seed(SEED + stage)
        motions, formation = control.plan_regrouping(
            path, x_med, y_med, ["n-gone", "Line_x", "Line_y"], "PSO", "PSO", "PP",
            "scenario_test_factory_1", sqx, sqy, (1, 1))
        output.append([stage, formation, motions])
    return output


SECTIONS = [("offsets", c_offsets), ("targets", c_targets), ("signos", c_signs),
             ("selector", c_selector), ("formacion", c_formation), ("avoidance", c_avoidance),
             ("meta_fuera", c_goal_outside), ("inspeccion", c_inspection),
             ("reagrupamiento", c_regrouping)]


def capture():
    snapshot = {}
    for name, function in SECTIONS:
        section(name, function, snapshot)
    return snapshot


def differences(a, b, path="", output=None, limit=5):
    if output is None:
        output = []
    if len(output) >= limit:
        return output
    if type(a) is not type(b):
        output.append("%s: %r != %r" % (path, a, b))
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            differences(a.get(k), b.get(k), path + "/" + k, output, limit)
    elif isinstance(a, list):
        if len(a) != len(b):
            output.append("%s: length %d != %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            differences(x, y, "%s[%d]" % (path, i), output, limit)
    elif a != b:
        output.append("%s: %r != %r" % (path, a, b))
    return output


if __name__ == "__main__":

    if len(sys.argv) != 3 or sys.argv[1] not in ("capture", "compare"):
        print(__doc__)
        sys.exit(2)

    mode, file = sys.argv[1], sys.argv[2]
    print("Capturing the 3-robot behavior (seed %d)..." % SEED, flush=True)
    current = capture()

    if mode == "capture":
        with io.open(file, "w", encoding="utf-8") as fh:
            json.dump(current, fh)
        print("Reference written to %s" % file)
        sys.exit(0)

    with io.open(file, encoding="utf-8") as fh:
        reference = json.load(fh)

    failures = 0
    print()
    for name, _ in SECTIONS:
        difs = differences(reference.get(name), current.get(name), name)
        n = len(reference.get(name)) if isinstance(reference.get(name), list) else 1
        state = "IDENTICAL" if not difs else "DIFFERENT"
        print("  %-15s %-10s (%d entries)" % (name, state, n))
        for d in difs:
            print("      " + d[:160])
        failures += bool(difs)

    print()
    print("RESULT: %s" % ("N = 3 behavior unchanged" if not failures else "%d section(s) changed" % failures))
    sys.exit(1 if failures else 0)
