"""
@file check_physical_layer.py
@brief Replays the robot driver against a fake CoppeliaSim and logs every call.

Why this exists
---------------
EVA_robot.EVA() and Position_Robots() cannot be checked offline with the real
remote API. Generalizing them from three loose robots to a list of N robots must
not change what they send to the simulator, so both versions are driven here by
the same fake simulator and the complete sequence of calls is compared: every
position and orientation read, every wheel speed written, in order, bit-exact.

The fake simulator integrates a unicycle model for each robot from the wheel
speeds it receives, so the control loop converges and exits as it does in
CoppeliaSim. It detects whether EVA() takes nine loose handles (before) or one
list of (left motor, right motor, body) handles (after).

Usage:
    python check_physical_layer.py capture reference.json
    python check_physical_layer.py compare reference.json
    python check_physical_layer.py smoke4           runs four robots, no reference

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import inspect
import io
import json
import math
import os
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
os.chdir(FOLDER)
sys.path.insert(0, FOLDER)

import Libraries.EVA_Class_bioinspired as EVA  # noqa: E402
import Libraries.Free_Space as FS           # noqa: E402

DT = 0.05
SCALE_ADVANCE = 0.004  # wheel units -> metres per step, only so the loop converges


class SimulatorFalse_:
    """Just enough of the legacy remote API for EVA() and Position_Robots()."""

    simx_opmode_streaming = 1
    simx_opmode_buffer = 2
    simx_opmode_blocking = 3
    simx_opmode_oneshot = 4

    def __init__(self, poses):
        self.log = []
        self.pose = {}
        self.wheel = {}
        self.motors = {}
        for i, (x, y, th) in enumerate(poses):
            left, der, body = 100 + 3 * i, 101 + 3 * i, 102 + 3 * i
            self.pose[body] = [x, y, th]
            self.motors[body] = (left, der)
            self.wheel[left] = 0.0
            self.wheel[der] = 0.0

    def handles(self):
        return [(100 + 3 * i, 101 + 3 * i, 102 + 3 * i) for i in range(len(self.pose))]

    def _advance(self, body):
        left, der = self.motors[body]
        wl, wr = self.wheel[left], self.wheel[der]
        v = 0.5 * (wl + wr) * SCALE_ADVANCE
        w = (wr - wl) * SCALE_ADVANCE / 0.12
        x, y, th = self.pose[body]
        self.pose[body] = [x + v * math.cos(th), y + v * math.sin(th), th + w]

    def simxGetConnectionId(self, clientID):
        self.log.append(["id", clientID])
        return 1

    def simxGetObjectPosition(self, clientID, body, rel, mode):
        self._advance(body)
        x, y, _ = self.pose[body]
        self.log.append(["pos", body, mode, repr(x), repr(y)])
        return 0, [x, y, 0.02]

    def simxGetObjectQuaternion(self, clientID, body, rel, mode):
        th = self.pose[body][2] - math.pi
        self.log.append(["quat", body, mode])
        return 0, [0.0, 0.0, math.sin(th / 2.0), math.cos(th / 2.0)]

    def simxSetJointTargetVelocity(self, clientID, motor, value, mode):
        self.wheel[motor] = float(value)
        self.log.append(["vel", motor, mode, repr(float(value))])
        return 0


def install(poses):
    false_ = SimulatorFalse_(poses)
    EVA.sim = false_
    EVA.LIMIT_FREQUENCY_LOOP = False
    samples = []
    EVA.Run_Record.sample = lambda positions, goals: samples.append(
        [len(positions), [[repr(float(v)) for v in p[:2]] for p in positions]])
    EVA.Run_Record.event = lambda *a, **k: samples.append(["event", a[0] if a else ""])
    return false_, samples


def arguments_robots(function, handles):
    """Loose handles for the old signature, one list for the new one."""

    if "robots" in inspect.signature(function).parameters:
        return [handles]
    return [h for triple in handles for h in triple]


def scenario(poses, points, gains=(0.8784, 0.0144, 0.0059)):
    false_, samples = install(poses)
    robot = EVA.EVA_robot()
    handles = false_.handles()
    rect = FS.rectangles_of_scene("scenario_test_factory_1")
    output = {"retornos": []}

    output["posiciones_iniciales"] = [
        [repr(v) for v in items] for items in
        robot.Position_Robots(0, *arguments_robots(robot.Position_Robots, handles))]

    phid, phi = [], []
    for it, (goals, rectangles, avoidance, formation) in enumerate(points):
        args = [list(gains), DT, goals, 0] + arguments_robots(robot.EVA, handles) + [1, it, phid, phi]
        phid, phi = robot.EVA(*args, rectangles=rect if rectangles else None,
                              robots_avoidance=avoidance, in_formation=formation)
        output["retornos"].append([[repr(float(v)) for v in phid], [repr(float(v)) for v in phi]])

    output["posiciones_finales"] = [
        [repr(v) for v in items] for items in
        robot.Position_Robots(0, *arguments_robots(robot.Position_Robots, handles))]
    output["calls"] = false_.log
    output["muestras"] = samples
    return output


POSES_3 = [(0.30, 1.50, 1.57), (0.25, 2.00, 1.57), (0.60, 2.00, 1.57)]

POINTS_3 = [
    ([[0.55, 2.10], [0.45, 2.40], [0.75, 2.40]], False, None, False),
    ([[0.60, 2.60], [0.50, 2.90], [0.80, 2.90]], True, None, False),
    ([[0.65, 3.10], [0.55, 3.40], [0.85, 3.40]], True, [0, 1], True),
    ([[0.70, 3.40], [0.70, 3.70], [0.70, 4.00]], True, [0, 1], True),
]


def capture():
    return {"tres_robots": scenario(POSES_3, POINTS_3)}


def compare(a, b, path="", output=None):
    if output is None:
        output = []
    if len(output) >= 5:
        return output
    if type(a) is not type(b):
        output.append("%s: %r != %r" % (path, a, b))
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            compare(a.get(k), b.get(k), path + "/" + k, output)
    elif isinstance(a, list):
        if len(a) != len(b):
            output.append("%s: length %d != %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, "%s[%d]" % (path, i), output)
    elif a != b:
        output.append("%s: %r != %r" % (path, a, b))
    return output


if __name__ == "__main__":

    mode = sys.argv[1] if len(sys.argv) > 1 else ""

    if mode == "smoke4":
        poses_4 = POSES_3 + [(5.0, 1.1, 3.14)]
        points_4 = [(m + [[4.8, 1.1]], r, e, f) for (m, r, e, f) in POINTS_3]
        res = scenario(poses_4, points_4)
        speeds = sum(1 for c in res["calls"] if c[0] == "vel")
        print("Four robots: %d simulator calls, %d wheel commands, %d samples; final positions %s"
              % (len(res["calls"]), speeds, len(res["muestras"]),
                 [[round(float(v), 3) for v in items] for items in res["posiciones_finales"]]))
        sys.exit(0)

    if mode not in ("capture", "compare") or len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)

    current = capture()
    calls = len(current["tres_robots"]["calls"])

    if mode == "capture":
        with io.open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(current, fh)
        print("Reference written: %d simulator calls, %d samples"
              % (calls, len(current["tres_robots"]["muestras"])))
        sys.exit(0)

    with io.open(sys.argv[2], encoding="utf-8") as fh:
        reference = json.load(fh)
    difs = compare(reference, current)
    print("Simulator calls compared: %d" % calls)
    for d in difs:
        print("   " + d[:180])
    print("RESULT: %s" % ("driver unchanged for three robots" if not difs else "DIFFERENT"))
    sys.exit(1 if difs else 0)
