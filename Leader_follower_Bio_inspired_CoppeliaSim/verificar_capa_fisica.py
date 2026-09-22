"""
@file verificar_capa_fisica.py
@brief Replays the robot driver against a fake CoppeliaSim and logs every call.

Why this exists
---------------
EVA_robot.EVA() and Position_Robots() cannot be checked offline with the real
remote API. Generalising them from three loose robots to a list of N robots must
not change what they send to the simulator, so both versions are driven here by
the same fake simulator and the complete sequence of calls is compared: every
position and orientation read, every wheel speed written, in order, bit-exact.

The fake simulator integrates a unicycle model for each robot from the wheel
speeds it receives, so the control loop converges and exits as it does in
CoppeliaSim. It detects whether EVA() takes nine loose handles (before) or one
list of (left motor, right motor, body) handles (after).

Usage:
    python verificar_capa_fisica.py capture reference.json
    python verificar_capa_fisica.py compare reference.json
    python verificar_capa_fisica.py smoke4           runs four robots, no reference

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

CARPETA = os.path.dirname(os.path.abspath(__file__))
os.chdir(CARPETA)
sys.path.insert(0, CARPETA)

import Libraries.EVA_Class_bioinspired as EVA  # noqa: E402
import Libraries.Espacio_Libre as EL           # noqa: E402

DT = 0.05
ESCALA_AVANCE = 0.004  # wheel units -> metres per step, only so the loop converges


class SimuladorFalso:
    """Just enough of the legacy remote API for EVA() and Position_Robots()."""

    simx_opmode_streaming = 1
    simx_opmode_buffer = 2
    simx_opmode_blocking = 3
    simx_opmode_oneshot = 4

    def __init__(self, poses):
        self.log = []
        self.pose = {}
        self.rueda = {}
        self.motores = {}
        for i, (x, y, th) in enumerate(poses):
            izq, der, cuerpo = 100 + 3 * i, 101 + 3 * i, 102 + 3 * i
            self.pose[cuerpo] = [x, y, th]
            self.motores[cuerpo] = (izq, der)
            self.rueda[izq] = 0.0
            self.rueda[der] = 0.0

    def handles(self):
        return [(100 + 3 * i, 101 + 3 * i, 102 + 3 * i) for i in range(len(self.pose))]

    def _avanzar(self, cuerpo):
        izq, der = self.motores[cuerpo]
        wl, wr = self.rueda[izq], self.rueda[der]
        v = 0.5 * (wl + wr) * ESCALA_AVANCE
        w = (wr - wl) * ESCALA_AVANCE / 0.12
        x, y, th = self.pose[cuerpo]
        self.pose[cuerpo] = [x + v * math.cos(th), y + v * math.sin(th), th + w]

    def simxGetConnectionId(self, clientID):
        self.log.append(["id", clientID])
        return 1

    def simxGetObjectPosition(self, clientID, cuerpo, rel, modo):
        self._avanzar(cuerpo)
        x, y, _ = self.pose[cuerpo]
        self.log.append(["pos", cuerpo, modo, repr(x), repr(y)])
        return 0, [x, y, 0.02]

    def simxGetObjectQuaternion(self, clientID, cuerpo, rel, modo):
        th = self.pose[cuerpo][2] - math.pi
        self.log.append(["quat", cuerpo, modo])
        return 0, [0.0, 0.0, math.sin(th / 2.0), math.cos(th / 2.0)]

    def simxSetJointTargetVelocity(self, clientID, motor, valor, modo):
        self.rueda[motor] = float(valor)
        self.log.append(["vel", motor, modo, repr(float(valor))])
        return 0


def instalar(poses):
    falso = SimuladorFalso(poses)
    EVA.sim = falso
    EVA.LIMITAR_FRECUENCIA_LAZO = False
    muestras = []
    EVA.Registro_Corrida.muestra = lambda posiciones, metas: muestras.append(
        [len(posiciones), [[repr(float(v)) for v in p[:2]] for p in posiciones]])
    EVA.Registro_Corrida.evento = lambda *a, **k: muestras.append(["evento", a[0] if a else ""])
    return falso, muestras


def argumentos_robots(funcion, handles):
    """Loose handles for the old signature, one list for the new one."""

    if "robots" in inspect.signature(funcion).parameters:
        return [handles]
    return [h for terna in handles for h in terna]


def escenario(poses, puntos, ganancias=(0.8784, 0.0144, 0.0059)):
    falso, muestras = instalar(poses)
    robot = EVA.EVA_robot()
    handles = falso.handles()
    rect = EL.rectangulos_de_escena("scenario_test_factory_1")
    salida = {"retornos": []}

    salida["posiciones_iniciales"] = [
        [repr(v) for v in lista] for lista in
        robot.Position_Robots(0, *argumentos_robots(robot.Position_Robots, handles))]

    phid, phi = [], []
    for it, (metas, rectangulos, evasion, formacion) in enumerate(puntos):
        args = [list(ganancias), DT, metas, 0] + argumentos_robots(robot.EVA, handles) + [1, it, phid, phi]
        phid, phi = robot.EVA(*args, rectangulos=rect if rectangulos else None,
                              robots_evasion=evasion, en_formacion=formacion)
        salida["retornos"].append([[repr(float(v)) for v in phid], [repr(float(v)) for v in phi]])

    salida["posiciones_finales"] = [
        [repr(v) for v in lista] for lista in
        robot.Position_Robots(0, *argumentos_robots(robot.Position_Robots, handles))]
    salida["llamadas"] = falso.log
    salida["muestras"] = muestras
    return salida


POSES_3 = [(0.30, 1.50, 1.57), (0.25, 2.00, 1.57), (0.60, 2.00, 1.57)]

PUNTOS_3 = [
    ([[0.55, 2.10], [0.45, 2.40], [0.75, 2.40]], False, None, False),
    ([[0.60, 2.60], [0.50, 2.90], [0.80, 2.90]], True, None, False),
    ([[0.65, 3.10], [0.55, 3.40], [0.85, 3.40]], True, [0, 1], True),
    ([[0.70, 3.40], [0.70, 3.70], [0.70, 4.00]], True, [0, 1], True),
]


def capturar():
    return {"tres_robots": escenario(POSES_3, PUNTOS_3)}


def comparar(a, b, ruta="", salida=None):
    if salida is None:
        salida = []
    if len(salida) >= 5:
        return salida
    if type(a) is not type(b):
        salida.append("%s: %r != %r" % (ruta, a, b))
    elif isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            comparar(a.get(k), b.get(k), ruta + "/" + k, salida)
    elif isinstance(a, list):
        if len(a) != len(b):
            salida.append("%s: length %d != %d" % (ruta, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            comparar(x, y, "%s[%d]" % (ruta, i), salida)
    elif a != b:
        salida.append("%s: %r != %r" % (ruta, a, b))
    return salida


if __name__ == "__main__":

    modo = sys.argv[1] if len(sys.argv) > 1 else ""

    if modo == "smoke4":
        poses_4 = POSES_3 + [(5.0, 1.1, 3.14)]
        puntos_4 = [(m + [[4.8, 1.1]], r, e, f) for (m, r, e, f) in PUNTOS_3]
        res = escenario(poses_4, puntos_4)
        velocidades = sum(1 for c in res["llamadas"] if c[0] == "vel")
        print("Four robots: %d simulator calls, %d wheel commands, %d samples; final positions %s"
              % (len(res["llamadas"]), velocidades, len(res["muestras"]),
                 [[round(float(v), 3) for v in lista] for lista in res["posiciones_finales"]]))
        sys.exit(0)

    if modo not in ("capture", "compare") or len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)

    actual = capturar()
    llamadas = len(actual["tres_robots"]["llamadas"])

    if modo == "capture":
        with io.open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(actual, fh)
        print("Reference written: %d simulator calls, %d samples"
              % (llamadas, len(actual["tres_robots"]["muestras"])))
        sys.exit(0)

    with io.open(sys.argv[2], encoding="utf-8") as fh:
        referencia = json.load(fh)
    difs = comparar(referencia, actual)
    print("Simulator calls compared: %d" % llamadas)
    for d in difs:
        print("   " + d[:180])
    print("RESULT: %s" % ("driver unchanged for three robots" if not difs else "DIFFERENT"))
    sys.exit(1 if difs else 0)
