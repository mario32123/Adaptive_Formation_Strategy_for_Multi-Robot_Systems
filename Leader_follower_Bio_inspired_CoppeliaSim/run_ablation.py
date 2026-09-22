"""
@file run_ablation.py
@brief Runs the whole ablation unattended, one variant after another.

Each variant is a set of environment overrides read by
Libraries/Swarm_controller_coppeliasim.py, so the source file keeps the defaults
the paper reports and no run can be mislabelled by a forgotten hand edit.

Between variants the scene is relaunched, because a run that ends with a robot
against a wall would otherwise hand the next variant a different starting state.

Usage:
    python run_ablation.py              run every variant once
    python run_ablation.py V1 V2        run only the ones named
    python run_ablation.py 5            five repetitions of every variant
    python run_ablation.py 5 V1 V2      five repetitions of those two
    python run_ablation.py 5 --map     five repetitions over the whole map
    python run_ablation.py --stages=4   one pass, four machines

Repetitions are not optional for a conclusion: two runs of the same configuration
measured 0.3792 m and 0.5618 m of mean formation error, so a single run per variant
cannot separate a real effect from the spread.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os
import subprocess
import sys
import time


FOLDER_LOGS = "logs_ablacion"

### Machines visited per run. None keeps whatever main_coppeliasim.py has;
### 0 sweeps the whole map. The statistical campaign uses the whole map, because
### two stages exercise only one recovery from an inspection and that is where
### most of the formation error lives.

STAGES = None

### Each entry: name, why it exists, and what it overrides ###

VARIANTS = [
    ("V0", "baseline 1D, primer neighbor",
     {"SWARM_CONTROL_2D": "0"}),

    ("V1", "2D + cohesion global, sin obstacles",
     {"SWARM_CONTROL_2D": "1", "SWARM_GLOBAL_COHESION": "1",
      "SWARM_WEIGHT_OBSTACLES": "0", "SWARM_WEIGHT_TURN": "0"}),

    ("V2", "2D + cohesion global + obstacles IR",
     {"SWARM_CONTROL_2D": "1", "SWARM_GLOBAL_COHESION": "1",
      "SWARM_WEIGHT_OBSTACLES": "0.5", "SWARM_WEIGHT_TURN": "0"}),

    ("V3", "V2 + separacion minima entre agents",
     {"SWARM_CONTROL_2D": "1", "SWARM_GLOBAL_COHESION": "1",
      "SWARM_WEIGHT_OBSTACLES": "0.5", "SWARM_WEIGHT_TURN": "0",
      "SWARM_WEIGHT_COLLISION": "1.0"}),

    ("V2R", "V2 with no limit on the swarm radius",
     {"SWARM_CONTROL_2D": "1", "SWARM_GLOBAL_COHESION": "1",
      "SWARM_WEIGHT_OBSTACLES": "0.5", "SWARM_WEIGHT_TURN": "0",
      "SWARM_RADIUS": "1000"}),

    ### Measured and discarded: the turning cost worsened the formation error by
    ### 55 % and tripled the run time, buying only a smoother heading profile.

    ("VG", "V2 + cost de turn (descartada)",
     {"SWARM_CONTROL_2D": "1", "SWARM_GLOBAL_COHESION": "1",
      "SWARM_WEIGHT_OBSTACLES": "0.5", "SWARM_WEIGHT_TURN": "0.15"}),
]


def restart():
    """Relaunches the simulator; returns True when the scene is ready."""

    ### Deliberately NOT capture_output: the reset script launches CoppeliaSim,
    ### which would inherit the pipes and hold them open for its whole life, so
    ### this call would block long after the reset itself had finished. Letting
    ### the child write straight to our stdout also makes a slow start visible
    ### instead of looking like a hang.

    result = subprocess.run([sys.executable, "-u", "restart_scene.py"])

    return result.returncode == 0


def execute(name, overrides, repetition=None):
    """Runs one variant once and returns True when it finished cleanly."""

    environment = dict(os.environ)
    environment.update(overrides)

    if repetition is not None:
        environment["SWARM_REPETITION"] = str(repetition)

    if STAGES is not None:
        environment["SWARM_STAGES"] = str(STAGES)

    ### Unbuffered, so a run that hangs still shows how far it got ###

    environment["PYTHONUNBUFFERED"] = "1"

    os.makedirs(FOLDER_LOGS, exist_ok=True)

    suffix = f"_rep{repetition}" if repetition is not None else ""
    path_log = os.path.join(FOLDER_LOGS, f"{name}{suffix}.log")

    start = time.time()

    with open(path_log, "w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "main_coppeliasim.py"],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   env=environment)

    duration = (time.time() - start) / 60.0
    print(f"    terminado en {duration:.1f} min, codigo {result.returncode}",
          flush=True)
    print(f"    log: {path_log}", flush=True)

    return result.returncode == 0


if __name__ == "__main__":

    ### Module-level assignment below rebinds STAGES directly; no global needed ###

    arguments = [a for a in sys.argv[1:]]

    ### A leading number means "repeat every selected variant this many times" ###

    repetitions = 1

    if arguments and arguments[0].isdigit():
        repetitions = int(arguments.pop(0))

    ### --stages N, or --map for the whole scene ###

    if "--map" in arguments:
        arguments.remove("--map")
        STAGES = 0

    for arg in list(arguments):
        if arg.startswith("--stages="):
            STAGES = int(arg.split("=", 1)[1])
            arguments.remove(arg)

    requested = [a.upper() for a in arguments]
    selection = [v for v in VARIANTS if not requested or v[0] in requested]

    if not selection:
        print(f"Ninguna variante coincide con {requested}.")
        print(f"Disponibles: {[v[0] for v in VARIANTS]}")
        raise SystemExit(1)

    total = len(selection) * repetitions

    print(f"Ablacion: {len(selection)} variantes x {repetitions} repeticiones "
          f"= {total} corridas")
    print()

    summary = []
    index = 0

    ### Repetition is the outer loop on purpose: it spreads each variant across
    ### the whole session instead of running all of one variant back to back, so a
    ### drift in the machine cannot masquerade as a difference between variants.

    for number in range(1, repetitions + 1):

        for name, description, overrides in selection:

            index += 1
            label = f"{name} rep {number}" if repetitions > 1 else name

            print(f"[{index}/{total}] {label}: {description}", flush=True)
            print(f"    overrides: {overrides}", flush=True)

            print("    reloading the scene...", flush=True)

            if not restart():
                print(f"    ABORTADA: la escena no quedo lista para {label}",
                      flush=True)
                summary.append((label, "scene not ready"))
                continue

            mark = number if repetitions > 1 else None

            if execute(name, overrides, mark):
                summary.append((label, "OK"))
            else:
                summary.append((label, "fallo"))

            print("", flush=True)

    print("=" * 50)
    print("SUMMARY DEL LOTE")
    print("=" * 50)

    for name, state in summary:
        print(f"  {name:<14} {state}")

    print()
    print("Comparar con: python comparar_variantes.py")
