"""
@file run_campaign.py
@brief Repeats the current controller (V3) on one scene, unattended, for the statistics.

Each repetition relaunches CoppeliaSim on the scene (restart_scene.py), so every
run starts from the pose saved in the .ttt rather than from wherever the previous
run left the robots, and then runs main_coppeliasim.py with no controller
overrides: the defaults in the source are the configuration the paper reports.

Every run records itself in run_records/ (Libraries/Run_Record.py);
after each one this prints the stages completed, contacts and failed arrivals read
from resumen_campana.csv, and at the end it rebuilds tabla_variantes.csv.

While it runs, Windows is asked not to sleep. The request lives only as long as
this process: nothing in the power settings is changed.

Usage:
    python run_campaign.py --scene 1 --repetitions 12
    python run_campaign.py --scene 1 --repetitions 12 --start-at 5    (resume at rep 5)

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import ctypes
import datetime
import os
import subprocess
import sys
import time


FOLDER = os.path.dirname(os.path.abspath(__file__))
FOLDER_LOGS = os.path.join(FOLDER, "logs_campana")
SUMMARY = os.path.join(FOLDER, "run_records", "resumen_campana.csv")

### Machines visited per run: the whole scene 1 has four ###

STAGES = 4

ATTEMPTS_RESTART = 2

### Minutes a relaunch of CoppeliaSim adds to every run, for the time estimate ###

MINUTOS_RESTART = 1.5

### SetThreadExecutionState flags ###

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def hour():
    return datetime.datetime.now().strftime("%H:%M:%S")


def warn(text):
    print(f"[{hour()}] {text}", flush=True)


def restart(scene):
    """Relaunches CoppeliaSim on the scene; True when the swarm is at its start pose."""

    ttt = os.path.join("scenarios", f"Scenario_Factory_{scene}.ttt")

    for attempt in range(1, ATTEMPTS_RESTART + 1):

        result = subprocess.run([sys.executable, "-u", "restart_scene.py", ttt],
                                   cwd=FOLDER)

        if result.returncode == 0:
            return True

        warn(f"  restart failed ({attempt}/{ATTEMPTS_RESTART})")

    return False


def execute(scene, repetition):
    """One run of main_coppeliasim.py; returns (exit code, minutes, log path)."""

    environment = dict(os.environ)
    environment.update({"SWARM_SCENE": str(scene),
                    "SWARM_REPETITION": str(repetition),
                    "SWARM_STAGES": str(STAGES),
                    "PYTHONUNBUFFERED": "1"})

    ### Noise campaign: unless a seed is given by hand, each run gets one of its
    ### own, derived from scene and repetition, so the noise of a run can be
    ### reproduced exactly while two runs never share a stream.

    if os.environ.get("SWARM_NOISE", "0").strip().lower() not in ("", "0", "no", "false"):
        environment.setdefault("SWARM_NOISE_SEED", str(1000 * scene + repetition))

    os.makedirs(FOLDER_LOGS, exist_ok=True)
    ### Runs of the selector ablation keep their own logs, so they never overwrite
    ### the logs of the closed campaign, which share scene and repetition numbers.

    fixed = os.environ.get("SWARM_FIXED_FORMATION", "").strip()
    suffix = f"_fija-{fixed}" if fixed else ""

    ### Same for the noise campaign, which shares scene and repetition numbers
    ### with the noiseless one it is compared against.

    if environment.get("SWARM_NOISE", "0").strip().lower() not in ("", "0", "no", "false"):
        suffix += "_ruido"

    path_log = os.path.join(FOLDER_LOGS, f"escena{scene}_rep{repetition}{suffix}.log")

    start = time.time()

    with open(path_log, "w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "main_coppeliasim.py"], cwd=FOLDER,
                                   stdout=log, stderr=subprocess.STDOUT, env=environment)

    return result.returncode, (time.time() - start) / 60.0, path_log


def row_of(scene, repetition):
    """Row of resumen_campana.csv written by this repetition, or None."""

    if not os.path.isfile(SUMMARY):
        return None

    suffix = f"-rep{repetition}_scene_{scene}"

    with open(SUMMARY, newline="", encoding="utf-8") as fh:
        rows = [f for f in csv.DictReader(fh) if f["carpeta"].endswith(suffix)]

    return rows[-1] if rows else None


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--scene", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=12)
    parser.add_argument("--start-at", type=int, default=1)
    args = parser.parse_args()

    repetitions = list(range(args.start_at, args.repetitions + 1))

    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    warn(f"Campaign: scene {args.scene}, repetitions {repetitions[0]} to "
           f"{repetitions[-1]} ({len(repetitions)} runs), {STAGES} stages")

    durations = []
    summary = []

    try:

        for index, rep in enumerate(repetitions, start=1):

            warn(f"[{index}/{len(repetitions)}] rep {rep}: restarting scene...")

            if not restart(args.scene):
                warn(f"  rep {rep} ABORTED: the scene was not ready")
                summary.append((rep, "scene not ready", 0.0))
                continue

            warn(f"  rep {rep}: running")

            code, minutos, path_log = execute(args.scene, rep)
            durations.append(minutos)

            row = row_of(args.scene, rep)

            if row is None:
                state = f"NO RECORD (exit code {code})"
            else:
                state = (f"stages {row['etapas_completadas']}/{row['etapas_pedidas']}"
                          f"{' FAILURE ' + row['fallo'] if row['fallo'] else ''}, "
                          f"contacts {row['contactos_total']}, "
                          f"failed arrivals {row['llegadas_fallidas']}, "
                          f"formation error {row['error_formacion_medio_m']} m")

            summary.append((rep, state, minutos))

            remain = len(repetitions) - index
            mean = sum(durations) / len(durations)
            end = datetime.datetime.now() + datetime.timedelta(
                minutes=remain * (mean + MINUTOS_RESTART))

            warn(f"  rep {rep} finished in {minutos:.1f} min: {state}")
            warn(f"  log {path_log}")
            warn(f"  {remain} left; estimated end {end:%H:%M}")

    finally:

        ### Leave the machine idle once the campaign is over ###

        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Stop-Process -Name coppeliaSim -Force -ErrorAction SilentlyContinue"],
                       capture_output=True)

        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)

        print("=" * 70, flush=True)
        print("CAMPAIGN SUMMARY", flush=True)
        print("=" * 70, flush=True)

        for rep, state, minutos in summary:
            print(f"  rep {rep:>2}  {minutos:5.1f} min  {state}", flush=True)

        subprocess.run([sys.executable, "summarize_campaign.py"], cwd=FOLDER)
