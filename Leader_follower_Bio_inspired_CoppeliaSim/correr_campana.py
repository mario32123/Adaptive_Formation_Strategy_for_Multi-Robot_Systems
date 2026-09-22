"""
@file correr_campana.py
@brief Repeats the current controller (V3) on one scene, unattended, for the statistics.

Each repetition relaunches CoppeliaSim on the scene (reiniciar_escena.py), so every
run starts from the pose saved in the .ttt rather than from wherever the previous
run left the robots, and then runs main_coppeliasim.py with no controller
overrides: the defaults in the source are the configuration the paper reports.

Every run records itself in resultados_corridas/ (Libraries/Registro_Corrida.py);
after each one this prints the stages completed, contacts and failed arrivals read
from resumen_campana.csv, and at the end it rebuilds tabla_variantes.csv.

While it runs, Windows is asked not to sleep. The request lives only as long as
this process: nothing in the power settings is changed.

Usage:
    python correr_campana.py --escena 1 --repeticiones 12
    python correr_campana.py --escena 1 --repeticiones 12 --desde 5    (resume at rep 5)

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


CARPETA = os.path.dirname(os.path.abspath(__file__))
CARPETA_LOGS = os.path.join(CARPETA, "logs_campana")
RESUMEN = os.path.join(CARPETA, "resultados_corridas", "resumen_campana.csv")

### Machines visited per run: the whole scene 1 has four ###

ETAPAS = 4

INTENTOS_REINICIO = 2

### Minutes a relaunch of CoppeliaSim adds to every run, for the time estimate ###

MINUTOS_REINICIO = 1.5

### SetThreadExecutionState flags ###

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def hora():
    return datetime.datetime.now().strftime("%H:%M:%S")


def avisar(texto):
    print(f"[{hora()}] {texto}", flush=True)


def reiniciar(escena):
    """Relaunches CoppeliaSim on the scene; True when the swarm is at its start pose."""

    ttt = os.path.join("scenerios", f"Scenario_Factory_{escena}.ttt")

    for intento in range(1, INTENTOS_REINICIO + 1):

        resultado = subprocess.run([sys.executable, "-u", "reiniciar_escena.py", ttt],
                                   cwd=CARPETA)

        if resultado.returncode == 0:
            return True

        avisar(f"  restart failed ({intento}/{INTENTOS_REINICIO})")

    return False


def correr(escena, repeticion):
    """One run of main_coppeliasim.py; returns (exit code, minutes, log path)."""

    entorno = dict(os.environ)
    entorno.update({"SWARM_ESCENA": str(escena),
                    "SWARM_REPETICION": str(repeticion),
                    "SWARM_ETAPAS": str(ETAPAS),
                    "PYTHONUNBUFFERED": "1"})

    ### Noise campaign: unless a seed is given by hand, each run gets one of its
    ### own, derived from scene and repetition, so the noise of a run can be
    ### reproduced exactly while two runs never share a stream.

    if os.environ.get("SWARM_RUIDO", "0").strip().lower() not in ("", "0", "no", "false"):
        entorno.setdefault("SWARM_RUIDO_SEMILLA", str(1000 * escena + repeticion))

    os.makedirs(CARPETA_LOGS, exist_ok=True)
    ### Runs of the selector ablation keep their own logs, so they never overwrite
    ### the logs of the closed campaign, which share scene and repetition numbers.

    fija = os.environ.get("SWARM_FORMACION_FIJA", "").strip()
    sufijo = f"_fija-{fija}" if fija else ""

    ### Same for the noise campaign, which shares scene and repetition numbers
    ### with the noiseless one it is compared against.

    if entorno.get("SWARM_RUIDO", "0").strip().lower() not in ("", "0", "no", "false"):
        sufijo += "_ruido"

    ruta_log = os.path.join(CARPETA_LOGS, f"escena{escena}_rep{repeticion}{sufijo}.log")

    inicio = time.time()

    with open(ruta_log, "w", encoding="utf-8") as log:
        resultado = subprocess.run([sys.executable, "main_coppeliasim.py"], cwd=CARPETA,
                                   stdout=log, stderr=subprocess.STDOUT, env=entorno)

    return resultado.returncode, (time.time() - inicio) / 60.0, ruta_log


def fila_de(escena, repeticion):
    """Row of resumen_campana.csv written by this repetition, or None."""

    if not os.path.isfile(RESUMEN):
        return None

    sufijo = f"-rep{repeticion}_scene_{escena}"

    with open(RESUMEN, newline="", encoding="utf-8") as fh:
        filas = [f for f in csv.DictReader(fh) if f["carpeta"].endswith(sufijo)]

    return filas[-1] if filas else None


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    parser.add_argument("--escena", type=int, default=1)
    parser.add_argument("--repeticiones", type=int, default=12)
    parser.add_argument("--desde", type=int, default=1)
    args = parser.parse_args()

    repeticiones = list(range(args.desde, args.repeticiones + 1))

    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    avisar(f"Campaign: scene {args.escena}, repetitions {repeticiones[0]} to "
           f"{repeticiones[-1]} ({len(repeticiones)} runs), {ETAPAS} stages")

    duraciones = []
    resumen = []

    try:

        for indice, rep in enumerate(repeticiones, start=1):

            avisar(f"[{indice}/{len(repeticiones)}] rep {rep}: restarting scene...")

            if not reiniciar(args.escena):
                avisar(f"  rep {rep} ABORTED: the scene was not ready")
                resumen.append((rep, "scene not ready", 0.0))
                continue

            avisar(f"  rep {rep}: running")

            codigo, minutos, ruta_log = correr(args.escena, rep)
            duraciones.append(minutos)

            fila = fila_de(args.escena, rep)

            if fila is None:
                estado = f"NO RECORD (exit code {codigo})"
            else:
                estado = (f"stages {fila['etapas_completadas']}/{fila['etapas_pedidas']}"
                          f"{' FAILURE ' + fila['fallo'] if fila['fallo'] else ''}, "
                          f"contacts {fila['contactos_total']}, "
                          f"failed arrivals {fila['llegadas_fallidas']}, "
                          f"formation error {fila['error_formacion_medio_m']} m")

            resumen.append((rep, estado, minutos))

            quedan = len(repeticiones) - indice
            media = sum(duraciones) / len(duraciones)
            fin = datetime.datetime.now() + datetime.timedelta(
                minutes=quedan * (media + MINUTOS_REINICIO))

            avisar(f"  rep {rep} finished in {minutos:.1f} min: {estado}")
            avisar(f"  log {ruta_log}")
            avisar(f"  {quedan} left; estimated end {fin:%H:%M}")

    finally:

        ### Leave the machine idle once the campaign is over ###

        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Stop-Process -Name coppeliaSim -Force -ErrorAction SilentlyContinue"],
                       capture_output=True)

        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)

        print("=" * 70, flush=True)
        print("CAMPAIGN SUMMARY", flush=True)
        print("=" * 70, flush=True)

        for rep, estado, minutos in resumen:
            print(f"  rep {rep:>2}  {minutos:5.1f} min  {estado}", flush=True)

        subprocess.run([sys.executable, "resumir_campana.py"], cwd=CARPETA)
