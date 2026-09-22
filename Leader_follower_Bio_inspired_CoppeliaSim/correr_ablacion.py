"""
@file correr_ablacion.py
@brief Runs the whole ablation unattended, one variant after another.

Each variant is a set of environment overrides read by
Libraries/Swarm_controller_coppeliasim.py, so the source file keeps the defaults
the paper reports and no run can be mislabelled by a forgotten hand edit.

Between variants the scene is relaunched, because a run that ends with a robot
against a wall would otherwise hand the next variant a different starting state.

Usage:
    python correr_ablacion.py              run every variant once
    python correr_ablacion.py V1 V2        run only the ones named
    python correr_ablacion.py 5            five repetitions of every variant
    python correr_ablacion.py 5 V1 V2      five repetitions of those two
    python correr_ablacion.py 5 --mapa     five repetitions over the whole map
    python correr_ablacion.py --etapas=4   one pass, four machines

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


CARPETA_LOGS = "logs_ablacion"

### Machines visited per run. None keeps whatever main_coppeliasim.py has;
### 0 sweeps the whole map. The statistical campaign uses the whole map, because
### two stages exercise only one recovery from an inspection and that is where
### most of the formation error lives.

ETAPAS = None

### Each entry: name, why it exists, and what it overrides ###

VARIANTES = [
    ("V0", "baseline 1D, primer vecino",
     {"SWARM_CONTROL_2D": "0"}),

    ("V1", "2D + cohesion global, sin obstaculos",
     {"SWARM_CONTROL_2D": "1", "SWARM_COHESION_GLOBAL": "1",
      "SWARM_PESO_OBSTACULOS": "0", "SWARM_PESO_GIRO": "0"}),

    ("V2", "2D + cohesion global + obstaculos IR",
     {"SWARM_CONTROL_2D": "1", "SWARM_COHESION_GLOBAL": "1",
      "SWARM_PESO_OBSTACULOS": "0.5", "SWARM_PESO_GIRO": "0"}),

    ("V3", "V2 + separacion minima entre agentes",
     {"SWARM_CONTROL_2D": "1", "SWARM_COHESION_GLOBAL": "1",
      "SWARM_PESO_OBSTACULOS": "0.5", "SWARM_PESO_GIRO": "0",
      "SWARM_PESO_COLISION": "1.0"}),

    ("V2R", "V2 sin limite de radio del enjambre",
     {"SWARM_CONTROL_2D": "1", "SWARM_COHESION_GLOBAL": "1",
      "SWARM_PESO_OBSTACULOS": "0.5", "SWARM_PESO_GIRO": "0",
      "SWARM_RADIO_ENJAMBRE": "1000"}),

    ### Measured and discarded: the turning cost worsened the formation error by
    ### 55 % and tripled the run time, buying only a smoother heading profile.

    ("VG", "V2 + coste de giro (descartada)",
     {"SWARM_CONTROL_2D": "1", "SWARM_COHESION_GLOBAL": "1",
      "SWARM_PESO_OBSTACULOS": "0.5", "SWARM_PESO_GIRO": "0.15"}),
]


def reiniciar():
    """Relaunches the simulator; returns True when the scene is ready."""

    ### Deliberately NOT capture_output: the reset script launches CoppeliaSim,
    ### which would inherit the pipes and hold them open for its whole life, so
    ### this call would block long after the reset itself had finished. Letting
    ### the child write straight to our stdout also makes a slow start visible
    ### instead of looking like a hang.

    resultado = subprocess.run([sys.executable, "-u", "reiniciar_escena.py"])

    return resultado.returncode == 0


def correr(nombre, overrides, repeticion=None):
    """Runs one variant once and returns True when it finished cleanly."""

    entorno = dict(os.environ)
    entorno.update(overrides)

    if repeticion is not None:
        entorno["SWARM_REPETICION"] = str(repeticion)

    if ETAPAS is not None:
        entorno["SWARM_ETAPAS"] = str(ETAPAS)

    ### Unbuffered, so a run that hangs still shows how far it got ###

    entorno["PYTHONUNBUFFERED"] = "1"

    os.makedirs(CARPETA_LOGS, exist_ok=True)

    sufijo = f"_rep{repeticion}" if repeticion is not None else ""
    ruta_log = os.path.join(CARPETA_LOGS, f"{nombre}{sufijo}.log")

    inicio = time.time()

    with open(ruta_log, "w", encoding="utf-8") as log:
        resultado = subprocess.run([sys.executable, "main_coppeliasim.py"],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   env=entorno)

    duracion = (time.time() - inicio) / 60.0
    print(f"    terminado en {duracion:.1f} min, codigo {resultado.returncode}",
          flush=True)
    print(f"    log: {ruta_log}", flush=True)

    return resultado.returncode == 0


if __name__ == "__main__":

    ### Module-level assignment below rebinds ETAPAS directly; no global needed ###

    argumentos = [a for a in sys.argv[1:]]

    ### A leading number means "repeat every selected variant this many times" ###

    repeticiones = 1

    if argumentos and argumentos[0].isdigit():
        repeticiones = int(argumentos.pop(0))

    ### --etapas N, or --mapa for the whole scene ###

    if "--mapa" in argumentos:
        argumentos.remove("--mapa")
        ETAPAS = 0

    for arg in list(argumentos):
        if arg.startswith("--etapas="):
            ETAPAS = int(arg.split("=", 1)[1])
            argumentos.remove(arg)

    pedidas = [a.upper() for a in argumentos]
    seleccion = [v for v in VARIANTES if not pedidas or v[0] in pedidas]

    if not seleccion:
        print(f"Ninguna variante coincide con {pedidas}.")
        print(f"Disponibles: {[v[0] for v in VARIANTES]}")
        raise SystemExit(1)

    total = len(seleccion) * repeticiones

    print(f"Ablacion: {len(seleccion)} variantes x {repeticiones} repeticiones "
          f"= {total} corridas")
    print()

    resumen = []
    indice = 0

    ### Repetition is the outer loop on purpose: it spreads each variant across
    ### the whole session instead of running all of one variant back to back, so a
    ### drift in the machine cannot masquerade as a difference between variants.

    for numero in range(1, repeticiones + 1):

        for nombre, descripcion, overrides in seleccion:

            indice += 1
            etiqueta = f"{nombre} rep {numero}" if repeticiones > 1 else nombre

            print(f"[{indice}/{total}] {etiqueta}: {descripcion}", flush=True)
            print(f"    overrides: {overrides}", flush=True)

            print("    reiniciando escena...", flush=True)

            if not reiniciar():
                print(f"    ABORTADA: la escena no quedo lista para {etiqueta}",
                      flush=True)
                resumen.append((etiqueta, "escena no lista"))
                continue

            marca = numero if repeticiones > 1 else None

            if correr(nombre, overrides, marca):
                resumen.append((etiqueta, "OK"))
            else:
                resumen.append((etiqueta, "fallo"))

            print("", flush=True)

    print("=" * 50)
    print("RESUMEN DEL LOTE")
    print("=" * 50)

    for nombre, estado in resumen:
        print(f"  {nombre:<14} {estado}")

    print()
    print("Comparar con: python comparar_variantes.py")
