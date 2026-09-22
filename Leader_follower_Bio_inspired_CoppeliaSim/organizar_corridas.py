# -*- coding: utf-8 -*-
"""
Files the runs left at the top of resultados_corridas/ into their experiment folder.

    1_sin_ruido_articulo/escena_N/   runs listed in resultados_finales/*.json, and the
                                     noiseless control of 21-09 (scene 1, repetitions 6-10)
    2_adaptab/                       incorporation and leader failure (repfall 1-5)
    3_ablacion/escena_N/             fixed n-gon, numbered repetitions
    4_ruido/escena_N/                runs with SWARM_RUIDO
    prueba/                          any other test run of these experiments

Runs of none of them stay where they are. The folder names are short on purpose:
Windows here has long paths disabled, and a move that would leave any file with a
full path beyond 259 characters is refused (see rutas_corridas.py).

    python organizar_corridas.py            (plan)
    python organizar_corridas.py --mover    (move)
"""

from __future__ import print_function

import json
import os
import re
import shutil
import sys

CARPETA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.join(CARPETA, "resultados_corridas")
LIMITE = 259


def escena_de(nombre):
    m = re.search(r"_scene_(\d+)$", nombre)
    return int(m.group(1)) if m else None


def destino_de(nombre, articulo):
    e = escena_de(nombre)
    if nombre in articulo:
        return os.path.join("1_sin_ruido_articulo", "escena_%d" % e)
    if nombre.startswith("2026092") and "-ruido" not in nombre and \
            re.search(r"-rep(6|7|8|9|10)_scene_1$", nombre):
        return os.path.join("1_sin_ruido_articulo", "escena_1")
    if "-n4" in nombre:
        return "2_adaptab" if re.search(r"-repfall\d+_", nombre) else "prueba"
    if "-fija-" in nombre:
        return os.path.join("3_ablacion", "escena_%d" % e) if re.search(r"-rep\d+_", nombre) else "prueba"
    if "-ruido" in nombre:
        return os.path.join("4_ruido", "escena_%d" % e)
    if re.search(r"-et1-rep", nombre):
        return "prueba"
    return None


def ruta_mas_larga(origen, destino):
    """Longest full path any file of the run would have once moved."""

    largo = 0
    for actual, _, archivos in os.walk(origen):
        for a in archivos:
            relativa = os.path.relpath(os.path.join(actual, a), origen)
            largo = max(largo, len(os.path.join(RAIZ, destino, os.path.basename(origen), relativa)))
    return largo


def principal():
    articulo = set()
    for e in (1, 9, 6):
        with open(os.path.join(CARPETA, "resultados_finales", "escenario_%d.json" % e)) as fh:
            articulo |= {c["carpeta"] for c in json.load(fh)["corridas"]}

    movimientos, rechazos = [], []
    for d in sorted(os.listdir(RAIZ)):
        origen = os.path.join(RAIZ, d)
        if not (d.startswith("20") and os.path.isfile(os.path.join(origen, "configuracion.json"))):
            continue
        destino = destino_de(d, articulo)
        if destino is None:
            continue
        largo = ruta_mas_larga(origen, destino)
        (movimientos if largo <= LIMITE else rechazos).append((d, destino, largo))

    for d, destino, largo in movimientos:
        print("%-34s <- %s" % (destino, d))
    for d, destino, largo in rechazos:
        print("REFUSED, a path would reach %d characters: %s -> %s" % (largo, d, destino))
    if not movimientos and not rechazos:
        print("nothing to file")

    if "--mover" in sys.argv:
        for d, destino, _ in movimientos:
            os.makedirs(os.path.join(RAIZ, destino), exist_ok=True)
            shutil.move(os.path.join(RAIZ, d), os.path.join(RAIZ, destino, d))
        print("moved %d runs" % len(movimientos))
    elif movimientos:
        print("\n(plan only; run with --mover to move)")


if __name__ == "__main__":
    principal()
