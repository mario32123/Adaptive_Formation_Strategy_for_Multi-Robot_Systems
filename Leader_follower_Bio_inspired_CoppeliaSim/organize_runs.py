# -*- coding: utf-8 -*-
"""
Files the runs left at the top of run_records/ into their experiment folder.

    1_sin_ruido_articulo/escena_N/   runs listed in final_results/*.json, and the
                                     noiseless control of 21-09 (scene 1, repetitions 6-10)
    2_adaptab/                       incorporation and leader failure (repfall 1-5)
    3_ablacion/escena_N/             fixed n-gon, numbered repetitions
    4_ruido/escena_N/                runs with SWARM_NOISE
    prueba/                          any other test run of these experiments

Runs of none of them stay where they are. The folder names are short on purpose:
Windows here has long paths disabled, and a move that would leave any file with a
full path beyond 259 characters is refused (see run_paths.py).

    python organize_runs.py            (plan)
    python organize_runs.py --move    (move)
"""

from __future__ import print_function

import json
import os
import re
import shutil
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(FOLDER, "run_records")
LIMIT = 259


def scene_of(name):
    m = re.search(r"_scene_(\d+)$", name)
    return int(m.group(1)) if m else None


def destination_of(name, paper):
    e = scene_of(name)
    if name in paper:
        return os.path.join("1_sin_ruido_articulo", "escena_%d" % e)
    if name.startswith("2026092") and "-ruido" not in name and \
            re.search(r"-rep(6|7|8|9|10)_scene_1$", name):
        return os.path.join("1_sin_ruido_articulo", "escena_1")
    if "-n4" in name:
        return "2_adaptab" if re.search(r"-repfall\d+_", name) else "prueba"
    if "-fija-" in name:
        return os.path.join("3_ablacion", "escena_%d" % e) if re.search(r"-rep\d+_", name) else "prueba"
    if "-ruido" in name:
        return os.path.join("4_ruido", "escena_%d" % e)
    if re.search(r"-et1-rep", name):
        return "prueba"
    return None


def path_most_long(origin, destination):
    """Longest full path any file of the run would have once moved."""

    length = 0
    for current, _, files in os.walk(origin):
        for a in files:
            relative = os.path.relpath(os.path.join(current, a), origin)
            length = max(length, len(os.path.join(ROOT, destination, os.path.basename(origin), relative)))
    return length


def main():
    paper = set()
    for e in (1, 9, 6):
        with open(os.path.join(FOLDER, "final_results", "escenario_%d.json" % e)) as fh:
            paper |= {c["carpeta"] for c in json.load(fh)["corridas"]}

    motions, rejections = [], []
    for d in sorted(os.listdir(ROOT)):
        origin = os.path.join(ROOT, d)
        if not (d.startswith("20") and os.path.isfile(os.path.join(origin, "configuracion.json"))):
            continue
        destination = destination_of(d, paper)
        if destination is None:
            continue
        length = path_most_long(origin, destination)
        (motions if length <= LIMIT else rejections).append((d, destination, length))

    for d, destination, length in motions:
        print("%-34s <- %s" % (destination, d))
    for d, destination, length in rejections:
        print("REFUSED, a path would reach %d characters: %s -> %s" % (length, d, destination))
    if not motions and not rejections:
        print("nothing to file")

    if "--move" in sys.argv:
        for d, destination, _ in motions:
            os.makedirs(os.path.join(ROOT, destination), exist_ok=True)
            shutil.move(os.path.join(ROOT, d), os.path.join(ROOT, destination, d))
        print("moved %d runs" % len(motions))
    elif motions:
        print("\n(plan only; run with --move to move)")


if __name__ == "__main__":
    main()
