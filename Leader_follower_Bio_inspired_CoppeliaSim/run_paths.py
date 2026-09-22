# -*- coding: utf-8 -*-
"""
Where each run lives inside run_records/.

New runs are written at the top of run_records/ (Libraries/Run_Record.py),
and the closed experiments are then filed into subfolders:

    1_sin_ruido_articulo/escena_N/   noiseless runs: the five of the article per scenario,
                                     plus the noiseless control of 21-09 in escena_1
    2_adaptab/                       a fourth robot joins and the leader fails (repfall 1-5)
    3_ablacion/escena_N/             the selector bypassed, the n-gon held everywhere
    4_ruido/escena_N/                sensor, localization and actuation noise
    4_ruido/cohesion70/              runs of the noise experiment with cohesion below 70 %
    4_ruido/descartadas/             invalid runs, never searched
    prueba/                          test runs that preceded the experiments

KEEP THE NAMES SHORT. Windows here has long paths disabled, so no file may have a full
path beyond 259 characters. run_records/ already takes 118, run folders reach
102 and some files inside them 30, which leaves about 6 to 19 characters of subfolder
depending on the experiment. organize_runs.py refuses any move that would exceed it.

A run keeps its folder name wherever it is filed, and that name is what
final_results/*.json and resumen_campana.csv refer to. The analysis scripts
therefore ask this module for a run by name or by pattern instead of assuming it
sits at the top level. Folders of discarded runs are never searched.
"""

import fnmatch
import os

FOLDER = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(FOLDER, "run_records")

### Runs that no comparison uses: invalid ones, and those Mario set apart on 2026-09-21
### (cohesion70, the noise runs with cohesion below 70 %, which do not count) ###

DISCARDS = {"descartadas", "descartadas_ruido", "_descartadas", "_descartadas_fallo_50pct", "cohesion70"}

_index = None


def _es_run(path):
    return os.path.isfile(os.path.join(path, "configuracion.json"))


def index(refresh=False):
    """Folder name -> full path of every valid run under run_records/."""

    global _index
    if _index is not None and not refresh:
        return _index

    _index = {}
    for current, subfolders, _ in os.walk(ROOT):
        subfolders[:] = [s for s in subfolders if s not in DISCARDS]
        for s in list(subfolders):
            path = os.path.join(current, s)
            if _es_run(path):
                if s in _index:
                    raise RuntimeError("run filed twice: %s\n  %s\n  %s" % (s, _index[s], path))
                _index[s] = path
                subfolders.remove(s)

    return _index


def path(name):
    """Full path of a run given its folder name, wherever it is filed."""

    try:
        return index()[os.path.basename(name)]
    except KeyError:
        raise FileNotFoundError("run not found under run_records/: %s" % name)


def find(pattern):
    """Full paths of the runs whose folder name matches a glob pattern, sorted by name."""

    return [index()[n] for n in sorted(index()) if fnmatch.fnmatchcase(n, pattern)]
