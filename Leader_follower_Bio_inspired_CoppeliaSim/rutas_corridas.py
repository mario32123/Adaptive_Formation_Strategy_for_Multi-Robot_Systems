# -*- coding: utf-8 -*-
"""
Where each run lives inside resultados_corridas/.

New runs are written at the top of resultados_corridas/ (Libraries/Registro_Corrida.py),
and the closed experiments are then filed into subfolders:

    1_sin_ruido_articulo/escena_N/   noiseless runs: the five of the article per scenario,
                                     plus the noiseless control of 21-09 in escena_1
    2_adaptab/                       a fourth robot joins and the leader fails (repfall 1-5)
    3_ablacion/escena_N/             the selector bypassed, the n-gon held everywhere
    4_ruido/escena_N/                sensor, localisation and actuation noise
    4_ruido/cohesion70/              runs of the noise experiment with cohesion below 70 %
    4_ruido/descartadas/             invalid runs, never searched
    prueba/                          test runs that preceded the experiments

KEEP THE NAMES SHORT. Windows here has long paths disabled, so no file may have a full
path beyond 259 characters. resultados_corridas/ already takes 118, run folders reach
102 and some files inside them 30, which leaves about 6 to 19 characters of subfolder
depending on the experiment. organizar_corridas.py refuses any move that would exceed it.

A run keeps its folder name wherever it is filed, and that name is what
resultados_finales/*.json and resumen_campana.csv refer to. The analysis scripts
therefore ask this module for a run by name or by pattern instead of assuming it
sits at the top level. Folders of discarded runs are never searched.
"""

import fnmatch
import os

CARPETA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.join(CARPETA, "resultados_corridas")

### Runs that no comparison uses: invalid ones, and those Mario set apart on 2026-09-21
### (cohesion70, the noise runs with cohesion below 70 %, which do not count) ###

DESCARTES = {"descartadas", "descartadas_ruido", "_descartadas", "_descartadas_fallo_50pct", "cohesion70"}

_indice = None


def _es_corrida(ruta):
    return os.path.isfile(os.path.join(ruta, "configuracion.json"))


def indice(refrescar=False):
    """Folder name -> full path of every valid run under resultados_corridas/."""

    global _indice
    if _indice is not None and not refrescar:
        return _indice

    _indice = {}
    for actual, subcarpetas, _ in os.walk(RAIZ):
        subcarpetas[:] = [s for s in subcarpetas if s not in DESCARTES]
        for s in list(subcarpetas):
            ruta = os.path.join(actual, s)
            if _es_corrida(ruta):
                if s in _indice:
                    raise RuntimeError("run filed twice: %s\n  %s\n  %s" % (s, _indice[s], ruta))
                _indice[s] = ruta
                subcarpetas.remove(s)

    return _indice


def ruta(nombre):
    """Full path of a run given its folder name, wherever it is filed."""

    try:
        return indice()[os.path.basename(nombre)]
    except KeyError:
        raise FileNotFoundError("run not found under resultados_corridas/: %s" % nombre)


def buscar(patron):
    """Full paths of the runs whose folder name matches a glob pattern, sorted by name."""

    return [indice()[n] for n in sorted(indice()) if fnmatch.fnmatchcase(n, patron)]
