# -*- coding: utf-8 -*-
"""
Noise campaign against the noiseless one, over the three test scenarios.

Two readings are produced, and both matter.

The WHOLE-MISSION reading is what the paper reports, every stage of every run.

The reading WITHOUT THE HARD STAGE separates a failure mode that predates the
noise. In each scenario one stage carries most of the error, and it is the stage
whose regrouping leaves a follower away from its slot. Which stage that is gets
decided from the NOISELESS runs alone, never from the noisy ones, so the choice
cannot be steered by the result it is about to produce.

    python analizar_ruido_global.py
"""

from __future__ import print_function

import csv
import glob
import json
import math
import os
import statistics as st

import rutas_corridas

CARPETA = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(CARPETA, "resultados_corridas")
FINALES = os.path.join(CARPETA, "resultados_finales")

ESCENAS = (1, 9, 6)


def resumen():
    ruta = os.path.join(RESULTADOS, "resumen_campana.csv")
    with open(ruta, newline="", encoding="utf-8") as fh:
        return {f["carpeta"]: f for f in csv.DictReader(fh)}


FILAS = resumen()


def valor(carpeta, clave):
    f = FILAS.get(os.path.basename(carpeta))
    if not f:
        return None
    v = f.get(clave)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def por_etapa(carpeta):
    ruta = os.path.join(carpeta, "metricas_formacion.csv")
    if not os.path.isfile(ruta):
        return {}
    d = {}
    with open(ruta, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d.setdefault(int(r["etapa"]), []).append(float(r["error"]))
    return {k: st.mean(v) for k, v in d.items()}


def completa(carpeta):
    """Whether the run completed its four stages.

    The summary says so for most runs, but two noiseless runs of scenario 6 were
    kept by hand and have no row in resumen_campana.csv. For those, a run that
    recorded formation samples in stage 4 is taken as complete."""

    v = valor(carpeta, "etapas_completadas")
    if v is not None:
        return v >= 4
    return 4 in por_etapa(carpeta)


def limpias(escena):
    ruta = os.path.join(FINALES, "escenario_%d.json" % escena)
    with open(ruta, encoding="utf-8") as fh:
        return [rutas_corridas.ruta(c["carpeta"]) for c in json.load(fh)["corridas"]]


def ruidosas(escena):
    ### Every noise run of the scene that has not been set apart (see rutas_corridas),
    ### whatever its repetition number: since 2026-09-21 the kept runs are chosen by
    ### folder, not by number.

    return rutas_corridas.buscar("*-ruido*_scene_%d" % escena)


def etapa_dificil(escena):
    """The stage with the largest error, decided on the noiseless runs only."""

    suma = {}
    for p in limpias(escena):
        for etapa, e in por_etapa(p).items():
            suma.setdefault(etapa, []).append(e)
    if not suma:
        return None
    return max(suma, key=lambda k: st.mean(suma[k]))


def error_de(carpeta, excluir=None):
    d = por_etapa(carpeta)
    v = [e for k, e in d.items() if k != excluir]
    return st.mean(v) if v else None


def mann_whitney_p(a, b):
    """Two-sided p. Exact while the enumeration is affordable, normal beyond that."""

    from itertools import combinations

    if not a or not b:
        return None

    if len(a) + len(b) > 22:
        return _mann_whitney_normal(a, b)

    n, m = len(a), len(b)
    juntos = [(v, 0) for v in a] + [(v, 1) for v in b]

    def u_de(asig):
        ga = [v for v, g in asig if g == 0]
        gb = [v for v, g in asig if g == 1]
        return sum(1.0 if x > y else (0.5 if x == y else 0.0) for x in ga for y in gb)

    observado = u_de(juntos)
    extremo = max(observado, n * m - observado)
    vals = [v for v, _ in juntos]
    total = extremos = 0

    for idx in combinations(range(n + m), n):
        et = [1] * (n + m)
        for i in idx:
            et[i] = 0
        u = u_de(list(zip(vals, et)))
        total += 1
        if max(u, n * m - u) >= extremo:
            extremos += 1

    return float(extremos) / total


def _mann_whitney_normal(a, b):
    """Normal approximation with tie correction, for the pooled comparisons."""

    n, m = len(a), len(b)
    juntos = sorted([(v, 0) for v in a] + [(v, 1) for v in b])

    ### Average ranks, so ties do not bias U ###

    rangos = [0.0] * len(juntos)
    i = 0
    while i < len(juntos):
        j = i
        while j + 1 < len(juntos) and juntos[j + 1][0] == juntos[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            rangos[k] = r
        i = j + 1

    suma_a = sum(r for r, (_, g) in zip(rangos, juntos) if g == 0)
    u = suma_a - n * (n + 1) / 2.0

    media = n * m / 2.0
    empates = {}
    for v, _ in juntos:
        empates[v] = empates.get(v, 0) + 1
    correccion = sum(t ** 3 - t for t in empates.values())
    N = n + m
    var = n * m / 12.0 * ((N + 1) - correccion / float(N * (N - 1)))

    if var <= 0:
        return None

    z = (abs(u - media) - 0.5) / math.sqrt(var)
    return math.erfc(z / math.sqrt(2.0))


def resume(xs):
    if not xs:
        return "--"
    if len(xs) == 1:
        return "%.4f (n=1)" % xs[0]
    return "%.4f +- %.4f" % (st.mean(xs), st.pstdev(xs))


def linea(titulo, a, b):
    p = mann_whitney_p(a, b)
    cambio = ""
    if a and b and st.mean(a):
        cambio = "%+.0f %%" % (100 * (st.mean(b) / st.mean(a) - 1))
    print("   %-22s %-22s %-22s %-8s %s"
          % (titulo, resume(a), resume(b), "--" if p is None else "%.4f" % p, cambio))


def principal():
    print("=" * 100)
    print("NOISE CAMPAIGN  |  three test scenarios, five runs per side")
    print("=" * 100)

    duras = {e: etapa_dificil(e) for e in ESCENAS}
    print("\nHardest stage of each scenario, decided on the noiseless runs alone:")
    for e in ESCENAS:
        print("   test scenario %d -> stage %s" % (e, duras[e]))

    todo_a, todo_b, sin_a, sin_b, con_a, con_b, fall_a, fall_b = [], [], [], [], [], [], [], []
    incompletas_a = incompletas_b = 0
    total_a = total_b = 0

    for e in ESCENAS:
        la, lb = limpias(e), ruidosas(e)

        ### A run that did not complete the mission is a result of its own, counted
        ### below, but its error is not comparable with that of a full mission.

        la_c = [p for p in la if completa(p)]
        lb_c = [p for p in lb if completa(p)]

        ta = [x for x in (error_de(p) for p in la_c) if x is not None]
        tb = [x for x in (error_de(p) for p in lb_c) if x is not None]
        sa = [x for x in (error_de(p, duras[e]) for p in la_c) if x is not None]
        sb = [x for x in (error_de(p, duras[e]) for p in lb_c) if x is not None]
        ca = [x for x in (valor(p, "contactos_robot") for p in la) if x is not None]
        cb = [x for x in (valor(p, "contactos_robot") for p in lb) if x is not None]
        fa = [x for x in (valor(p, "llegadas_fallidas") for p in la) if x is not None]
        fb = [x for x in (valor(p, "llegadas_fallidas") for p in lb) if x is not None]

        incompletas_a += sum(1 for p in la if not completa(p))
        incompletas_b += sum(1 for p in lb if not completa(p))
        total_a += len(la)
        total_b += len(lb)

        print("\nTest scenario %d" % e)
        print("   %-22s %-22s %-22s %-8s %s"
              % ("metric", "noiseless", "with noise", "p", "change"))
        linea("formation error", ta, tb)
        linea("  without stage %d" % duras[e], sa, sb)
        linea("robot contacts", ca, cb)
        linea("failed arrivals", fa, fb)

        todo_a += ta; todo_b += tb
        sin_a += sa; sin_b += sb
        con_a += ca; con_b += cb
        fall_a += fa; fall_b += fb

    print("\n" + "=" * 100)
    print("ALL THREE SCENARIOS")
    print("   %-22s %-22s %-22s %-8s %s" % ("metric", "noiseless", "with noise", "p", "change"))
    linea("formation error", todo_a, todo_b)
    linea("  without hard stage", sin_a, sin_b)
    linea("robot contacts", con_a, con_b)
    linea("failed arrivals", fall_a, fall_b)
    print("   %-22s %-22s %-22s" % ("runs not completed",
                                    "%d of %d" % (incompletas_a, total_a),
                                    "%d of %d" % (incompletas_b, total_b)))
    print()


if __name__ == "__main__":
    principal()
