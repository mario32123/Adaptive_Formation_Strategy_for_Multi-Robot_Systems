# -*- coding: utf-8 -*-
"""
Noiseless campaign against the noise campaign, scenario by scenario.

The noiseless runs are the ones fixed in resultados_finales/escenario_{1,9,6}.json,
and the noise runs are the folders whose tag carries -ruido. Every metric comes from
resumen_campana.csv, which is written from the TRUE poses in both campaigns, so what
is compared is how the control degrades and not the noise itself.

The two groups are independent, because PSO is not seeded and no run can be repeated
exactly, so the test is a Mann-Whitney U rather than a paired one. With five runs per
side the smallest two-sided p reachable is 0.008, which is why the campaign uses five.

    python comparar_ruido.py
"""

from __future__ import print_function

import csv
import glob
import json
import math
import os
from itertools import combinations

import rutas_corridas

CARPETA = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(CARPETA, "resultados_corridas")
RESUMEN = os.path.join(RESULTADOS, "resumen_campana.csv")
FINALES = os.path.join(CARPETA, "resultados_finales")

ESCENAS = (1, 9, 6)

METRICAS = [("error_formacion_medio_m", "formation error (m)", "%.3f", True),
            ("cohesion_pct", "in tolerance (%)", "%.1f", False),
            ("contactos_robot", "robot contacts", "%.1f", True),
            ("holgura_min_obstaculo_m", "worst clearance (m)", "%.3f", False),
            ("llegadas_fallidas", "failed arrivals", "%.1f", True)]


def filas_resumen():
    if not os.path.isfile(RESUMEN):
        return {}
    with open(RESUMEN, newline="", encoding="utf-8") as fh:
        return {f["carpeta"]: f for f in csv.DictReader(fh)}


def numero(fila, clave):
    try:
        return float(fila[clave])
    except (KeyError, TypeError, ValueError):
        return None


def corridas_sin_ruido(escena):
    ruta = os.path.join(FINALES, "escenario_%d.json" % escena)
    if not os.path.isfile(ruta):
        return []
    with open(ruta, encoding="utf-8") as fh:
        return [c["carpeta"] for c in json.load(fh)["corridas"]]


def corridas_con_ruido(escena):
    ### Every noise run of the scene that has not been set apart (see rutas_corridas).

    return [os.path.basename(p) for p in rutas_corridas.buscar("*-ruido*_scene_%d" % escena)]


def valores(carpetas, clave, resumen):
    salida = []
    for carpeta in carpetas:
        fila = resumen.get(carpeta)
        if fila:
            v = numero(fila, clave)
            if v is not None:
                salida.append(v)
    return salida


def resume(xs, formato):
    if not xs:
        return "--"
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return (formato + " (n=1)") % m
    d = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return (formato + " +- " + formato) % (m, d)


def mann_whitney_p(a, b):
    """Exact two-sided p of the Mann-Whitney U, fine for these sample sizes."""

    if not a or not b or len(a) + len(b) > 20:
        return None

    n, m = len(a), len(b)
    juntos = [(v, 0) for v in a] + [(v, 1) for v in b]

    def u_de(asignacion):
        grupo_a = [v for v, g in asignacion if g == 0]
        grupo_b = [v for v, g in asignacion if g == 1]
        u = 0.0
        for x in grupo_a:
            for y in grupo_b:
                u += 1.0 if x > y else (0.5 if x == y else 0.0)
        return u

    observado = u_de(juntos)
    extremo = max(observado, n * m - observado)

    valores_ordenados = [v for v, _ in juntos]
    total = extremos = 0

    for indices in combinations(range(n + m), n):
        etiquetas = [1] * (n + m)
        for i in indices:
            etiquetas[i] = 0
        u = u_de(list(zip(valores_ordenados, etiquetas)))
        total += 1
        if max(u, n * m - u) >= extremo:
            extremos += 1

    return float(extremos) / total


def principal():
    resumen = filas_resumen()

    print("=" * 96)
    print("SENSOR NOISE  |  noiseless campaign against degraded sensing, localisation and actuation")
    print("=" * 96)

    faltan = False

    for escena in ESCENAS:
        limpias = corridas_sin_ruido(escena)
        ruidosas = corridas_con_ruido(escena)

        print("\nTest scenario %d   (%d noiseless, %d with noise)"
              % (escena, len(limpias), len(ruidosas)))

        if not ruidosas:
            print("   no noise runs yet for this scenario")
            faltan = True
            continue

        print("   %-24s %-22s %-22s %s" % ("metric", "noiseless", "with noise", "p"))

        for clave, titulo, formato, _ in METRICAS:
            a = valores(limpias, clave, resumen)
            b = valores(ruidosas, clave, resumen)
            p = mann_whitney_p(a, b)
            print("   %-24s %-22s %-22s %s"
                  % (titulo, resume(a, formato), resume(b, formato),
                     "--" if p is None else "%.3f" % p))

    if faltan:
        print("\nTo launch the missing runs, one scenario at a time:")
        print("   set SWARM_RUIDO=1")
        print("   python correr_campana.py --escena 1 --repeticiones 5")

    print()


if __name__ == "__main__":
    principal()
