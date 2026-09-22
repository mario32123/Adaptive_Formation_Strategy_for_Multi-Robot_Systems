# -*- coding: utf-8 -*-
"""The distortion rate of Chang et al. (RCIM 2023, eq. 38) over our own runs.

    rho = sum_i ||p_i^best - p_i|| / sum_i ||p_i^best - c|| * 100 %

p_i^best is the post of robot i in the BEST formation, which they obtain by optimising
the rotation angle and the target assignment with the centroid held fixed. So the
nominal shape is taken from our prescribed posts, its centroid is moved onto the real
centroid, and then the rotation and the assignment that minimise the total distance are
searched, exactly as they describe. The rotation has a closed form (Kabsch in 2-D) and
with three robots the six assignments are enumerated.

Chang deducts the time in which no feasible formation exists. We have no such concept,
so every sample of the formation phase counts, which is the more severe reading."""

from __future__ import print_function

import csv
import io
import json
import math
import os
from itertools import permutations

import rutas_corridas

BASE = os.path.dirname(os.path.abspath(__file__))
ESCENARIOS = (1, 9, 6)


def leer_robot(carpeta, n):
    ruta = os.path.join(carpeta, "formacion_robot_%d.csv" % n)
    filas = []
    with io.open(ruta, newline="") as fh:
        for f in csv.DictReader(fh):
            pref = "swarm_robot_%d_" % n
            filas.append((float(f[pref + "x_real"]), float(f[pref + "y_real"]),
                          float(f[pref + "x_ideal"]), float(f[pref + "y_ideal"])))
    return filas


def centroide(puntos):
    return (sum(p[0] for p in puntos) / len(puntos),
            sum(p[1] for p in puntos) / len(puntos))


def rho_del_paso(reales, ideales):
    """One sample of eq. 38, with rotation and assignment optimised."""

    c = centroide(reales)
    cq = centroide(ideales)

    p = [(x - c[0], y - c[1]) for x, y in reales]          # real, centred
    q = [(x - cq[0], y - cq[1]) for x, y in ideales]       # nominal shape, centred

    mejor = None

    for orden in permutations(range(len(q))):
        qs = [q[i] for i in orden]

        # Kabsch in 2-D: the angle that aligns qs with p
        num = sum(qs[i][0] * p[i][1] - qs[i][1] * p[i][0] for i in range(len(p)))
        den = sum(qs[i][0] * p[i][0] + qs[i][1] * p[i][1] for i in range(len(p)))
        ang = math.atan2(num, den)
        co, si = math.cos(ang), math.sin(ang)

        r = [(co * x - si * y, si * x + co * y) for x, y in qs]
        coste = sum(math.hypot(r[i][0] - p[i][0], r[i][1] - p[i][1]) for i in range(len(p)))

        if mejor is None or coste < mejor[0]:
            mejor = (coste, r)

    coste, r = mejor
    radio = sum(math.hypot(x, y) for x, y in r)

    return None if radio <= 1e-9 else 100.0 * coste / radio


def rho_de_corrida(carpeta):
    robots = [leer_robot(carpeta, n) for n in (1, 2, 3)]
    n = min(len(r) for r in robots)

    valores = []
    for k in range(n):
        reales = [robots[j][k][0:2] for j in range(3)]
        ideales = [robots[j][k][2:4] for j in range(3)]
        v = rho_del_paso(reales, ideales)
        if v is not None:
            valores.append(v)

    if not valores:
        return None

    return {"media": sum(valores) / len(valores),
            "maxima": max(valores),
            "muestras": len(valores)}


def desviacion(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


### --- sanity check, a formation with no error must give rho = 0 ------------- ###

_ideal = [(0.0, 0.0), (0.6, 0.0), (0.3, -0.3)]
assert rho_del_paso(_ideal, _ideal) < 1e-6, rho_del_paso(_ideal, _ideal)

### --- and a known displacement of one robot must give something sensible ---- ###

_movido = [(0.0, 0.0), (0.6, 0.0), (0.3, -0.45)]
print("comprobacion: un robot desplazado 0.15 m da rho = %.1f %%\n"
      % rho_del_paso(_movido, _ideal))

### --- the campaign --------------------------------------------------------- ###

todas = []

for esc in ESCENARIOS:
    with io.open(os.path.join(BASE, "resultados_finales", "escenario_%d.json" % esc)) as fh:
        datos = json.load(fh)

    print("Test scenario %d" % esc)
    medias = []

    for corrida in datos["corridas"]:
        try:
            carpeta = rutas_corridas.ruta(corrida["carpeta"])
        except FileNotFoundError:
            carpeta = ""
        if not os.path.isdir(carpeta):
            print("   FALTA %s" % corrida["carpeta"])
            continue

        r = rho_de_corrida(carpeta)
        if r is None:
            print("   SIN DATOS %s" % corrida["carpeta"])
            continue

        medias.append(r["media"])
        todas.append(r["media"])
        print("   %-12s rho medio %6.2f %%   maximo %7.2f %%   (%d muestras, cohesion %.1f %%)"
              % (corrida["carpeta"].split("-")[-1][:12], r["media"], r["maxima"],
                 r["muestras"], corrida["cohesion_pct"]))

    if medias:
        print("   -> escenario %d: %.2f +- %.2f %%\n" % (esc, sum(medias) / len(medias),
                                                         desviacion(medias)))

if todas:
    print("CAMPANA COMPLETA: rho = %.2f +- %.2f %% sobre %d corridas"
          % (sum(todas) / len(todas), desviacion(todas), len(todas)))
    print("Chang et al. reportan 13.4 %% sin ruido y 15.4 %% con ruido de informacion.")
