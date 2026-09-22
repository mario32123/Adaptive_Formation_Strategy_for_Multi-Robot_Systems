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

import run_paths

BASE = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = (1, 9, 6)


def read_robot(folder, n):
    path = os.path.join(folder, "formacion_robot_%d.csv" % n)
    rows = []
    with io.open(path, newline="") as fh:
        for f in csv.DictReader(fh):
            pref = "swarm_robot_%d_" % n
            rows.append((float(f[pref + "x_real"]), float(f[pref + "y_real"]),
                          float(f[pref + "x_ideal"]), float(f[pref + "y_ideal"])))
    return rows


def centroid(points):
    return (sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points))


def rho_of_step(real, ideal):
    """One sample of eq. 38, with rotation and assignment optimised."""

    c = centroid(real)
    cq = centroid(ideal)

    p = [(x - c[0], y - c[1]) for x, y in real]          # real, centred
    q = [(x - cq[0], y - cq[1]) for x, y in ideal]       # nominal shape, centred

    best = None

    for order in permutations(range(len(q))):
        qs = [q[i] for i in order]

        # Kabsch in 2-D: the angle that aligns qs with p
        num = sum(qs[i][0] * p[i][1] - qs[i][1] * p[i][0] for i in range(len(p)))
        den = sum(qs[i][0] * p[i][0] + qs[i][1] * p[i][1] for i in range(len(p)))
        ang = math.atan2(num, den)
        co, si = math.cos(ang), math.sin(ang)

        r = [(co * x - si * y, si * x + co * y) for x, y in qs]
        cost = sum(math.hypot(r[i][0] - p[i][0], r[i][1] - p[i][1]) for i in range(len(p)))

        if best is None or cost < best[0]:
            best = (cost, r)

    cost, r = best
    radius = sum(math.hypot(x, y) for x, y in r)

    return None if radius <= 1e-9 else 100.0 * cost / radius


def rho_of_run(folder):
    robots = [read_robot(folder, n) for n in (1, 2, 3)]
    n = min(len(r) for r in robots)

    values = []
    for k in range(n):
        real = [robots[j][k][0:2] for j in range(3)]
        ideal = [robots[j][k][2:4] for j in range(3)]
        v = rho_of_step(real, ideal)
        if v is not None:
            values.append(v)

    if not values:
        return None

    return {"media": sum(values) / len(values),
            "maxima": max(values),
            "muestras": len(values)}


def deviation(xs):
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


### --- sanity check, a formation with no error must give rho = 0 ------------- ###

_ideal = [(0.0, 0.0), (0.6, 0.0), (0.3, -0.3)]
assert rho_of_step(_ideal, _ideal) < 1e-6, rho_of_step(_ideal, _ideal)

### --- and a known displacement of one robot must give something sensible ---- ###

_moved = [(0.0, 0.0), (0.6, 0.0), (0.3, -0.45)]
print("check, one robot moved 0.15 m gives rho = %.1f %%\n"
      % rho_of_step(_moved, _ideal))

### --- the campaign --------------------------------------------------------- ###

all = []

for esc in SCENARIOS:
    with io.open(os.path.join(BASE, "final_results", "escenario_%d.json" % esc)) as fh:
        data = json.load(fh)

    print("Test scenario %d" % esc)
    means = []

    for run in data["corridas"]:
        try:
            folder = run_paths.path(run["carpeta"])
        except FileNotFoundError:
            folder = ""
        if not os.path.isdir(folder):
            print("   FALTA %s" % run["carpeta"])
            continue

        r = rho_of_run(folder)
        if r is None:
            print("   NO DATA %s" % run["carpeta"])
            continue

        means.append(r["media"])
        all.append(r["media"])
        print("   %-12s rho medio %6.2f %%   maximo %7.2f %%   (%d samples, cohesion %.1f %%)"
              % (run["carpeta"].split("-")[-1][:12], r["media"], r["maxima"],
                 r["muestras"], run["cohesion_pct"]))

    if means:
        print("   -> scenario %d, %.2f +- %.2f %%\n" % (esc, sum(means) / len(means),
                                                         deviation(means)))

if all:
    print("WHOLE CAMPAIGN, rho = %.2f +- %.2f %% over %d runs"
          % (sum(all) / len(all), deviation(all), len(all)))
    print("Chang et al. report 13.4 %% without noise and 15.4 %% with noise on the information.")
