# -*- coding: utf-8 -*-
"""
Noiseless campaign against the noise campaign, scenario by scenario.

The noiseless runs are the ones fixed in final_results/escenario_{1,9,6}.json,
and the noise runs are the folders whose tag carries -ruido. Every metric comes from
resumen_campana.csv, which is written from the TRUE poses in both campaigns, so what
is compared is how the control degrades and not the noise itself.

The two groups are independent, because PSO is not seeded and no run can be repeated
exactly, so the test is a Mann-Whitney U rather than a paired one. With five runs per
side the smallest two-sided p reachable is 0.008, which is why the campaign uses five.

    python compare_noise.py
"""

from __future__ import print_function

import csv
import glob
import json
import math
import os
from itertools import combinations

import run_paths

FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(FOLDER, "run_records")
SUMMARY = os.path.join(RESULTS, "resumen_campana.csv")
FINALS = os.path.join(FOLDER, "final_results")

SCENES = (1, 9, 6)

METRICS = [("error_formacion_medio_m", "formation error (m)", "%.3f", True),
            ("cohesion_pct", "in tolerance (%)", "%.1f", False),
            ("contactos_robot", "robot contacts", "%.1f", True),
            ("holgura_min_obstaculo_m", "worst clearance (m)", "%.3f", False),
            ("llegadas_fallidas", "failed arrivals", "%.1f", True)]


def rows_summary():
    if not os.path.isfile(SUMMARY):
        return {}
    with open(SUMMARY, newline="", encoding="utf-8") as fh:
        return {f["carpeta"]: f for f in csv.DictReader(fh)}


def number(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def runs_without_noise(scene):
    path = os.path.join(FINALS, "escenario_%d.json" % scene)
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [c["carpeta"] for c in json.load(fh)["corridas"]]


def runs_with_noise(scene):
    ### Every noise run of the scene that has not been set apart (see run_paths).

    return [os.path.basename(p) for p in run_paths.find("*-ruido*_scene_%d" % scene)]


def values(folders, key, summary):
    output = []
    for folder in folders:
        row = summary.get(folder)
        if row:
            v = number(row, key)
            if v is not None:
                output.append(v)
    return output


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
    together = [(v, 0) for v in a] + [(v, 1) for v in b]

    def u_of(assignment):
        group_a = [v for v, g in assignment if g == 0]
        group_b = [v for v, g in assignment if g == 1]
        u = 0.0
        for x in group_a:
            for y in group_b:
                u += 1.0 if x > y else (0.5 if x == y else 0.0)
        return u

    observed = u_of(together)
    extreme = max(observed, n * m - observed)

    values_sorted = [v for v, _ in together]
    total = extremes = 0

    for indices in combinations(range(n + m), n):
        labels = [1] * (n + m)
        for i in indices:
            labels[i] = 0
        u = u_of(list(zip(values_sorted, labels)))
        total += 1
        if max(u, n * m - u) >= extreme:
            extremes += 1

    return float(extremes) / total


def main():
    summary = rows_summary()

    print("=" * 96)
    print("SENSOR NOISE  |  noiseless campaign against degraded sensing, localization and actuation")
    print("=" * 96)

    missing = False

    for scene in SCENES:
        clean = runs_without_noise(scene)
        noisy = runs_with_noise(scene)

        print("\nTest scenario %d   (%d noiseless, %d with noise)"
              % (scene, len(clean), len(noisy)))

        if not noisy:
            print("   no noise runs yet for this scenario")
            missing = True
            continue

        print("   %-24s %-22s %-22s %s" % ("metric", "noiseless", "with noise", "p"))

        for key, title, formato, _ in METRICS:
            a = values(clean, key, summary)
            b = values(noisy, key, summary)
            p = mann_whitney_p(a, b)
            print("   %-24s %-22s %-22s %s"
                  % (title, resume(a, formato), resume(b, formato),
                     "--" if p is None else "%.3f" % p))

    if missing:
        print("\nTo launch the missing runs, one scenario at a time:")
        print("   set SWARM_NOISE=1")
        print("   python run_campaign.py --scene 1 --repetitions 5")

    print()


if __name__ == "__main__":
    main()
