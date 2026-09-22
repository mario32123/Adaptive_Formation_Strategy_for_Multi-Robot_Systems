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

    python analyze_noise.py
"""

from __future__ import print_function

import csv
import glob
import json
import math
import os
import statistics as st

import run_paths

FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(FOLDER, "run_records")
FINALS = os.path.join(FOLDER, "final_results")

SCENES = (1, 9, 6)


def summary():
    path = os.path.join(RESULTS, "resumen_campana.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        return {f["carpeta"]: f for f in csv.DictReader(fh)}


ROWS = summary()


def value(folder, key):
    f = ROWS.get(os.path.basename(folder))
    if not f:
        return None
    v = f.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def per_stage(folder):
    path = os.path.join(folder, "metricas_formacion.csv")
    if not os.path.isfile(path):
        return {}
    d = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d.setdefault(int(r["etapa"]), []).append(float(r["error"]))
    return {k: st.mean(v) for k, v in d.items()}


def complete(folder):
    """Whether the run completed its four stages.

    The summary says so for most runs, but two noiseless runs of scenario 6 were
    kept by hand and have no row in resumen_campana.csv. For those, a run that
    recorded formation samples in stage 4 is taken as complete."""

    v = value(folder, "etapas_completadas")
    if v is not None:
        return v >= 4
    return 4 in per_stage(folder)


def clean(scene):
    path = os.path.join(FINALS, "escenario_%d.json" % scene)
    with open(path, encoding="utf-8") as fh:
        return [run_paths.path(c["carpeta"]) for c in json.load(fh)["corridas"]]


def noisy(scene):
    ### Every noise run of the scene that has not been set apart (see run_paths),
    ### whatever its repetition number: since 2026-09-21 the kept runs are chosen by
    ### folder, not by number.

    return run_paths.find("*-ruido*_scene_%d" % scene)


def stage_hard(scene):
    """The stage with the largest error, decided on the noiseless runs only."""

    accum = {}
    for p in clean(scene):
        for stage, e in per_stage(p).items():
            accum.setdefault(stage, []).append(e)
    if not accum:
        return None
    return max(accum, key=lambda k: st.mean(accum[k]))


def error_of(folder, exclude=None):
    d = per_stage(folder)
    v = [e for k, e in d.items() if k != exclude]
    return st.mean(v) if v else None


def mann_whitney_p(a, b):
    """Two-sided p. Exact while the enumeration is affordable, normal beyond that."""

    from itertools import combinations

    if not a or not b:
        return None

    if len(a) + len(b) > 22:
        return _mann_whitney_normal(a, b)

    n, m = len(a), len(b)
    together = [(v, 0) for v in a] + [(v, 1) for v in b]

    def u_of(assignment):
        ga = [v for v, g in assignment if g == 0]
        gb = [v for v, g in assignment if g == 1]
        return sum(1.0 if x > y else (0.5 if x == y else 0.0) for x in ga for y in gb)

    observed = u_of(together)
    extreme = max(observed, n * m - observed)
    vals = [v for v, _ in together]
    total = extremes = 0

    for idx in combinations(range(n + m), n):
        et = [1] * (n + m)
        for i in idx:
            et[i] = 0
        u = u_of(list(zip(vals, et)))
        total += 1
        if max(u, n * m - u) >= extreme:
            extremes += 1

    return float(extremes) / total


def _mann_whitney_normal(a, b):
    """Normal approximation with tie correction, for the pooled comparisons."""

    n, m = len(a), len(b)
    together = sorted([(v, 0) for v in a] + [(v, 1) for v in b])

    ### Average ranks, so ties do not bias U ###

    ranges = [0.0] * len(together)
    i = 0
    while i < len(together):
        j = i
        while j + 1 < len(together) and together[j + 1][0] == together[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranges[k] = r
        i = j + 1

    accum_a = sum(r for r, (_, g) in zip(ranges, together) if g == 0)
    u = accum_a - n * (n + 1) / 2.0

    mean = n * m / 2.0
    ties = {}
    for v, _ in together:
        ties[v] = ties.get(v, 0) + 1
    correction = sum(t ** 3 - t for t in ties.values())
    N = n + m
    var = n * m / 12.0 * ((N + 1) - correction / float(N * (N - 1)))

    if var <= 0:
        return None

    z = (abs(u - mean) - 0.5) / math.sqrt(var)
    return math.erfc(z / math.sqrt(2.0))


def resume(xs):
    if not xs:
        return "--"
    if len(xs) == 1:
        return "%.4f (n=1)" % xs[0]
    return "%.4f +- %.4f" % (st.mean(xs), st.pstdev(xs))


def line(title, a, b):
    p = mann_whitney_p(a, b)
    change = ""
    if a and b and st.mean(a):
        change = "%+.0f %%" % (100 * (st.mean(b) / st.mean(a) - 1))
    print("   %-22s %-22s %-22s %-8s %s"
          % (title, resume(a), resume(b), "--" if p is None else "%.4f" % p, change))


def main():
    print("=" * 100)
    print("NOISE CAMPAIGN  |  three test scenarios, five runs per side")
    print("=" * 100)

    hard = {e: stage_hard(e) for e in SCENES}
    print("\nHardest stage of each scenario, decided on the noiseless runs alone:")
    for e in SCENES:
        print("   test scenario %d -> stage %s" % (e, hard[e]))

    all_a, all_b, without_a, without_b, with_a, with_b, fall_a, fall_b = [], [], [], [], [], [], [], []
    incomplete_a = incomplete_b = 0
    total_a = total_b = 0

    for e in SCENES:
        group_a, group_b = clean(e), noisy(e)

        ### A run that did not complete the mission is a result of its own, counted
        ### below, but its error is not comparable with that of a full mission.

        group_a_done = [p for p in group_a if complete(p)]
        group_b_done = [p for p in group_b if complete(p)]

        ta = [x for x in (error_of(p) for p in group_a_done) if x is not None]
        tb = [x for x in (error_of(p) for p in group_b_done) if x is not None]
        sa = [x for x in (error_of(p, hard[e]) for p in group_a_done) if x is not None]
        sb = [x for x in (error_of(p, hard[e]) for p in group_b_done) if x is not None]
        ca = [x for x in (value(p, "contactos_robot") for p in group_a) if x is not None]
        cb = [x for x in (value(p, "contactos_robot") for p in group_b) if x is not None]
        fa = [x for x in (value(p, "llegadas_fallidas") for p in group_a) if x is not None]
        fb = [x for x in (value(p, "llegadas_fallidas") for p in group_b) if x is not None]

        incomplete_a += sum(1 for p in group_a if not complete(p))
        incomplete_b += sum(1 for p in group_b if not complete(p))
        total_a += len(group_a)
        total_b += len(group_b)

        print("\nTest scenario %d" % e)
        print("   %-22s %-22s %-22s %-8s %s"
              % ("metric", "noiseless", "with noise", "p", "change"))
        line("formation error", ta, tb)
        line("  without stage %d" % hard[e], sa, sb)
        line("robot contacts", ca, cb)
        line("failed arrivals", fa, fb)

        all_a += ta; all_b += tb
        without_a += sa; without_b += sb
        with_a += ca; with_b += cb
        fall_a += fa; fall_b += fb

    print("\n" + "=" * 100)
    print("ALL THREE SCENARIOS")
    print("   %-22s %-22s %-22s %-8s %s" % ("metric", "noiseless", "with noise", "p", "change"))
    line("formation error", all_a, all_b)
    line("  without hard stage", without_a, without_b)
    line("robot contacts", with_a, with_b)
    line("failed arrivals", fall_a, fall_b)
    print("   %-22s %-22s %-22s" % ("runs not completed",
                                    "%d of %d" % (incomplete_a, total_a),
                                    "%d of %d" % (incomplete_b, total_b)))
    print()


if __name__ == "__main__":
    main()
