# -*- coding: utf-8 -*-
"""
Every figure of the noiseless results of the article (Section III, outcomes from
simulation experiments), from the runs listed in final_results/escenario_N.json.

Follower error: measured position against the position the active formation
prescribes, p_{k+1} - delta_k, on the measured positions of both robots, one sample
per formation step (the last pose logged in the step). Leader error: measured
position against the waypoint it is driving to. Nothing here depends on wall-clock
time except the convergence in seconds.

    python paper_results_noiseless.py
"""

from __future__ import print_function

import ast
import collections
import csv
import io
import json
import math
import os
import statistics as st
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FOLDER)
sys.path.insert(0, os.path.join(FOLDER, "Libraries"))

import run_paths                                   # noqa: E402
from Formation_Metrics import offsets_formation        # noqa: E402

STRING = ["EVA_0", "EVA_0#0", "EVA_0#1"]                # tail, middle, leader
LABEL = {0: "Follower 2", 1: "Follower 1"}
SCENES = [(1, "Test scenario 1"), (9, "Test scenario 2"), (6, "Test scenario 3")]
THRESHOLD_LARGE_M = 0.5
STILL_M = 0.02                                         # a follower that moved less than this in a step


def runs(scene):
    with io.open(os.path.join(FOLDER, "final_results", "escenario_%d.json" % scene), encoding="utf-8") as fh:
        return [run_paths.path(c["carpeta"]) for c in json.load(fh)["corridas"]]


def metrics(c):
    """(stage, step) -> (formation, signal, both links in tolerance) and the per-stage mean error."""

    per_step, info, err = collections.defaultdict(list), {}, collections.defaultdict(list)
    with io.open(os.path.join(c, "metricas_formacion.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["fase"] != "formacion":
                continue
            k = (int(r["etapa"]), int(r["paso"]))
            per_step[k].append(int(r["en_tolerancia"]))
            err[k[0]].append(float(r["error"]))
            info.setdefault(k, (r["formacion"], ast.literal_eval(r["signal"])))
    steps = {k: (info[k][0], info[k][1], all(v == 1 for v in vs)) for k, vs in per_step.items()}
    return steps, {e: st.mean(v) for e, v in err.items()}


def poses(c):
    """(stage, step) -> robot -> (x, y, x_goal, y_goal), last sample of the step, and step start time."""

    u, t0 = collections.defaultdict(dict), {}
    with io.open(os.path.join(c, "trayectorias.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["fase"] != "formacion":
                continue
            k = (int(r["etapa"]), int(r["paso"]))
            u[k][r["robot"]] = (float(r["x"]), float(r["y"]), float(r["x_meta"]), float(r["y_meta"]))
            t0.setdefault(k, float(r["t_s"]))
    return u, t0


def regroupings(c):
    """stage -> (all robots reached their slot, largest residual distance, arrived, assignments)."""

    output = {}
    with io.open(os.path.join(c, "llegadas.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["fase"] != "reagrupamiento":
                continue
            e = int(r["etapa"])
            ok, dist, n_ok, n = output.get(e, (True, 0.0, 0, 0))
            has_arrived = r["llego"] == "True"
            output[e] = (ok and has_arrived, max(dist, float(r["distancia_final_m"])), n_ok + has_arrived, n + 1)
    return output


def analyze(c):
    steps, err_stage = metrics(c)
    u, t0 = poses(c)
    res = {"f": {0: [], 1: []}, "lider": [], "norma": [], "norma_etapa": collections.defaultdict(list),
           "conv": [], "quieto": [0, 0], "err_stage": err_stage, "reag": regroupings(c)}

    convergence = {}
    for (e, p), (_, _, ok) in sorted(steps.items()):
        if ok and e not in convergence:
            convergence[e] = p

    previous = {}
    for e in sorted({k[0] for k in u}):
        items = sorted(p for (ee, p) in u if ee == e)
        if e in convergence:
            res["conv"].append((convergence[e] - items[0], t0.get((e, convergence[e]), 0) - t0.get((e, items[0]), 0)))
        for p in items:
            k = (e, p)
            if k not in steps or any(n not in u[k] for n in STRING):
                continue
            formation, signal, _ = steps[k]
            ox, oy = offsets_formation(formation, 3, signal)
            P = [u[k][n] for n in STRING]
            for j in (0, 1):
                ex = P[j][0] - (P[j + 1][0] - ox[j])
                ey = P[j][1] - (P[j + 1][1] - oy[j])
                res["f"][j].append((ex, ey))
                res["norma"].append(math.hypot(ex, ey))
                res["norma_etapa"][e].append(math.hypot(ex, ey))
            res["lider"].append((P[2][0] - P[2][2], P[2][1] - P[2][3]))

            ### A follower that stays put while the leader advances ###
            if e in previous:
                A = previous[e]
                leader_advance = math.hypot(P[2][0] - A[2][0], P[2][1] - A[2][1]) > STILL_M
                for j in (0, 1):
                    res["quieto"][1] += 1
                    if leader_advance and math.hypot(P[j][0] - A[j][0], P[j][1] - A[j][1]) < STILL_M:
                        res["quieto"][0] += 1
            previous[e] = P
    return res


def mse(v):
    return (sum(a * a for a, _ in v) / len(v), sum(b * b for _, b in v) / len(v))


def ms(xs, fmt="%.4f"):
    return (fmt + " +- " + fmt) % (st.mean(xs), st.stdev(xs))


stages_complete, stages_incomplete, pairs_r = [], [], []

for scene, title in SCENES:
    R = [analyze(c) for c in runs(scene)]
    print("=" * 96)
    print("%s (scene %d), %d runs" % (title, scene, len(R)))

    print("   MSE per axis (m2), mean +- sd over runs, and the largest error of the campaign (m)")
    for j in (1, 0):
        mx = [mse(r["f"][j])[0] for r in R]
        my = [mse(r["f"][j])[1] for r in R]
        print("      %-11s x %s   y %s   max|x| %.3f  max|y| %.3f"
              % (LABEL[j], ms(mx), ms(my), max(abs(a) for r in R for a, _ in r["f"][j]),
                 max(abs(b) for r in R for _, b in r["f"][j])))
    lx = [mse(r["lider"])[0] for r in R]
    ly = [mse(r["lider"])[1] for r in R]
    print("      %-11s x %s   y %s   max|x| %.3f  max|y| %.3f"
          % ("Leader", ms(lx), ms(ly), max(abs(a) for r in R for a, _ in r["lider"]),
             max(abs(b) for r in R for _, b in r["lider"])))

    norms = [x for r in R for x in r["norma"]]
    print("   follower samples above %.1f m: %.1f %%" % (THRESHOLD_LARGE_M, 100.0 * sum(x > THRESHOLD_LARGE_M for x in norms) / len(norms)))
    per_stage = collections.defaultdict(list)
    for r in R:
        for e, v in r["norma_etapa"].items():
            per_stage[e].extend(v)
    print("      per stage: %s" % "  ".join("st%d %.0f %%" % (e, 100.0 * sum(x > THRESHOLD_LARGE_M for x in v) / len(v))
                                          for e, v in sorted(per_stage.items())))

    steps = [p for r in R for p, _ in r["conv"]]
    segs = [s for r in R for _, s in r["conv"] if s > 0]
    print("   convergence after a change: %.1f +- %.1f steps, %.0f +- %.0f s (n=%d)"
          % (st.mean(steps), st.stdev(steps), st.mean(segs), st.stdev(segs), len(steps)))

    q = [sum(r["quieto"][0] for r in R), sum(r["quieto"][1] for r in R)]
    print("   follower stationary while the leader advances: %.1f %% of follower-steps" % (100.0 * q[0] / q[1]))

    arrived = sum(v[2] for r in R for v in r["reag"].values())
    assigned = sum(v[3] for r in R for v in r["reag"].values())
    print("   regrouping assignments completed: %.1f %% (%d of %d)" % (100.0 * arrived / assigned, arrived, assigned))

    comp, inc = [], []
    for r in R:
        for e, err in r["err_stage"].items():
            if e == 1 or r["reag"].get(e, (True,))[0]:
                comp.append(err)
            else:
                inc.append(err)
            if e in r["reag"]:
                pairs_r.append((r["reag"][e][1], err))
    stages_complete += comp
    stages_incomplete += inc
    print("   stages from a complete regrouping: %d, mean error %.4f m | incomplete: %d, %.4f m"
          % (len(comp), st.mean(comp), len(inc), st.mean(inc) if inc else float("nan")))

print("=" * 96)
print("WHOLE CAMPAIGN: %d stages complete %.4f m, %d incomplete %.4f m"
      % (len(stages_complete), st.mean(stages_complete), len(stages_incomplete), st.mean(stages_incomplete)))
xs, ys = [a for a, _ in pairs_r], [b for _, b in pairs_r]
print("Pearson r between residual regrouping distance and the error of the stage: %.3f over %d stages"
      % (st.correlation(xs, ys), len(pairs_r)))
