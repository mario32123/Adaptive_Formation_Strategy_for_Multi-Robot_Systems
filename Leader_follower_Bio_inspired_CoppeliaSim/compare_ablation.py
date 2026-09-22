"""
@file compare_ablation.py
@brief Selector ablation. The swarm that chooses its formation against the one that holds
       the n-gon everywhere.

The adaptive runs are the closed campaign, taken from final_results/escenario_N.json,
and the fixed n-gon runs are the folders whose tag carries -fija-ngone, the tag the published runs use,. Every figure comes
from resumen_campana.csv, except the runs that were stopped by hand, which carry a
NO_COMPLETADA.txt in their folder and are counted as missions that did not finish.

Runs in which the path planner returned a waypoint outside the arena are flagged. In those
the robots were driven towards an impossible goal, so part of their contacts and of their
formation error belongs to that defect and not to the fixed formation.

Usage:
    python compare_ablation.py

@author Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
@author EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import glob
import io
import json
import os
import statistics

import run_paths

FOLDER = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(FOLDER, "run_records")
SUMMARY = os.path.join(RESULTS, "resumen_campana.csv")
FINALS = os.path.join(FOLDER, "final_results")

SCENES = [(1, "Test 1"), (9, "Test 2"), (6, "Test 3")]

### A waypoint this far out cannot belong to a 10 by 10 m arena ###

LIMIT_ARENA_M = 11.0


def rows_summary():
    with io.open(SUMMARY, encoding="utf-8", newline="") as file:
        return {f["carpeta"]: f for f in csv.DictReader(file)}


def number(row, key):
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def goal_outside_the_arena(folder):
    """True when the planner handed a robot a waypoint outside the arena."""

    path = os.path.join(run_paths.path(folder), "trayectorias.csv")

    if not os.path.exists(path):
        return False

    with io.open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if (abs(float(row["x_meta"])) > LIMIT_ARENA_M
                    or abs(float(row["y_meta"])) > LIMIT_ARENA_M):
                return True

    return False


def runs_adaptive(scene):
    """The runs of the closed campaign, with their figures as fixed in final_results.

    Those files carry the figures of every run, which is what the article reports. Two runs
    of scene 6 were launched by hand and never wrote a row in resumen_campana.csv, so the
    json is the only complete source.
    """

    path = os.path.join(FINALS, "escenario_%d.json" % scene)

    if not os.path.exists(path):
        return []

    return json.load(io.open(path, encoding="utf-8"))["corridas"]


def runs_fixed(scene):
    pattern = "*fija-ngone-et4-rep?_scene_%d" % scene
    return [os.path.basename(p) for p in run_paths.find(pattern)]


def describe(name, folders, summary):
    """Figures of one set of runs, and the rows that could not be measured."""

    data = {"corridas": len(folders), "completas": 0, "sin_resumen": [], "suspicious": [],
             "etapas": [], "contactos": [], "t_contacto": [], "llegadas": [], "llegadas_total": [],
             "duration": [], "error": [], "cohesion": [], "holgura": []}

    for entry in folders:

        folder = entry["carpeta"] if isinstance(entry, dict) else entry

        if goal_outside_the_arena(folder):
            data["suspicious"].append(folder)

        row = entry if isinstance(entry, dict) else summary.get(folder)

        if row is None:
            data["sin_resumen"].append(folder)
            continue

        stages = number(row, "etapas_completadas") or 0
        data["etapas"].append(stages)

        if stages >= 4:
            data["completas"] += 1

        for key, destination in (("contactos_robot", "contactos"),
                               ("tiempo_en_contacto_s", "t_contacto"),
                               ("llegadas_fallidas", "llegadas"),
                               ("llegadas_total", "llegadas_total"),
                               ("duracion_total_s", "duration"),
                               ("error_formacion_medio_m", "error"),
                               ("cohesion_pct", "cohesion"),
                               ("holgura_min_obstaculo_m", "holgura")):

            value = number(row, key)

            if value is not None:
                data[destination].append(value)

    return name, data


def summary_text(data, key, formato="%.3f"):
    v = data[key]
    if not v:
        return "--"
    if len(v) == 1:
        return formato % v[0]
    return (formato + " +- " + formato) % (statistics.fmean(v), statistics.stdev(v))


def main():

    summary = rows_summary()

    print("=" * 96)
    print("SELECTOR ABLATION  |  adaptive formation against a fixed n-gon")
    print("=" * 96)

    suspicious = []

    for scene, label in SCENES:

        collections = [describe("adaptive", runs_adaptive(scene), summary),
                     describe("fixed n-gon", runs_fixed(scene), summary)]

        print()
        print("%s (scene %d)" % (label, scene))
        print("  %-12s %7s %9s %9s %11s %12s %10s %9s"
              % ("variant", "runs", "complete", "contacts", "in contact", "failed arr.",
                 "error m", "cohesion"))

        for name, data in collections:

            suspicious.extend(data["suspicious"])

            print("  %-12s %7d %9s %9s %11s %12s %10s %9s"
                  % (name, data["corridas"],
                     "%d/%d" % (data["completas"], data["corridas"]),
                     summary_text(data, "contactos", "%.1f"),
                     summary_text(data, "t_contacto", "%.0f"),
                     summary_text(data, "llegadas", "%.1f"),
                     summary_text(data, "error", "%.3f"),
                     summary_text(data, "cohesion", "%.1f")))

            for folder in data["sin_resumen"]:
                note = os.path.join(run_paths.path(folder), "NO_COMPLETADA.txt")
                print("      %s has no summary%s" % (folder.split("rep")[-1],
                                                     " (stopped by hand)" if os.path.exists(note) else ""))

    print()
    print("Runs whose planner produced a waypoint outside the arena, to be read with care")

    for folder in sorted(set(suspicious)):
        print("  %s" % folder.split("-et4-")[-1])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
