"""
@file analyze_adaptability.py
@brief Per stage report of the adaptability runs: incorporation and leader failure.

The adaptability run of the article carries both scenarios, as the second subsumes
the first: a free agent joins the swarm in stage 1 and the leader fails halfway
through stage 2. The campaign summary in resumen_campana.csv averages over the
whole run, so it cannot separate them; this reads the per run records instead
(eventos.csv, metricas_formacion.csv, llegadas.csv and contactos.csv) and reports
each stage on its own, together with the figures the results section quotes.

Usage:
    python analyze_adaptability.py                       # every -n4 run
    python analyze_adaptability.py run_records/20260917_..._scene_1 ...

@author Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
@author EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import glob
import io
import json
import os
import statistics
import sys

import run_paths

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_records")


def rows(folder, name):
    """Rows of one of the csv records of a run, empty when the file is missing."""

    path = os.path.join(folder, name)

    if not os.path.exists(path):
        return []

    with io.open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def events(folder, tipo, stage=None):
    """Events of one type, with their detail already read back from json."""

    output = []

    for row in rows(folder, "eventos.csv"):

        if row["tipo"] != tipo:
            continue

        if stage is not None and int(row["etapa"]) != stage:
            continue

        detail = json.loads(row["detalle"]) if row["detalle"].startswith("{") else {}
        detail["t_s"] = float(row["t_s"])
        detail["etapa"] = int(row["etapa"])
        detail["paso_registro"] = row["paso"]
        output.append(detail)

    return output


def samples_formation(folder, stage):
    """Formation samples of a stage, in order and tagged with the route they belong to.

    A stage that loses its leader is driven in two parts: the route planned at the
    start and the one the new leader plans from where it stands. The second part
    counts its waypoints from one again, so the step number alone does not order
    the stage, and every sample carries the index of its route as well.
    """

    samples = []
    path = 0
    previous = 0

    for row in rows(folder, "metricas_formacion.csv"):

        if int(row["etapa"]) != stage or row["fase"] != "formacion":
            continue

        step = int(row["paso"])

        if step < previous:
            path = path + 1

        previous = step

        samples.append({"path": path, "paso": step,
                         "error": float(row["error"]),
                         "en_tolerancia": int(row["en_tolerancia"])})

    return samples


def summary_formation(samples):
    """Mean error, worst error and cohesion over a set of samples."""

    if not samples:
        return None

    errors = [m["error"] for m in samples]

    return {"samples": len(errors),
            "mean": statistics.fmean(errors),
            "max": max(errors),
            "cohesion": 100.0 * sum(m["en_tolerancia"] for m in samples) / len(errors)}


def formation(folder, stage):
    """Formation figures over the whole stage."""

    return summary_formation(samples_formation(folder, stage))


def line_formation(title, measure):
    """One line of formation figures, or a note when the stage has no samples."""

    if measure is None:
        return "   %-34s no samples" % title

    return ("   %-34s mean %.4f m, max %.4f m, cohesion %.1f %% (%d samples)"
            % (title, measure["mean"], measure["max"], measure["cohesion"], measure["samples"]))


def report(folder):
    """Prints the report of one run and returns its figures for the summary."""

    name = os.path.basename(folder)

    print("=" * 96)
    print(name)
    print("=" * 96)

    summary = {}
    path_summary = os.path.join(folder, "resumen.json")

    if os.path.exists(path_summary):
        summary = json.load(io.open(path_summary, encoding="utf-8"))

    config = json.load(io.open(os.path.join(folder, "configuracion.json"),
                                      encoding="utf-8"))

    ### The runs published with the article recorded this constant under its
    ### Spanish name, so both spellings are accepted ###

    constants = config["constantes"]["Swarm_controller_coppeliasim"]
    order = constants.get("NAMES_ROBOTS") or constants["NOMBRES_ROBOTS"]

    per_stage = summary.get("por_etapa_y_fase", {})
    stages = sorted({int(row["etapa"]) for row in rows(folder, "metricas_formacion.csv")})

    data = {"carpeta": name}

    ### A robot that failed stays out of the swarm for the rest of the run ###

    fallen = set()

    for stage in stages:

        fallen.update(event.get("robot") for event in events(folder, "fallo_lider", stage))

        print()
        print("STAGE %d" % stage)

        ### Incorporation of the free agent ###

        for event in events(folder, "incorporacion", stage):
            print("   incorporation: %s joins at step %s, %.2f m from the nearest member "
                  "in sight, %.0f s into the run"
                  % (event.get("robot"), event.get("paso"), event.get("distancia_m", 0.0),
                     event["t_s"]))
            data["paso_incorporacion"] = event.get("paso")
            data["distancia_incorporacion"] = event.get("distancia_m")

        for event in events(folder, "incorporacion_en_formacion", stage):
            print("   incorporation: it holds its slot at step %s, %.1f s after joining, "
                  "link error %.3f m"
                  % (event.get("paso"), event.get("segundos", 0.0), event.get("error_m", 0.0)))
            data["segundos_hasta_tolerancia"] = event.get("segundos")

        for event in events(folder, "incorporacion_no_lograda", stage):
            print("   incorporation: %s did not join in motion; the inspection gathered it"
                  % event.get("robot"))
            data["incorporacion_en_marcha"] = False

        ### Leader failure ###

        failures = events(folder, "fallo_lider", stage)
        detections = events(folder, "fallo_lider_detectado", stage)
        replanes = events(folder, "replanificacion_lider", stage)

        for event in failures:
            print("   failure: the wheels of %s are cut at step %s, at (%.2f, %.2f)"
                  % (event.get("robot"), event.get("paso"),
                     event.get("posicion", [0, 0])[0], event.get("posicion", [0, 0])[1]))
            data["paso_fallo"] = event.get("paso")

        for event in detections:
            print("   failure: detected after %s waypoints without progress, %.1f s later; "
                  "%s takes the lead"
                  % (event.get("pasos"), event.get("segundos", 0.0), event.get("nuevo_lider")))
            data["segundos_deteccion"] = event.get("segundos")
            data["pasos_deteccion"] = event.get("pasos")
            data["nuevo_lider"] = event.get("nuevo_lider")

        for event in replanes:
            print("   failure: %s planned the rest of the stage from (%.2f, %.2f), %s waypoints"
                  % (event.get("robot"), event.get("desde", [0, 0])[0],
                     event.get("desde", [0, 0])[1], event.get("puntos")))
            data["puntos_replanificacion"] = event.get("puntos")

        ### Formation error: whole stage, and split at the failure when there is one ###

        print(line_formation("formation, whole stage", formation(folder, stage)))

        if failures:

            ### The failure happens on the first route of the stage; everything the
            ### new leader plans afterwards belongs to the recovery.

            step_failure = int(failures[0].get("paso", 0))
            samples = samples_formation(folder, stage)

            before = [m for m in samples if m["path"] == 0 and m["paso"] < step_failure]
            past = [m for m in samples if m["path"] > 0 or m["paso"] >= step_failure]

            print(line_formation("formation, before the failure", summary_formation(before)))
            print(line_formation("formation, after the failure", summary_formation(past)))

            after = summary_formation(past)

            if after:
                data["error_medio_tras_fallo"] = after["mean"]
                data["cohesion_tras_fallo"] = after["cohesion"]

        ### Inspection: who arrived, and the machines nobody went to ###

        arrivals = [f for f in rows(folder, "llegadas.csv")
                    if int(f["etapa"]) == stage and f["fase"] == "inspeccion"]

        losses = events(folder, "inspeccion_perdida", stage)
        reassigned = events(folder, "inspeccion_reasignada", stage)

        ### Machines of the room and robots that inspect none of them. Each room of
        ### this scenario has one machine per robot of the closed campaigns, so with a
        ### fourth robot the tail of the chain has none (Scenery puts its waiting point
        ### first), unless it takes over the machine of a robot that failed.

        without_machine = {order[0]} if len(order) > 3 else set()
        without_machine.update(fallen)

        for event in reassigned:
            without_machine.discard(event.get("robot"))

        if arrivals:

            machines = len(arrivals) - (1 if len(order) > 3 else 0)

            arrived = sum(1 for f in arrivals
                           if f["llego"] == "True" and f["robot"] not in without_machine)

            print("   inspection: %d of %d machines inspected%s%s"
                  % (arrived, machines,
                     "".join(", %s took over the machine of %s" % (e.get("robot"), e.get("de"))
                             for e in reassigned),
                     ", machine of %s left behind" % ", ".join(e.get("robot", "") for e in losses)
                     if losses else ""))

            data["llegadas"] = "%d/%d" % (arrived, machines)
            data["inspecciones_perdidas"] = len(losses)

        ### Contacts and duration of the stage ###

        contacts = [f for f in rows(folder, "contactos.csv") if int(f["etapa"]) == stage]

        duration = sum(phase.get("duracion_s", 0.0) or 0.0 for phase in per_stage
                       if phase.get("etapa") == stage)

        print("   stage: %.1f s, %d contact(s)%s"
              % (duration, len(contacts),
                 ", %.1f s in contact" % sum(float(f["duracion_s"]) for f in contacts)
                 if contacts else ""))

        data["duracion_etapa_%d" % stage] = duration
        data["contactos_etapa_%d" % stage] = len(contacts)

    print()

    return data


def main(arguments):

    folders = arguments or run_paths.find("*-n4*")

    if not folders:
        print("No adaptability runs found in %s" % ROOT)
        return 1

    rows_summary = [report(folder) for folder in folders if os.path.isdir(folder)]

    ### One line per run, so a campaign can be read at a glance ###

    print("=" * 96)
    print("SUMMARY  (%d run(s))" % len(rows_summary))
    print("=" * 96)

    header = ("%-14s %8s %9s %10s %9s %9s %9s %8s"
                % ("run", "joins", "to slot", "failure", "detect", "cohesion", "arrivals", "lost"))
    print(header)
    print("-" * len(header))

    for row in rows_summary:

        print("%-14s %8s %9s %10s %9s %9s %9s %8s"
              % (row["carpeta"].split("rep")[-1].split("_scene")[0][:14],
                 row.get("paso_incorporacion", "-"),
                 "%.0f s" % row["segundos_hasta_tolerancia"]
                 if row.get("segundos_hasta_tolerancia") is not None else "-",
                 "step %s" % row.get("paso_fallo", "-"),
                 "%.1f s" % row["segundos_deteccion"]
                 if row.get("segundos_deteccion") is not None else "-",
                 "%.1f %%" % row["cohesion_tras_fallo"]
                 if row.get("cohesion_tras_fallo") is not None else "-",
                 row.get("llegadas", "-"),
                 row.get("inspecciones_perdidas", "-")))

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
