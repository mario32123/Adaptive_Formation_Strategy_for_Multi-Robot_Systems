"""
@file summarize_campaign.py
@brief Table per variant from run_records/resumen_campana.csv.

Every run of main_coppeliasim.py appends one row to resumen_campana.csv (see
Libraries/Run_Record.py). This groups the rows by variant, scene and stage
count and reports, for each group, how many runs there are and the mean and
standard deviation of the figures the results section uses. Contacts are also
given as a total, and clearances as the worst run, because for safety the worst
case matters more than the average.

Runs that did not complete every stage are left out of the table and counted
apart, so a crash can never lower an average.

Usage:
    python summarize_campaign.py
    python summarize_campaign.py run_records/resumen_campana.csv

Writes run_records/tabla_variantes.csv next to the input.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import math
import os
import sys
from collections import defaultdict


### Anchored to this file, like the output folders of main_coppeliasim.py ###

ENTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "run_records", "resumen_campana.csv")

### Figures reported as mean and standard deviation ###

MEANS = [
    "duracion_total_s", "duracion_formacion_s", "duracion_reagrupamiento_s", "duracion_inspeccion_s",
    "error_formacion_medio_m", "error_formacion_max_m", "error_formacion_rms_m", "cohesion_pct",
    "contactos_total", "tiempo_en_contacto_s",
    "holgura_min_obstaculo_m", "holgura_min_robots_m", "holgura_ir_min_m",
    "llegadas_fallidas", "distancia_final_max_m", "rondas_extra",
    "cambios_formacion", "retenciones",
]

### Figures where the worst run is reported as well ###

TOTALS = ["contactos_total", "contactos_obstaculo", "contactos_robot", "llegadas_fallidas"]
WORST = ["holgura_min_obstaculo_m", "holgura_min_robots_m", "solape_maximo_m"]


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def mean_deviation(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


if __name__ == "__main__":

    entry = sys.argv[1] if len(sys.argv) > 1 else ENTRY

    if not os.path.isfile(entry):
        raise SystemExit("%s does not exist: no run has finished yet." % entry)

    with open(entry, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    groups = defaultdict(list)
    incomplete = defaultdict(int)

    for f in rows:

        key = (f["variante"], f["escena"], f["etapas_pedidas"])

        if f["etapas_completadas"] != f["etapas_pedidas"]:
            incomplete[key] += 1
            continue

        groups[key].append(f)

    output = []

    for key in sorted(set(groups) | set(incomplete)):

        runs = groups.get(key, [])
        variant, scene, stages = key

        line = {"variante": variant, "escena": scene, "etapas": stages,
                 "corridas": len(runs), "incompletas": incomplete.get(key, 0)}

        for field in MEANS:
            m, s = mean_deviation([number(f.get(field)) for f in runs])
            line[field + "_media"] = None if m is None else round(m, 4)
            line[field + "_desv"] = None if s is None else round(s, 4)

        for field in TOTALS:
            values = [number(f.get(field)) for f in runs]
            line[field + "_suma"] = sum(v for v in values if v is not None)

        for field in WORST:
            values = [number(f.get(field)) for f in runs if number(f.get(field)) is not None]
            if not values:
                line[field + "_peor"] = None
            elif field == "solape_maximo_m":
                line[field + "_peor"] = max(values)
            else:
                line[field + "_peor"] = min(values)

        output.append(line)

    ### Console view: the figures that go into the tables ###

    print("=" * 100)
    print("CAMPAIGN  (%s, %d runs)" % (entry, len(rows)))
    print("=" * 100)

    for l in output:

        print()
        print("%s | %s | %s stages | %d complete runs, %d incomplete"
              % (l["variante"], l["escena"], l["etapas"], l["corridas"], l["incompletas"]))

        if not l["corridas"]:
            continue

        def ms(field, formato="%.3f"):
            m, s = l[field + "_media"], l[field + "_desv"]
            return "-" if m is None else (formato + " +- " + formato) % (m, s)

        print("   total duration          %s s" % ms("duracion_total_s", "%.0f"))
        print("   formation error         %s m   (max %s m)" % (ms("error_formacion_medio_m"), ms("error_formacion_max_m")))
        print("   cohesion                %s %%" % ms("cohesion_pct", "%.1f"))
        print("   contacts                %s per run, %d in total (obstacle %d, robots %d)"
              % (ms("contactos_total", "%.2f"), l["contactos_total_suma"],
                 l["contactos_obstaculo_suma"], l["contactos_robot_suma"]))
        print("   min obstacle clearance  %s m   (worst run %s m)"
              % (ms("holgura_min_obstaculo_m"), l["holgura_min_obstaculo_m_peor"]))
        print("   min robot clearance     %s m   (worst run %s m)"
              % (ms("holgura_min_robots_m"), l["holgura_min_robots_m_peor"]))
        print("   failed arrivals         %s per run, %d in total"
              % (ms("llegadas_fallidas", "%.2f"), l["llegadas_fallidas_suma"]))

    destination = os.path.join(os.path.dirname(entry), "tabla_variantes.csv")

    if output:
        with open(destination, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(output[0].keys()))
            writer.writeheader()
            writer.writerows(output)

        print()
        print("written", destination)
