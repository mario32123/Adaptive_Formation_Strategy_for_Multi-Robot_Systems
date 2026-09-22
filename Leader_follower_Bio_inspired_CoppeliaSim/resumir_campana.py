"""
@file resumir_campana.py
@brief Table per variant from resultados_corridas/resumen_campana.csv.

Every run of main_coppeliasim.py appends one row to resumen_campana.csv (see
Libraries/Registro_Corrida.py). This groups the rows by variant, scene and stage
count and reports, for each group, how many runs there are and the mean and
standard deviation of the figures the results section uses. Contacts are also
given as a total, and clearances as the worst run, because for safety the worst
case matters more than the average.

Runs that did not complete every stage are left out of the table and counted
apart, so a crash can never lower an average.

Usage:
    python resumir_campana.py
    python resumir_campana.py resultados_corridas/resumen_campana.csv

Writes resultados_corridas/tabla_variantes.csv next to the input.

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

ENTRADA = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "resultados_corridas", "resumen_campana.csv")

### Figures reported as mean and standard deviation ###

MEDIAS = [
    "duracion_total_s", "duracion_formacion_s", "duracion_reagrupamiento_s", "duracion_inspeccion_s",
    "error_formacion_medio_m", "error_formacion_max_m", "error_formacion_rms_m", "cohesion_pct",
    "contactos_total", "tiempo_en_contacto_s",
    "holgura_min_obstaculo_m", "holgura_min_robots_m", "holgura_ir_min_m",
    "llegadas_fallidas", "distancia_final_max_m", "rondas_extra",
    "cambios_formacion", "retenciones",
]

### Figures where the worst run is reported as well ###

TOTALES = ["contactos_total", "contactos_obstaculo", "contactos_robot", "llegadas_fallidas"]
PEORES = ["holgura_min_obstaculo_m", "holgura_min_robots_m", "solape_maximo_m"]


def numero(texto):
    try:
        return float(texto)
    except (TypeError, ValueError):
        return None


def media_desviacion(valores):
    valores = [v for v in valores if v is not None]
    if not valores:
        return None, None
    media = sum(valores) / len(valores)
    if len(valores) < 2:
        return media, 0.0
    return media, math.sqrt(sum((v - media) ** 2 for v in valores) / (len(valores) - 1))


if __name__ == "__main__":

    entrada = sys.argv[1] if len(sys.argv) > 1 else ENTRADA

    if not os.path.isfile(entrada):
        raise SystemExit("%s does not exist: no run has finished yet." % entrada)

    with open(entrada, encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))

    grupos = defaultdict(list)
    incompletas = defaultdict(int)

    for f in filas:

        clave = (f["variante"], f["escena"], f["etapas_pedidas"])

        if f["etapas_completadas"] != f["etapas_pedidas"]:
            incompletas[clave] += 1
            continue

        grupos[clave].append(f)

    salida = []

    for clave in sorted(set(grupos) | set(incompletas)):

        corridas = grupos.get(clave, [])
        variante, escena, etapas = clave

        linea = {"variante": variante, "escena": escena, "etapas": etapas,
                 "corridas": len(corridas), "incompletas": incompletas.get(clave, 0)}

        for campo in MEDIAS:
            m, s = media_desviacion([numero(f.get(campo)) for f in corridas])
            linea[campo + "_media"] = None if m is None else round(m, 4)
            linea[campo + "_desv"] = None if s is None else round(s, 4)

        for campo in TOTALES:
            valores = [numero(f.get(campo)) for f in corridas]
            linea[campo + "_suma"] = sum(v for v in valores if v is not None)

        for campo in PEORES:
            valores = [numero(f.get(campo)) for f in corridas if numero(f.get(campo)) is not None]
            if not valores:
                linea[campo + "_peor"] = None
            elif campo == "solape_maximo_m":
                linea[campo + "_peor"] = max(valores)
            else:
                linea[campo + "_peor"] = min(valores)

        salida.append(linea)

    ### Console view: the figures that go into the tables ###

    print("=" * 100)
    print("CAMPAIGN  (%s, %d runs)" % (entrada, len(filas)))
    print("=" * 100)

    for l in salida:

        print()
        print("%s | %s | %s stages | %d complete runs, %d incomplete"
              % (l["variante"], l["escena"], l["etapas"], l["corridas"], l["incompletas"]))

        if not l["corridas"]:
            continue

        def ms(campo, formato="%.3f"):
            m, s = l[campo + "_media"], l[campo + "_desv"]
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

    destino = os.path.join(os.path.dirname(entrada), "tabla_variantes.csv")

    if salida:
        with open(destino, "w", newline="", encoding="utf-8") as fh:
            escritor = csv.DictWriter(fh, fieldnames=list(salida[0].keys()))
            escritor.writeheader()
            escritor.writerows(salida)

        print()
        print("written", destino)
