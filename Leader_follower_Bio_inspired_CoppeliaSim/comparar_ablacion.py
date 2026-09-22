"""
@file comparar_ablacion.py
@brief Selector ablation. The swarm that chooses its formation against the one that holds
       the n-gon everywhere.

The adaptive runs are the closed campaign, taken from resultados_finales/escenario_N.json,
and the fixed n-gon runs are the folders whose tag carries -fija-ngone. Every figure comes
from resumen_campana.csv, except the runs that were stopped by hand, which carry a
NO_COMPLETADA.txt in their folder and are counted as missions that did not finish.

Runs in which the path planner returned a waypoint outside the arena are flagged. In those
the robots were driven towards an impossible goal, so part of their contacts and of their
formation error belongs to that defect and not to the fixed formation.

Usage:
    python comparar_ablacion.py

@author Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
@author EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import glob
import io
import json
import os
import statistics

import rutas_corridas

CARPETA = os.path.dirname(os.path.abspath(__file__))
RESULTADOS = os.path.join(CARPETA, "resultados_corridas")
RESUMEN = os.path.join(RESULTADOS, "resumen_campana.csv")
FINALES = os.path.join(CARPETA, "resultados_finales")

ESCENAS = [(1, "Test 1"), (9, "Test 2"), (6, "Test 3")]

### A waypoint this far out cannot belong to a 10 by 10 m arena ###

LIMITE_ARENA_M = 11.0


def filas_resumen():
    with io.open(RESUMEN, encoding="utf-8", newline="") as archivo:
        return {f["carpeta"]: f for f in csv.DictReader(archivo)}


def numero(fila, clave):
    valor = fila.get(clave, "")
    try:
        return float(valor)
    except (TypeError, ValueError):
        return None


def meta_fuera_de_la_arena(carpeta):
    """True when the planner handed a robot a waypoint outside the arena."""

    ruta = os.path.join(rutas_corridas.ruta(carpeta), "trayectorias.csv")

    if not os.path.exists(ruta):
        return False

    with io.open(ruta, encoding="utf-8", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            if (abs(float(fila["x_meta"])) > LIMITE_ARENA_M
                    or abs(float(fila["y_meta"])) > LIMITE_ARENA_M):
                return True

    return False


def corridas_adaptativas(escena):
    """The runs of the closed campaign, with their figures as fixed in resultados_finales.

    Those files carry the figures of every run, which is what the article reports. Two runs
    of scene 6 were launched by hand and never wrote a row in resumen_campana.csv, so the
    json is the only complete source.
    """

    ruta = os.path.join(FINALES, "escenario_%d.json" % escena)

    if not os.path.exists(ruta):
        return []

    return json.load(io.open(ruta, encoding="utf-8"))["corridas"]


def corridas_fijas(escena):
    patron = "*fija-ngone-et4-rep?_scene_%d" % escena
    return [os.path.basename(p) for p in rutas_corridas.buscar(patron)]


def describe(nombre, carpetas, resumen):
    """Figures of one set of runs, and the rows that could not be measured."""

    datos = {"corridas": len(carpetas), "completas": 0, "sin_resumen": [], "sospechosas": [],
             "etapas": [], "contactos": [], "t_contacto": [], "llegadas": [], "llegadas_total": [],
             "duracion": [], "error": [], "cohesion": [], "holgura": []}

    for entrada in carpetas:

        carpeta = entrada["carpeta"] if isinstance(entrada, dict) else entrada

        if meta_fuera_de_la_arena(carpeta):
            datos["sospechosas"].append(carpeta)

        fila = entrada if isinstance(entrada, dict) else resumen.get(carpeta)

        if fila is None:
            datos["sin_resumen"].append(carpeta)
            continue

        etapas = numero(fila, "etapas_completadas") or 0
        datos["etapas"].append(etapas)

        if etapas >= 4:
            datos["completas"] += 1

        for clave, destino in (("contactos_robot", "contactos"),
                               ("tiempo_en_contacto_s", "t_contacto"),
                               ("llegadas_fallidas", "llegadas"),
                               ("llegadas_total", "llegadas_total"),
                               ("duracion_total_s", "duracion"),
                               ("error_formacion_medio_m", "error"),
                               ("cohesion_pct", "cohesion"),
                               ("holgura_min_obstaculo_m", "holgura")):

            valor = numero(fila, clave)

            if valor is not None:
                datos[destino].append(valor)

    return nombre, datos


def resumen_texto(datos, clave, formato="%.3f"):
    v = datos[clave]
    if not v:
        return "--"
    if len(v) == 1:
        return formato % v[0]
    return (formato + " +- " + formato) % (statistics.fmean(v), statistics.stdev(v))


def principal():

    resumen = filas_resumen()

    print("=" * 96)
    print("SELECTOR ABLATION  |  adaptive formation against a fixed n-gon")
    print("=" * 96)

    sospechosas = []

    for escena, etiqueta in ESCENAS:

        conjuntos = [describe("adaptive", corridas_adaptativas(escena), resumen),
                     describe("fixed n-gon", corridas_fijas(escena), resumen)]

        print()
        print("%s (scene %d)" % (etiqueta, escena))
        print("  %-12s %7s %9s %9s %11s %12s %10s %9s"
              % ("variant", "runs", "complete", "contacts", "in contact", "failed arr.",
                 "error m", "cohesion"))

        for nombre, datos in conjuntos:

            sospechosas.extend(datos["sospechosas"])

            print("  %-12s %7d %9s %9s %11s %12s %10s %9s"
                  % (nombre, datos["corridas"],
                     "%d/%d" % (datos["completas"], datos["corridas"]),
                     resumen_texto(datos, "contactos", "%.1f"),
                     resumen_texto(datos, "t_contacto", "%.0f"),
                     resumen_texto(datos, "llegadas", "%.1f"),
                     resumen_texto(datos, "error", "%.3f"),
                     resumen_texto(datos, "cohesion", "%.1f")))

            for carpeta in datos["sin_resumen"]:
                nota = os.path.join(rutas_corridas.ruta(carpeta), "NO_COMPLETADA.txt")
                print("      %s has no summary%s" % (carpeta.split("rep")[-1],
                                                     " (stopped by hand)" if os.path.exists(nota) else ""))

    print()
    print("Runs whose planner produced a waypoint outside the arena, to be read with care")

    for carpeta in sorted(set(sospechosas)):
        print("  %s" % carpeta.split("-et4-")[-1])

    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
