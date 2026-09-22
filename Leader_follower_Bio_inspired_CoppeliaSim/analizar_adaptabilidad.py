"""
@file analizar_adaptabilidad.py
@brief Per stage report of the adaptability runs: incorporation and leader failure.

The adaptability run of the article carries both scenarios, as the second subsumes
the first: a free agent joins the swarm in stage 1 and the leader fails halfway
through stage 2. The campaign summary in resumen_campana.csv averages over the
whole run, so it cannot separate them; this reads the per run records instead
(eventos.csv, metricas_formacion.csv, llegadas.csv and contactos.csv) and reports
each stage on its own, together with the figures the results section quotes.

Usage:
    python analizar_adaptabilidad.py                       # every -n4 run
    python analizar_adaptabilidad.py resultados_corridas/20260917_..._scene_1 ...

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

import rutas_corridas

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados_corridas")


def filas(carpeta, nombre):
    """Rows of one of the csv records of a run, empty when the file is missing."""

    ruta = os.path.join(carpeta, nombre)

    if not os.path.exists(ruta):
        return []

    with io.open(ruta, encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def eventos(carpeta, tipo, etapa=None):
    """Events of one type, with their detail already read back from json."""

    salida = []

    for fila in filas(carpeta, "eventos.csv"):

        if fila["tipo"] != tipo:
            continue

        if etapa is not None and int(fila["etapa"]) != etapa:
            continue

        detalle = json.loads(fila["detalle"]) if fila["detalle"].startswith("{") else {}
        detalle["t_s"] = float(fila["t_s"])
        detalle["etapa"] = int(fila["etapa"])
        detalle["paso_registro"] = fila["paso"]
        salida.append(detalle)

    return salida


def muestras_formacion(carpeta, etapa):
    """Formation samples of a stage, in order and tagged with the route they belong to.

    A stage that loses its leader is driven in two parts: the route planned at the
    start and the one the new leader plans from where it stands. The second part
    counts its waypoints from one again, so the step number alone does not order
    the stage, and every sample carries the index of its route as well.
    """

    muestras = []
    ruta = 0
    anterior = 0

    for fila in filas(carpeta, "metricas_formacion.csv"):

        if int(fila["etapa"]) != etapa or fila["fase"] != "formacion":
            continue

        paso = int(fila["paso"])

        if paso < anterior:
            ruta = ruta + 1

        anterior = paso

        muestras.append({"ruta": ruta, "paso": paso,
                         "error": float(fila["error"]),
                         "en_tolerancia": int(fila["en_tolerancia"])})

    return muestras


def resumen_formacion(muestras):
    """Mean error, worst error and cohesion over a set of samples."""

    if not muestras:
        return None

    errores = [m["error"] for m in muestras]

    return {"muestras": len(errores),
            "medio": statistics.fmean(errores),
            "maximo": max(errores),
            "cohesion": 100.0 * sum(m["en_tolerancia"] for m in muestras) / len(errores)}


def formacion(carpeta, etapa):
    """Formation figures over the whole stage."""

    return resumen_formacion(muestras_formacion(carpeta, etapa))


def linea_formacion(titulo, medida):
    """One line of formation figures, or a note when the stage has no samples."""

    if medida is None:
        return "   %-34s no samples" % titulo

    return ("   %-34s mean %.4f m, max %.4f m, cohesion %.1f %% (%d samples)"
            % (titulo, medida["medio"], medida["maximo"], medida["cohesion"], medida["muestras"]))


def informe(carpeta):
    """Prints the report of one run and returns its figures for the summary."""

    nombre = os.path.basename(carpeta)

    print("=" * 96)
    print(nombre)
    print("=" * 96)

    resumen = {}
    ruta_resumen = os.path.join(carpeta, "resumen.json")

    if os.path.exists(ruta_resumen):
        resumen = json.load(io.open(ruta_resumen, encoding="utf-8"))

    configuracion = json.load(io.open(os.path.join(carpeta, "configuracion.json"),
                                      encoding="utf-8"))

    orden = configuracion["constantes"]["Swarm_controller_coppeliasim"]["NOMBRES_ROBOTS"]

    por_etapa = resumen.get("por_etapa_y_fase", {})
    etapas = sorted({int(fila["etapa"]) for fila in filas(carpeta, "metricas_formacion.csv")})

    datos = {"carpeta": nombre}

    ### A robot that failed stays out of the swarm for the rest of the run ###

    caidos = set()

    for etapa in etapas:

        caidos.update(evento.get("robot") for evento in eventos(carpeta, "fallo_lider", etapa))

        print()
        print("STAGE %d" % etapa)

        ### Incorporation of the free agent ###

        for evento in eventos(carpeta, "incorporacion", etapa):
            print("   incorporation: %s joins at step %s, %.2f m from the nearest member "
                  "in sight, %.0f s into the run"
                  % (evento.get("robot"), evento.get("paso"), evento.get("distancia_m", 0.0),
                     evento["t_s"]))
            datos["paso_incorporacion"] = evento.get("paso")
            datos["distancia_incorporacion"] = evento.get("distancia_m")

        for evento in eventos(carpeta, "incorporacion_en_formacion", etapa):
            print("   incorporation: it holds its slot at step %s, %.1f s after joining, "
                  "link error %.3f m"
                  % (evento.get("paso"), evento.get("segundos", 0.0), evento.get("error_m", 0.0)))
            datos["segundos_hasta_tolerancia"] = evento.get("segundos")

        for evento in eventos(carpeta, "incorporacion_no_lograda", etapa):
            print("   incorporation: %s did not join in motion; the inspection gathered it"
                  % evento.get("robot"))
            datos["incorporacion_en_marcha"] = False

        ### Leader failure ###

        fallos = eventos(carpeta, "fallo_lider", etapa)
        detecciones = eventos(carpeta, "fallo_lider_detectado", etapa)
        replanes = eventos(carpeta, "replanificacion_lider", etapa)

        for evento in fallos:
            print("   failure: the wheels of %s are cut at step %s, at (%.2f, %.2f)"
                  % (evento.get("robot"), evento.get("paso"),
                     evento.get("posicion", [0, 0])[0], evento.get("posicion", [0, 0])[1]))
            datos["paso_fallo"] = evento.get("paso")

        for evento in detecciones:
            print("   failure: detected after %s waypoints without progress, %.1f s later; "
                  "%s takes the lead"
                  % (evento.get("pasos"), evento.get("segundos", 0.0), evento.get("nuevo_lider")))
            datos["segundos_deteccion"] = evento.get("segundos")
            datos["pasos_deteccion"] = evento.get("pasos")
            datos["nuevo_lider"] = evento.get("nuevo_lider")

        for evento in replanes:
            print("   failure: %s planned the rest of the stage from (%.2f, %.2f), %s waypoints"
                  % (evento.get("robot"), evento.get("desde", [0, 0])[0],
                     evento.get("desde", [0, 0])[1], evento.get("puntos")))
            datos["puntos_replanificacion"] = evento.get("puntos")

        ### Formation error: whole stage, and split at the failure when there is one ###

        print(linea_formacion("formation, whole stage", formacion(carpeta, etapa)))

        if fallos:

            ### The failure happens on the first route of the stage; everything the
            ### new leader plans afterwards belongs to the recovery.

            paso_fallo = int(fallos[0].get("paso", 0))
            muestras = muestras_formacion(carpeta, etapa)

            antes = [m for m in muestras if m["ruta"] == 0 and m["paso"] < paso_fallo]
            tras = [m for m in muestras if m["ruta"] > 0 or m["paso"] >= paso_fallo]

            print(linea_formacion("formation, before the failure", resumen_formacion(antes)))
            print(linea_formacion("formation, after the failure", resumen_formacion(tras)))

            despues = resumen_formacion(tras)

            if despues:
                datos["error_medio_tras_fallo"] = despues["medio"]
                datos["cohesion_tras_fallo"] = despues["cohesion"]

        ### Inspection: who arrived, and the machines nobody went to ###

        llegadas = [f for f in filas(carpeta, "llegadas.csv")
                    if int(f["etapa"]) == etapa and f["fase"] == "inspeccion"]

        perdidas = eventos(carpeta, "inspeccion_perdida", etapa)
        reasignadas = eventos(carpeta, "inspeccion_reasignada", etapa)

        ### Machines of the room and robots that inspect none of them. Each room of
        ### this scenario has one machine per robot of the closed campaigns, so with a
        ### fourth robot the tail of the chain has none (Scenery puts its waiting point
        ### first), unless it takes over the machine of a robot that failed.

        sin_maquina = {orden[0]} if len(orden) > 3 else set()
        sin_maquina.update(caidos)

        for evento in reasignadas:
            sin_maquina.discard(evento.get("robot"))

        if llegadas:

            maquinas = len(llegadas) - (1 if len(orden) > 3 else 0)

            llegaron = sum(1 for f in llegadas
                           if f["llego"] == "True" and f["robot"] not in sin_maquina)

            print("   inspection: %d of %d machines inspected%s%s"
                  % (llegaron, maquinas,
                     "".join(", %s took over the machine of %s" % (e.get("robot"), e.get("de"))
                             for e in reasignadas),
                     ", machine of %s left behind" % ", ".join(e.get("robot", "") for e in perdidas)
                     if perdidas else ""))

            datos["llegadas"] = "%d/%d" % (llegaron, maquinas)
            datos["inspecciones_perdidas"] = len(perdidas)

        ### Contacts and duration of the stage ###

        contactos = [f for f in filas(carpeta, "contactos.csv") if int(f["etapa"]) == etapa]

        duracion = sum(fase.get("duracion_s", 0.0) or 0.0 for fase in por_etapa
                       if fase.get("etapa") == etapa)

        print("   stage: %.1f s, %d contact(s)%s"
              % (duracion, len(contactos),
                 ", %.1f s in contact" % sum(float(f["duracion_s"]) for f in contactos)
                 if contactos else ""))

        datos["duracion_etapa_%d" % etapa] = duracion
        datos["contactos_etapa_%d" % etapa] = len(contactos)

    print()

    return datos


def principal(argumentos):

    carpetas = argumentos or rutas_corridas.buscar("*-n4*")

    if not carpetas:
        print("No adaptability runs found in %s" % RAIZ)
        return 1

    filas_resumen = [informe(carpeta) for carpeta in carpetas if os.path.isdir(carpeta)]

    ### One line per run, so a campaign can be read at a glance ###

    print("=" * 96)
    print("SUMMARY  (%d run(s))" % len(filas_resumen))
    print("=" * 96)

    cabecera = ("%-14s %8s %9s %10s %9s %9s %9s %8s"
                % ("run", "joins", "to slot", "failure", "detect", "cohesion", "arrivals", "lost"))
    print(cabecera)
    print("-" * len(cabecera))

    for fila in filas_resumen:

        print("%-14s %8s %9s %10s %9s %9s %9s %8s"
              % (fila["carpeta"].split("rep")[-1].split("_scene")[0][:14],
                 fila.get("paso_incorporacion", "-"),
                 "%.0f s" % fila["segundos_hasta_tolerancia"]
                 if fila.get("segundos_hasta_tolerancia") is not None else "-",
                 "step %s" % fila.get("paso_fallo", "-"),
                 "%.1f s" % fila["segundos_deteccion"]
                 if fila.get("segundos_deteccion") is not None else "-",
                 "%.1f %%" % fila["cohesion_tras_fallo"]
                 if fila.get("cohesion_tras_fallo") is not None else "-",
                 fila.get("llegadas", "-"),
                 fila.get("inspecciones_perdidas", "-")))

    return 0


if __name__ == "__main__":
    raise SystemExit(principal(sys.argv[1:]))
