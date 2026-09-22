"""
@file Registro_Corrida.py
@brief Everything one CoppeliaSim run produces, saved as it happens in a folder of its own.

Why this exists
---------------
Until 2026-09-13 a run left behind the formation metrics of the formation phase
and little else. The per-robot trajectory CSVs were overwritten by the next run
and covered only that phase; the positions of the regroup and inspection phases
were never written; the log existed only when the output was redirected by hand;
and contacts were seen only by an external watcher polling every 5 s. Results for
the paper depended on copying files after each run.

Each run now gets resultados_corridas/<date>_<variant>/ with:

    corrida.log          everything printed, as it is printed
    configuracion.json   constants, flags, goals and scene the run used
    trayectorias.csv     measured position and current goal of every robot,
                         every MUESTREO_TRAYECTORIA control iterations, all phases
    contactos.csv        one row per contact episode, detected from the measured
                         positions of EVERY control iteration
    eventos.csv          stage and phase boundaries, formation changes,
                         retentions, regroup moves, waits, warnings
    llegadas.csv         distance of every robot to its goal when each regroup
                         move and each inspection ends
    resumen.json         the figures of the run, per stage and phase

and one row is appended to resultados_corridas/resumen_campana.csv, which is what
the tables of the paper are built from (see resumir_campana.py).

Everything is written incrementally and flushed, so a run that dies keeps what it
measured. When no run has been started every function returns immediately, so the
libraries keep working from scripts that never call iniciar().

Contacts are geometric: a robot is the disc circumscribing its 0.081 x 0.204 m
platform, so a contact here is an overlap of those discs or of a disc and an
obstacle. It is conservative by construction; a reported contact may be a near
miss of the real body, a real body contact is never missed.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime


### One trajectory sample every this many control iterations. The loop runs at
### 20 Hz, so 4 gives 5 Hz: about 35 000 rows for a four-stage run of 38 minutes.
### Contacts are checked on every iteration regardless.

MUESTREO_TRAYECTORIA = 4

### A contact episode closes only once the clearance is back above this, so a
### robot sliding along an obstacle is one episode rather than dozens.

HISTERESIS_CONTACTO_M = 0.005

### Phases whose figures are broken out in the summary ###

FASES_RESUMEN = ["formacion", "reagrupamiento", "inspeccion"]

### Columns of resumen_campana.csv, fixed so every run of a campaign lines up ###

CAMPOS_CAMPANA = [
    "carpeta", "fecha_inicio", "variante", "escena", "repeticion",
    "etapas_pedidas", "etapas_completadas", "fallo",
    "duracion_total_s", "duraciones_etapas_s",
    "duracion_formacion_s", "duracion_reagrupamiento_s", "duracion_inspeccion_s",
    "contactos_total", "contactos_obstaculo", "contactos_robot",
    "contactos_formacion", "contactos_reagrupamiento", "contactos_inspeccion",
    "tiempo_en_contacto_s", "solape_maximo_m",
    "holgura_min_obstaculo_m", "holgura_min_robots_m",
    "holgura_min_obstaculo_formacion_m", "holgura_min_robots_formacion_m",
    "holgura_min_obstaculo_reagrupamiento_m", "holgura_min_robots_reagrupamiento_m",
    "holgura_min_obstaculo_inspeccion_m", "holgura_min_robots_inspeccion_m",
    "llegadas_total", "llegadas_fallidas", "distancia_final_max_m",
    "rondas_extra", "waypoints_no_alcanzados",
    "cambios_formacion", "retenciones", "relajaciones_por_tope",
    "error_formacion_medio_m", "error_formacion_max_m", "error_formacion_rms_m",
    "cohesion_pct", "holgura_ir_min_m", "holgura_ir_media_m",
]

_estado = None


class _Duplicador:
    """Writes to the console and to the run log at once."""

    def __init__(self, original, archivo):
        self.original = original
        self.archivo = archivo

    def write(self, texto):
        self.original.write(texto)
        try:
            self.archivo.write(texto)
        except ValueError:
            pass
        return len(texto)

    def flush(self):
        self.original.flush()
        try:
            self.archivo.flush()
        except ValueError:
            pass

    def __getattr__(self, nombre):
        return getattr(self.original, nombre)


class _Corrida:
    """State of the run being recorded."""

    def __init__(self, carpeta, rectangulos, radio_robot, nombres_robots, datos):

        self.carpeta = carpeta
        self.rectangulos = list(rectangulos)
        self.radio = radio_robot
        self.nombres = list(nombres_robots)
        self.datos = datos

        self.t0 = time.time()
        self.etapa = 0
        self.fase = "preparacion"
        self.paso = 0
        self.iteracion = 0

        self.inicio_fase = None
        self.inicio_etapa = {}
        self.duracion_etapa = {}
        self.duracion_fase = defaultdict(float)

        self.min_obstaculo = {}
        self.min_robots = {}
        self.abiertos = {}
        self.contactos = []
        self.llegadas = []
        self.conteo = defaultdict(int)

        def abrir(nombre, cabecera):
            fh = open(os.path.join(carpeta, nombre), "w", newline="", encoding="utf-8")
            escritor = csv.writer(fh)
            escritor.writerow(cabecera)
            return fh, escritor

        self.f_tray, self.w_tray = abrir("trayectorias.csv", [
            "t_s", "etapa", "fase", "paso", "iteracion", "robot", "x", "y", "x_meta", "y_meta"])
        self.f_cont, self.w_cont = abrir("contactos.csv", [
            "etapa", "fase", "paso", "tipo", "robots", "t_inicio_s", "t_fin_s",
            "duracion_s", "solape_max_m", "x", "y"])
        self.f_even, self.w_even = abrir("eventos.csv", [
            "t_s", "etapa", "fase", "paso", "tipo", "detalle"])
        self.f_lleg, self.w_lleg = abrir("llegadas.csv", [
            "t_s", "etapa", "fase", "robot", "x_meta", "y_meta", "distancia_final_m",
            "llego", "rondas_extra"])

        self.f_log = open(os.path.join(carpeta, "corrida.log"), "w", encoding="utf-8")

    def t(self):
        return time.time() - self.t0


def activo():
    """True while a run is being recorded."""
    return _estado is not None


def constantes_de(modulo):
    """Upper-case constants of a module that can be written to JSON."""
    return {k: v for k, v in vars(modulo).items()
            if k.isupper() and isinstance(v, (bool, int, float, str, list, tuple))}


def iniciar(carpeta_base, nombre, rectangulos, configuracion, variante, escena,
            repeticion="", radio_robot=0.11, nombres_robots=("EVA_0", "EVA_0#0", "EVA_0#1")):
    """
    Opens the folder of a run and starts recording.

    Arguments:

        carpeta_base  (String)     = where run folders are created
        nombre        (String)     = variant tag, stage count and repetition
        rectangulos   (List Tuple) = obstacles of the scene as (x0, x1, y0, y1)
        configuracion (Dict)       = everything the run was configured with
        variante      (String)     = variant tag alone, used to group runs
        escena        (String)     = scenario key
        repeticion    (String)     = repetition number, may be empty
        radio_robot   (Float)      = radius of the disc that stands for a robot
        nombres_robots(List)       = names in the order of every position list

    Return:

        (String) = folder of the run
    """
    global _estado

    if _estado is not None:
        finalizar()

    marca = datetime.now()
    carpeta = os.path.join(carpeta_base, f"{marca:%Y%m%d_%H%M%S}_{nombre}")
    os.makedirs(carpeta, exist_ok=True)

    datos = {"carpeta": carpeta, "carpeta_base": carpeta_base,
             "fecha_inicio": f"{marca:%Y-%m-%d %H:%M:%S}", "variante": variante,
             "escena": escena, "repeticion": repeticion}

    _estado = _Corrida(carpeta, rectangulos, radio_robot, nombres_robots, datos)

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except Exception:
        commit = ""

    completa = dict(configuracion)
    completa["corrida"] = datos
    completa["entorno"] = {
        "python": sys.version, "plataforma": platform.platform(), "argv": sys.argv,
        "commit_git": commit,
        "variables_swarm": {k: v for k, v in os.environ.items() if k.startswith("SWARM_")},
    }

    with open(os.path.join(carpeta, "configuracion.json"), "w", encoding="utf-8") as fh:
        json.dump(completa, fh, indent=2, default=str)

    sys.stdout = _Duplicador(sys.stdout, _estado.f_log)
    sys.stderr = _Duplicador(sys.stderr, _estado.f_log)

    evento("inicio_corrida", carpeta)

    return carpeta


def evento(tipo, detalle="", **campos):
    """One row of eventos.csv. Extra fields are stored as JSON in 'detalle'."""

    if _estado is None:
        return

    _estado.conteo[tipo] += 1

    if campos:
        detalle = json.dumps(dict(campos, texto=detalle) if detalle else campos, default=str)

    _estado.w_even.writerow([f"{_estado.t():.2f}", _estado.etapa, _estado.fase,
                             _estado.paso, tipo, detalle])
    _estado.f_even.flush()


def _cerrar_fase():

    e = _estado

    if e.inicio_fase is None:
        return

    duracion = e.t() - e.inicio_fase
    e.duracion_fase[(e.etapa, e.fase)] += duracion
    e.inicio_fase = None

    evento("fin_fase", duracion_s=round(duracion, 2))


def etapa(numero, **campos):
    """Start of a stage; the first phase is planning the leader's route."""

    if _estado is None:
        return

    _cerrar_fase()

    _estado.etapa = numero
    _estado.inicio_etapa[numero] = _estado.t()

    evento("inicio_etapa", **campos)

    fase("ruta_lider")


def fin_etapa(numero):
    """End of a stage."""

    if _estado is None:
        return

    _cerrar_fase()

    duracion = _estado.t() - _estado.inicio_etapa.get(numero, _estado.t())
    _estado.duracion_etapa[numero] = duracion

    evento("fin_etapa", duracion_s=round(duracion, 2))

    _estado.fase = "entre_etapas"


def fase(nombre):
    """Start of a phase inside the current stage."""

    if _estado is None:
        return

    _cerrar_fase()

    _estado.fase = nombre
    _estado.paso = 0
    _estado.inicio_fase = _estado.t()

    evento("inicio_fase")


def paso(numero):
    """Waypoint of the current phase."""

    if _estado is not None:
        _estado.paso = numero


def _seguir_contacto(clave, holgura, x, y):

    e = _estado
    abierto = e.abiertos.get(clave)

    if holgura < 0.0:

        if abierto is None:
            e.abiertos[clave] = {"etapa": e.etapa, "fase": e.fase, "paso": e.paso,
                                 "inicio": e.t(), "min": holgura, "x": x, "y": y}
        elif holgura < abierto["min"]:
            abierto.update(min=holgura, x=x, y=y)

    elif abierto is not None and holgura >= HISTERESIS_CONTACTO_M:
        _cerrar_contacto(clave)


def _cerrar_contacto(clave):

    e = _estado
    c = e.abiertos.pop(clave)

    tipo = clave[0]
    robots = (e.nombres[clave[1]] if tipo == "obstaculo"
              else f"{e.nombres[clave[1]]}-{e.nombres[clave[2]]}")

    fin = e.t()

    fila = {"etapa": c["etapa"], "fase": c["fase"], "paso": c["paso"], "tipo": tipo,
            "robots": robots, "t_inicio_s": round(c["inicio"], 2), "t_fin_s": round(fin, 2),
            "duracion_s": round(fin - c["inicio"], 2), "solape_max_m": round(-c["min"], 4),
            "x": round(c["x"], 3), "y": round(c["y"], 3)}

    e.contactos.append(fila)
    e.w_cont.writerow([fila[k] for k in ["etapa", "fase", "paso", "tipo", "robots", "t_inicio_s",
                                         "t_fin_s", "duracion_s", "solape_max_m", "x", "y"]])
    e.f_cont.flush()

    evento("contacto", clase=tipo, robots=robots, solape_max_m=fila["solape_max_m"],
           duracion_s=fila["duracion_s"])


def muestra(posiciones, metas):
    """
    One control iteration: contacts on every call, trajectory every
    MUESTREO_TRAYECTORIA calls.

    Arguments:

        posiciones (List) = measured [x, y, ...] of every robot
        metas      (List) = point each robot is driving to
    """
    if _estado is None:
        return

    e = _estado
    e.iteracion += 1

    clave_fase = (e.etapa, e.fase)
    n = len(posiciones)

    for i in range(n):

        px, py = posiciones[i][0], posiciones[i][1]

        holgura = min(math.hypot(max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1))
                      for x0, x1, y0, y1 in e.rectangulos) - e.radio

        e.min_obstaculo[clave_fase] = min(e.min_obstaculo.get(clave_fase, math.inf), holgura)

        _seguir_contacto(("obstaculo", i), holgura, px, py)

    for i in range(n):
        for j in range(i + 1, n):

            holgura = math.hypot(posiciones[i][0] - posiciones[j][0],
                                 posiciones[i][1] - posiciones[j][1]) - 2.0 * e.radio

            e.min_robots[clave_fase] = min(e.min_robots.get(clave_fase, math.inf), holgura)

            _seguir_contacto(("robot", i, j), holgura,
                             (posiciones[i][0] + posiciones[j][0]) / 2.0,
                             (posiciones[i][1] + posiciones[j][1]) / 2.0)

    if e.iteracion % MUESTREO_TRAYECTORIA == 0:

        t = f"{e.t():.2f}"

        for i in range(n):
            e.w_tray.writerow([t, e.etapa, e.fase, e.paso, e.iteracion, e.nombres[i],
                               f"{posiciones[i][0]:.4f}", f"{posiciones[i][1]:.4f}",
                               f"{float(metas[i][0]):.4f}", f"{float(metas[i][1]):.4f}"])

        if e.iteracion % (MUESTREO_TRAYECTORIA * 50) == 0:
            e.f_tray.flush()


def llegadas(metas, distancias, rondas_extra, umbral):
    """Final distance of every robot to its goal when a regroup move or inspection ends."""

    if _estado is None:
        return

    e = _estado

    for r, (meta, distancia) in enumerate(zip(metas, distancias)):

        fila = {"etapa": e.etapa, "fase": e.fase, "robot": e.nombres[r],
                "x_meta": round(float(meta[0]), 3), "y_meta": round(float(meta[1]), 3),
                "distancia_final_m": round(distancia, 3), "llego": distancia < umbral,
                "rondas_extra": rondas_extra}

        e.llegadas.append(fila)
        e.w_lleg.writerow([f"{e.t():.2f}"] + [fila[k] for k in ["etapa", "fase", "robot", "x_meta",
                                                                "y_meta", "distancia_final_m",
                                                                "llego", "rondas_extra"]])

    e.f_lleg.flush()


def _redondear(valor, cifras=4):
    return None if valor is None or valor == math.inf else round(valor, cifras)


def finalizar(etapas_pedidas=None, etapas_completadas=None, fallo=None,
              resumen_formacion=None, resumen_holgura=None, archivos=()):
    """
    Closes the run: summary, copies of the per-run CSVs, row in the campaign table.

    Arguments:

        etapas_pedidas, etapas_completadas (Integer) = stages asked for and finished
        fallo             (String) = cause when the run stopped early, else None
        resumen_formacion (Dict)   = RegistroFormacion.resumen()
        resumen_holgura   (Dict)   = RegistroFormacion.resumen_holgura()
        archivos          (List)   = (source path, name inside the run folder) pairs

    Return:

        (String) = folder of the run, None when nothing was being recorded
    """
    global _estado

    if _estado is None:
        return None

    e = _estado

    _cerrar_fase()

    for clave in list(e.abiertos):
        _cerrar_contacto(clave)

    for origen, destino in archivos:
        if origen and os.path.isfile(origen):
            shutil.copy(origen, os.path.join(e.carpeta, destino))

    resumen_formacion = resumen_formacion or {}
    resumen_holgura = resumen_holgura or {}

    def suma_fase(nombre):
        return round(sum(v for (et, f), v in e.duracion_fase.items() if f == nombre), 1)

    def minimo(tabla, nombre=None):
        valores = [v for (et, f), v in tabla.items() if nombre is None or f == nombre]
        return _redondear(min(valores)) if valores else None

    inspecciones = [ll for ll in e.llegadas if ll["fase"] == "inspeccion"]

    fila = {
        "carpeta": os.path.basename(e.carpeta),
        "fecha_inicio": e.datos["fecha_inicio"],
        "variante": e.datos["variante"],
        "escena": e.datos["escena"],
        "repeticion": e.datos["repeticion"],
        "etapas_pedidas": etapas_pedidas,
        "etapas_completadas": etapas_completadas,
        "fallo": fallo or "",
        "duracion_total_s": round(e.t(), 1),
        "duraciones_etapas_s": ";".join(f"{e.duracion_etapa[k]:.1f}" for k in sorted(e.duracion_etapa)),
        "duracion_formacion_s": suma_fase("formacion"),
        "duracion_reagrupamiento_s": suma_fase("reagrupamiento"),
        "duracion_inspeccion_s": suma_fase("inspeccion"),
        "contactos_total": len(e.contactos),
        "contactos_obstaculo": sum(1 for c in e.contactos if c["tipo"] == "obstaculo"),
        "contactos_robot": sum(1 for c in e.contactos if c["tipo"] == "robot"),
        "contactos_formacion": sum(1 for c in e.contactos if c["fase"] == "formacion"),
        "contactos_reagrupamiento": sum(1 for c in e.contactos if c["fase"] == "reagrupamiento"),
        "contactos_inspeccion": sum(1 for c in e.contactos if c["fase"] == "inspeccion"),
        "tiempo_en_contacto_s": round(sum(c["duracion_s"] for c in e.contactos), 2),
        "solape_maximo_m": max((c["solape_max_m"] for c in e.contactos), default=0.0),
        "holgura_min_obstaculo_m": minimo(e.min_obstaculo),
        "holgura_min_robots_m": minimo(e.min_robots),
        "llegadas_total": len(inspecciones),
        "llegadas_fallidas": sum(1 for ll in inspecciones if not ll["llego"]),
        "distancia_final_max_m": max((ll["distancia_final_m"] for ll in inspecciones), default=None),
        "rondas_extra": e.conteo["espera_punto_final"],
        "waypoints_no_alcanzados": e.conteo["waypoint_no_alcanzado"],
        "cambios_formacion": e.conteo["cambio_formacion"],
        "retenciones": e.conteo["retencion_n_gone"],
        "relajaciones_por_tope": e.conteo["relajacion_por_tope"],
        "error_formacion_medio_m": _redondear(resumen_formacion.get("error_medio_m")),
        "error_formacion_max_m": _redondear(resumen_formacion.get("error_max_m")),
        "error_formacion_rms_m": _redondear(resumen_formacion.get("error_rms_m")),
        "cohesion_pct": _redondear(resumen_formacion.get("cohesion_pct"), 2),
        "holgura_ir_min_m": _redondear(resumen_holgura.get("holgura_min_m")),
        "holgura_ir_media_m": _redondear(resumen_holgura.get("holgura_media_m")),
    }

    for nombre in FASES_RESUMEN:
        fila[f"holgura_min_obstaculo_{nombre}_m"] = minimo(e.min_obstaculo, nombre)
        fila[f"holgura_min_robots_{nombre}_m"] = minimo(e.min_robots, nombre)

    resumen = {
        "resumen": fila,
        "por_etapa_y_fase": [
            {"etapa": et, "fase": f, "duracion_s": round(v, 2),
             "holgura_min_obstaculo_m": _redondear(e.min_obstaculo.get((et, f))),
             "holgura_min_robots_m": _redondear(e.min_robots.get((et, f)))}
            for (et, f), v in sorted(e.duracion_fase.items())],
        "contactos": e.contactos,
        "llegadas": e.llegadas,
        "conteo_eventos": dict(e.conteo),
        "metricas_formacion": resumen_formacion,
        "holgura_infrarrojos": resumen_holgura,
        "iteraciones_de_control": e.iteracion,
    }

    evento("fin_corrida", etapas_completadas=etapas_completadas, fallo=fallo or "")

    with open(os.path.join(e.carpeta, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, indent=2, default=str)

    ruta_campana = os.path.join(e.datos["carpeta_base"], "resumen_campana.csv")
    nueva = not os.path.isfile(ruta_campana)

    with open(ruta_campana, "a", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=CAMPOS_CAMPANA, extrasaction="ignore")
        if nueva:
            escritor.writeheader()
        escritor.writerow(fila)

    for fh in (e.f_tray, e.f_cont, e.f_even, e.f_lleg):
        fh.close()

    if isinstance(sys.stdout, _Duplicador):
        sys.stdout = sys.stdout.original
    if isinstance(sys.stderr, _Duplicador):
        sys.stderr = sys.stderr.original

    e.f_log.close()

    _estado = None

    return e.carpeta
