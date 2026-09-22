"""
@file Run_Record.py
@brief Everything one CoppeliaSim run produces, saved as it happens in a folder of its own.

Why this exists
---------------
Until 2026-09-13 a run left behind the formation metrics of the formation phase
and little else. The per-robot trajectory CSVs were overwritten by the next run
and covered only that phase; the positions of the regroup and inspection phases
were never written; the log existed only when the output was redirected by hand;
and contacts were seen only by an external watcher polling every 5 s. Results for
the paper depended on copying files after each run.

Each run now gets run_records/<date>_<variant>/ with:

    corrida.log          everything printed, as it is printed
    configuracion.json   constants, flags, goals and scene the run used
    trayectorias.csv     measured position and current goal of every robot,
                         every SAMPLING_TRAJECTORY control iterations, all phases
    contactos.csv        one row per contact episode, detected from the measured
                         positions of EVERY control iteration
    eventos.csv          stage and phase boundaries, formation changes,
                         retentions, regroup moves, waits, warnings
    llegadas.csv         distance of every robot to its goal when each regroup
                         move and each inspection ends
    resumen.json         the figures of the run, per stage and phase

and one row is appended to run_records/resumen_campana.csv, which is what
the tables of the paper are built from (see summarize_campaign.py).

Everything is written incrementally and flushed, so a run that dies keeps what it
measured. When no run has been started every function returns immediately, so the
libraries keep working from scripts that never call start().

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

SAMPLING_TRAJECTORY = 4

### A contact episode closes only once the clearance is back above this, so a
### robot sliding along an obstacle is one episode rather than dozens.

HYSTERESIS_CONTACT_M = 0.005

### Phases whose figures are broken out in the summary ###

PHASES_SUMMARY = ["formacion", "reagrupamiento", "inspeccion"]

### Columns of resumen_campana.csv, fixed so every run of a campaign lines up ###

FIELDS_CAMPAIGN = [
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

_state = None


class _Duplicator:
    """Writes to the console and to the run log at once."""

    def __init__(self, original, file):
        self.original = original
        self.file = file

    def write(self, text):
        self.original.write(text)
        try:
            self.file.write(text)
        except ValueError:
            pass
        return len(text)

    def flush(self):
        self.original.flush()
        try:
            self.file.flush()
        except ValueError:
            pass

    def __getattr__(self, name):
        return getattr(self.original, name)


class _Run:
    """State of the run being recorded."""

    def __init__(self, folder, rectangles, radius_robot, names_robots, data):

        self.folder = folder
        self.rectangles = list(rectangles)
        self.radius = radius_robot
        self.names = list(names_robots)
        self.data = data

        self.t0 = time.time()
        self.stage = 0
        self.phase = "preparacion"
        self.step = 0
        self.iteration = 0

        self.start_phase = None
        self.start_stage = {}
        self.duration_stage = {}
        self.duration_phase = defaultdict(float)

        self.min_obstacle = {}
        self.min_robots = {}
        self.ongoing = {}
        self.contacts = []
        self.arrivals = []
        self.count = defaultdict(int)

        def open_file(name, header):
            fh = open(os.path.join(folder, name), "w", newline="", encoding="utf-8")
            writer = csv.writer(fh)
            writer.writerow(header)
            return fh, writer

        self.f_tray, self.w_tray = open_file("trayectorias.csv", [
            "t_s", "etapa", "fase", "paso", "iteracion", "robot", "x", "y", "x_meta", "y_meta"])
        self.f_count, self.w_count = open_file("contactos.csv", [
            "etapa", "fase", "paso", "tipo", "robots", "t_inicio_s", "t_fin_s",
            "duracion_s", "solape_max_m", "x", "y"])
        self.f_even, self.w_even = open_file("eventos.csv", [
            "t_s", "etapa", "fase", "paso", "tipo", "detalle"])
        self.f_arrival, self.w_arrival = open_file("llegadas.csv", [
            "t_s", "etapa", "fase", "robot", "x_meta", "y_meta", "distancia_final_m",
            "llego", "rondas_extra"])

        self.f_log = open(os.path.join(folder, "corrida.log"), "w", encoding="utf-8")

    def t(self):
        return time.time() - self.t0


def active():
    """True while a run is being recorded."""
    return _state is not None


def constants_of(module):
    """Upper-case constants of a module that can be written to JSON."""
    return {k: v for k, v in vars(module).items()
            if k.isupper() and isinstance(v, (bool, int, float, str, list, tuple))}


def start(folder_base, name, rectangles, config, variant, scene,
            repetition="", radius_robot=0.11, names_robots=("EVA_0", "EVA_0#0", "EVA_0#1")):
    """
    Opens the folder of a run and starts recording.

    Arguments:

        folder_base  (String)     = where run folders are created
        name        (String)     = variant tag, stage count and repetition
        rectangles   (List Tuple) = obstacles of the scene as (x0, x1, y0, y1)
        configuracion (Dict)       = everything the run was configured with
        variant      (String)     = variant tag alone, used to group runs
        escena        (String)     = scenario key
        repetition    (String)     = repetition number, may be empty
        radius_robot   (Float)      = radius of the disc that stands for a robot
        names_robots(List)       = names in the order of every position list

    Return:

        (String) = folder of the run
    """
    global _state

    if _state is not None:
        finish()

    mark = datetime.now()
    folder = os.path.join(folder_base, f"{mark:%Y%m%d_%H%M%S}_{name}")
    os.makedirs(folder, exist_ok=True)

    data = {"carpeta": folder, "carpeta_base": folder_base,
             "fecha_inicio": f"{mark:%Y-%m-%d %H:%M:%S}", "variante": variant,
             "escena": scene, "repeticion": repetition}

    _state = _Run(folder, rectangles, radius_robot, names_robots, data)

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except Exception:
        commit = ""

    complete = dict(config)
    complete["corrida"] = data
    complete["entorno"] = {
        "python": sys.version, "plataforma": platform.platform(), "argv": sys.argv,
        "commit_git": commit,
        "variables_swarm": {k: v for k, v in os.environ.items() if k.startswith("SWARM_")},
    }

    with open(os.path.join(folder, "configuracion.json"), "w", encoding="utf-8") as fh:
        json.dump(complete, fh, indent=2, default=str)

    sys.stdout = _Duplicator(sys.stdout, _state.f_log)
    sys.stderr = _Duplicator(sys.stderr, _state.f_log)

    event("inicio_corrida", folder)

    return folder


def event(tipo, detail="", **fields):
    """One row of eventos.csv. Extra fields are stored as JSON in 'detail'."""

    if _state is None:
        return

    _state.count[tipo] += 1

    if fields:
        detail = json.dumps(dict(fields, text=detail) if detail else fields, default=str)

    _state.w_even.writerow([f"{_state.t():.2f}", _state.stage, _state.phase,
                             _state.step, tipo, detail])
    _state.f_even.flush()


def _close_phase():

    e = _state

    if e.start_phase is None:
        return

    duration = e.t() - e.start_phase
    e.duration_phase[(e.stage, e.phase)] += duration
    e.start_phase = None

    event("fin_fase", duration_s=round(duration, 2))


def stage(number, **fields):
    """Start of a stage; the first phase is planning the leader's route."""

    if _state is None:
        return

    _close_phase()

    _state.stage = number
    _state.start_stage[number] = _state.t()

    event("inicio_etapa", **fields)

    phase("ruta_lider")


def end_stage(number):
    """End of a stage."""

    if _state is None:
        return

    _close_phase()

    duration = _state.t() - _state.start_stage.get(number, _state.t())
    _state.duration_stage[number] = duration

    event("fin_etapa", duration_s=round(duration, 2))

    _state.phase = "entre_etapas"


def phase(name):
    """Start of a phase inside the current stage."""

    if _state is None:
        return

    _close_phase()

    _state.phase = name
    _state.step = 0
    _state.start_phase = _state.t()

    event("inicio_fase")


def step(number):
    """Waypoint of the current phase."""

    if _state is not None:
        _state.step = number


def _follow_contact(key, clearance, x, y):

    e = _state
    ongoing = e.ongoing.get(key)

    if clearance < 0.0:

        if ongoing is None:
            e.ongoing[key] = {"etapa": e.stage, "fase": e.phase, "paso": e.step,
                                 "start": e.t(), "min": clearance, "x": x, "y": y}
        elif clearance < ongoing["min"]:
            ongoing.update(min=clearance, x=x, y=y)

    elif ongoing is not None and clearance >= HYSTERESIS_CONTACT_M:
        _close_contact(key)


def _close_contact(key):

    e = _state
    c = e.ongoing.pop(key)

    tipo = key[0]
    robots = (e.names[key[1]] if tipo == "obstaculo"
              else f"{e.names[key[1]]}-{e.names[key[2]]}")

    end = e.t()

    row = {"etapa": c["etapa"], "fase": c["fase"], "paso": c["paso"], "tipo": tipo,
            "robots": robots, "t_inicio_s": round(c["start"], 2), "t_fin_s": round(end, 2),
            "duracion_s": round(end - c["start"], 2), "solape_max_m": round(-c["min"], 4),
            "x": round(c["x"], 3), "y": round(c["y"], 3)}

    e.contacts.append(row)
    e.w_count.writerow([row[k] for k in ["etapa", "fase", "paso", "tipo", "robots", "t_inicio_s",
                                         "t_fin_s", "duracion_s", "solape_max_m", "x", "y"]])
    e.f_count.flush()

    event("contacto", class_of=tipo, robots=robots, overlap_max_m=row["solape_max_m"],
           duration_s=row["duracion_s"])


def sample(positions, goals):
    """
    One control iteration: contacts on every call, trajectory every
    SAMPLING_TRAJECTORY calls.

    Arguments:

        positions (List) = measured [x, y, ...] of every robot
        goals      (List) = point each robot is driving to
    """
    if _state is None:
        return

    e = _state
    e.iteration += 1

    key_phase = (e.stage, e.phase)
    n = len(positions)

    for i in range(n):

        px, py = positions[i][0], positions[i][1]

        clearance = min(math.hypot(max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1))
                      for x0, x1, y0, y1 in e.rectangles) - e.radius

        e.min_obstacle[key_phase] = min(e.min_obstacle.get(key_phase, math.inf), clearance)

        _follow_contact(("obstaculo", i), clearance, px, py)

    for i in range(n):
        for j in range(i + 1, n):

            clearance = math.hypot(positions[i][0] - positions[j][0],
                                 positions[i][1] - positions[j][1]) - 2.0 * e.radius

            e.min_robots[key_phase] = min(e.min_robots.get(key_phase, math.inf), clearance)

            _follow_contact(("robot", i, j), clearance,
                             (positions[i][0] + positions[j][0]) / 2.0,
                             (positions[i][1] + positions[j][1]) / 2.0)

    if e.iteration % SAMPLING_TRAJECTORY == 0:

        t = f"{e.t():.2f}"

        for i in range(n):
            e.w_tray.writerow([t, e.stage, e.phase, e.step, e.iteration, e.names[i],
                               f"{positions[i][0]:.4f}", f"{positions[i][1]:.4f}",
                               f"{float(goals[i][0]):.4f}", f"{float(goals[i][1]):.4f}"])

        if e.iteration % (SAMPLING_TRAJECTORY * 50) == 0:
            e.f_tray.flush()


def arrivals(goals, distances, rounds_extra, threshold):
    """Final distance of every robot to its goal when a regroup move or inspection ends."""

    if _state is None:
        return

    e = _state

    for r, (goal, distance) in enumerate(zip(goals, distances)):

        row = {"etapa": e.stage, "fase": e.phase, "robot": e.names[r],
                "x_meta": round(float(goal[0]), 3), "y_meta": round(float(goal[1]), 3),
                "distancia_final_m": round(distance, 3), "llego": distance < threshold,
                "rondas_extra": rounds_extra}

        e.arrivals.append(row)
        e.w_arrival.writerow([f"{e.t():.2f}"] + [row[k] for k in ["etapa", "fase", "robot", "x_meta",
                                                                "y_meta", "distancia_final_m",
                                                                "llego", "rondas_extra"]])

    e.f_arrival.flush()


def _round_off(value, figures=4):
    return None if value is None or value == math.inf else round(value, figures)


def finish(stages_requested=None, stages_completed=None, failure=None,
              summary_formation=None, summary_clearance=None, files=()):
    """
    Closes the run: summary, copies of the per-run CSVs, row in the campaign table.

    Arguments:

        etapas_pedidas, etapas_completadas (Integer) = stages asked for and finished
        failure             (String) = cause when the run stopped early, else None
        summary_formation (Dict)   = RecordFormation.resumen()
        summary_clearance   (Dict)   = RecordFormation.summary_clearance()
        files          (List)   = (source path, name inside the run folder) pairs

    Return:

        (String) = folder of the run, None when nothing was being recorded
    """
    global _state

    if _state is None:
        return None

    e = _state

    _close_phase()

    for key in list(e.ongoing):
        _close_contact(key)

    for origin, destination in files:
        if origin and os.path.isfile(origin):
            shutil.copy(origin, os.path.join(e.folder, destination))

    summary_formation = summary_formation or {}
    summary_clearance = summary_clearance or {}

    def accum_phase(name):
        return round(sum(v for (et, f), v in e.duration_phase.items() if f == name), 1)

    def minimum(table, name=None):
        values = [v for (et, f), v in table.items() if name is None or f == name]
        return _round_off(min(values)) if values else None

    inspections = [ll for ll in e.arrivals if ll["fase"] == "inspeccion"]

    row = {
        "carpeta": os.path.basename(e.folder),
        "fecha_inicio": e.data["fecha_inicio"],
        "variante": e.data["variante"],
        "escena": e.data["escena"],
        "repeticion": e.data["repeticion"],
        "etapas_pedidas": stages_requested,
        "etapas_completadas": stages_completed,
        "fallo": failure or "",
        "duracion_total_s": round(e.t(), 1),
        "duraciones_etapas_s": ";".join(f"{e.duration_stage[k]:.1f}" for k in sorted(e.duration_stage)),
        "duracion_formacion_s": accum_phase("formacion"),
        "duracion_reagrupamiento_s": accum_phase("reagrupamiento"),
        "duracion_inspeccion_s": accum_phase("inspeccion"),
        "contactos_total": len(e.contacts),
        "contactos_obstaculo": sum(1 for c in e.contacts if c["tipo"] == "obstaculo"),
        "contactos_robot": sum(1 for c in e.contacts if c["tipo"] == "robot"),
        "contactos_formacion": sum(1 for c in e.contacts if c["fase"] == "formacion"),
        "contactos_reagrupamiento": sum(1 for c in e.contacts if c["fase"] == "reagrupamiento"),
        "contactos_inspeccion": sum(1 for c in e.contacts if c["fase"] == "inspeccion"),
        "tiempo_en_contacto_s": round(sum(c["duracion_s"] for c in e.contacts), 2),
        "solape_maximo_m": max((c["solape_max_m"] for c in e.contacts), default=0.0),
        "holgura_min_obstaculo_m": minimum(e.min_obstacle),
        "holgura_min_robots_m": minimum(e.min_robots),
        "llegadas_total": len(inspections),
        "llegadas_fallidas": sum(1 for ll in inspections if not ll["llego"]),
        "distancia_final_max_m": max((ll["distancia_final_m"] for ll in inspections), default=None),
        "rondas_extra": e.count["espera_punto_final"],
        "waypoints_no_alcanzados": e.count["waypoint_no_alcanzado"],
        "cambios_formacion": e.count["cambio_formacion"],
        "retenciones": e.count["retencion_n_gone"],
        "relajaciones_por_tope": e.count["relajacion_por_tope"],
        "error_formacion_medio_m": _round_off(summary_formation.get("error_medio_m")),
        "error_formacion_max_m": _round_off(summary_formation.get("error_max_m")),
        "error_formacion_rms_m": _round_off(summary_formation.get("error_rms_m")),
        "cohesion_pct": _round_off(summary_formation.get("cohesion_pct"), 2),
        "holgura_ir_min_m": _round_off(summary_clearance.get("holgura_min_m")),
        "holgura_ir_media_m": _round_off(summary_clearance.get("holgura_media_m")),
    }

    for name in PHASES_SUMMARY:
        row[f"holgura_min_obstaculo_{name}_m"] = minimum(e.min_obstacle, name)
        row[f"holgura_min_robots_{name}_m"] = minimum(e.min_robots, name)

    summary = {
        "resumen": row,
        "por_etapa_y_fase": [
            {"etapa": et, "fase": f, "duracion_s": round(v, 2),
             "holgura_min_obstaculo_m": _round_off(e.min_obstacle.get((et, f))),
             "holgura_min_robots_m": _round_off(e.min_robots.get((et, f)))}
            for (et, f), v in sorted(e.duration_phase.items())],
        "contactos": e.contacts,
        "llegadas": e.arrivals,
        "conteo_eventos": dict(e.count),
        "metricas_formacion": summary_formation,
        "holgura_infrarrojos": summary_clearance,
        "iteraciones_de_control": e.iteration,
    }

    event("fin_corrida", stages_completed=stages_completed, failure=failure or "")

    with open(os.path.join(e.folder, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    path_campaign = os.path.join(e.data["carpeta_base"], "resumen_campana.csv")
    new = not os.path.isfile(path_campaign)

    with open(path_campaign, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS_CAMPAIGN, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)

    for fh in (e.f_tray, e.f_count, e.f_even, e.f_arrival):
        fh.close()

    if isinstance(sys.stdout, _Duplicator):
        sys.stdout = sys.stdout.original
    if isinstance(sys.stderr, _Duplicator):
        sys.stderr = sys.stderr.original

    e.f_log.close()

    _state = None

    return e.folder
