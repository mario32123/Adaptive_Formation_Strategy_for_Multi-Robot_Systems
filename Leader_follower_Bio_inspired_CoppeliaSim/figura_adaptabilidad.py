"""
@file figura_adaptabilidad.py
@brief Figure of the adaptability run: incorporation of a new agent and leader failure.

The adaptability scenarios were illustrated with screenshots of CoppeliaSim, which
show what happened but not where it happened. This draws the two events from the
measured trajectories of one run (trayectorias.csv) over the layout of the scenario
as Scenery.py draws it, and marks the step at which each event took place, taken
from the events of that same run (eventos.csv).

Panel (a) is the first stage, in which the free agent joins the swarm as the tail.
Panel (b) is the second stage, in which the leader stops halfway along its route:
the route of the robot that takes over is drawn from the point of the takeover.

Output, straight into the article folder:

    16.Fig_adaptability_incorporation.pdf
    17.Fig_adaptability_leader_failure.pdf

PNG previews go to figures/.

Usage:
    python figura_adaptabilidad.py                 # the newest -fall run
    python figura_adaptabilidad.py resultados_corridas/20260917_..._scene_1

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import glob
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import Libraries.Scenery as sc

CARPETA_ARTICULO = os.path.join("..", "IEEE_Access_Swarm_Cut_NoAlg")
CARPETA_VISTAS = "figures"

### Type sizes of the figures they sit beside, shown at a third of the text width ###

TAM_EJES = 18
TAM_MARCAS = 12
TAM_LEYENDA = 12

### One colour per robot, in the order of the chain: tail first, leader last ###

COLORES = ["#D55E00", "#009E73", "#0072B2", "#7A00B2"]


def filas(carpeta, nombre):

    with io.open(os.path.join(carpeta, nombre), encoding="utf-8", newline="") as archivo:
        return list(csv.DictReader(archivo))


def eventos(carpeta, tipo, etapa=None):

    salida = []

    for fila in filas(carpeta, "eventos.csv"):

        if fila["tipo"] != tipo or (etapa is not None and int(fila["etapa"]) != etapa):
            continue

        detalle = json.loads(fila["detalle"]) if fila["detalle"].startswith("{") else {}
        detalle["paso"] = detalle.get("paso", fila["paso"])
        salida.append(detalle)

    return salida


def trayectorias(carpeta, etapa, fases=("formacion",), desde=None, hasta=None, ruta=None):
    """Measured path of every robot in a stage, in the order of the chain.

    A stage whose leader fails is driven in two parts, and the second counts its
    waypoints from one again, so 'ruta' selects the part: 0 is the route planned at
    the start of the stage and 1 the one the new leader plans. Without it the whole
    stage is returned, and 'desde' and 'hasta' then apply to every part.
    """

    rutas = {}
    indice = 0
    anterior = 0

    for fila in filas(carpeta, "trayectorias.csv"):

        if int(fila["etapa"]) != etapa or fila["fase"] not in fases:
            continue

        paso = int(fila["paso"])

        if paso < anterior:
            indice = indice + 1

        anterior = paso

        if ruta is not None and indice != ruta:
            continue

        if desde is not None and paso < desde:
            continue

        if hasta is not None and paso > hasta:
            continue

        rutas.setdefault(fila["robot"], ([], []))
        rutas[fila["robot"]][0].append(float(fila["x"]))
        rutas[fila["robot"]][1].append(float(fila["y"]))

    return rutas


def lienzo(escena):
    """The layout of the scenario, drawn by the same code the simulations use."""

    getattr(sc.Scenary(), escena)(1)

    figura = plt.gcf()
    eje = figura.gca()

    eje.set_title("")
    eje.set_xlabel("X (m)", fontsize=TAM_EJES)
    eje.set_ylabel("Y (m)", fontsize=TAM_EJES)
    eje.tick_params(labelsize=TAM_MARCAS)
    eje.set_aspect("equal")

    leyenda = eje.get_legend()

    if leyenda is not None:
        leyenda.remove()

    return figura, eje


def inspeccion(eje, carpeta, etapa, orden, manejadores):
    """The inspection of the stage, dotted: where each robot ends and what it reaches."""

    rutas = trayectorias(carpeta, etapa, fases=("inspeccion",))

    for i, robot in enumerate(orden):

        if robot not in rutas:
            continue

        x, y = rutas[robot]

        eje.plot(x, y, ":", color=COLORES[i], linewidth=1.4)
        eje.plot(x[-1], y[-1], "s", color=COLORES[i], markersize=7, zorder=4)

    trazo, = eje.plot([], [], ":", color="0.35", linewidth=1.4, label="inspection")
    manejadores.append(trazo)


def leyenda(eje, manejadores):
    """Legend of the trajectories only: every object of the layout carries a label
    of its own, and a legend built from the axes would list the twenty of them."""

    eje.legend(handles=manejadores, fontsize=TAM_LEYENDA, loc="upper center",
               bbox_to_anchor=(0.5, -0.14), ncol=2, framealpha=0.9)


def guardar(figura, nombre):

    figura.savefig(os.path.join(CARPETA_ARTICULO, nombre + ".pdf"), bbox_inches="tight")
    figura.savefig(os.path.join(CARPETA_VISTAS, nombre + ".png"), dpi=150, bbox_inches="tight")
    plt.close(figura)

    print("escrito", nombre)


def panel_incorporacion(carpeta, orden, escena):
    """Stage 1: the free agent drives its own route and joins the swarm as the tail."""

    incorporaciones = eventos(carpeta, "incorporacion", 1)

    if not incorporaciones:
        print("the run has no incorporation event; panel (a) is skipped")
        return

    paso = int(incorporaciones[0]["paso"])
    agente = incorporaciones[0]["robot"]

    figura, eje = lienzo(escena)

    rutas = trayectorias(carpeta, 1)
    manejadores = []

    for i, robot in enumerate(orden):

        if robot not in rutas:
            continue

        x, y = rutas[robot]

        ### The agent is drawn dashed while it is not a member, solid afterwards ###

        if robot == agente:

            antes = trayectorias(carpeta, 1, hasta=paso - 1).get(robot, ([], []))
            despues = trayectorias(carpeta, 1, desde=paso).get(robot, ([], []))

            trazo, = eje.plot(antes[0], antes[1], "--", color=COLORES[i], linewidth=1.6,
                              label="%s (free agent)" % robot)
            eje.plot(despues[0], despues[1], "-", color=COLORES[i], linewidth=1.6)
        else:
            trazo, = eje.plot(x, y, "-", color=COLORES[i], linewidth=1.6, label=robot)

        manejadores.append(trazo)

        eje.plot(x[0], y[0], "o", color=COLORES[i], markersize=6)

    ### Where it joined, from the event of the run ###

    union = trayectorias(carpeta, 1, desde=paso, hasta=paso).get(agente, ([], []))

    if union[0]:
        marca, = eje.plot(union[0][0], union[1][0], "*", color="k", markersize=16, zorder=5,
                          label="incorporation (step %d)" % paso)
        manejadores.append(marca)

    inspeccion(eje, carpeta, 1, orden, manejadores)

    leyenda(eje, manejadores)

    guardar(figura, "16.Fig_adaptability_incorporation")


def panel_fallo(carpeta, orden, escena):
    """Stage 2: the leader stops and the nearest member leads the rest of the stage."""

    fallos = eventos(carpeta, "fallo_lider", 2)
    detecciones = eventos(carpeta, "fallo_lider_detectado", 2)

    if not fallos:
        print("the run has no leader failure event; panel (b) is skipped")
        return

    paso = int(fallos[0]["paso"])
    caido = fallos[0]["robot"]
    nuevo = detecciones[0]["nuevo_lider"] if detecciones else None

    figura, eje = lienzo(escena)

    rutas = trayectorias(carpeta, 2)
    manejadores = []

    for i, robot in enumerate(orden):

        if robot not in rutas:
            continue

        x, y = rutas[robot]

        etiqueta = robot

        if robot == caido:
            etiqueta = "%s (leader, fails)" % robot
        elif robot == nuevo:
            etiqueta = "%s (takes the lead)" % robot

        trazo, = eje.plot(x, y, "-", color=COLORES[i], linewidth=1.6, label=etiqueta)
        eje.plot(x[0], y[0], "o", color=COLORES[i], markersize=6)

        manejadores.append(trazo)

    ### Where the leader stopped, and where the swarm noticed ###

    parada = fallos[0].get("posicion")

    if parada:
        marca, = eje.plot(parada[0], parada[1], "X", color="k", markersize=14, zorder=5,
                          label="leader fails (step %d)" % paso)
        manejadores.append(marca)

    if detecciones and nuevo in rutas:

        ### Where the new leader stood when it took over: the start of the route it
        ### planned. The steps between the failure and the takeover are short, as the
        ### followers are already at set points that a stopped leader no longer moves,
        ### and the trajectory, sampled every four control iterations, can miss them.

        tras = trayectorias(carpeta, 2, ruta=1).get(nuevo, ([], []))

        if tras[0]:
            marca, = eje.plot(tras[0][0], tras[1][0], "^", color="k", markersize=11, zorder=5,
                              label="takeover (%.0f s later)"
                                    % detecciones[0].get("segundos", 0.0))
            manejadores.append(marca)

    inspeccion(eje, carpeta, 2, orden, manejadores)

    leyenda(eje, manejadores)

    guardar(figura, "17.Fig_adaptability_leader_failure")


if __name__ == "__main__":

    argumentos = sys.argv[1:]

    if argumentos:
        carpeta = argumentos[0]
    else:
        import rutas_corridas

        candidatos = rutas_corridas.buscar("*-fall*")

        if not candidatos:
            raise SystemExit("No run with a leader failure in resultados_corridas")

        carpeta = candidatos[-1]

    print("run:", os.path.basename(carpeta))

    configuracion = json.load(io.open(os.path.join(carpeta, "configuracion.json"),
                                      encoding="utf-8"))

    orden = configuracion["constantes"]["Swarm_controller_coppeliasim"]["NOMBRES_ROBOTS"]
    escena = configuracion["escena"]

    os.makedirs(CARPETA_VISTAS, exist_ok=True)

    panel_incorporacion(carpeta, orden, escena)
    panel_fallo(carpeta, orden, escena)
