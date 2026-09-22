"""
@file figure_adaptability.py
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
    python figure_adaptability.py                 # the newest -fall run
    python figure_adaptability.py run_records/20260917_..._scene_1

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

FOLDER_PAPER = os.path.join("..", "IEEE_Access_Swarm_Cut_NoAlg")
FOLDER_SEEN = "figures"

### Type sizes of the figures they sit beside, shown at a third of the text width ###

SIZE_AXES = 18
SIZE_MARKS = 12
SIZE_LEGEND = 12

### One colour per robot, in the order of the chain: tail first, leader last ###

COLORS = ["#D55E00", "#009E73", "#0072B2", "#7A00B2"]


def rows(folder, name):

    with io.open(os.path.join(folder, name), encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def events(folder, tipo, stage=None):

    output = []

    for row in rows(folder, "eventos.csv"):

        if row["tipo"] != tipo or (stage is not None and int(row["etapa"]) != stage):
            continue

        detail = json.loads(row["detalle"]) if row["detalle"].startswith("{") else {}
        detail["paso"] = detail.get("paso", row["paso"])
        output.append(detail)

    return output


def trajectories(folder, stage, phases=("formacion",), since=None, until=None, path=None):
    """Measured path of every robot in a stage, in the order of the chain.

    A stage whose leader fails is driven in two parts, and the second counts its
    waypoints from one again, so 'path' selects the part: 0 is the route planned at
    the start of the stage and 1 the one the new leader plans. Without it the whole
    stage is returned, and 'since' and 'until' then apply to every part.
    """

    paths = {}
    index = 0
    previous = 0

    for row in rows(folder, "trayectorias.csv"):

        if int(row["etapa"]) != stage or row["fase"] not in phases:
            continue

        step = int(row["paso"])

        if step < previous:
            index = index + 1

        previous = step

        if path is not None and index != path:
            continue

        if since is not None and step < since:
            continue

        if until is not None and step > until:
            continue

        paths.setdefault(row["robot"], ([], []))
        paths[row["robot"]][0].append(float(row["x"]))
        paths[row["robot"]][1].append(float(row["y"]))

    return paths


def canvas(scene):
    """The layout of the scenario, drawn by the same code the simulations use."""

    getattr(sc.Scenery(), scene)(1)

    figure = plt.gcf()
    axis = figure.gca()

    axis.set_title("")
    axis.set_xlabel("X (m)", fontsize=SIZE_AXES)
    axis.set_ylabel("Y (m)", fontsize=SIZE_AXES)
    axis.tick_params(labelsize=SIZE_MARKS)
    axis.set_aspect("equal")

    legend = axis.get_legend()

    if legend is not None:
        legend.remove()

    return figure, axis


def inspection(axis, folder, stage, order, handlers):
    """The inspection of the stage, dotted: where each robot ends and what it reaches."""

    paths = trajectories(folder, stage, phases=("inspeccion",))

    for i, robot in enumerate(order):

        if robot not in paths:
            continue

        x, y = paths[robot]

        axis.plot(x, y, ":", color=COLORS[i], linewidth=1.4)
        axis.plot(x[-1], y[-1], "s", color=COLORS[i], markersize=7, zorder=4)

    stroke, = axis.plot([], [], ":", color="0.35", linewidth=1.4, label="inspection")
    handlers.append(stroke)


def legend(axis, handlers):
    """Legend of the trajectories only: every object of the layout carries a label
    of its own, and a legend built from the axes would list the twenty of them."""

    axis.legend(handles=handlers, fontsize=SIZE_LEGEND, loc="upper center",
               bbox_to_anchor=(0.5, -0.14), ncol=2, framealpha=0.9)


def save(figure, name):

    figure.savefig(os.path.join(FOLDER_PAPER, name + ".pdf"), bbox_inches="tight")
    figure.savefig(os.path.join(FOLDER_SEEN, name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(figure)

    print("escrito", name)


def panel_joining(folder, order, scene):
    """Stage 1: the free agent drives its own route and joins the swarm as the tail."""

    joinings = events(folder, "incorporacion", 1)

    if not joinings:
        print("the run has no incorporation event; panel (a) is skipped")
        return

    step = int(joinings[0]["paso"])
    agent = joinings[0]["robot"]

    figure, axis = canvas(scene)

    paths = trajectories(folder, 1)
    handlers = []

    for i, robot in enumerate(order):

        if robot not in paths:
            continue

        x, y = paths[robot]

        ### The agent is drawn dashed while it is not a member, solid afterwards ###

        if robot == agent:

            before = trajectories(folder, 1, until=step - 1).get(robot, ([], []))
            after = trajectories(folder, 1, since=step).get(robot, ([], []))

            stroke, = axis.plot(before[0], before[1], "--", color=COLORS[i], linewidth=1.6,
                              label="%s (free agent)" % robot)
            axis.plot(after[0], after[1], "-", color=COLORS[i], linewidth=1.6)
        else:
            stroke, = axis.plot(x, y, "-", color=COLORS[i], linewidth=1.6, label=robot)

        handlers.append(stroke)

        axis.plot(x[0], y[0], "o", color=COLORS[i], markersize=6)

    ### Where it joined, from the event of the run ###

    union = trajectories(folder, 1, since=step, until=step).get(agent, ([], []))

    if union[0]:
        mark, = axis.plot(union[0][0], union[1][0], "*", color="k", markersize=16, zorder=5,
                          label="incorporation (step %d)" % step)
        handlers.append(mark)

    inspection(axis, folder, 1, order, handlers)

    legend(axis, handlers)

    save(figure, "16.Fig_adaptability_incorporation")


def panel_failure(folder, order, scene):
    """Stage 2: the leader stops and the nearest member leads the rest of the stage."""

    failures = events(folder, "fallo_lider", 2)
    detections = events(folder, "fallo_lider_detectado", 2)

    if not failures:
        print("the run has no leader failure event; panel (b) is skipped")
        return

    step = int(failures[0]["paso"])
    fallen = failures[0]["robot"]
    new = detections[0]["nuevo_lider"] if detections else None

    figure, axis = canvas(scene)

    paths = trajectories(folder, 2)
    handlers = []

    for i, robot in enumerate(order):

        if robot not in paths:
            continue

        x, y = paths[robot]

        label = robot

        if robot == fallen:
            label = "%s (leader, fails)" % robot
        elif robot == new:
            label = "%s (takes the lead)" % robot

        stroke, = axis.plot(x, y, "-", color=COLORS[i], linewidth=1.6, label=label)
        axis.plot(x[0], y[0], "o", color=COLORS[i], markersize=6)

        handlers.append(stroke)

    ### Where the leader stopped, and where the swarm noticed ###

    stop = failures[0].get("posicion")

    if stop:
        mark, = axis.plot(stop[0], stop[1], "X", color="k", markersize=14, zorder=5,
                          label="leader fails (step %d)" % step)
        handlers.append(mark)

    if detections and new in paths:

        ### Where the new leader stood when it took over: the start of the route it
        ### planned. The steps between the failure and the takeover are short, as the
        ### followers are already at set points that a stopped leader no longer moves,
        ### and the trajectory, sampled every four control iterations, can miss them.

        past = trajectories(folder, 2, path=1).get(new, ([], []))

        if past[0]:
            mark, = axis.plot(past[0][0], past[1][0], "^", color="k", markersize=11, zorder=5,
                              label="takeover (%.0f s later)"
                                    % detections[0].get("segundos", 0.0))
            handlers.append(mark)

    inspection(axis, folder, 2, order, handlers)

    legend(axis, handlers)

    save(figure, "17.Fig_adaptability_leader_failure")


if __name__ == "__main__":

    arguments = sys.argv[1:]

    if arguments:
        folder = arguments[0]
    else:
        import run_paths

        candidates = run_paths.find("*-fall*")

        if not candidates:
            raise SystemExit("No run with a leader failure in run_records")

        folder = candidates[-1]

    print("run:", os.path.basename(folder))

    config = json.load(io.open(os.path.join(folder, "configuracion.json"),
                                      encoding="utf-8"))

    ### The runs published with the article recorded this constant under its
    ### Spanish name, so both spellings are accepted ###

    constants = config["constantes"]["Swarm_controller_coppeliasim"]
    order = constants.get("NAMES_ROBOTS") or constants["NOMBRES_ROBOTS"]
    scene = config["escena"]

    os.makedirs(FOLDER_SEEN, exist_ok=True)

    panel_joining(folder, order, scene)
    panel_failure(folder, order, scene)
