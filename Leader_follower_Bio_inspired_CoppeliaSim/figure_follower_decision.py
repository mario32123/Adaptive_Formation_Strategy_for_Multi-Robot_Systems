"""
@file figure_follower_decision.py
@brief Figure of one follower's decision at a single control step.

What it replaces
----------------
The previous figure of this subsection drew the whole factory floor with the swarm
as a cluster of three dots in one corner, so the subject of the figure occupied a
few percent of the canvas and its error arrows were unreadable at column width.
It also illustrated the per-axis errors of the older formulation, which the section
no longer uses.

What it shows instead
---------------------
    (a) the geometry the controller actually works with: the follower, its heading,
        the infrared fan with the distances it measures, the targets induced by the
        visible neighbours, the bounded search box, and the step finally taken.

    (b) the cost over that same box, evaluated with the real cost function, so the
        reader can see the basin of the cohesion term deformed by the obstacle
        term and cut by the infeasible region. This is the evidence for the claim
        that the problem is neither convex nor differentiable.

Output:
    figures/follower_decision_a.pdf and figures/follower_decision_b.pdf (and .png),
    one per subfigure; the letters and descriptions live in the LaTeX subcaptions.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

import Libraries.Bioinspired_Algorithm as PA
import Libraries.Formation_Metrics as MF
import Libraries.Swarm_controller_coppeliasim as SW


FOLDER = "figures"
RESOLUTION = 240

### The deployed controller is V3, which adds the inter-agent constraint to the
### obstacle one. That term is what makes the feasible set non-convex: it removes
### a disc around each teammate, so the admissible steps are the search box minus
### discs. Drawing the landscape without it would show a convex basin and would
### not support what the text claims.

WEIGHT_COLLISION_V3 = 1.0

### Column-width figure for a two-column layout, so the type stays legible ###

SIZE_LABEL = 11
SIZE_TICK = 9
SIZE_TITLE = 11
SIZE_ANNOTATION = 8.5


def config():
    """
    The instant drawn: a follower trailing its neighbours with a wall ahead.

    Both terms of the cost are active here, which is the point: with a clear path
    the problem collapses to the convex cohesion term and there would be nothing
    to show.

    Return:

        (Dict) = positions, formation offsets, targets and infrared readings
    """
    x_robots = [1.00, 1.26, 1.70]
    y_robots = [1.00, 1.08, 1.30]

    ### The controlled robot is the tail of the chain ###

    k = 0

    offsets_x, offsets_y = MF.offsets_formation("Line_x", 3, 1)

    targets = SW.targets_of_formation(x_robots, y_robots, k,
                                          offsets_x, offsets_y,
                                          radius=SW.RADIUS_SWARM_M,
                                          only_first_neighbor=False)

    ### A wall ahead and slightly to the left: the two middle sensors see it ###

    readings = [None, 0.34, 0.30, None]

    return {
        "x": x_robots,
        "y": y_robots,
        "k": k,
        "targets": targets,
        "readings": readings,
        "phi": 0.0,
    }


def landscape(cfg):
    """Evaluates the real cost over the whole search box."""

    functions = PA.functions()
    step_max = PA.STEP_MAX_FOLLOWER_M

    axes = np.linspace(-step_max, step_max, RESOLUTION)
    DX, DY = np.meshgrid(axes, axes)
    Z = np.zeros_like(DX)

    angles = [math.radians(a) for a in SW.ANGLES_IR_DEG]

    for i in range(DX.shape[0]):
        for j in range(DX.shape[1]):

            Z[i, j] = functions.function_swarm_controller_2D(
                cfg["x"], cfg["y"], cfg["k"], [DX[i, j], DY[i, j]],
                cfg["targets"],
                SW.WEIGHT_COHESION, WEIGHT_COLLISION_V3, SW.DISTANCE_SAFETY_M,
                weight_obstacles=SW.WEIGHT_OBSTACLES,
                weight_turn=0.0,
                phi_robot=cfg["phi"],
                readings_ir=cfg["readings"],
                angles_ir=angles,
                threshold_ir=SW.THRESHOLD_IR_M)

    return axes, DX, DY, Z


def draw_geometry(ax, cfg, step_chosen):
    """Panel (a): what the controller sees and what it decides."""

    x_robots, y_robots, k = cfg["x"], cfg["y"], cfg["k"]
    angles = [math.radians(a) for a in SW.ANGLES_IR_DEG]

    ### Neighbours ###

    for j in range(len(x_robots)):

        if j == k:
            continue

        es_leader = (j == len(x_robots) - 1)

        ax.plot(x_robots[j], y_robots[j], marker="o", markersize=11,
                markerfacecolor="#2B5D8C" if es_leader else "#C0392B",
                markeredgecolor="black", markeredgewidth=0.8, linestyle="none",
                zorder=4)

        ax.annotate("leader" if es_leader else f"F{len(x_robots) - 1 - j}",
                    (x_robots[j], y_robots[j]), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=SIZE_ANNOTATION)

    ### Targets induced by each visible neighbour ###

    for index, (target_x, target_y) in enumerate(cfg["targets"]):

        ax.plot(target_x, target_y, marker="x", markersize=9,
                color="#1B7F5C", markeredgewidth=2.0, linestyle="none",
                zorder=5,
                label="targets $\\mathbf{g}_k^{\\,j}$" if index == 0 else None)

    ### The infrared fan, drawn only where it actually detects ###

    for distance, angle in zip(cfg["readings"], angles):

        reach = distance if distance is not None else SW.THRESHOLD_IR_M
        detects = distance is not None

        theta = cfg["phi"] + SW.SIGN_ANGLE_IR * angle
        extreme_x = x_robots[k] + reach * math.cos(theta)
        extreme_y = y_robots[k] + reach * math.sin(theta)

        ax.plot([x_robots[k], extreme_x], [y_robots[k], extreme_y],
                linestyle="-" if detects else ":",
                color="#B3541E" if detects else "0.6",
                linewidth=1.6 if detects else 1.0, zorder=3)

        if detects:
            ax.plot(extreme_x, extreme_y, marker="s", markersize=4,
                    color="#B3541E", zorder=4)
            ax.annotate(f"{distance:.2f} m", (extreme_x, extreme_y),
                        textcoords="offset points", xytext=(6, 2),
                        fontsize=SIZE_ANNOTATION - 0.5, color="#B3541E")

    ### The controlled robot ###

    ax.plot(x_robots[k], y_robots[k], marker="o", markersize=11,
            markerfacecolor="#C0392B", markeredgecolor="black",
            markeredgewidth=1.4, linestyle="none", zorder=6)

    ax.annotate("F2", (x_robots[k], y_robots[k]), textcoords="offset points",
                xytext=(-13, -4), ha="center", fontsize=SIZE_ANNOTATION,
                fontweight="bold")

    ### The disc each teammate removes from the admissible set.
    ###
    ### This is the term that makes the problem non-convex, so it has to be
    ### visible: the feasible set is the search box minus one disc per teammate,
    ### and the segment joining two admissible steps can pass through one.

    for j in range(len(x_robots)):

        if j == k:
            continue

        ax.add_patch(Circle((x_robots[j], y_robots[j]), SW.DISTANCE_SAFETY_M,
                            facecolor="#B3541E", edgecolor="#B3541E",
                            linestyle="--", linewidth=1.3, alpha=0.13, zorder=1))

        ax.add_patch(Circle((x_robots[j], y_robots[j]), SW.DISTANCE_SAFETY_M,
                            facecolor="none", edgecolor="#B3541E",
                            linestyle="--", linewidth=1.3, zorder=2))

    ### The search box, which is the whole decision space ###

    step_max = PA.STEP_MAX_FOLLOWER_M

    ax.add_patch(Rectangle((x_robots[k] - step_max, y_robots[k] - step_max),
                           2 * step_max, 2 * step_max,
                           fill=False, edgecolor="0.35", linestyle="--",
                           linewidth=1.1, zorder=2))

    ax.annotate("search box",
                (x_robots[k] - step_max, y_robots[k] - step_max),
                textcoords="offset points", xytext=(3, 4),
                fontsize=SIZE_ANNOTATION - 0.5, color="0.3")

    ### The step actually taken ###

    ax.annotate("", xy=(x_robots[k] + step_chosen[0],
                        y_robots[k] + step_chosen[1]),
                xytext=(x_robots[k], y_robots[k]),
                arrowprops=dict(arrowstyle="-|>", linewidth=2.2,
                                color="#1B7F5C", mutation_scale=16),
                zorder=7)

    ax.set_xlabel("$x$ (m)", fontsize=SIZE_LABEL)
    ax.set_ylabel("$y$ (m)", fontsize=SIZE_LABEL)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=SIZE_TICK)
    ax.grid(alpha=0.25, linewidth=0.6)

    ### Room above the box for the legend and the leader marker ###

    ax.set_xlim(x_robots[k] - step_max - 0.10, max(x_robots) + 0.18)
    ax.set_ylim(y_robots[k] - step_max - 0.06, y_robots[k] + step_max + 0.24)

    ax.legend(fontsize=SIZE_ANNOTATION - 0.5, loc="upper left",
              framealpha=0.93, handlelength=1.2, borderpad=0.4)


def draw_landscape(ax, fig, cfg, DX, DY, Z, step_chosen):
    """Panel (b): the cost over the search box, with the infeasible region."""

    ### Infeasible candidates carry a flat penalty orders of magnitude above the
    ### rest, so plotting them raw would flatten everything else into one colour.
    ### They are masked out and drawn as a hatched region instead.

    threshold_infeasible = min(SW.WEIGHT_OBSTACLES,
                            WEIGHT_COLLISION_V3) * PA.PENALTY_STEP_INFEASIBLE * 0.5
    feasible = Z < threshold_infeasible

    Z_drawing = np.where(feasible, Z, np.nan)

    map = ax.contourf(DX, DY, Z_drawing, levels=26, cmap="viridis")
    ax.contour(DX, DY, Z_drawing, levels=13, colors="white",
               linewidths=0.7, alpha=0.5)

    ### The excluded set, which is what the constraint removes ###

    ax.contourf(DX, DY, (~feasible).astype(float), levels=[0.5, 1.5],
                colors="none", hatches=["///"], zorder=3)
    ax.contour(DX, DY, (~feasible).astype(float), levels=[0.5],
               colors="#B3541E", linewidths=1.6, zorder=4)

    ### Where the optimizer landed ###

    ax.plot(step_chosen[0], step_chosen[1], marker="o", markersize=9,
            markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=1.8, linestyle="none", zorder=6,
            label="step taken")

    ax.set_xlabel("$\\Delta x$ (m)", fontsize=SIZE_LABEL)
    ax.set_ylabel("$\\Delta y$ (m)", fontsize=SIZE_LABEL)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=SIZE_TICK)

    ### The -0.4 of both axes met at the lower-left corner; the y one is dropped ###

    ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])

    bar = fig.colorbar(map, ax=ax, fraction=0.046, pad=0.03)
    bar.ax.tick_params(labelsize=SIZE_TICK)
    bar.set_label("cost", fontsize=SIZE_LABEL - 1)

    ax.legend(fontsize=SIZE_ANNOTATION, loc="lower left", framealpha=0.93)


if __name__ == "__main__":

    plt.rcParams.update({
        "font.family": "serif",
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    cfg = config()

    print(f"robot controlado : F2 en ({cfg['x'][0]:.2f}, {cfg['y'][0]:.2f})")
    print(f"objetivos        : "
          f"{[(round(a, 3), round(b, 3)) for a, b in cfg['targets']]}")
    print(f"readings IR      : {cfg['readings']}")

    axes, DX, DY, Z = landscape(cfg)

    ### The step the optimizer actually returns for this instant ###

    optimizer = PA.PSO()
    angles = [math.radians(a) for a in SW.ANGLES_IR_DEG]

    steps = []

    for _ in range(9):
        dx, dy, _ = optimizer.PSO_Controller_2D(
            cfg["x"], cfg["y"], cfg["k"], cfg["targets"],
            weight_cohesion=SW.WEIGHT_COHESION,
            weight_collision=WEIGHT_COLLISION_V3,
            distance_safety=SW.DISTANCE_SAFETY_M,
            weight_obstacles=SW.WEIGHT_OBSTACLES,
            phi_robot=cfg["phi"],
            readings_ir=cfg["readings"],
            angles_ir=angles,
            threshold_ir=SW.THRESHOLD_IR_M)
        steps.append((dx, dy))

    step_chosen = (sum(p[0] for p in steps) / len(steps),
                    sum(p[1] for p in steps) / len(steps))

    print(f"paso elegido     : ({step_chosen[0]:+.4f}, {step_chosen[1]:+.4f})")

    ### How much of the box the constraint removes, quoted in the caption ###

    threshold = min(SW.WEIGHT_OBSTACLES,
                 WEIGHT_COLLISION_V3) * PA.PENALTY_STEP_INFEASIBLE * 0.5
    fraction = 100.0 * float(np.mean(Z >= threshold))

    print(f"region infactible: {fraction:.1f} % de la caja de busqueda")

    ### One file per panel, placed side by side as subfigures in LaTeX: the letters
    ### and the descriptions go in the subcaptions, not inside the images.

    os.makedirs(FOLDER, exist_ok=True)

    fig_a, ax_a = plt.subplots(figsize=(3.5, 3.2), constrained_layout=True)
    draw_geometry(ax_a, cfg, step_chosen)

    fig_b, ax_b = plt.subplots(figsize=(3.7, 3.2), constrained_layout=True)
    draw_landscape(ax_b, fig_b, cfg, DX, DY, Z, step_chosen)

    for name, figure in (("follower_decision_a", fig_a), ("follower_decision_b", fig_b)):
        for extension in ("pdf", "png"):
            path = os.path.join(FOLDER, f"{name}.{extension}")
            figure.savefig(path, dpi=400, bbox_inches="tight")
            print(f"guardado: {path}")
