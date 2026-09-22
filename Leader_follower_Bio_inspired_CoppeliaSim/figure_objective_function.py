"""
@file figure_objective_function.py
@brief Renders the cost landscape of the Formation Controller.

Produces a two-panel figure comparing the cost function with and without the
inter-agent repulsion term, over the search space the optimizer actually explores
([-STEP_MAX, +STEP_MAX] in both axes).

The point of the figure is the shape: without repulsion the landscape is a single
convex basin with a closed-form minimum; with it, the landscape develops a barrier
and the feasible optimum moves away from the unconstrained one.

Output:
    figures/cost_landscape.pdf  and  .png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import Libraries.Bioinspired_Algorithm as PA
import Libraries.Formation_Metrics as MF
import Libraries.Swarm_controller_coppeliasim as SW


STEP_MAX = 0.4
RESOLUTION = 260
FOLDER = "figures"


def landscape(object_functions, x_robots, y_robots, k, targets,
            weight_collision, distance_safety):
    """Evaluates the cost over a grid of candidate steps."""

    grid_axis = np.linspace(-STEP_MAX, STEP_MAX, RESOLUTION)
    DX, DY = np.meshgrid(grid_axis, grid_axis)
    Z = np.zeros_like(DX)

    for i in range(DX.shape[0]):
        for j in range(DX.shape[1]):
            Z[i, j] = object_functions.function_swarm_controller_2D(
                x_robots, y_robots, k, [DX[i, j], DY[i, j]], targets,
                1.0, weight_collision, distance_safety)

    return grid_axis, DX, DY, Z


if __name__ == "__main__":

    functions = PA.functions()

    ### A conflicting instant, the one that produces collisions in practice:
    ### R1 has fallen behind and sits between R0 and the leader, so the slot the
    ### leader assigns to R0 is occupied by R1. Cohesion pulls R0 straight into
    ### its neighbour and only the repulsion term opposes that pull.

    x_robots = [1.00, 1.15, 1.75]
    y_robots = [1.00, 1.00, 1.00]
    k = 0

    offsets_x, offsets_y = MF.offsets_formation("Line_x", 3, 1)
    targets = SW.targets_of_formation(x_robots, y_robots, k, offsets_x, offsets_y,
                                          only_first_neighbor=False)

    print(f"robot controlado : R{k} en ({x_robots[k]:.2f}, {y_robots[k]:.2f})")
    print(f"objetivos        : {[(round(a, 3), round(b, 3)) for a, b in targets]}")

    grid_axis, DX, DY, Z_without = landscape(functions, x_robots, y_robots, k, targets,
                                  0.0, 0.0)
    grid_axis, DX, DY, Z_with = landscape(functions, x_robots, y_robots, k, targets,
                                  SW.WEIGHT_COLLISION if SW.WEIGHT_COLLISION > 0 else 8.0,
                                  SW.DISTANCE_SAFETY_M)

    ### Minima of each landscape ###

    i_without = np.unravel_index(np.argmin(Z_without), Z_without.shape)
    i_with = np.unravel_index(np.argmin(Z_with), Z_with.shape)

    print(f"minimo sin repulsion : ({DX[i_without]:+.3f}, {DY[i_without]:+.3f})  f = {Z_without[i_without]:.4f}")
    print(f"minimo con repulsion : ({DX[i_with]:+.3f}, {DY[i_with]:+.3f})  f = {Z_with[i_with]:.4f}")

    ### ------------------------------------------------------------------ ###

    ### Large type: these figures are meant to stay readable in a two-column
    ### layout and in slides, so the axis labels are set to SIZE_LABEL and the
    ### canvas is scaled accordingly instead of shrinking the text.

    SIZE_LABEL = 32
    SIZE_TICK = 24
    SIZE_TITLE = 30
    SIZE_LEGEND = 22

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": SIZE_TICK,
        "axes.linewidth": 1.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": SIZE_TICK,
        "ytick.labelsize": SIZE_TICK,
        "xtick.major.size": 7,
        "ytick.major.size": 7,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
    })

    fig, axes = plt.subplots(1, 2, figsize=(24, 10.5), constrained_layout=True)

    panels = [
        (axes[0], Z_without, i_without, "(a) cohesion only", None),
        (axes[1], Z_with, i_with, "(b) cohesion + inter-agent repulsion", None),
    ]

    for ax, Z, idx, title, _ in panels:

        map = ax.contourf(DX, DY, Z, levels=28, cmap="viridis")
        ax.contour(DX, DY, Z, levels=14, colors="white", linewidths=1.0, alpha=0.55)

        ### Global minimum of this landscape ###

        ax.plot(DX[idx], DY[idx], marker="o", markersize=20, markerfacecolor="white",
                markeredgecolor="black", markeredgewidth=3.0, linestyle="none",
                label="global minimum")

        ### Unconstrained optimum, for reference in panel (b) ###

        if idx is i_with:
            ax.plot(DX[i_without], DY[i_without], marker="x", markersize=22, color="crimson",
                    markeredgewidth=4.5, linestyle="none",
                    label="optimum without repulsion")

        ax.set_xlabel(r"$\Delta x$ (m)", fontsize=SIZE_LABEL, labelpad=12)
        ax.set_title(title, fontsize=SIZE_TITLE, pad=16)
        ax.set_aspect("equal")
        ax.set_xlim(-STEP_MAX, STEP_MAX)
        ax.set_ylim(-STEP_MAX, STEP_MAX)
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])

        bar = fig.colorbar(map, ax=ax, fraction=0.046, pad=0.03)
        bar.ax.tick_params(labelsize=SIZE_TICK)
        bar.set_label("cost", fontsize=SIZE_LABEL, labelpad=14)

        ax.legend(loc="lower left", fontsize=SIZE_LEGEND, framealpha=0.92,
                  handlelength=1.4, borderpad=0.5)

    axes[0].set_ylabel(r"$\Delta y$ (m)", fontsize=SIZE_LABEL, labelpad=12)

    os.makedirs(FOLDER, exist_ok=True)

    for extension in ("pdf", "png"):
        path = os.path.join(FOLDER, f"cost_landscape.{extension}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"guardado: {path}")

    ### ------------------------------------------------------------------ ###
    ### Second figure: cross-section along dy = dy* to show non-convexity   ###
    ### ------------------------------------------------------------------ ###

    row = i_with[0]
    cut_without = Z_without[row, :]
    cut_with = Z_with[row, :]

    fig2, ax2 = plt.subplots(figsize=(13, 9), constrained_layout=True)

    ax2.plot(grid_axis, cut_without, linewidth=4.0, color="#0B6E99", label="cohesion only")
    ax2.plot(grid_axis, cut_with, linewidth=4.0, color="#B3541E", label="+ repulsion")

    ax2.set_xlabel(r"$\Delta x$ (m)", fontsize=SIZE_LABEL, labelpad=12)
    ax2.set_ylabel("cost", fontsize=SIZE_LABEL, labelpad=12)
    ax2.set_xlim(-STEP_MAX, STEP_MAX)
    ax2.grid(alpha=0.25, linewidth=1.0)
    ax2.legend(fontsize=SIZE_LEGEND, framealpha=0.92)
    ax2.set_title(rf"cross-section at $\Delta y$ = {DY[i_with]:+.2f} m",
                  fontsize=SIZE_TITLE, pad=16)

    for extension in ("pdf", "png"):
        path = os.path.join(FOLDER, f"cost_cross_section.{extension}")
        fig2.savefig(path, dpi=300, bbox_inches="tight")
        print(f"guardado: {path}")

    ### ------------------------------------------------------------------ ###
    ### Third figure: 3-D surfaces, where the barrier is easiest to read     ###
    ### ------------------------------------------------------------------ ###

    fig3 = plt.figure(figsize=(26, 11.5))

    surfaces = [
        (Z_without, i_without, "(a) cohesion only"),
        (Z_with, i_with, "(b) cohesion + inter-agent repulsion"),
    ]

    for index, (Z, idx, title) in enumerate(surfaces, start=1):

        ax3 = fig3.add_subplot(1, 2, index, projection="3d")

        surface = ax3.plot_surface(DX, DY, Z, cmap="viridis",
                                      linewidth=0, antialiased=True,
                                      rstride=3, cstride=3, alpha=0.96)

        ### Contours projected on the floor, to keep the level structure visible ###

        ax3.contour(DX, DY, Z, levels=14, zdir="z",
                    offset=float(np.min(Z)) - 0.06, colors="0.35", linewidths=1.0)

        ### Mark the minimum on the surface ###

        ax3.scatter([DX[idx]], [DY[idx]], [Z[idx]], s=420, c="white",
                    edgecolors="black", linewidths=3.0, depthshade=False,
                    label="global minimum")

        ax3.set_xlabel(r"$\Delta x$ (m)", fontsize=SIZE_LABEL, labelpad=30)
        ax3.set_ylabel(r"$\Delta y$ (m)", fontsize=SIZE_LABEL, labelpad=30)

        ### labelpad kept small on z: a large one pushes the label outside the
        ### tight bounding box and it gets clipped on the left panel.

        ax3.set_zlabel("cost", fontsize=SIZE_LABEL, labelpad=18)
        ax3.set_title(title, fontsize=SIZE_TITLE, pad=28)

        ax3.tick_params(axis="both", labelsize=SIZE_TICK, pad=8)
        ax3.tick_params(axis="z", labelsize=SIZE_TICK, pad=12)

        ax3.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax3.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax3.set_zlim(float(np.min(Z)) - 0.06, float(np.max(Z_with)))

        ax3.view_init(elev=28, azim=-125)
        ax3.legend(fontsize=SIZE_LEGEND, loc="upper left", framealpha=0.92)

    fig3.subplots_adjust(left=0.07, right=0.97, wspace=0.14)

    for extension in ("pdf", "png"):
        path = os.path.join(FOLDER, f"cost_landscape_3d.{extension}")
        fig3.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.45)
        print(f"guardado: {path}")

    ### Numerical check of non-convexity along the cross-section ###

    differences = np.diff(cut_with)
    changes_sign = int(np.sum(np.diff(np.sign(differences)) != 0))

    print()
    print(f"cambios de pendiente en el corte, sin repulsion: "
          f"{int(np.sum(np.diff(np.sign(np.diff(cut_without))) != 0))}")
    print(f"cambios de pendiente en el corte, con repulsion: {changes_sign}")
    print("(more than one change of slope means the function is not convex)")
