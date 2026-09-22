"""
@file figura_funcion_objetivo.py
@brief Renders the cost landscape of the Formation Controller.

Produces a two-panel figure comparing the cost function with and without the
inter-agent repulsion term, over the search space the optimizer actually explores
([-PASO_MAX, +PASO_MAX] in both axes).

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
import Libraries.Metricas_Formacion as MF
import Libraries.Swarm_controller_coppeliasim as SW


PASO_MAX = 0.4
RESOLUCION = 260
CARPETA = "figures"


def paisaje(objeto_funciones, x_robots, y_robots, k, objetivos,
            peso_colision, distancia_seguridad):
    """Evaluates the cost over a grid of candidate steps."""

    ejes = np.linspace(-PASO_MAX, PASO_MAX, RESOLUCION)
    DX, DY = np.meshgrid(ejes, ejes)
    Z = np.zeros_like(DX)

    for i in range(DX.shape[0]):
        for j in range(DX.shape[1]):
            Z[i, j] = objeto_funciones.function_swarm_controller_2D(
                x_robots, y_robots, k, [DX[i, j], DY[i, j]], objetivos,
                1.0, peso_colision, distancia_seguridad)

    return ejes, DX, DY, Z


if __name__ == "__main__":

    funciones = PA.functions()

    ### A conflicting instant, the one that produces collisions in practice:
    ### R1 has fallen behind and sits between R0 and the leader, so the slot the
    ### leader assigns to R0 is occupied by R1. Cohesion pulls R0 straight into
    ### its neighbour and only the repulsion term opposes that pull.

    x_robots = [1.00, 1.15, 1.75]
    y_robots = [1.00, 1.00, 1.00]
    k = 0

    offsets_x, offsets_y = MF.offsets_formacion("Line_x", 3, 1)
    objetivos = SW.objetivos_de_formacion(x_robots, y_robots, k, offsets_x, offsets_y,
                                          solo_primer_vecino=False)

    print(f"robot controlado : R{k} en ({x_robots[k]:.2f}, {y_robots[k]:.2f})")
    print(f"objetivos        : {[(round(a, 3), round(b, 3)) for a, b in objetivos]}")

    ejes, DX, DY, Z_sin = paisaje(funciones, x_robots, y_robots, k, objetivos,
                                  0.0, 0.0)
    ejes, DX, DY, Z_con = paisaje(funciones, x_robots, y_robots, k, objetivos,
                                  SW.PESO_COLISION if SW.PESO_COLISION > 0 else 8.0,
                                  SW.DISTANCIA_SEGURIDAD_M)

    ### Minima of each landscape ###

    i_sin = np.unravel_index(np.argmin(Z_sin), Z_sin.shape)
    i_con = np.unravel_index(np.argmin(Z_con), Z_con.shape)

    print(f"minimo sin repulsion : ({DX[i_sin]:+.3f}, {DY[i_sin]:+.3f})  f = {Z_sin[i_sin]:.4f}")
    print(f"minimo con repulsion : ({DX[i_con]:+.3f}, {DY[i_con]:+.3f})  f = {Z_con[i_con]:.4f}")

    ### ------------------------------------------------------------------ ###

    ### Large type: these figures are meant to stay readable in a two-column
    ### layout and in slides, so the axis labels are set to TAM_LABEL and the
    ### canvas is scaled accordingly instead of shrinking the text.

    TAM_LABEL = 32
    TAM_TICK = 24
    TAM_TITULO = 30
    TAM_LEYENDA = 22

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": TAM_TICK,
        "axes.linewidth": 1.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.labelsize": TAM_TICK,
        "ytick.labelsize": TAM_TICK,
        "xtick.major.size": 7,
        "ytick.major.size": 7,
        "xtick.major.width": 1.4,
        "ytick.major.width": 1.4,
    })

    fig, axes = plt.subplots(1, 2, figsize=(24, 10.5), constrained_layout=True)

    paneles = [
        (axes[0], Z_sin, i_sin, "(a) cohesion only", None),
        (axes[1], Z_con, i_con, "(b) cohesion + inter-agent repulsion", None),
    ]

    for ax, Z, idx, titulo, _ in paneles:

        mapa = ax.contourf(DX, DY, Z, levels=28, cmap="viridis")
        ax.contour(DX, DY, Z, levels=14, colors="white", linewidths=1.0, alpha=0.55)

        ### Global minimum of this landscape ###

        ax.plot(DX[idx], DY[idx], marker="o", markersize=20, markerfacecolor="white",
                markeredgecolor="black", markeredgewidth=3.0, linestyle="none",
                label="global minimum")

        ### Unconstrained optimum, for reference in panel (b) ###

        if idx is i_con:
            ax.plot(DX[i_sin], DY[i_sin], marker="x", markersize=22, color="crimson",
                    markeredgewidth=4.5, linestyle="none",
                    label="optimum without repulsion")

        ax.set_xlabel(r"$\Delta x$ (m)", fontsize=TAM_LABEL, labelpad=12)
        ax.set_title(titulo, fontsize=TAM_TITULO, pad=16)
        ax.set_aspect("equal")
        ax.set_xlim(-PASO_MAX, PASO_MAX)
        ax.set_ylim(-PASO_MAX, PASO_MAX)
        ax.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])

        barra = fig.colorbar(mapa, ax=ax, fraction=0.046, pad=0.03)
        barra.ax.tick_params(labelsize=TAM_TICK)
        barra.set_label("cost", fontsize=TAM_LABEL, labelpad=14)

        ax.legend(loc="lower left", fontsize=TAM_LEYENDA, framealpha=0.92,
                  handlelength=1.4, borderpad=0.5)

    axes[0].set_ylabel(r"$\Delta y$ (m)", fontsize=TAM_LABEL, labelpad=12)

    os.makedirs(CARPETA, exist_ok=True)

    for extension in ("pdf", "png"):
        ruta = os.path.join(CARPETA, f"cost_landscape.{extension}")
        fig.savefig(ruta, dpi=300, bbox_inches="tight")
        print(f"guardado: {ruta}")

    ### ------------------------------------------------------------------ ###
    ### Second figure: cross-section along dy = dy* to show non-convexity   ###
    ### ------------------------------------------------------------------ ###

    fila = i_con[0]
    corte_sin = Z_sin[fila, :]
    corte_con = Z_con[fila, :]

    fig2, ax2 = plt.subplots(figsize=(13, 9), constrained_layout=True)

    ax2.plot(ejes, corte_sin, linewidth=4.0, color="#0B6E99", label="cohesion only")
    ax2.plot(ejes, corte_con, linewidth=4.0, color="#B3541E", label="+ repulsion")

    ax2.set_xlabel(r"$\Delta x$ (m)", fontsize=TAM_LABEL, labelpad=12)
    ax2.set_ylabel("cost", fontsize=TAM_LABEL, labelpad=12)
    ax2.set_xlim(-PASO_MAX, PASO_MAX)
    ax2.grid(alpha=0.25, linewidth=1.0)
    ax2.legend(fontsize=TAM_LEYENDA, framealpha=0.92)
    ax2.set_title(rf"cross-section at $\Delta y$ = {DY[i_con]:+.2f} m",
                  fontsize=TAM_TITULO, pad=16)

    for extension in ("pdf", "png"):
        ruta = os.path.join(CARPETA, f"cost_cross_section.{extension}")
        fig2.savefig(ruta, dpi=300, bbox_inches="tight")
        print(f"guardado: {ruta}")

    ### ------------------------------------------------------------------ ###
    ### Third figure: 3-D surfaces, where the barrier is easiest to read     ###
    ### ------------------------------------------------------------------ ###

    fig3 = plt.figure(figsize=(26, 11.5))

    superficies = [
        (Z_sin, i_sin, "(a) cohesion only"),
        (Z_con, i_con, "(b) cohesion + inter-agent repulsion"),
    ]

    for indice, (Z, idx, titulo) in enumerate(superficies, start=1):

        ax3 = fig3.add_subplot(1, 2, indice, projection="3d")

        superficie = ax3.plot_surface(DX, DY, Z, cmap="viridis",
                                      linewidth=0, antialiased=True,
                                      rstride=3, cstride=3, alpha=0.96)

        ### Contours projected on the floor, to keep the level structure visible ###

        ax3.contour(DX, DY, Z, levels=14, zdir="z",
                    offset=float(np.min(Z)) - 0.06, colors="0.35", linewidths=1.0)

        ### Mark the minimum on the surface ###

        ax3.scatter([DX[idx]], [DY[idx]], [Z[idx]], s=420, c="white",
                    edgecolors="black", linewidths=3.0, depthshade=False,
                    label="global minimum")

        ax3.set_xlabel(r"$\Delta x$ (m)", fontsize=TAM_LABEL, labelpad=30)
        ax3.set_ylabel(r"$\Delta y$ (m)", fontsize=TAM_LABEL, labelpad=30)

        ### labelpad kept small on z: a large one pushes the label outside the
        ### tight bounding box and it gets clipped on the left panel.

        ax3.set_zlabel("cost", fontsize=TAM_LABEL, labelpad=18)
        ax3.set_title(titulo, fontsize=TAM_TITULO, pad=28)

        ax3.tick_params(axis="both", labelsize=TAM_TICK, pad=8)
        ax3.tick_params(axis="z", labelsize=TAM_TICK, pad=12)

        ax3.set_xticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax3.set_yticks([-0.4, -0.2, 0.0, 0.2, 0.4])
        ax3.set_zlim(float(np.min(Z)) - 0.06, float(np.max(Z_con)))

        ax3.view_init(elev=28, azim=-125)
        ax3.legend(fontsize=TAM_LEYENDA, loc="upper left", framealpha=0.92)

    fig3.subplots_adjust(left=0.07, right=0.97, wspace=0.14)

    for extension in ("pdf", "png"):
        ruta = os.path.join(CARPETA, f"cost_landscape_3d.{extension}")
        fig3.savefig(ruta, dpi=300, bbox_inches="tight", pad_inches=0.45)
        print(f"guardado: {ruta}")

    ### Numerical check of non-convexity along the cross-section ###

    diferencias = np.diff(corte_con)
    cambios_signo = int(np.sum(np.diff(np.sign(diferencias)) != 0))

    print()
    print(f"cambios de pendiente en el corte, sin repulsion: "
          f"{int(np.sum(np.diff(np.sign(np.diff(corte_sin))) != 0))}")
    print(f"cambios de pendiente en el corte, con repulsion: {cambios_signo}")
    print("(mas de un cambio de pendiente => la funcion no es convexa)")
