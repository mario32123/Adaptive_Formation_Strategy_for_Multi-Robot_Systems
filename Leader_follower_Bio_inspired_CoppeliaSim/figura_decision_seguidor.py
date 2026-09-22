"""
@file figura_decision_seguidor.py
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
import Libraries.Metricas_Formacion as MF
import Libraries.Swarm_controller_coppeliasim as SW


CARPETA = "figures"
RESOLUCION = 240

### The deployed controller is V3, which adds the inter-agent constraint to the
### obstacle one. That term is what makes the feasible set non-convex: it removes
### a disc around each teammate, so the admissible steps are the search box minus
### discs. Drawing the landscape without it would show a convex basin and would
### not support what the text claims.

PESO_COLISION_V3 = 1.0

### Column-width figure for a two-column layout, so the type stays legible ###

TAM_ETIQUETA = 11
TAM_TICK = 9
TAM_TITULO = 11
TAM_ANOTACION = 8.5


def configuracion():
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

    offsets_x, offsets_y = MF.offsets_formacion("Line_x", 3, 1)

    objetivos = SW.objetivos_de_formacion(x_robots, y_robots, k,
                                          offsets_x, offsets_y,
                                          radio=SW.RADIO_ENJAMBRE_M,
                                          solo_primer_vecino=False)

    ### A wall ahead and slightly to the left: the two middle sensors see it ###

    lecturas = [None, 0.34, 0.30, None]

    return {
        "x": x_robots,
        "y": y_robots,
        "k": k,
        "objetivos": objetivos,
        "lecturas": lecturas,
        "phi": 0.0,
    }


def paisaje(cfg):
    """Evaluates the real cost over the whole search box."""

    funciones = PA.functions()
    paso_max = PA.PASO_MAX_SEGUIDOR_M

    ejes = np.linspace(-paso_max, paso_max, RESOLUCION)
    DX, DY = np.meshgrid(ejes, ejes)
    Z = np.zeros_like(DX)

    angulos = [math.radians(a) for a in SW.ANGULOS_IR_DEG]

    for i in range(DX.shape[0]):
        for j in range(DX.shape[1]):

            Z[i, j] = funciones.function_swarm_controller_2D(
                cfg["x"], cfg["y"], cfg["k"], [DX[i, j], DY[i, j]],
                cfg["objetivos"],
                SW.PESO_COHESION, PESO_COLISION_V3, SW.DISTANCIA_SEGURIDAD_M,
                peso_obstaculos=SW.PESO_OBSTACULOS,
                peso_giro=0.0,
                phi_robot=cfg["phi"],
                lecturas_ir=cfg["lecturas"],
                angulos_ir=angulos,
                umbral_ir=SW.UMBRAL_IR_M)

    return ejes, DX, DY, Z


def dibujar_geometria(ax, cfg, paso_elegido):
    """Panel (a): what the controller sees and what it decides."""

    x_robots, y_robots, k = cfg["x"], cfg["y"], cfg["k"]
    angulos = [math.radians(a) for a in SW.ANGULOS_IR_DEG]

    ### Neighbours ###

    for j in range(len(x_robots)):

        if j == k:
            continue

        es_lider = (j == len(x_robots) - 1)

        ax.plot(x_robots[j], y_robots[j], marker="o", markersize=11,
                markerfacecolor="#2B5D8C" if es_lider else "#C0392B",
                markeredgecolor="black", markeredgewidth=0.8, linestyle="none",
                zorder=4)

        ax.annotate("leader" if es_lider else f"F{len(x_robots) - 1 - j}",
                    (x_robots[j], y_robots[j]), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=TAM_ANOTACION)

    ### Targets induced by each visible neighbour ###

    for indice, (objetivo_x, objetivo_y) in enumerate(cfg["objetivos"]):

        ax.plot(objetivo_x, objetivo_y, marker="x", markersize=9,
                color="#1B7F5C", markeredgewidth=2.0, linestyle="none",
                zorder=5,
                label="targets $\\mathbf{g}_k^{\\,j}$" if indice == 0 else None)

    ### The infrared fan, drawn only where it actually detects ###

    for distancia, angulo in zip(cfg["lecturas"], angulos):

        alcance = distancia if distancia is not None else SW.UMBRAL_IR_M
        detecta = distancia is not None

        theta = cfg["phi"] + SW.SIGNO_ANGULO_IR * angulo
        extremo_x = x_robots[k] + alcance * math.cos(theta)
        extremo_y = y_robots[k] + alcance * math.sin(theta)

        ax.plot([x_robots[k], extremo_x], [y_robots[k], extremo_y],
                linestyle="-" if detecta else ":",
                color="#B3541E" if detecta else "0.6",
                linewidth=1.6 if detecta else 1.0, zorder=3)

        if detecta:
            ax.plot(extremo_x, extremo_y, marker="s", markersize=4,
                    color="#B3541E", zorder=4)
            ax.annotate(f"{distancia:.2f} m", (extremo_x, extremo_y),
                        textcoords="offset points", xytext=(6, 2),
                        fontsize=TAM_ANOTACION - 0.5, color="#B3541E")

    ### The controlled robot ###

    ax.plot(x_robots[k], y_robots[k], marker="o", markersize=11,
            markerfacecolor="#C0392B", markeredgecolor="black",
            markeredgewidth=1.4, linestyle="none", zorder=6)

    ax.annotate("F2", (x_robots[k], y_robots[k]), textcoords="offset points",
                xytext=(-13, -4), ha="center", fontsize=TAM_ANOTACION,
                fontweight="bold")

    ### The disc each teammate removes from the admissible set.
    ###
    ### This is the term that makes the problem non-convex, so it has to be
    ### visible: the feasible set is the search box minus one disc per teammate,
    ### and the segment joining two admissible steps can pass through one.

    for j in range(len(x_robots)):

        if j == k:
            continue

        ax.add_patch(Circle((x_robots[j], y_robots[j]), SW.DISTANCIA_SEGURIDAD_M,
                            facecolor="#B3541E", edgecolor="#B3541E",
                            linestyle="--", linewidth=1.3, alpha=0.13, zorder=1))

        ax.add_patch(Circle((x_robots[j], y_robots[j]), SW.DISTANCIA_SEGURIDAD_M,
                            facecolor="none", edgecolor="#B3541E",
                            linestyle="--", linewidth=1.3, zorder=2))

    ### The search box, which is the whole decision space ###

    paso_max = PA.PASO_MAX_SEGUIDOR_M

    ax.add_patch(Rectangle((x_robots[k] - paso_max, y_robots[k] - paso_max),
                           2 * paso_max, 2 * paso_max,
                           fill=False, edgecolor="0.35", linestyle="--",
                           linewidth=1.1, zorder=2))

    ax.annotate("search box",
                (x_robots[k] - paso_max, y_robots[k] - paso_max),
                textcoords="offset points", xytext=(3, 4),
                fontsize=TAM_ANOTACION - 0.5, color="0.3")

    ### The step actually taken ###

    ax.annotate("", xy=(x_robots[k] + paso_elegido[0],
                        y_robots[k] + paso_elegido[1]),
                xytext=(x_robots[k], y_robots[k]),
                arrowprops=dict(arrowstyle="-|>", linewidth=2.2,
                                color="#1B7F5C", mutation_scale=16),
                zorder=7)

    ax.set_xlabel("$x$ (m)", fontsize=TAM_ETIQUETA)
    ax.set_ylabel("$y$ (m)", fontsize=TAM_ETIQUETA)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=TAM_TICK)
    ax.grid(alpha=0.25, linewidth=0.6)

    ### Room above the box for the legend and the leader marker ###

    ax.set_xlim(x_robots[k] - paso_max - 0.10, max(x_robots) + 0.18)
    ax.set_ylim(y_robots[k] - paso_max - 0.06, y_robots[k] + paso_max + 0.24)

    ax.legend(fontsize=TAM_ANOTACION - 0.5, loc="upper left",
              framealpha=0.93, handlelength=1.2, borderpad=0.4)


def dibujar_paisaje(ax, fig, cfg, DX, DY, Z, paso_elegido):
    """Panel (b): the cost over the search box, with the infeasible region."""

    ### Infeasible candidates carry a flat penalty orders of magnitude above the
    ### rest, so plotting them raw would flatten everything else into one colour.
    ### They are masked out and drawn as a hatched region instead.

    umbral_infactible = min(SW.PESO_OBSTACULOS,
                            PESO_COLISION_V3) * PA.PENALIZACION_PASO_INFACTIBLE * 0.5
    factible = Z < umbral_infactible

    Z_dibujo = np.where(factible, Z, np.nan)

    mapa = ax.contourf(DX, DY, Z_dibujo, levels=26, cmap="viridis")
    ax.contour(DX, DY, Z_dibujo, levels=13, colors="white",
               linewidths=0.7, alpha=0.5)

    ### The excluded set, which is what the constraint removes ###

    ax.contourf(DX, DY, (~factible).astype(float), levels=[0.5, 1.5],
                colors="none", hatches=["///"], zorder=3)
    ax.contour(DX, DY, (~factible).astype(float), levels=[0.5],
               colors="#B3541E", linewidths=1.6, zorder=4)

    ### Where the optimizer landed ###

    ax.plot(paso_elegido[0], paso_elegido[1], marker="o", markersize=9,
            markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=1.8, linestyle="none", zorder=6,
            label="step taken")

    ax.set_xlabel("$\\Delta x$ (m)", fontsize=TAM_ETIQUETA)
    ax.set_ylabel("$\\Delta y$ (m)", fontsize=TAM_ETIQUETA)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=TAM_TICK)

    ### The -0.4 of both axes met at the lower-left corner; the y one is dropped ###

    ax.set_yticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4])

    barra = fig.colorbar(mapa, ax=ax, fraction=0.046, pad=0.03)
    barra.ax.tick_params(labelsize=TAM_TICK)
    barra.set_label("cost", fontsize=TAM_ETIQUETA - 1)

    ax.legend(fontsize=TAM_ANOTACION, loc="lower left", framealpha=0.93)


if __name__ == "__main__":

    plt.rcParams.update({
        "font.family": "serif",
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })

    cfg = configuracion()

    print(f"robot controlado : F2 en ({cfg['x'][0]:.2f}, {cfg['y'][0]:.2f})")
    print(f"objetivos        : "
          f"{[(round(a, 3), round(b, 3)) for a, b in cfg['objetivos']]}")
    print(f"lecturas IR      : {cfg['lecturas']}")

    ejes, DX, DY, Z = paisaje(cfg)

    ### The step the optimizer actually returns for this instant ###

    optimizador = PA.PSO()
    angulos = [math.radians(a) for a in SW.ANGULOS_IR_DEG]

    pasos = []

    for _ in range(9):
        dx, dy, _ = optimizador.PSO_Controller_2D(
            cfg["x"], cfg["y"], cfg["k"], cfg["objetivos"],
            peso_cohesion=SW.PESO_COHESION,
            peso_colision=PESO_COLISION_V3,
            distancia_seguridad=SW.DISTANCIA_SEGURIDAD_M,
            peso_obstaculos=SW.PESO_OBSTACULOS,
            phi_robot=cfg["phi"],
            lecturas_ir=cfg["lecturas"],
            angulos_ir=angulos,
            umbral_ir=SW.UMBRAL_IR_M)
        pasos.append((dx, dy))

    paso_elegido = (sum(p[0] for p in pasos) / len(pasos),
                    sum(p[1] for p in pasos) / len(pasos))

    print(f"paso elegido     : ({paso_elegido[0]:+.4f}, {paso_elegido[1]:+.4f})")

    ### How much of the box the constraint removes, quoted in the caption ###

    umbral = min(SW.PESO_OBSTACULOS,
                 PESO_COLISION_V3) * PA.PENALIZACION_PASO_INFACTIBLE * 0.5
    fraccion = 100.0 * float(np.mean(Z >= umbral))

    print(f"region infactible: {fraccion:.1f} % de la caja de busqueda")

    ### One file per panel, placed side by side as subfigures in LaTeX: the letters
    ### and the descriptions go in the subcaptions, not inside the images.

    os.makedirs(CARPETA, exist_ok=True)

    fig_a, ax_a = plt.subplots(figsize=(3.5, 3.2), constrained_layout=True)
    dibujar_geometria(ax_a, cfg, paso_elegido)

    fig_b, ax_b = plt.subplots(figsize=(3.7, 3.2), constrained_layout=True)
    dibujar_paisaje(ax_b, fig_b, cfg, DX, DY, Z, paso_elegido)

    for nombre, figura in (("follower_decision_a", fig_a), ("follower_decision_b", fig_b)):
        for extension in ("pdf", "png"):
            ruta = os.path.join(CARPETA, f"{nombre}.{extension}")
            figura.savefig(ruta, dpi=400, bbox_inches="tight")
            print(f"guardado: {ruta}")
