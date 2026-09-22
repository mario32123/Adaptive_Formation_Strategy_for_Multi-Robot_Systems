"""
@file figura_lazo_control.py
@brief Block diagram of the whole control chain, from the optimizer to the wheels.

Why it is drawn from the code
-----------------------------
The diagram documents what runs, not a textbook loop: the two nested rates, where
the simulator sits in each of them, and the transport mode used on every exchange,
which is what makes the inner loop viable at all. Every symbol and every number in
it is read from the implementation, so a discrepancy between figure and code is a
bug in one of the two rather than an artistic licence.

Three details a generic diagram would get wrong:

  * the outer loop commands a POSITION, and the PID closes on HEADING only; the
    linear speed is a saturated proportional law on the distance error, not a
    second PID;
  * the same measured pose closes both loops, so the simulator is not a plant
    hanging off the inner loop, it sits inside both;
  * the derivative filter is inert with the gains in use. Its pole is placed at
    1/(10 max|root|) of kd s^2 + kp s + ki, which for these gains gives a time
    constant of 0.67 ms against a 50 ms period, so alpha rounds to 1 and the
    derivative is an unfiltered finite difference.

Output:
    figures/control_loop.pdf  and  .png

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import Libraries.Bioinspired_Algorithm as PA
import Libraries.EVA_Class_bioinspired as EVA
import Libraries.Swarm_controller_coppeliasim as SW


CARPETA = "figures"

TINTA = "#1A1A1A"
BORDE = "#3C4A53"
OPTIMIZADOR = "#DCE6EE"
ROBOT = "#E8E0D2"
SIMULADOR = "#D8E6DC"
ACENTO = "#B3541E"

TAM_CAJA = 9.0
TAM_NOTA = 7.8
TAM_FLECHA = 8.0

ALTO_LINEA = 0.030
ALTO_TITULO = 0.034
MARGEN_CAJA = 0.016


def caja(ax, x, y_centro, ancho, titulo, lineas, color):
    """One block, sized to its own content and centred on y_centro."""

    alto = 2 * MARGEN_CAJA + ALTO_TITULO + len(lineas) * ALTO_LINEA
    y = y_centro - alto / 2

    ax.add_patch(FancyBboxPatch(
        (x, y), ancho, alto,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=color, edgecolor=BORDE, linewidth=1.0, zorder=3))

    cursor = y + alto - MARGEN_CAJA

    ax.text(x + ancho / 2, cursor, titulo, ha="center", va="top",
            fontsize=TAM_CAJA, fontweight="bold", color=TINTA, zorder=4)

    cursor -= ALTO_TITULO

    for linea in lineas:
        ax.text(x + ancho / 2, cursor, linea, ha="center", va="top",
                fontsize=TAM_NOTA, color=TINTA, zorder=4)
        cursor -= ALTO_LINEA


def flecha(ax, desde, hasta, etiqueta=None, color=TINTA):
    """A straight arrow, labelled with what travels along it."""

    ax.add_patch(FancyArrowPatch(
        desde, hasta, arrowstyle="-|>", mutation_scale=10,
        linewidth=1.1, color=color, zorder=5, shrinkA=1.0, shrinkB=1.0))

    if etiqueta:
        ax.text((desde[0] + hasta[0]) / 2, (desde[1] + hasta[1]) / 2 + 0.024,
                etiqueta, ha="center", va="center", fontsize=TAM_FLECHA,
                color=color, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none",
                          boxstyle="round,pad=0.10", alpha=0.94))


def camino(ax, puntos, etiqueta=None, posicion=None, color=TINTA, estilo="-"):
    """A multi-segment route; only the last segment carries the arrow head."""

    for i in range(len(puntos) - 1):

        ultimo = (i == len(puntos) - 2)

        ax.add_patch(FancyArrowPatch(
            puntos[i], puntos[i + 1],
            arrowstyle="-|>" if ultimo else "-", mutation_scale=10,
            linewidth=1.1, color=color, linestyle=estilo,
            zorder=5, shrinkA=0, shrinkB=1.0 if ultimo else 0))

    if etiqueta and posicion:
        ax.text(posicion[0], posicion[1], etiqueta, ha="center", va="center",
                fontsize=TAM_FLECHA, color=color, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none",
                          boxstyle="round,pad=0.10", alpha=0.94))


def banda(ax, x, y0, ancho, y1, texto):
    """Labels a rate band; the label sits above it, never under a box."""

    ax.add_patch(Rectangle((x, y0), ancho, y1 - y0, facecolor="#F5F7F8",
                           edgecolor="#CBD4DA", linewidth=0.8,
                           linestyle="--", zorder=1))

    ax.text(x + 0.010, y1 + 0.010, texto, ha="left", va="bottom",
            fontsize=TAM_NOTA, color="#54656F", style="italic", zorder=2)


if __name__ == "__main__":

    ### Everything quoted in the figure is read from the implementation ###

    kp, ki, kd = SW.PID_KP, SW.PID_KI, SW.PID_KD
    dt = SW.DELTA_T_S
    radio_llegada = EVA.RADIO_LLEGADA_M
    omega_max = EVA.OMEGA_MAX
    max_iter = EVA.MAX_ITER_WAYPOINT
    v_base = EVA.VELOCIDAD_LINEAL_BASE
    v_max = EVA.VELOCIDAD_MAX
    ancho_ruedas = EVA.DISTANCIA_ENTRE_RUEDAS
    radio_rueda = EVA.RADIO_RUEDA
    paso_max = PA.PASO_MAX_SEGUIDOR_M

    print(f"PID: kp={kp} ki={ki} kd={kd}, dt={dt} s")
    print(f"rueda: L={ancho_ruedas} cm, R={radio_rueda} cm")
    print(f"llegada={radio_llegada} m, omega_max={omega_max}, tope={max_iter}")

    plt.rcParams.update({"font.family": "serif"})

    ### The axes fill the whole figure. With the default subplot margins they took
    ### 77 % of its width: the boxes were too narrow for their lines, and the first
    ### and the last were clipped at the edge of the axes.
    ###
    ### The box metrics are in axes units, so they only mean something once the
    ### vertical scale is fixed; the height keeps the 2.65 in per unit they were
    ### tuned for, whatever span the limits cover.

    X_MIN, X_MAX = -0.012, 1.012
    Y_MIN, Y_MAX = 0.22, 0.90
    PULGADAS_POR_UNIDAD_Y = 2.75 * 0.77 / 0.80

    fig, ax = plt.subplots(figsize=(7.16, (Y_MAX - Y_MIN) * PULGADAS_POR_UNIDAD_Y))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    ### Module level, so a plain assignment rebinds them for caja() ###

    ### Five boxes share the width that held four, so the lines are shorter and a
    ### little further apart: the superscript of g_k^j otherwise reaches the line
    ### below it.

    ALTO_LINEA = 0.065
    ALTO_TITULO = 0.072
    MARGEN_CAJA = 0.031

    ### Five stages in one row. Perception folds into the targets that use it and
    ### the set point becomes the label on the arrow that carries it, which is
    ### what it is: the hand-over between the optimizer and the platform.
    ###
    ### The reactive avoidance sits between the two. The PSO checks the point a
    ### step ends at, never the straight line to it, so the way to the set point
    ### is bent around teammates and scene objects before the PID closes on it.
    ###
    ### The linear speed is labelled 'proportional', not 'saturated': for the
    ### followers it is v max(1, e_d), so it never falls below the nominal speed
    ### and only the wheel saturation bounds it. The previous label described a
    ### min() that the code does not implement.

    Y = 0.620
    ANCHO = 0.172
    PASO = 0.2045
    X0 = 0.006

    etapas = [
        ("Targets",
         [r"$\mathbf{g}_k^{\,j}$ per neighbour,",
          "infrared ring,",
          "teammates filtered"],
         OPTIMIZADOR),
        ("PSO",
         [r"$\min \ w_{c}f_{c}+w_{o}f_{o}$",
          r"over $\mathbf{s}\in\mathcal{F}$"],
         OPTIMIZADOR),
        ("Avoidance",
         ["teammates, map,",
          "heading bent,",
          "speed scaled"],
         ROBOT),
        ("Robot control",
         ["PID on heading,",
          "proportional speed"],
         ROBOT),
        ("CoppeliaSim",
         ["EVA platform,",
          "pose measured"],
         SIMULADOR),
    ]

    for indice, (titulo, lineas, color) in enumerate(etapas):

        x = X0 + indice * PASO
        caja(ax, x, Y, ANCHO, titulo, lineas, color)

        if indice > 0:
            flecha(ax, (x - (PASO - ANCHO), Y), (x, Y))

    ### What each hand-over carries ###

    etiquetas = [None,
                 None,
                 r"set point $\mathbf{p}_k+\mathbf{s}^{*}$",
                 r"$\theta_{\mathrm{ref}}$, speed factor",
                 r"$\omega_l,\ \omega_r$"]

    for indice, etiqueta in enumerate(etiquetas):

        if etiqueta is None:
            continue

        x = X0 + indice * PASO - (PASO - ANCHO) / 2

        ax.text(x, Y + 0.225, etiqueta, ha="center", va="center",
                fontsize=TAM_FLECHA, color=TINTA, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none",
                          boxstyle="round,pad=0.10", alpha=0.94))

    ### The measured pose returns and closes every loop at once ###

    x_ultimo = X0 + 4 * PASO + ANCHO / 2
    x_primero = X0 + ANCHO / 2
    y_retorno = 0.345

    camino(ax, [(x_ultimo, Y - 0.180), (x_ultimo, y_retorno),
                (x_primero, y_retorno), (x_primero, Y - 0.180)],
           "measured pose: closes the formation loop, the avoidance and the robot controller",
           ((x_ultimo + x_primero) / 2, y_retorno - 0.072), color=ACENTO)

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.axis("off")

    os.makedirs(CARPETA, exist_ok=True)

    for extension in ("pdf", "png"):
        ruta_salida = os.path.join(CARPETA, f"control_loop.{extension}")
        fig.savefig(ruta_salida, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"guardado: {ruta_salida}")
