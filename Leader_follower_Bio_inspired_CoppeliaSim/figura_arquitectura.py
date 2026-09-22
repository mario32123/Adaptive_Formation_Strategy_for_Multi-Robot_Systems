"""
@file figura_arquitectura.py
@brief Block diagram of the proposed architecture (Fig. 3 of the IEEE Access article).

What the figure has to show
---------------------------
The four stages of one inspection cycle, in the order in which they run, and the
chain that keeps a formation inside the Swarm Stage:

  * A. the leader route comes from a bio-inspired path planner developed in a
    separate study; no algorithm selector is drawn, since only PSO is used;
  * B. from the second cycle on, the followers are driven one at a time to their
    slots around the first waypoint of the new route;
  * C. the Formation Selector (MLP 3-2-3 trained with PSO) is queried at the
    anticipated waypoint, its decision passes the switching rules, and the
    Formation Controller turns the offsets of the chosen formation into set
    points that the reactive avoidance and the PID drive in CoppeliaSim;
  * D. every robot plans its own route to its machine.

The formations are drawn with the offsets of Swarm_controller_coppeliasim.py for
three robots: in the n-gon the leader and follower 2 are 0.60 m apart along x and
follower 1 sits 0.30 m behind and 0.30 m to the side; in both lines the followers
trail the leader at 0.30 m. The robots are differential drives seen from above, as
in Figs. 1 and 2, with the leader in blue as in Fig. 1.

Output:
    figures/architecture.pdf  and  .png

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D


CARPETA = "figures"

TINTA = "#1A1A1A"
BORDE = "#3C4A53"
OPTIMIZADOR = "#DCE6EE"
ROBOT = "#E8E0D2"
SIMULADOR = "#D8E6DC"
ACENTO = "#B3541E"
PANEL = "#F7F9FA"
PANEL_BORDE = "#8C9AA3"
NOTA = "#54656F"

LIDER = "#3FA9E0"
SEGUIDOR = "#FFFFFF"
RUEDA = "#2B2B2B"
OBSTACULO = "#4F7FC0"
MAQUINA = "#46C3D6"
LIMITE = "#C0392B"

TAM_PANEL = 8.4
TAM_TITULO = 7.6
TAM_TEXTO = 6.8
TAM_FLECHA = 6.6

X_MAX, Y_MAX = 100.0, 67.0
ANCHO_PULGADAS = 7.16

ALTO_TITULO = 2.5
ALTO_LINEA = 2.3
MARGEN = 1.0

ESPACIADO = 2.6     # 0.30 m of formation spacing, in figure units
TAM_TESELA = 2.0    # robot size inside the formation tiles


### Drawing primitives ###

def alto_caja(n_lineas):
    return 2 * MARGEN + ALTO_TITULO + n_lineas * ALTO_LINEA


def caja(ax, x, y_arriba, ancho, titulo, lineas, color, x_texto=None):
    """One block hanging from y_arriba; returns its bottom edge."""

    alto = alto_caja(len(lineas))
    y = y_arriba - alto

    ax.add_patch(FancyBboxPatch(
        (x, y), ancho, alto, boxstyle="round,pad=0,rounding_size=0.9",
        facecolor=color, edgecolor=BORDE, linewidth=0.9, zorder=3))

    ax.text(x + ancho / 2, y_arriba - MARGEN, titulo, ha="center", va="top",
            fontsize=TAM_TITULO, fontweight="bold", color=TINTA, zorder=4)

    centro = x + ancho / 2 if x_texto is None else x_texto
    cursor = y_arriba - MARGEN - ALTO_TITULO

    for linea in lineas:
        ax.text(centro, cursor, linea, ha="center", va="top",
                fontsize=TAM_TEXTO, color=TINTA, zorder=4)
        cursor -= ALTO_LINEA

    return y


def panel(ax, x, y, ancho, alto, titulo, nota=None):
    ax.add_patch(FancyBboxPatch(
        (x, y), ancho, alto, boxstyle="round,pad=0,rounding_size=1.2",
        facecolor=PANEL, edgecolor=PANEL_BORDE, linewidth=0.9,
        linestyle=(0, (4, 2)), zorder=1))

    ax.text(x + 1.2, y + alto - 0.9, titulo, ha="left", va="top",
            fontsize=TAM_PANEL, fontweight="bold", color=TINTA, zorder=2)

    if nota:
        ax.text(x + 1.2, y + alto - 3.6, nota, ha="left", va="top",
                fontsize=TAM_FLECHA, style="italic", color=NOTA, zorder=2)


def etiqueta(ax, x, y, texto, color=TINTA, **kw):
    ax.text(x, y, texto, ha="center", va="center", fontsize=TAM_FLECHA,
            color=color, zorder=7,
            bbox=dict(facecolor="white", edgecolor="none",
                      boxstyle="round,pad=0.12", alpha=0.95), **kw)


def camino(ax, puntos, color=TINTA, estilo="-", ancho=0.9, flecha=True):
    """Polyline; only the last segment carries the arrow head."""

    for i in range(len(puntos) - 1):
        ultimo = (i == len(puntos) - 2)
        ax.add_patch(FancyArrowPatch(
            puntos[i], puntos[i + 1],
            arrowstyle="-|>" if (ultimo and flecha) else "-", mutation_scale=7,
            linewidth=ancho, color=color, linestyle=estilo, zorder=5,
            shrinkA=0, shrinkB=0.6 if ultimo else 0,
            capstyle="round", joinstyle="round"))


def robot(ax, x, y, rumbo, tam, color=SEGUIDOR, zorder=6):
    """Differential-drive robot seen from above: body, two side wheels, axle and a
    heading mark. Local +x is the direction of motion."""

    t = Affine2D().rotate_deg(rumbo).translate(x, y) + ax.transData

    partes = [
        FancyBboxPatch((-0.40 * tam, -0.31 * tam), 0.80 * tam, 0.62 * tam,
                       boxstyle="round,pad=0,rounding_size=%.3f" % (0.12 * tam),
                       facecolor=color, edgecolor=TINTA, linewidth=0.7),
        Polygon([(0.33 * tam, 0.0), (0.14 * tam, 0.13 * tam), (0.14 * tam, -0.13 * tam)],
                closed=True, facecolor=TINTA, edgecolor=TINTA, linewidth=0.3),
    ]

    ### Two side wheels on the axle, with tread marks as in Figs. 1 and 2 ###

    for lado in (1, -1):
        y0 = 0.32 * tam if lado == 1 else -0.54 * tam
        partes.append(FancyBboxPatch((-0.28 * tam, y0), 0.56 * tam, 0.22 * tam,
                                     boxstyle="round,pad=0,rounding_size=%.3f" % (0.05 * tam),
                                     facecolor=RUEDA, edgecolor=RUEDA, linewidth=0.4))

    for p in partes:
        p.set_transform(t)
        p.set_zorder(zorder)
        ax.add_patch(p)

    lineas = [([0, 0], [-0.31 * tam, 0.31 * tam], TINTA, 0.5)]
    for lado in (1, -1):
        yc = lado * 0.43 * tam
        for xs in (-0.14, 0.0, 0.14):
            lineas.append(([xs * tam, xs * tam], [yc - 0.08 * tam, yc + 0.08 * tam], "white", 0.45))

    for xs_, ys_, c, w in lineas:
        linea = plt.Line2D(xs_, ys_, color=c, linewidth=w)
        linea.set_transform(t)
        linea.set_zorder(zorder + 0.1)
        ax.add_line(linea)


def rectangulo(ax, x, y, w, h, color, zorder=2.5):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=zorder))


def limite(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=LIMITE,
                           linewidth=0.8, zorder=2))


def formacion(ax, cx, cy, tipo):
    """Three robots with the offsets of the controller, centred on (cx, cy)."""

    if tipo == "n-gon":
        rel = [(0.0, 0.0), (-ESPACIADO, -ESPACIADO), (-2 * ESPACIADO, 0.0)]
        rumbo = 0
    elif tipo == "Line-x":
        rel = [(0.0, 0.0), (-ESPACIADO, 0.0), (-2 * ESPACIADO, 0.0)]
        rumbo = 0
    else:
        rel = [(0.0, 0.0), (0.0, -ESPACIADO), (0.0, -2 * ESPACIADO)]
        rumbo = 90

    mx = sum(p[0] for p in rel) / 3
    my = (max(p[1] for p in rel) + min(p[1] for p in rel)) / 2

    for i, (px, py) in enumerate(rel):
        robot(ax, cx + px - mx, cy + py - my, rumbo, TAM_TESELA,
              LIDER if i == 0 else SEGUIDOR)


def mlp(ax, x0, yc, ancho, alto):
    """Small 3-2-3 network glyph."""

    capas = [3, 2, 3]
    xs = [x0, x0 + ancho / 2, x0 + ancho]
    nodos = []

    for n, x in zip(capas, xs):
        paso = alto / 2.6
        ys = [yc + (i - (n - 1) / 2) * paso for i in range(n)]
        nodos.append([(x, y) for y in ys])

    for a, b in zip(nodos[:-1], nodos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#7A8A94", linewidth=0.35, zorder=4)

    for capa in nodos:
        for (x, y) in capa:
            ax.add_patch(Circle((x, y), 0.55, facecolor="white", edgecolor=TINTA,
                                linewidth=0.6, zorder=5))


if __name__ == "__main__":

    plt.rcParams.update({"font.family": "serif"})

    fig = plt.figure(figsize=(ANCHO_PULGADAS, ANCHO_PULGADAS * Y_MAX / X_MAX))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, Y_MAX)
    ax.set_aspect("equal")
    ax.axis("off")

    ### Panels ###

    panel(ax, 1.0, 42.5, 30.5, 21.5, "A. Path Planning Leader Stage")
    panel(ax, 33.5, 42.5, 31.5, 21.5, "B. Regrouping Stage", "from the second cycle on")
    panel(ax, 67.0, 42.5, 32.0, 21.5, "D. Inspection Stage")
    panel(ax, 1.0, 1.0, 98.0, 39.5, "C. Swarm Stage")

    ### A. Leader route ###

    abajo = caja(ax, 2.6, 58.4, 12.2, "Path planner",
                 ["bio-inspired,", "separate study;", "layout and goal"], OPTIMIZADOR)

    limite(ax, 16.6, 44.2, 13.6, 14.0)
    rectangulo(ax, 19.6, 47.8, 2.2, 6.6, OBSTACULO)
    rectangulo(ax, 24.6, 50.6, 2.2, 6.6, OBSTACULO)
    rectangulo(ax, 27.2, 44.6, 2.4, 2.4, MAQUINA)

    ruta = [(18.0, 55.8), (18.2, 50.5), (18.8, 46.2), (21.0, 46.0), (23.4, 46.2),
            (25.6, 47.6), (26.6, 48.2)]
    camino(ax, ruta, color=TINTA, estilo=(0, (2.5, 1.5)), ancho=0.8, flecha=False)
    for (px, py) in ruta[1:]:
        ax.add_patch(Circle((px, py), 0.32, facecolor=TINTA, edgecolor="none", zorder=6))
    robot(ax, 18.0, 56.0, -90, 2.2, LIDER)

    camino(ax, [(14.8, (58.4 + abajo) / 2), (16.6, (58.4 + abajo) / 2)])

    ### B. Regrouping ###

    for i, linea in enumerate([r"slot$_k$ = waypoint$_1$ + $\mathbf{r}_k$",
                               "one follower at a time,",
                               "planned route and",
                               "reactive avoidance"]):
        ax.text(34.7, 57.4 - i * 2.4, linea, ha="left", va="top", fontsize=TAM_TEXTO,
                color=TINTA, zorder=4)

    limite(ax, 50.2, 44.2, 13.9, 14.0)
    rectangulo(ax, 51.0, 54.8, 2.4, 2.4, MAQUINA)
    rectangulo(ax, 51.0, 45.0, 2.4, 2.4, MAQUINA)
    rectangulo(ax, 54.0, 48.8, 1.6, 5.0, OBSTACULO)

    lider_b = (61.4, 51.4)
    slot_1 = (lider_b[0] - ESPACIADO, lider_b[1] - ESPACIADO)
    slot_2 = (lider_b[0] - 2 * ESPACIADO, lider_b[1])

    for s in (slot_1, slot_2):
        ax.add_patch(Circle(s, 1.15, facecolor="none", edgecolor=NOTA, linewidth=0.7,
                            linestyle=(0, (2, 1.2)), zorder=4))

    camino(ax, [(55.2, 56.3), (58.2, 55.6), (59.2, 52.8), slot_1], color=ACENTO,
           estilo=(0, (2.5, 1.5)), ancho=0.8)
    camino(ax, [(55.0, 46.2), (57.4, 46.4), (57.8, 49.0), slot_2], color=ACENTO,
           estilo=(0, (2.5, 1.5)), ancho=0.8)

    robot(ax, 54.9, 56.5, -20, 2.2)
    robot(ax, 54.6, 46.2, 0, 2.2)
    robot(ax, lider_b[0], lider_b[1], 0, 2.2, LIDER)
    camino(ax, [(62.7, 51.4), (63.9, 51.4)], color=TINTA, estilo=(0, (1.5, 1.2)),
           ancho=0.7, flecha=False)

    ### D. Inspection ###

    for i, linea in enumerate(["each robot plans its",
                               "route to a machine,",
                               "reactive avoidance,",
                               r"arrival within $0.15\,$m"]):
        ax.text(68.2, 57.4 - i * 2.4, linea, ha="left", va="top", fontsize=TAM_TEXTO,
                color=TINTA, zorder=4)

    limite(ax, 84.4, 44.2, 13.9, 14.0)
    maquinas = [(95.0, 54.9), (95.0, 45.0), (88.6, 55.0)]
    for (mx, my) in maquinas:
        rectangulo(ax, mx, my, 2.4, 2.4, MAQUINA)

    lider_d = (91.0, 50.6)
    salidas = [lider_d, (lider_d[0] - ESPACIADO, lider_d[1] - ESPACIADO),
               (lider_d[0] - 2 * ESPACIADO, lider_d[1])]
    destinos = [(94.4, 55.8), (94.4, 46.2), (89.8, 54.4)]
    rumbos = [45, -20, 60]

    for (sx, sy), (dx, dy) in zip(salidas, destinos):
        camino(ax, [(sx, sy), (dx, dy)], color=ACENTO, estilo=(0, (2.5, 1.5)), ancho=0.8)

    for i, ((sx, sy), r) in enumerate(zip(salidas, rumbos)):
        robot(ax, sx, sy, r, 2.2, LIDER if i == 0 else SEGUIDOR)

    ### Links between stages ###

    camino(ax, [(31.5, 53.0), (33.5, 53.0)])
    camino(ax, [(83.0, 40.5), (83.0, 42.5)])
    camino(ax, [(49.2, 42.5), (49.2, 40.5)])
    camino(ax, [(83.0, 64.0), (83.0, 65.6), (16.0, 65.6), (16.0, 64.0)],
           color=NOTA, estilo=(0, (3, 2)))
    etiqueta(ax, 49.5, 65.6, "next inspection cycle", color=NOTA)

    ### C. Formation Selector chain ###

    Y1 = 36.4

    ax.text(97.8, 39.6, "leader", ha="right", va="top", fontsize=TAM_FLECHA, color=TINTA)
    robot(ax, 91.6, 38.75, 0, 1.6, LIDER)
    ax.text(89.8, 39.6, "follower", ha="right", va="top", fontsize=TAM_FLECHA, color=TINTA)
    robot(ax, 81.6, 38.75, 0, 1.6)

    abajo_d = caja(ax, 3.0, Y1, 17.0, "Descriptors",
                   [r"$x_{\max}$, $y_{\max}$, $Area$", r"at waypoint $k{+}3$", "of the leader route"],
                   OPTIMIZADOR)
    y_c1 = (Y1 + abajo_d) / 2

    camino(ax, [(27.0, 44.2), (27.0, 41.6), (17.8, 41.6), (17.8, Y1)])
    etiqueta(ax, 22.4, 41.6, "leader route")

    x_fs = 24.0
    abajo_fs = caja(ax, x_fs, Y1, 23.0, "Formation Selector",
                    ["MLP 3-2-3,", "weights by PSO,", "softmax, arg max"], OPTIMIZADOR,
                    x_texto=x_fs + 7.6)
    mlp(ax, x_fs + 15.2, (Y1 - MARGEN - ALTO_TITULO + abajo_fs) / 2 - 0.2, 6.4, 6.4)
    camino(ax, [(20.0, y_c1), (24.0, y_c1)])

    abajo_r = caja(ax, 51.0, Y1, 18.0, "Switching rules",
                   ["confirmed after", r"3 waypoints; $n$-gon", "once all robots clear"],
                   OPTIMIZADOR)
    camino(ax, [(47.0, y_c1), (51.0, y_c1)])

    ancho_t, hueco = 8.3, 0.55
    x_t = 72.6
    alto_t = Y1 - abajo_r
    for i, tipo in enumerate(["n-gon", "Line-x", "Line-y"]):
        xt = x_t + i * (ancho_t + hueco)
        ax.add_patch(FancyBboxPatch((xt, abajo_r), ancho_t, alto_t,
                                    boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor="white", edgecolor=BORDE, linewidth=0.8, zorder=3))
        formacion(ax, xt + ancho_t / 2, abajo_r + alto_t / 2 + 1.2, tipo)
        ax.text(xt + ancho_t / 2, abajo_r + 0.7, tipo, ha="center", va="bottom",
                fontsize=TAM_TEXTO, color=TINTA, zorder=6)
    camino(ax, [(69.0, y_c1), (72.6, y_c1)])
    x_fin_t = x_t + 3 * ancho_t + 2 * hueco

    ### C. Formation Controller chain ###

    Y2 = 19.6

    abajo_fc = caja(ax, 3.0, Y2, 24.5, "Formation Controller",
                    [r"targets $\mathbf{g}_k^{\,j}$ from $\delta_k$ (chain)",
                     "PSO per follower:",
                     r"$\min\ w_{c}f_{c}+w_{o}f_{o}$",
                     r"s.t. $d_{\mathrm{safe}}$, $d_{\mathrm{agent}}$"],
                    OPTIMIZADOR)
    y_c2 = (Y2 + abajo_fc) / 2

    medio_t = (x_t + x_fin_t) / 2
    camino(ax, [(medio_t, abajo_r), (medio_t, 22.4), (15.25, 22.4), (15.25, Y2)])
    etiqueta(ax, 46.0, 22.4, r"offsets $\delta_k$ of the selected formation")

    def fila(x, ancho, titulo, lineas, color):
        alto = alto_caja(len(lineas))
        return caja(ax, x, y_c2 + alto / 2, ancho, titulo, lineas, color)

    fila(34.0, 18.0, "Reactive avoidance",
         ["heading bent around", "teammates, machines;", "speed scaled"], ROBOT)
    camino(ax, [(27.5, y_c2), (34.0, y_c2)])
    etiqueta(ax, 30.75, y_c2 + 1.9, "set point")

    fila(58.5, 17.0, "Robot controller",
         ["PID on heading,", "proportional speed;", "leader on its route"], ROBOT)
    camino(ax, [(52.0, y_c2), (58.5, y_c2)])
    etiqueta(ax, 55.25, y_c2 + 1.9, r"$\theta_{\mathrm{ref}}$")

    alto_sim = alto_caja(4)
    abajo_sim = caja(ax, 82.0, y_c2 + alto_sim / 2, 16.0, "CoppeliaSim",
                     ["EVA robots,", "differential drive", "", ""], SIMULADOR)
    for i in range(3):
        robot(ax, 86.0 + i * 4.0, abajo_sim + 2.6, 0, 2.2, LIDER if i == 2 else SEGUIDOR)
    camino(ax, [(75.5, y_c2), (82.0, y_c2)])
    etiqueta(ax, 78.75, y_c2 + 1.9, r"$\omega_l,\ \omega_r$")

    camino(ax, [(90.0, abajo_sim), (90.0, 3.4), (15.25, 3.4), (15.25, abajo_fc)], color=ACENTO)
    etiqueta(ax, 52.0, 3.4, "measured pose: closes the formation loop and the avoidance", color=ACENTO)

    os.makedirs(CARPETA, exist_ok=True)

    for extension in ("pdf", "png"):
        ruta_salida = os.path.join(CARPETA, f"architecture.{extension}")
        fig.savefig(ruta_salida, dpi=400, facecolor="white")
        print(f"guardado: {ruta_salida}")
