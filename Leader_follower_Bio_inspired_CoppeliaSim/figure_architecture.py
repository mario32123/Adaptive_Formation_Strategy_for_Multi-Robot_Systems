"""
@file figure_architecture.py
@brief Block diagram of the proposed architecture (Fig. 1 of the IEEE Access article).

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


FOLDER = "figures"

INK = "#1A1A1A"
EDGE = "#3C4A53"
OPTIMIZER = "#DCE6EE"
ROBOT = "#E8E0D2"
SIMULATOR = "#D8E6DC"
ACCENT = "#B3541E"
PANEL = "#F7F9FA"
PANEL_EDGE = "#8C9AA3"
NOTE = "#54656F"

LEADER = "#3FA9E0"
FOLLOWER = "#FFFFFF"
WHEEL = "#2B2B2B"
OBSTACLE = "#4F7FC0"
MACHINE = "#46C3D6"
LIMIT = "#C0392B"

SIZE_PANEL = 8.4
SIZE_TITLE = 7.6
SIZE_TEXT = 6.8
SIZE_ARROW = 6.6

X_MAX, Y_MAX = 100.0, 67.0
WIDTH_INCHES = 7.16

HEIGHT_TITLE = 2.5
HEIGHT_LINE = 2.3
MARGIN = 1.0

SPACING = 2.6     # 0.30 m of formation spacing, in figure units
SIZE_TILE = 2.0    # robot size inside the formation tiles


### Drawing primitives ###

def height_box(n_lines, n_title=1):
    return 2 * MARGIN + n_title * HEIGHT_TITLE + n_lines * HEIGHT_LINE


def box(ax, x, y_above, width, title, lines, color, x_text=None):
    """One block hanging from y_above; returns its bottom edge."""

    titles = title.split("\n")
    height = height_box(len(lines), len(titles))
    y = y_above - height

    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=0.9",
        facecolor=color, edgecolor=EDGE, linewidth=0.9, zorder=3))

    cursor = y_above - MARGIN

    for line in titles:
        ax.text(x + width / 2, cursor, line, ha="center", va="top",
                fontsize=SIZE_TITLE, fontweight="bold", color=INK, zorder=4)
        cursor -= HEIGHT_TITLE

    center = x + width / 2 if x_text is None else x_text

    for line in lines:
        ax.text(center, cursor, line, ha="center", va="top",
                fontsize=SIZE_TEXT, color=INK, zorder=4)
        cursor -= HEIGHT_LINE

    return y


def panel(ax, x, y, width, height, title, note=None):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle="round,pad=0,rounding_size=1.2",
        facecolor=PANEL, edgecolor=PANEL_EDGE, linewidth=0.9,
        linestyle=(0, (4, 2)), zorder=1))

    ax.text(x + 1.2, y + height - 0.9, title, ha="left", va="top",
            fontsize=SIZE_PANEL, fontweight="bold", color=INK, zorder=2)

    if note:
        ax.text(x + 1.2, y + height - 3.6, note, ha="left", va="top",
                fontsize=SIZE_ARROW, style="italic", color=NOTE, zorder=2)


def label(ax, x, y, text, color=INK, **kw):
    ax.text(x, y, text, ha="center", va="center", fontsize=SIZE_ARROW,
            color=color, zorder=7,
            bbox=dict(facecolor="white", edgecolor="none",
                      boxstyle="round,pad=0.12", alpha=0.95), **kw)


def route(ax, points, color=INK, style="-", width=0.9, arrow=True):
    """Polyline; only the last segment carries the arrow head."""

    for i in range(len(points) - 1):
        last = (i == len(points) - 2)
        ax.add_patch(FancyArrowPatch(
            points[i], points[i + 1],
            arrowstyle="-|>" if (last and arrow) else "-", mutation_scale=7,
            linewidth=width, color=color, linestyle=style, zorder=5,
            shrinkA=0, shrinkB=0.6 if last else 0,
            capstyle="round", joinstyle="round"))


def robot(ax, x, y, heading, size, color=FOLLOWER, zorder=6):
    """Differential-drive robot seen from above: body, two side wheels, axle and a
    heading mark. Local +x is the direction of motion."""

    t = Affine2D().rotate_deg(heading).translate(x, y) + ax.transData

    parts = [
        FancyBboxPatch((-0.40 * size, -0.31 * size), 0.80 * size, 0.62 * size,
                       boxstyle="round,pad=0,rounding_size=%.3f" % (0.12 * size),
                       facecolor=color, edgecolor=INK, linewidth=0.7),
        Polygon([(0.33 * size, 0.0), (0.14 * size, 0.13 * size), (0.14 * size, -0.13 * size)],
                closed=True, facecolor=INK, edgecolor=INK, linewidth=0.3),
    ]

    ### Two side wheels on the axle, with tread marks as in Figs. 1 and 2 ###

    for side in (1, -1):
        y0 = 0.32 * size if side == 1 else -0.54 * size
        parts.append(FancyBboxPatch((-0.28 * size, y0), 0.56 * size, 0.22 * size,
                                     boxstyle="round,pad=0,rounding_size=%.3f" % (0.05 * size),
                                     facecolor=WHEEL, edgecolor=WHEEL, linewidth=0.4))

    for p in parts:
        p.set_transform(t)
        p.set_zorder(zorder)
        ax.add_patch(p)

    lines = [([0, 0], [-0.31 * size, 0.31 * size], INK, 0.5)]
    for side in (1, -1):
        yc = side * 0.43 * size
        for xs in (-0.14, 0.0, 0.14):
            lines.append(([xs * size, xs * size], [yc - 0.08 * size, yc + 0.08 * size], "white", 0.45))

    for xs_, ys_, c, w in lines:
        line = plt.Line2D(xs_, ys_, color=c, linewidth=w)
        line.set_transform(t)
        line.set_zorder(zorder + 0.1)
        ax.add_line(line)


def rectangle(ax, x, y, w, h, color, zorder=2.5):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=zorder))


def limit(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=LIMIT,
                           linewidth=0.8, zorder=2))


def formation(ax, cx, cy, tipo):
    """Three robots with the offsets of the controller, centred on (cx, cy)."""

    if tipo == "n-gon":
        rel = [(0.0, 0.0), (-SPACING, -SPACING), (-2 * SPACING, 0.0)]
        heading = 0
    elif tipo == "Line-x":
        rel = [(0.0, 0.0), (-SPACING, 0.0), (-2 * SPACING, 0.0)]
        heading = 0
    else:
        rel = [(0.0, 0.0), (0.0, -SPACING), (0.0, -2 * SPACING)]
        heading = 90

    mx = sum(p[0] for p in rel) / 3
    my = (max(p[1] for p in rel) + min(p[1] for p in rel)) / 2

    for i, (px, py) in enumerate(rel):
        robot(ax, cx + px - mx, cy + py - my, heading, SIZE_TILE,
              LEADER if i == 0 else FOLLOWER)


def mlp(ax, x0, yc, width, height):
    """Small 3-2-3 network glyph."""

    layers = [3, 2, 3]
    xs = [x0, x0 + width / 2, x0 + width]
    nodes = []

    for n, x in zip(layers, xs):
        step = height / 2.6
        ys = [yc + (i - (n - 1) / 2) * step for i in range(n)]
        nodes.append([(x, y) for y in ys])

    for a, b in zip(nodes[:-1], nodes[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#7A8A94", linewidth=0.35, zorder=4)

    for layer in nodes:
        for (x, y) in layer:
            ax.add_patch(Circle((x, y), 0.55, facecolor="white", edgecolor=INK,
                                linewidth=0.6, zorder=5))


if __name__ == "__main__":

    plt.rcParams.update({"font.family": "serif"})

    fig = plt.figure(figsize=(WIDTH_INCHES, WIDTH_INCHES * Y_MAX / X_MAX))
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

    below = box(ax, 2.6, 58.4, 12.2, "Path planner",
                 ["Bio-inspired", "algorithm, area", "layout and goal",
                  "position"], OPTIMIZER)

    limit(ax, 16.6, 44.2, 13.6, 14.0)
    rectangle(ax, 19.6, 47.8, 2.2, 6.6, OBSTACLE)
    rectangle(ax, 24.6, 50.6, 2.2, 6.6, OBSTACLE)
    rectangle(ax, 27.2, 44.6, 2.4, 2.4, MACHINE)

    path = [(18.0, 55.8), (18.2, 50.5), (18.8, 46.2), (21.0, 46.0), (23.4, 46.2),
            (25.6, 47.6), (26.6, 48.2)]
    route(ax, path, color=INK, style=(0, (2.5, 1.5)), width=0.8, arrow=False)
    for (px, py) in path[1:]:
        ax.add_patch(Circle((px, py), 0.32, facecolor=INK, edgecolor="none", zorder=6))
    robot(ax, 18.0, 56.0, -90, 2.2, LEADER)

    route(ax, [(14.8, (58.4 + below) / 2), (16.6, (58.4 + below) / 2)])

    ### B. Regrouping ###

    for i, line in enumerate([r"slot$_k$ = waypoint$_1$ + $\mathbf{r}_k$",
                               "one follower at a time,",
                               "planned route and",
                               "reactive avoidance"]):
        ax.text(34.7, 57.4 - i * 2.4, line, ha="left", va="top", fontsize=SIZE_TEXT,
                color=INK, zorder=4)

    limit(ax, 50.2, 44.2, 13.9, 14.0)
    rectangle(ax, 51.0, 54.8, 2.4, 2.4, MACHINE)
    rectangle(ax, 51.0, 45.0, 2.4, 2.4, MACHINE)
    rectangle(ax, 54.0, 48.8, 1.6, 5.0, OBSTACLE)

    leader_b = (61.4, 51.4)
    slot_1 = (leader_b[0] - SPACING, leader_b[1] - SPACING)
    slot_2 = (leader_b[0] - 2 * SPACING, leader_b[1])

    for s in (slot_1, slot_2):
        ax.add_patch(Circle(s, 1.15, facecolor="none", edgecolor=NOTE, linewidth=0.7,
                            linestyle=(0, (2, 1.2)), zorder=4))

    route(ax, [(55.2, 56.3), (58.2, 55.6), (59.2, 52.8), slot_1], color=ACCENT,
           style=(0, (2.5, 1.5)), width=0.8)
    route(ax, [(55.0, 46.2), (57.4, 46.4), (57.8, 49.0), slot_2], color=ACCENT,
           style=(0, (2.5, 1.5)), width=0.8)

    robot(ax, 54.9, 56.5, -20, 2.2)
    robot(ax, 54.6, 46.2, 0, 2.2)
    robot(ax, leader_b[0], leader_b[1], 0, 2.2, LEADER)
    route(ax, [(62.7, 51.4), (63.9, 51.4)], color=INK, style=(0, (1.5, 1.2)),
           width=0.7, arrow=False)

    ### D. Inspection ###

    for i, line in enumerate(["each robot plans its",
                               "route to a machine,",
                               "reactive avoidance,",
                               r"arrival within $0.15\,$m"]):
        ax.text(68.2, 57.4 - i * 2.4, line, ha="left", va="top", fontsize=SIZE_TEXT,
                color=INK, zorder=4)

    limit(ax, 84.4, 44.2, 13.9, 14.0)
    machines = [(95.0, 54.9), (95.0, 45.0), (88.6, 55.0)]
    for (mx, my) in machines:
        rectangle(ax, mx, my, 2.4, 2.4, MACHINE)

    leader_d = (91.0, 50.6)
    outputs = [leader_d, (leader_d[0] - SPACING, leader_d[1] - SPACING),
               (leader_d[0] - 2 * SPACING, leader_d[1])]
    destinations = [(94.4, 55.8), (94.4, 46.2), (89.8, 54.4)]
    headings = [45, -20, 60]

    for (sx, sy), (dx, dy) in zip(outputs, destinations):
        route(ax, [(sx, sy), (dx, dy)], color=ACCENT, style=(0, (2.5, 1.5)), width=0.8)

    for i, ((sx, sy), r) in enumerate(zip(outputs, headings)):
        robot(ax, sx, sy, r, 2.2, LEADER if i == 0 else FOLLOWER)

    ### Links between stages ###

    route(ax, [(31.5, 53.0), (33.5, 53.0)])
    route(ax, [(83.0, 40.5), (83.0, 42.5)])
    route(ax, [(49.2, 42.5), (49.2, 40.5)])
    route(ax, [(83.0, 64.0), (83.0, 65.6), (16.0, 65.6), (16.0, 64.0)],
           color=NOTE, style=(0, (3, 2)))
    label(ax, 49.5, 65.6, "next inspection cycle", color=NOTE)

    ### C. Formation Selector chain ###

    Y1 = 36.4

    ax.text(97.8, 39.6, "leader", ha="right", va="top", fontsize=SIZE_ARROW, color=INK)
    robot(ax, 91.6, 38.75, 0, 1.6, LEADER)
    ax.text(89.8, 39.6, "follower", ha="right", va="top", fontsize=SIZE_ARROW, color=INK)
    robot(ax, 81.6, 38.75, 0, 1.6)

    below_d = box(ax, 3.0, Y1, 17.0, "Descriptors",
                   [r"$x_{\max}$, $y_{\max}$, $Area$", "at each waypoint",
                    "along the leader's route"],
                   OPTIMIZER)
    y_c1 = (Y1 + below_d) / 2

    route(ax, [(27.0, 44.2), (27.0, 41.6), (17.8, 41.6), (17.8, Y1)])
    label(ax, 22.4, 41.6, "leader route")

    x_fs = 24.0
    below_fs = box(ax, x_fs, Y1, 23.0, "Formation Selector",
                    ["MLP 3-2-3,", "weights by PSO,", "softmax, arg max"], OPTIMIZER,
                    x_text=x_fs + 7.6)
    mlp(ax, x_fs + 15.2, (Y1 - MARGIN - HEIGHT_TITLE + below_fs) / 2 - 0.2, 6.4, 6.4)
    route(ax, [(20.0, y_c1), (24.0, y_c1)])

    below_r = box(ax, 51.0, Y1, 18.0, "Switching rules",
                   ["confirmed after", "3 waypoints"],
                   OPTIMIZER)
    route(ax, [(47.0, y_c1), (51.0, y_c1)])

    width_t, gap = 8.3, 0.55
    x_t = 72.6

    ### The tiles hold drawn robots, so their height is the one a three-line block
    ### measures and does not follow the switching-rules block above them.

    height_t = height_box(3)
    y_t = Y1 - height_t
    for i, tipo in enumerate(["n-gon", "Line-x", "Line-y"]):
        xt = x_t + i * (width_t + gap)
        ax.add_patch(FancyBboxPatch((xt, y_t), width_t, height_t,
                                    boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor="white", edgecolor=EDGE, linewidth=0.8, zorder=3))
        formation(ax, xt + width_t / 2, y_t + height_t / 2 + 1.2, tipo)
        ax.text(xt + width_t / 2, y_t + 0.7, tipo, ha="center", va="bottom",
                fontsize=SIZE_TEXT, color=INK, zorder=6)
    route(ax, [(69.0, y_c1), (72.6, y_c1)])
    x_end_t = x_t + 3 * width_t + 2 * gap

    ### C. Formation Controller chain ###

    Y2 = 19.6

    below_fc = box(ax, 3.0, Y2, 24.5, "Formation Controller",
                    [r"targets $\mathbf{g}_k^{\,j}$ from $\delta_k$ (chain)",
                     "PSO per follower:",
                     r"$\min\ w_{c}f_{c}+w_{o}f_{o}$",
                     r"s.t. $d_{\mathrm{safe}}$, $d_{\mathrm{agent}}$"],
                    OPTIMIZER)
    y_c2 = (Y2 + below_fc) / 2

    mean_t = (x_t + x_end_t) / 2
    route(ax, [(mean_t, y_t), (mean_t, 22.4), (15.25, 22.4), (15.25, Y2)])
    label(ax, 46.0, 22.4, r"offsets $\delta_k$ of the selected formation")

    def row(x, width, title, lines, color):
        height = height_box(len(lines))
        return box(ax, x, y_c2 + height / 2, width, title, lines, color)

    row(34.0, 18.0, "Reactive avoidance",
         ["avoid teammates", "and machines"], ROBOT)
    route(ax, [(27.5, y_c2), (34.0, y_c2)])
    label(ax, 30.75, y_c2 + 1.9, "set point")

    row(58.5, 17.0, "Robot controller",
         ["PID heading control"], ROBOT)
    route(ax, [(52.0, y_c2), (58.5, y_c2)])
    label(ax, 55.25, y_c2 + 1.9, r"$\theta_{\mathrm{ref}}$")

    x_sim, width_sim = 80.5, 18.0
    mid_sim = x_sim + width_sim / 2
    height_sim = height_box(2, 3)
    below_sim = box(ax, x_sim, y_c2 + height_sim / 2, width_sim,
                     "Mobile robots\nmovement and robot\npose estimation",
                     ["", ""], SIMULATOR)
    for i in range(3):
        robot(ax, mid_sim + (i - 1) * 4.0, below_sim + 2.6, 0, 2.2,
              LEADER if i == 2 else FOLLOWER)
    route(ax, [(75.5, y_c2), (x_sim, y_c2)])
    label(ax, (75.5 + x_sim) / 2, y_c2 + 1.9, r"$\omega_l,\ \omega_r$")

    route(ax, [(mid_sim, below_sim), (mid_sim, 3.4), (15.25, 3.4), (15.25, below_fc)],
          color=ACCENT)
    label(ax, 52.0, 3.4,
          "Measure pose: closes the formation loop and the avoidance obstacle/teammate",
          color=ACCENT)

    os.makedirs(FOLDER, exist_ok=True)

    for extension in ("pdf", "png"):
        path_output = os.path.join(FOLDER, f"architecture.{extension}")
        fig.savefig(path_output, dpi=400, facecolor="white")
        print(f"guardado: {path_output}")
