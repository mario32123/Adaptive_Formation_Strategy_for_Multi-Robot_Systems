"""
@file figure_control_loop.py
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


FOLDER = "figures"

INK = "#1A1A1A"
EDGE = "#3C4A53"
OPTIMIZER = "#DCE6EE"
ROBOT = "#E8E0D2"
SIMULATOR = "#D8E6DC"
ACCENT = "#B3541E"

SIZE_BOX = 9.0
SIZE_NOTE = 7.8
SIZE_ARROW = 8.0

HEIGHT_LINE = 0.030
HEIGHT_TITLE = 0.034
MARGIN_BOX = 0.016


def box(ax, x, y_center, width, title, lines, color):
    """One block, sized to its own content and centred on y_center."""

    height = 2 * MARGIN_BOX + HEIGHT_TITLE + len(lines) * HEIGHT_LINE
    y = y_center - height / 2

    ax.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.008,rounding_size=0.014",
        facecolor=color, edgecolor=EDGE, linewidth=1.0, zorder=3))

    cursor = y + height - MARGIN_BOX

    ax.text(x + width / 2, cursor, title, ha="center", va="top",
            fontsize=SIZE_BOX, fontweight="bold", color=INK, zorder=4)

    cursor -= HEIGHT_TITLE

    for line in lines:
        ax.text(x + width / 2, cursor, line, ha="center", va="top",
                fontsize=SIZE_NOTE, color=INK, zorder=4)
        cursor -= HEIGHT_LINE


def arrow(ax, since, until, label=None, color=INK):
    """A straight arrow, labeled with what travels along it."""

    ax.add_patch(FancyArrowPatch(
        since, until, arrowstyle="-|>", mutation_scale=10,
        linewidth=1.1, color=color, zorder=5, shrinkA=1.0, shrinkB=1.0))

    if label:
        ax.text((since[0] + until[0]) / 2, (since[1] + until[1]) / 2 + 0.024,
                label, ha="center", va="center", fontsize=SIZE_ARROW,
                color=color, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none",
                          boxstyle="round,pad=0.10", alpha=0.94))


def route(ax, points, label=None, position=None, color=INK, style="-"):
    """A multi-segment route; only the last segment carries the arrow head."""

    for i in range(len(points) - 1):

        last = (i == len(points) - 2)

        ax.add_patch(FancyArrowPatch(
            points[i], points[i + 1],
            arrowstyle="-|>" if last else "-", mutation_scale=10,
            linewidth=1.1, color=color, linestyle=style,
            zorder=5, shrinkA=0, shrinkB=1.0 if last else 0))

    if label and position:
        ax.text(position[0], position[1], label, ha="center", va="center",
                fontsize=SIZE_ARROW, color=color, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none",
                          boxstyle="round,pad=0.10", alpha=0.94))


def band(ax, x, y0, width, y1, text):
    """Labels a rate band; the label sits above it, never under a box."""

    ax.add_patch(Rectangle((x, y0), width, y1 - y0, facecolor="#F5F7F8",
                           edgecolor="#CBD4DA", linewidth=0.8,
                           linestyle="--", zorder=1))

    ax.text(x + 0.010, y1 + 0.010, text, ha="left", va="bottom",
            fontsize=SIZE_NOTE, color="#54656F", style="italic", zorder=2)


if __name__ == "__main__":

    ### Everything quoted in the figure is read from the implementation ###

    kp, ki, kd = SW.PID_KP, SW.PID_KI, SW.PID_KD
    dt = SW.DELTA_T_S
    radius_arrival = EVA.RADIUS_ARRIVAL_M
    omega_max = EVA.OMEGA_MAX
    max_iter = EVA.MAX_ITER_WAYPOINT
    v_base = EVA.SPEED_LINEAL_BASE
    v_max = EVA.SPEED_MAX
    width_wheels = EVA.DISTANCE_BETWEEN_WHEELS
    radius_wheel = EVA.RADIUS_WHEEL
    step_max = PA.STEP_MAX_FOLLOWER_M

    print(f"PID: kp={kp} ki={ki} kd={kd}, dt={dt} s")
    print(f"rueda: L={width_wheels} cm, R={radius_wheel} cm")
    print(f"llegada={radius_arrival} m, omega_max={omega_max}, tope={max_iter}")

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
    INCHES_PER_UNIT_Y = 2.75 * 0.77 / 0.80

    fig, ax = plt.subplots(figsize=(7.16, (Y_MAX - Y_MIN) * INCHES_PER_UNIT_Y))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)

    ### Module level, so a plain assignment rebinds them for box() ###

    ### Five boxes share the width that held four, so the lines are shorter and a
    ### little further apart: the superscript of g_k^j otherwise reaches the line
    ### below it.

    HEIGHT_LINE = 0.065
    HEIGHT_TITLE = 0.072
    MARGIN_BOX = 0.031

    ### Five stages in one row. Perception folds into the targets that use it and
    ### the set point becomes the label on the arrow that carries it, which is
    ### what it is: the hand-over between the optimizer and the platform.
    ###
    ### The reactive avoidance sits between the two. The PSO checks the point a
    ### step ends at, never the straight line to it, so the way to the set point
    ### is bent around teammates and scene objects before the PID closes on it.
    ###
    ### The linear speed is labeled 'proportional', not 'saturated': for the
    ### followers it is v max(1, e_d), so it never falls below the nominal speed
    ### and only the wheel saturation bounds it. The previous label described a
    ### min() that the code does not implement.

    Y = 0.620
    WIDTH = 0.172
    STEP = 0.2045
    X0 = 0.006

    stages = [
        ("Targets",
         [r"$\mathbf{g}_k^{\,j}$ per neighbour,",
          "infrared ring,",
          "teammates filtered"],
         OPTIMIZER),
        ("PSO",
         [r"$\min \ w_{c}f_{c}+w_{o}f_{o}$",
          r"over $\mathbf{s}\in\mathcal{F}$"],
         OPTIMIZER),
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
         SIMULATOR),
    ]

    for index, (title, lines, color) in enumerate(stages):

        x = X0 + index * STEP
        box(ax, x, Y, WIDTH, title, lines, color)

        if index > 0:
            arrow(ax, (x - (STEP - WIDTH), Y), (x, Y))

    ### What each hand-over carries ###

    labels = [None,
                 None,
                 r"set point $\mathbf{p}_k+\mathbf{s}^{*}$",
                 r"$\theta_{\mathrm{ref}}$, speed factor",
                 r"$\omega_l,\ \omega_r$"]

    for index, label in enumerate(labels):

        if label is None:
            continue

        x = X0 + index * STEP - (STEP - WIDTH) / 2

        ax.text(x, Y + 0.225, label, ha="center", va="center",
                fontsize=SIZE_ARROW, color=INK, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none",
                          boxstyle="round,pad=0.10", alpha=0.94))

    ### The measured pose returns and closes every loop at once ###

    x_last = X0 + 4 * STEP + WIDTH / 2
    x_first = X0 + WIDTH / 2
    y_return_value = 0.345

    route(ax, [(x_last, Y - 0.180), (x_last, y_return_value),
                (x_first, y_return_value), (x_first, Y - 0.180)],
           "measured pose: closes the formation loop, the avoidance and the robot controller",
           ((x_last + x_first) / 2, y_return_value - 0.072), color=ACCENT)

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.axis("off")

    os.makedirs(FOLDER, exist_ok=True)

    for extension in ("pdf", "png"):
        path_output = os.path.join(FOLDER, f"control_loop.{extension}")
        fig.savefig(path_output, dpi=400, bbox_inches="tight", facecolor="white")
        print(f"guardado: {path_output}")
