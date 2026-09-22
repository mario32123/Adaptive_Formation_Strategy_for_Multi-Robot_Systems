"""
Plot_Network_Topology.py

Draws the topology of the formation-selector neural network trained by
Bioinspired_Algorithm.py, as a vector figure ready to be included in a manuscript.

Environment features enter as input ports on the left, two sigmoid neurons h1 and
h2 form the hidden layer, three linear neurons produce the logits z1 to z3, and the
decoder turns them into the selected formation: a softmax gives one probability per
formation and the arg max picks the largest.

Label convention
----------------
Standard layer notation, so the reader can count the 17 parameters the article
quotes. The figure used to label each weight with its index in the particle vector
(W0, W1, W2, W4, ...), which skipped the indices held by the biases and read as a
numbering mistake. The mapping to Particles, identical in Datos_Selector.py and in
Swarm_controller_coppeliasim.py, is:

    w(1)_1k = Particles[0:3]    b(1)_1 = Particles[3]      k = Area, x_max, y_max
    w(1)_2k = Particles[4:7]    b(1)_2 = Particles[7]
    w(2)_1j = Particles[8:10]   b(2)_1 = Particles[10]     j = h1, h2
    w(2)_2j = Particles[11:13]  b(2)_2 = Particles[13]
    w(2)_3j = Particles[14:16]  b(2)_3 = Particles[16]

Output k is the formation at index k-1 of the controller table: n-gon, Line-x,
Line-y.

The figure carries NO title: the caption belongs in the manuscript. It is black on
white by default; set USE_COLOR = True to colour-code weights, biases and outputs.

Output goes to results_evaluation_selector_controller/network_topology.pdf
(plus a .png copy for quick preview).

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

# --------------------------------------------------------------------------- #
#  CONFIGURATION                                                              #
# --------------------------------------------------------------------------- #

OUT_FOLDER = "results_evaluation_selector_controller"
STEM = "network_topology"

USE_COLOR = False        # True colour-codes weights / biases / outputs

BLACK = "#000000"
WHITE = "#ffffff"

C_W = "#2a78d6" if USE_COLOR else BLACK      # weight labels
C_B = "#eb6834" if USE_COLOR else BLACK      # bias labels
C_Y = "#1baf7a" if USE_COLOR else BLACK      # output labels

R_CIRC = 0.44            # neuron radius
S_SQ = 0.17              # half side of the input ports

### Text sizes, in points. The figure is about 7.9 in wide and is printed in one
### column, 3.5 in, so these come out near 8 pt for the nodes and 6.5 pt for the
### weights; the vertical spacing below is what keeps weight labels of that size
### from overlapping.

F_NODE = 18              # input names and neuron symbols
F_HEAD = 15.5            # layer headers
F_SUB = 14.5             # activation under each header
F_LBL = 14.5             # weights, biases and probabilities

### Times, as the body of the article, with the matching STIX mathematics ###

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,  # embed TrueType, keeps the text selectable
    "ps.fonttype": 42,
    "savefig.facecolor": WHITE,
})

# --------------------------------------------------------------------------- #
#  GEOMETRY                                                                   #
# --------------------------------------------------------------------------- #

X_IN, X_HID, X_OUT = 0.0, 2.9, 5.8
X_SOFT_L, X_SOFT_R = 6.75, 7.30        # softmax block
X_ARG_L, X_ARG_R = 8.70, 9.25          # arg max block
X_FORM = 9.95                          # "Formation" label

Y_IN = [4.95, 2.95, 0.95]
Y_HID = [4.25, 1.65]
Y_OUT = [5.30, 2.95, 0.60]

P_IN = [np.array([X_IN, y]) for y in Y_IN]
P_HID = [np.array([X_HID, y]) for y in Y_HID]
P_OUT = [np.array([X_OUT, y]) for y in Y_OUT]

IN_NAME = [r"$Area$", r"$x_{\mathrm{max}}$", r"$y_{\mathrm{max}}$"]
HID_NAME = [r"$h_1$", r"$h_2$"]
OUT_NAME = [r"$z_1$", r"$z_2$", r"$z_3$"]

### Order of the controller table: argmax index k-1 is this formation ###

FORMATION_NAME = ["n-gon", "Line-x", "Line-y"]

X_LBL_IN = 0.70          # where the input-side weight labels sit
### The hidden-to-output labels sit just before the output layer rather than just
### after the hidden one: there the six lines are 0.76 to 0.90 apart, against
### 0.58 next to the hidden neurons, where a label also ran into the bias of h2.

X_LBL_HID = (X_OUT - X_HID) - 0.85   # offset from the hidden layer

BIAS_LEN = 0.50          # length of the vertical bias stems


def w_in_hid(i, j):
    """Label of the weight from input i to hidden neuron j (both zero-based)."""
    return rf"$w^{{(1)}}_{{{j + 1}{i + 1}}}$"


def w_hid_out(j, k):
    """Label of the weight from hidden neuron j to output neuron k (zero-based)."""
    return rf"$w^{{(2)}}_{{{k + 1}{j + 1}}}$"


def draw_link(ax, p0, p1, r0, r1, text, x_label, color):
    """Hairline between two node borders, with its weight label at x_label."""
    d = p1 - p0
    u = d / np.linalg.norm(d)
    a, b = p0 + u * r0, p1 - u * r1
    ax.plot([a[0], b[0]], [a[1], b[1]], color=BLACK, linewidth=1.0, zorder=1)

    xq = p0[0] + x_label
    yq = p0[1] + (xq - p0[0]) / (p1[0] - p0[0]) * (p1[1] - p0[1])
    ax.text(xq, yq, text, ha="center", va="center", fontsize=F_LBL, color=color,
            zorder=5, bbox=dict(boxstyle="round,pad=0.08", facecolor=WHITE,
                                edgecolor="none", alpha=0.95))


def draw_bias(ax, p, label):
    """Short stem entering the neuron from above."""
    y0 = p[1] + R_CIRC + BIAS_LEN
    y1 = p[1] + R_CIRC + 0.04
    ax.add_patch(FancyArrowPatch((p[0], y0), (p[0], y1), arrowstyle="-|>",
                                 mutation_scale=14, linewidth=1.0, color=BLACK,
                                 shrinkA=0, shrinkB=0, zorder=1))
    ax.text(p[0] + 0.13, y0 - 0.08, label, ha="left", va="center",
            fontsize=F_LBL, color=C_B, zorder=5,
            bbox=dict(boxstyle="round,pad=0.08", facecolor=WHITE,
                      edgecolor="none", alpha=0.95))


def draw_arrow(ax, x0, x1, y, scale=14, width=1.0):
    """Horizontal arrow at height y."""
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=scale, linewidth=width,
                                 color=BLACK, shrinkA=0, shrinkB=0, zorder=1))


def draw_block(ax, x_left, x_right, y_bot, y_top, text):
    """Tall rounded block with its operation written vertically."""
    ax.add_patch(FancyBboxPatch((x_left, y_bot), x_right - x_left, y_top - y_bot,
                                boxstyle="round,pad=0.0,rounding_size=0.10",
                                facecolor=WHITE, edgecolor=BLACK,
                                linewidth=1.5, zorder=3))
    ax.text((x_left + x_right) / 2, (y_top + y_bot) / 2, text,
            ha="center", va="center", rotation=90, fontsize=F_NODE,
            color=BLACK, zorder=4)


def build():
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    ax.set_facecolor(WHITE)

    # ---- connections -------------------------------------------------------
    for i, p_in in enumerate(P_IN):
        for j, p_hid in enumerate(P_HID):
            draw_link(ax, p_in, p_hid, 0.20, R_CIRC, w_in_hid(i, j), X_LBL_IN, C_W)

    for j, p_hid in enumerate(P_HID):
        for k, p_out in enumerate(P_OUT):
            draw_link(ax, p_hid, p_out, R_CIRC, R_CIRC, w_hid_out(j, k),
                      X_LBL_HID, C_W)

    # ---- input ports -------------------------------------------------------
    for p, name in zip(P_IN, IN_NAME):
        ax.add_patch(Rectangle((p[0] - S_SQ, p[1] - S_SQ), 2 * S_SQ, 2 * S_SQ,
                               facecolor=WHITE, edgecolor=BLACK,
                               linewidth=1.2, zorder=3))
        ax.text(p[0] - S_SQ - 0.22, p[1], name, ha="right", va="center",
                fontsize=F_NODE, color=BLACK)

    # ---- neurons -----------------------------------------------------------
    for p, name in zip(P_HID + P_OUT, HID_NAME + OUT_NAME):
        ax.add_patch(Circle(p, R_CIRC, facecolor=WHITE, edgecolor=BLACK,
                            linewidth=1.5, zorder=3))
        ax.text(p[0], p[1], name, ha="center", va="center", fontsize=F_NODE,
                color=BLACK, zorder=4)

    # ---- biases ------------------------------------------------------------
    for j, p in enumerate(P_HID):
        draw_bias(ax, p, rf"$b^{{(1)}}_{{{j + 1}}}$")
    for k, p in enumerate(P_OUT):
        draw_bias(ax, p, rf"$b^{{(2)}}_{{{k + 1}}}$")

    # ---- decoder: logits -> softmax -> probabilities -> arg max -------------
    ### The output neurons are linear; the softmax is drawn as its own block so
    ### the logits z_k of the loss and the probabilities p_k are told apart, and
    ### each probability carries the formation it belongs to.

    y_top, y_bot = Y_OUT[0] + 0.62, Y_OUT[2] - 0.62
    y_mid = Y_OUT[1]

    for p in P_OUT:
        draw_arrow(ax, p[0] + R_CIRC, X_SOFT_L - 0.04, p[1])

    draw_block(ax, X_SOFT_L, X_SOFT_R, y_bot, y_top, "softmax")

    x_p = (X_SOFT_R + X_ARG_L) / 2

    for k, y in enumerate(Y_OUT):
        draw_arrow(ax, X_SOFT_R + 0.04, X_ARG_L - 0.04, y)
        ax.text(x_p, y + 0.10, rf"$p_{k + 1}$", ha="center", va="bottom",
                fontsize=F_LBL, color=C_Y)
        ax.text(x_p, y - 0.10, FORMATION_NAME[k], ha="center", va="top",
                fontsize=F_LBL, style="italic", color=C_Y)

    draw_block(ax, X_ARG_L, X_ARG_R, y_bot, y_top, "arg max")

    draw_arrow(ax, X_ARG_R + 0.04, X_FORM - 0.12, y_mid, scale=16, width=1.2)
    ax.text(X_FORM, y_mid, "Formation", ha="left", va="center", fontsize=F_NODE,
            color=BLACK)

    # ---- layer headers -----------------------------------------------------
    y_head = 7.1
    for x, title, sub in [(X_IN, "Input", "normalized"),
                          (X_HID, "Hidden layer", "sigmoid"),
                          (X_OUT, "Output layer", "linear"),
                          ((X_SOFT_L + X_ARG_R) / 2, "Decoder", "")]:
        ax.text(x, y_head, title, ha="center", va="bottom", fontsize=F_HEAD,
                color=BLACK)
        if sub:
            ax.text(x, y_head - 0.12, sub, ha="center", va="top", fontsize=F_SUB,
                    style="italic", color=BLACK)

    # ---- frame -------------------------------------------------------------
    ax.set_xlim(X_IN - 1.5, X_FORM + 1.4)
    ax.set_ylim(y_bot - 0.3, y_head + 0.75)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout(pad=0.2)

    os.makedirs(OUT_FOLDER, exist_ok=True)
    pdf = os.path.join(OUT_FOLDER, f"{STEM}.pdf")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(os.path.join(OUT_FOLDER, f"{STEM}.png"), dpi=300,
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print(f"figure written -> {pdf}")
    print(f"preview        -> {os.path.join(OUT_FOLDER, STEM + '.png')}")


if __name__ == "__main__":
    build()
