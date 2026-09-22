"""
@file figure_data_pipeline.py
@brief Draws, step by step, how the Formation Selector training samples are obtained.

Why this figure
---------------
The dataset used to be ten rows of three integers read off four plots by eye, and
the article could only assert that. What replaced it is a procedure over the
scenario geometry, and a procedure can be shown: this draws the steps that turn a
floor plan into labeled rows, on one of the training layouts of the article.

    (a) the scenario as the planner sees it, a list of rectangles
    (b) the sampling grid, and which of its points a robot body fits in
    (c) at point B, the two free spans and the box whose free area is the third
        descriptor, with the samples that measure it
    (d) at point A, the three formations drawn to scale, which is the
        admissibility test the label comes from
    (e) the label of every free point of the scenario
    (f) the rows those points become in the CSV (overview sheet only)

Why two points
--------------
No point labeled Line-x or Line-y in the training set has a partly occupied span
box: inside a corridor the box is the corridor itself, so its free area equals the
product of the spans and shows nothing. B is where a 0.70 m corridor meets the left
aisle, and its box crosses several bars; A is inside that same corridor, where the
0.70 m span admits Line-x and rules out the n-gon (0.74 m) and Line-y (1.04 m).

Usage:
    python figure_data_pipeline.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os
import textwrap

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

import Libraries.Free_Space as FS
import Libraries.Formation_Metrics as MF
import build_selector_dataset as C


### Training layout (c) of the figure of training layouts in the article ###

SCENE = "scenario_test_factory_17"

POINT_A = (4.25, 6.25)
POINT_B = (0.75, 6.25)

### Names as the article writes them; the code keeps its own ###

NAME = {"n-gone": "n-gon", "Line_x": "Line-x", "Line_y": "Line-y"}

RADIUS_ROBOT_M = C.DIAMETER_ROBOT_M / 2.0

STEP = C.STEP_GRID_M

### Black, red and blue: three classes as far apart as a light ground allows. The
### x span is drawn in the red of Line-x and the y span in the blue of Line-y.

COLOR = {"n-gone": "black", "Line_x": "#d62728", "Line_y": "#1f4fd6"}

RED_X = COLOR["Line_x"]

BLUE_Y = COLOR["Line_y"]

### A formation that does not fit is drawn in grey, so red only ever means Line-x ###

NO_FITS = "0.45"

### Points A and B, in a colour none of the classes uses ###

MARK = "#1a9e3a"

OUTPUT = "figuras_selector/Proceso_Datos_Selector"

### The same panels are written twice: once as a single overview sheet, with the
### captions and titles that make it readable on its own, and once as separate
### files for the article. In the second form nothing is written outside the
### drawing, because that text belongs in the paragraphs around the figure and
### repeating it in the image only makes the two drift apart.

FOLDER_SEPARATED = "figuras_selector/explication"

WITHOUT_TEXT_OUTSIDE = False

### Text size. The overview sheet keeps the sizes the layout was tuned for; the
### separate figures multiply them, because a figure that goes into a two-column
### article is printed at about a third of the width it is drawn at.

SIZE_PAPER = 32.0

SIZE_ANNOTATION = 8.5

SCALE_TEXT = 1.0

### Axis labels and tick numbers are drawn at the full article size, 32 pt, the
### largest text in the panels: at a third of the page width anything smaller on
### the axes is hard to read.

SIZE_AXES = SIZE_ANNOTATION

WIDTH_PIE = 66


def size(base):
    """One text size, scaled for whichever figure is being drawn."""

    return base * SCALE_TEXT


def stroke(base):
    """Line width or marker area, grown with the text but not as fast."""

    return base * (SCALE_TEXT ** 0.5)


def positions_formation(formation, center):
    """
    Where the three robots stand, with the formation centred on a point.

    Arguments:

        formacion (String)       = 'n-gone', 'Line_x' or 'Line_y'
        center    (Float, Float) = point the footprint is centred on

    Return:

        (List Tuple) = the three positions
    """
    offsets_x, offsets_y = MF.offsets_formation(formation, 3, 1)

    rx = [0.0] * 3
    ry = [0.0] * 3

    for i in range(1, -1, -1):
        rx[i] = rx[i + 1] - offsets_x[i]
        ry[i] = ry[i + 1] - offsets_y[i]

    dx = center[0] - (max(rx) + min(rx)) / 2.0
    dy = center[1] - (max(ry) + min(ry)) / 2.0

    return [(x + dx, y + dy) for x, y in zip(rx, ry)]


def draw_scene(axis, rectangles, alpha=1.0):
    """Walls and blocks, in the colours the scenario plots use."""

    for x0, x1, y0, y1 in rectangles:

        wall = (x1 - x0) >= 10.0 or (y1 - y0) >= 10.0

        axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                facecolor="#f6d0d0" if wall else "#d3dcee",
                                edgecolor="red" if wall else "blue",
                                linewidth=stroke(1.0), alpha=alpha, zorder=1))


def pie(axis, text):
    """Caption under the axes, skipped when the figure goes out on its own."""

    if WITHOUT_TEXT_OUTSIDE:
        return

    axis.text(0.0, -0.14, textwrap.fill(text, WIDTH_PIE), fontsize=size(7.6),
             color="0.25", transform=axis.transAxes, va="top", linespacing=1.5)


def title_panel(axis, text):
    """Panel title, skipped when the figure goes out on its own."""

    if WITHOUT_TEXT_OUTSIDE:
        return

    axis.set_title(text, fontsize=size(10.5), loc="left", pad=8)


def frame(axis, title):
    """Common axis setup for the panels that show the whole floor."""

    axis.set_xlim(-0.7, 10.7)
    axis.set_ylim(-0.7, 10.7)
    axis.set_aspect("equal")
    title_panel(axis, title)
    axis.set_xlabel("X (m)", fontsize=size(SIZE_AXES))
    axis.set_ylabel("Y (m)", fontsize=size(SIZE_AXES))
    axis.tick_params(labelsize=size(SIZE_AXES))


def points_of_grid(rectangles):
    """Every grid point, split into free and occupied."""

    free = []
    occupied_items = []

    y = STEP / 2.0

    while y < 10.5:

        x = STEP / 2.0

        while x < 10.5:

            if FS.point_occupied(x, y, rectangles, RADIUS_ROBOT_M):
                occupied_items.append((x, y))
            else:
                free.append((x, y))

            x += STEP

        y += STEP

    return free, occupied_items


def samples_of_area(rectangles, point):
    """
    The samples area_free uses for the span box of a point, split into free and
    occupied, with the same placement, so the drawing is the measurement.
    """
    px, py = point

    low_x, height_x = FS.limits_opening(px, py, rectangles, "x")
    low_y, height_y = FS.limits_opening(px, py, rectangles, "y")

    width = height_x - low_x
    height = height_y - low_y

    steps_x = max(1, int(width / FS.STEP_SAMPLING_M))
    steps_y = max(1, int(height / FS.STEP_SAMPLING_M))

    free = []
    occupied = []

    for i in range(steps_x):

        qx = low_x + (i + 0.5) * (width / steps_x)

        for j in range(steps_y):

            qy = low_y + (j + 0.5) * (height / steps_y)

            (occupied if FS.point_occupied(qx, qy, rectangles) else free).append((qx, qy))

    return (low_x, height_x, low_y, height_y), free, occupied


def panel_geometry(axis, rectangles):
    """(a) the scenario as the planner reads it."""

    draw_scene(axis, rectangles)
    frame(axis, "(a)  Scenario geometry")
    pie(axis, "The planner and the descriptors read the same %d rectangles from "
             "Scenery.py: walls in red, obstacles in blue." % len(rectangles))


def panel_grid(axis, rectangles, free, occupied_items):
    """(b) the sampling grid, with the two points used in (c) and (d)."""

    draw_scene(axis, rectangles, alpha=0.3)

    axis.scatter([p[0] for p in occupied_items], [p[1] for p in occupied_items],
                s=stroke(6), c="0.78", marker="x", linewidths=stroke(0.6), zorder=3)
    axis.scatter([p[0] for p in free], [p[1] for p in free],
                s=stroke(8), c="0.15", zorder=3)

    for name, (qx, qy) in (("A", POINT_A), ("B", POINT_B)):

        axis.scatter([qx], [qy], s=stroke(130), facecolor="none", edgecolor=MARK,
                    linewidths=stroke(2.0), zorder=4)

        axis.text(qx + 0.30, qy + 0.42, name, fontsize=size(10), weight="bold",
                 color=MARK, zorder=6, ha="left", va="bottom",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))

    frame(axis, "(b)  Sampling grid")
    pie(axis, "The floor is swept every %.2f m. A point is discarded when the robot "
             "body, of radius %.3f m, does not fit there: %d kept, %d discarded."
             % (STEP, RADIUS_ROBOT_M, len(free), len(occupied_items)))


def panel_descriptors(axis, rectangles, point):
    """(c) the three descriptors at point B."""

    px, py = point

    box, free, occupied = samples_of_area(rectangles, point)
    bx0, bx1, by0, by1 = box

    area, opening_x, opening_y = FS.descriptors(px, py, rectangles)

    draw_scene(axis, rectangles, alpha=0.3)

    axis.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0,
                            facecolor="#ffe9a8", edgecolor="#c8a02a",
                            linewidth=stroke(1.4), alpha=0.55, zorder=2))

    axis.scatter([p[0] for p in free], [p[1] for p in free],
                s=stroke(2.2), c="0.25", zorder=3)
    axis.scatter([p[0] for p in occupied], [p[1] for p in occupied],
                s=stroke(2.2), c="0.72", marker="x", linewidths=stroke(0.35), zorder=3)

    axis.annotate("", xy=(bx0, py), xytext=(bx1, py),
                 arrowprops=dict(arrowstyle="<->", color=RED_X, lw=stroke(1.9)),
                 zorder=5)
    axis.annotate("", xy=(px, by0), xytext=(px, by1),
                 arrowprops=dict(arrowstyle="<->", color=BLUE_Y, lw=stroke(1.9)),
                 zorder=5)

    box_text = dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.5)

    axis.annotate(r"$x_{\mathrm{max}}$ = %.2f m" % opening_x,
                 xy=((bx0 + bx1) / 2.0 + 1.2, py), xytext=((bx0 + bx1) / 2.0 + 2.0, py + 1.55),
                 fontsize=size(9.5), color=RED_X, weight="bold", ha="center",
                 va="center", zorder=7, bbox=box_text,
                 arrowprops=dict(arrowstyle="-", color=RED_X, lw=stroke(0.9)))

    axis.annotate(r"$y_{\mathrm{max}}$ = %.2f m" % opening_y,
                 xy=(px, by1 - 0.9), xytext=(px + 3.3, by1 - 0.55),
                 fontsize=size(9.5), color=BLUE_Y, weight="bold", ha="center",
                 va="center", zorder=7, bbox=box_text,
                 arrowprops=dict(arrowstyle="-", color=BLUE_Y, lw=stroke(0.9)))

    fraction = area / (opening_x * opening_y)

    axis.text((bx0 + bx1) / 2.0 + 0.9, by0 + 1.9,
             r"$Area$ = %.2f m$^2$" "\n" r"%d %% of $x_{\mathrm{max}}\,y_{\mathrm{max}}$"
             % (area, round(100 * fraction)),
             fontsize=size(9.5), color="#7a5a00", weight="bold", ha="center",
             va="center", zorder=7, bbox=box_text)

    axis.scatter([px], [py], s=stroke(55), c="black", zorder=8)
    axis.text(px + 0.25, py + 0.28, "B", fontsize=size(10), weight="bold", color=MARK,
             zorder=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))

    frame(axis, "(c)  Descriptors at B")
    pie(axis, "x_max and y_max are the free spans through B, each bounded by the "
             "nearest obstacle that crosses it. The yellow box is what they delimit; "
             "sampled every %.2f m, %d %% of it is free, so Area = %.2f m2."
             % (FS.STEP_SAMPLING_M, round(100 * fraction), area))


def panel_admissibility(axis, rectangles, point):
    """(d) which formations fit at point A, drawn to scale along the corridor."""

    px, py = point

    _area, opening_x, opening_y = FS.descriptors(px, py, rectangles)
    candidates = C.admissible(opening_x, opening_y)

    draw_scene(axis, rectangles)

    ### Side by side along the corridor, so every formation is tested against the
    ### walls of the corridor A is in; labels alternate above and below it.

    displacement = {"n-gone": -1.30, "Line_x": 0.0, "Line_y": 1.30}
    above = {"n-gone": True, "Line_x": False, "Line_y": True}

    for formation in C.FORMATIONS:

        fits = formation in candidates
        color = COLOR[formation] if fits else NO_FITS

        center = (px + displacement[formation], py)

        for qx, qy in positions_formation(formation, center):
            axis.add_patch(Circle((qx, qy), RADIUS_ROBOT_M,
                                 facecolor=color if fits else "white",
                                 edgecolor=color, linewidth=stroke(1.5),
                                 alpha=0.95, zorder=4))

        width, height = C.footprint(formation)

        requests_x = width + C.MARGIN_FEASIBILITY_M
        requests_y = height + C.MARGIN_FEASIBILITY_M

        axis.add_patch(Rectangle((center[0] - requests_x / 2.0, center[1] - requests_y / 2.0),
                                requests_x, requests_y, facecolor="none", edgecolor=color,
                                linestyle="--", linewidth=stroke(1.2), zorder=3))

        y_text = py + 1.20 if above[formation] else py - 1.20

        axis.text(center[0], y_text,
                 "%s\n%s\nneeds %.2f × %.2f m"
                 % (NAME[formation], "fits" if fits else "does not fit", requests_x, requests_y),
                 ha="center", va="center", fontsize=size(7.6), color=color, zorder=6,
                 bbox=dict(facecolor="white", edgecolor=color, linewidth=0.8,
                           alpha=0.95, boxstyle="round,pad=0.30"))

    axis.text(px, py - 2.15,
             r"A:  $x_{\mathrm{max}}$ = %.2f m,  $y_{\mathrm{max}}$ = %.2f m" % (opening_x, opening_y),
             ha="center", va="center", fontsize=size(7.6), color="black", zorder=6,
             bbox=dict(facecolor="white", edgecolor="0.5", linewidth=0.8,
                       alpha=0.95, boxstyle="round,pad=0.30"))

    axis.set_xlim(px - 2.5, px + 2.5)
    axis.set_ylim(py - 2.5, py + 2.5)
    axis.set_aspect("equal")
    title_panel(axis, "(d)  Admissibility test at A")
    axis.set_xlabel("X (m)", fontsize=size(SIZE_AXES))
    axis.set_ylabel("Y (m)", fontsize=size(SIZE_AXES))
    axis.tick_params(labelsize=size(SIZE_AXES))

    pie(axis, "Each formation is drawn to scale inside its footprint enlarged by a "
             "clearance of %.3f m, two robot diameters. The %.2f m corridor admits "
             "Line-x and rules out the n-gon and Line-y."
             % (C.MARGIN_FEASIBILITY_M, opening_y))


def panel_labels(axis, rectangles, free):
    """(e) the label of every free point."""

    draw_scene(axis, rectangles, alpha=0.3)

    per_class = {f: [] for f in C.FORMATIONS}

    for qx, qy in free:
        _a, vx, vy = FS.descriptors(qx, qy, rectangles)
        adm = C.admissible(vx, vy)
        if adm:
            per_class[adm[0]].append((qx, qy))

    for formation in C.FORMATIONS:
        pts = per_class[formation]
        axis.scatter([p[0] for p in pts], [p[1] for p in pts],
                    s=stroke(24), c=COLOR[formation], zorder=3,
                    label="%s (%d)" % (NAME[formation], len(pts)))

    frame(axis, "(e)  Label of every kept point")

    ### Above the drawing, in one row: every part of this layout carries points,
    ### so a legend inside the axes would hide some of them.

    axis.legend(fontsize=size(7.6), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, frameon=False, handletextpad=0.15, columnspacing=0.8,
               borderaxespad=0.2)

    pie(axis, "The label is the first admissible formation in the order "
             "n-gon > Line-x > Line-y.")


def panel_grid_labels(axis, rectangles, free, occupied_items):
    """
    (a) of the article figure: the grid and the labels in one drawing. The kept
    points are exactly the labeled ones, so separate panels for the geometry,
    the grid and the labels repeat the same map three times.
    """
    draw_scene(axis, rectangles, alpha=0.3)

    per_class = {f: [] for f in C.FORMATIONS}
    discarded = list(occupied_items)

    for qx, qy in free:
        _a, vx, vy = FS.descriptors(qx, qy, rectangles)
        adm = C.admissible(vx, vy)
        if adm:
            per_class[adm[0]].append((qx, qy))
        else:
            discarded.append((qx, qy))

    axis.scatter([p[0] for p in discarded], [p[1] for p in discarded],
                s=stroke(6), c="0.72", marker="x", linewidths=stroke(0.6), zorder=3)

    for formation in C.FORMATIONS:
        pts = per_class[formation]
        axis.scatter([p[0] for p in pts], [p[1] for p in pts],
                    s=stroke(24), c=COLOR[formation], zorder=3,
                    label="%s (%d)" % (NAME[formation], len(pts)))

    for name, (qx, qy) in (("A", POINT_A), ("B", POINT_B)):

        axis.scatter([qx], [qy], s=stroke(150), facecolor="none", edgecolor=MARK,
                    linewidths=stroke(2.0), zorder=4)

        axis.text(qx + 0.30, qy + 0.42, name, fontsize=size(10), weight="bold",
                 color=MARK, zorder=6, ha="left", va="bottom",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))

    ### No legend: the caption names the colours and the text gives the counts ###

    frame(axis, "(a)  Sampling grid and labels")


def panel_rows(axis, scene, point):
    """(f) the rows this becomes."""

    axis.axis("off")
    axis.set_title("(f)  Rows written to the dataset", fontsize=size(10.5),
                  loc="left", pad=8)

    rows = C.generate([scene])

    px, py = point

    chosen = [f for f in rows if abs(f["x"] - px) < 1e-6 and abs(f["y"] - py) < 1e-6]

    seen = set(f["formacion"] for f in chosen)

    for f in rows:
        if f["formacion"] not in seen:
            seen.add(f["formacion"])
            chosen.append(f)

    lines = ["%-6s %-6s %-8s %-7s %-7s %-6s %s"
              % ("x", "y", "area", "x_max", "y_max", "label", "class"),
              "-" * 56]

    for f in chosen:
        lines.append("%-6.2f %-6.2f %-8.3f %-7.2f %-7.2f %-6d %s"
                      % (f["x"], f["y"], f["area"], f["x_max"], f["y_max"],
                         f["label"], NAME[f["formacion"]]))

    axis.text(0.0, 0.93, "\n".join(lines), family="monospace", fontsize=size(9),
             va="top", transform=axis.transAxes)

    note = ("%d rows come from this scenario. The first is point A; the other two "
            "are one per remaining class. The three descriptors are the network "
            "inputs and the label is its target." % len(rows))

    axis.text(0.0, 0.55, textwrap.fill(note, 58), fontsize=size(8.6), va="top",
             color="0.2", transform=axis.transAxes, linespacing=1.6)


def build(scene):
    """Draws the six panels on one overview sheet."""

    rectangles = FS.rectangles_of_scene(scene)

    free, occupied_items = points_of_grid(rectangles)

    figure, axes = plt.subplots(2, 3, figsize=(16.0, 11.0))

    panel_geometry(axes[0][0], rectangles)
    panel_grid(axes[0][1], rectangles, free, occupied_items)
    panel_descriptors(axes[0][2], rectangles, POINT_B)
    panel_admissibility(axes[1][0], rectangles, POINT_A)
    panel_labels(axes[1][1], rectangles, free)
    panel_rows(axes[1][2], scene, POINT_A)

    figure.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.10,
                           wspace=0.22, hspace=0.45)

    save(figure, os.path.dirname(OUTPUT), os.path.basename(OUTPUT), dpi=160)


def build_separated(scene, folder=FOLDER_SEPARATED):
    """
    Writes the three panels of the article figure, which LaTeX sets in a single
    row as subfigures.

    The grid and the labels share one drawing, because the kept points are the
    labeled ones. No letter or legend is drawn: the subfigure captions and the
    figure caption carry them. The three files have the same size and margins,
    so their axes line up in the row.
    """
    global WITHOUT_TEXT_OUTSIDE, SCALE_TEXT

    if not os.path.isdir(folder):
        os.makedirs(folder)

    rectangles = FS.rectangles_of_scene(scene)

    free, occupied_items = points_of_grid(rectangles)

    previous = WITHOUT_TEXT_OUTSIDE
    previous_scale = SCALE_TEXT

    WITHOUT_TEXT_OUTSIDE = True
    SCALE_TEXT = SIZE_PAPER / SIZE_ANNOTATION

    side = 6.2 * 1.95

    margins = dict(left=0.17, right=0.98, top=0.98, bottom=0.13)

    panels = [
        ("1_grid_and_labels",
         lambda axis: panel_grid_labels(axis, rectangles, free, occupied_items)),
        ("2_descriptors",
         lambda axis: panel_descriptors(axis, rectangles, POINT_B)),
        ("3_admissibility",
         lambda axis: panel_admissibility(axis, rectangles, POINT_A)),
    ]

    try:

        for name, draw in panels:

            figure, axis = plt.subplots(figsize=(side, side))
            draw(axis)
            figure.subplots_adjust(**margins)
            save(figure, folder, name)

    finally:
        WITHOUT_TEXT_OUTSIDE = previous
        SCALE_TEXT = previous_scale


def save(figure, folder, name, dpi=200, close=True):
    """
    Writes one figure in both formats. A file open in a viewer cannot be
    overwritten on Windows; that is reported and the rest are still written.
    """
    for extension in ("png", "pdf"):

        path = os.path.join(folder, "%s.%s" % (name, extension))

        try:
            figure.savefig(path, dpi=dpi)
            print("escrito", path)
        except PermissionError:
            print("NO escrito (ongoing en otro programa):", path)

    if close:
        plt.close(figure)


if __name__ == "__main__":

    rectangles = FS.rectangles_of_scene(SCENE)

    for name, (qx, qy) in (("A", POINT_A), ("B", POINT_B)):
        area, vx, vy = FS.descriptors(qx, qy, rectangles)
        print("%s (%.2f, %.2f): area %.2f  x_max %.2f  y_max %.2f  fraction libre %.2f  admissible %s"
              % (name, qx, qy, area, vx, vy, area / (vx * vy), C.admissible(vx, vy)))

    build(SCENE)

    print()

    build_separated(SCENE)
