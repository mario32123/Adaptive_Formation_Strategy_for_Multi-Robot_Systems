"""
@file figura_proceso_datos.py
@brief Draws, step by step, how the Formation Selector training samples are obtained.

Why this figure
---------------
The dataset used to be ten rows of three integers read off four plots by eye, and
the article could only assert that. What replaced it is a procedure over the
scenario geometry, and a procedure can be shown: this draws the steps that turn a
floor plan into labelled rows, on one of the training layouts of the article.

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
No point labelled Line-x or Line-y in the training set has a partly occupied span
box: inside a corridor the box is the corridor itself, so its free area equals the
product of the spans and shows nothing. B is where a 0.70 m corridor meets the left
aisle, and its box crosses several bars; A is inside that same corridor, where the
0.70 m span admits Line-x and rules out the n-gon (0.74 m) and Line-y (1.04 m).

Usage:
    python figura_proceso_datos.py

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

import Libraries.Espacio_Libre as EL
import Libraries.Metricas_Formacion as MF
import construir_datos_selector as C


### Training layout (c) of the figure of training layouts in the article ###

ESCENA = "scenario_test_factory_17"

PUNTO_A = (4.25, 6.25)
PUNTO_B = (0.75, 6.25)

### Names as the article writes them; the code keeps its own ###

NOMBRE = {"n-gone": "n-gon", "Line_x": "Line-x", "Line_y": "Line-y"}

RADIO_ROBOT_M = C.DIAMETRO_ROBOT_M / 2.0

PASO = C.PASO_REJILLA_M

### Black, red and blue: three classes as far apart as a light ground allows. The
### x span is drawn in the red of Line-x and the y span in the blue of Line-y.

COLOR = {"n-gone": "black", "Line_x": "#d62728", "Line_y": "#1f4fd6"}

ROJO_X = COLOR["Line_x"]

AZUL_Y = COLOR["Line_y"]

### A formation that does not fit is drawn in grey, so red only ever means Line-x ###

NO_CABE = "0.45"

### Points A and B, in a colour none of the classes uses ###

MARCA = "#1a9e3a"

SALIDA = "figuras_selector/Proceso_Datos_Selector"

### The same panels are written twice: once as a single overview sheet, with the
### captions and titles that make it readable on its own, and once as separate
### files for the article. In the second form nothing is written outside the
### drawing, because that text belongs in the paragraphs around the figure and
### repeating it in the image only makes the two drift apart.

CARPETA_SEPARADAS = "figuras_selector/explication"

SIN_TEXTO_FUERA = False

### Text size. The overview sheet keeps the sizes the layout was tuned for; the
### separate figures multiply them, because a figure that goes into a two-column
### article is printed at about a third of the width it is drawn at.

TAM_ARTICULO = 32.0

TAM_ANOTACION = 8.5

ESCALA_TEXTO = 1.0

### Axis labels and tick numbers are drawn at the full article size, 32 pt, the
### largest text in the panels: at a third of the page width anything smaller on
### the axes is hard to read.

TAM_EJES = TAM_ANOTACION

ANCHO_PIE = 66


def tam(base):
    """One text size, scaled for whichever figure is being drawn."""

    return base * ESCALA_TEXTO


def trazo(base):
    """Line width or marker area, grown with the text but not as fast."""

    return base * (ESCALA_TEXTO ** 0.5)


def posiciones_formacion(formacion, centro):
    """
    Where the three robots stand, with the formation centred on a point.

    Arguments:

        formacion (String)       = 'n-gone', 'Line_x' or 'Line_y'
        centro    (Float, Float) = point the footprint is centred on

    Return:

        (List Tuple) = the three positions
    """
    offsets_x, offsets_y = MF.offsets_formacion(formacion, 3, 1)

    rx = [0.0] * 3
    ry = [0.0] * 3

    for i in range(1, -1, -1):
        rx[i] = rx[i + 1] - offsets_x[i]
        ry[i] = ry[i + 1] - offsets_y[i]

    dx = centro[0] - (max(rx) + min(rx)) / 2.0
    dy = centro[1] - (max(ry) + min(ry)) / 2.0

    return [(x + dx, y + dy) for x, y in zip(rx, ry)]


def dibujar_escena(eje, rectangulos, alpha=1.0):
    """Walls and blocks, in the colours the scenario plots use."""

    for x0, x1, y0, y1 in rectangulos:

        pared = (x1 - x0) >= 10.0 or (y1 - y0) >= 10.0

        eje.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                facecolor="#f6d0d0" if pared else "#d3dcee",
                                edgecolor="red" if pared else "blue",
                                linewidth=trazo(1.0), alpha=alpha, zorder=1))


def pie(eje, texto):
    """Caption under the axes, skipped when the figure goes out on its own."""

    if SIN_TEXTO_FUERA:
        return

    eje.text(0.0, -0.14, textwrap.fill(texto, ANCHO_PIE), fontsize=tam(7.6),
             color="0.25", transform=eje.transAxes, va="top", linespacing=1.5)


def titulo_panel(eje, texto):
    """Panel title, skipped when the figure goes out on its own."""

    if SIN_TEXTO_FUERA:
        return

    eje.set_title(texto, fontsize=tam(10.5), loc="left", pad=8)


def marco(eje, titulo):
    """Common axis setup for the panels that show the whole floor."""

    eje.set_xlim(-0.7, 10.7)
    eje.set_ylim(-0.7, 10.7)
    eje.set_aspect("equal")
    titulo_panel(eje, titulo)
    eje.set_xlabel("X (m)", fontsize=tam(TAM_EJES))
    eje.set_ylabel("Y (m)", fontsize=tam(TAM_EJES))
    eje.tick_params(labelsize=tam(TAM_EJES))


def puntos_de_rejilla(rectangulos):
    """Every grid point, split into free and occupied."""

    libres = []
    ocupados = []

    y = PASO / 2.0

    while y < 10.5:

        x = PASO / 2.0

        while x < 10.5:

            if EL.punto_ocupado(x, y, rectangulos, RADIO_ROBOT_M):
                ocupados.append((x, y))
            else:
                libres.append((x, y))

            x += PASO

        y += PASO

    return libres, ocupados


def muestras_de_area(rectangulos, punto):
    """
    The samples area_libre uses for the span box of a point, split into free and
    occupied, with the same placement, so the drawing is the measurement.
    """
    px, py = punto

    bajo_x, alto_x = EL.limites_vano(px, py, rectangulos, "x")
    bajo_y, alto_y = EL.limites_vano(px, py, rectangulos, "y")

    ancho = alto_x - bajo_x
    alto = alto_y - bajo_y

    pasos_x = max(1, int(ancho / EL.PASO_MUESTREO_M))
    pasos_y = max(1, int(alto / EL.PASO_MUESTREO_M))

    libres = []
    ocupadas = []

    for i in range(pasos_x):

        qx = bajo_x + (i + 0.5) * (ancho / pasos_x)

        for j in range(pasos_y):

            qy = bajo_y + (j + 0.5) * (alto / pasos_y)

            (ocupadas if EL.punto_ocupado(qx, qy, rectangulos) else libres).append((qx, qy))

    return (bajo_x, alto_x, bajo_y, alto_y), libres, ocupadas


def panel_geometria(eje, rectangulos):
    """(a) the scenario as the planner reads it."""

    dibujar_escena(eje, rectangulos)
    marco(eje, "(a)  Scenario geometry")
    pie(eje, "The planner and the descriptors read the same %d rectangles from "
             "Scenery.py: walls in red, obstacles in blue." % len(rectangulos))


def panel_rejilla(eje, rectangulos, libres, ocupados):
    """(b) the sampling grid, with the two points used in (c) and (d)."""

    dibujar_escena(eje, rectangulos, alpha=0.3)

    eje.scatter([p[0] for p in ocupados], [p[1] for p in ocupados],
                s=trazo(6), c="0.78", marker="x", linewidths=trazo(0.6), zorder=3)
    eje.scatter([p[0] for p in libres], [p[1] for p in libres],
                s=trazo(8), c="0.15", zorder=3)

    for nombre, (qx, qy) in (("A", PUNTO_A), ("B", PUNTO_B)):

        eje.scatter([qx], [qy], s=trazo(130), facecolor="none", edgecolor=MARCA,
                    linewidths=trazo(2.0), zorder=4)

        eje.text(qx + 0.30, qy + 0.42, nombre, fontsize=tam(10), weight="bold",
                 color=MARCA, zorder=6, ha="left", va="bottom",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))

    marco(eje, "(b)  Sampling grid")
    pie(eje, "The floor is swept every %.2f m. A point is discarded when the robot "
             "body, of radius %.3f m, does not fit there: %d kept, %d discarded."
             % (PASO, RADIO_ROBOT_M, len(libres), len(ocupados)))


def panel_descriptores(eje, rectangulos, punto):
    """(c) the three descriptors at point B."""

    px, py = punto

    caja, libres, ocupadas = muestras_de_area(rectangulos, punto)
    bx0, bx1, by0, by1 = caja

    area, vano_x, vano_y = EL.descriptores(px, py, rectangulos)

    dibujar_escena(eje, rectangulos, alpha=0.3)

    eje.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0,
                            facecolor="#ffe9a8", edgecolor="#c8a02a",
                            linewidth=trazo(1.4), alpha=0.55, zorder=2))

    eje.scatter([p[0] for p in libres], [p[1] for p in libres],
                s=trazo(2.2), c="0.25", zorder=3)
    eje.scatter([p[0] for p in ocupadas], [p[1] for p in ocupadas],
                s=trazo(2.2), c="0.72", marker="x", linewidths=trazo(0.35), zorder=3)

    eje.annotate("", xy=(bx0, py), xytext=(bx1, py),
                 arrowprops=dict(arrowstyle="<->", color=ROJO_X, lw=trazo(1.9)),
                 zorder=5)
    eje.annotate("", xy=(px, by0), xytext=(px, by1),
                 arrowprops=dict(arrowstyle="<->", color=AZUL_Y, lw=trazo(1.9)),
                 zorder=5)

    caja_texto = dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.5)

    eje.annotate(r"$x_{\mathrm{max}}$ = %.2f m" % vano_x,
                 xy=((bx0 + bx1) / 2.0 + 1.2, py), xytext=((bx0 + bx1) / 2.0 + 2.0, py + 1.55),
                 fontsize=tam(9.5), color=ROJO_X, weight="bold", ha="center",
                 va="center", zorder=7, bbox=caja_texto,
                 arrowprops=dict(arrowstyle="-", color=ROJO_X, lw=trazo(0.9)))

    eje.annotate(r"$y_{\mathrm{max}}$ = %.2f m" % vano_y,
                 xy=(px, by1 - 0.9), xytext=(px + 3.3, by1 - 0.55),
                 fontsize=tam(9.5), color=AZUL_Y, weight="bold", ha="center",
                 va="center", zorder=7, bbox=caja_texto,
                 arrowprops=dict(arrowstyle="-", color=AZUL_Y, lw=trazo(0.9)))

    fraccion = area / (vano_x * vano_y)

    eje.text((bx0 + bx1) / 2.0 + 0.9, by0 + 1.9,
             r"$Area$ = %.2f m$^2$" "\n" r"%d %% of $x_{\mathrm{max}}\,y_{\mathrm{max}}$"
             % (area, round(100 * fraccion)),
             fontsize=tam(9.5), color="#7a5a00", weight="bold", ha="center",
             va="center", zorder=7, bbox=caja_texto)

    eje.scatter([px], [py], s=trazo(55), c="black", zorder=8)
    eje.text(px + 0.25, py + 0.28, "B", fontsize=tam(10), weight="bold", color=MARCA,
             zorder=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))

    marco(eje, "(c)  Descriptors at B")
    pie(eje, "x_max and y_max are the free spans through B, each bounded by the "
             "nearest obstacle that crosses it. The yellow box is what they delimit; "
             "sampled every %.2f m, %d %% of it is free, so Area = %.2f m2."
             % (EL.PASO_MUESTREO_M, round(100 * fraccion), area))


def panel_admisibilidad(eje, rectangulos, punto):
    """(d) which formations fit at point A, drawn to scale along the corridor."""

    px, py = punto

    _area, vano_x, vano_y = EL.descriptores(px, py, rectangulos)
    candidatas = C.admisibles(vano_x, vano_y)

    dibujar_escena(eje, rectangulos)

    ### Side by side along the corridor, so every formation is tested against the
    ### walls of the corridor A is in; labels alternate above and below it.

    desplazamiento = {"n-gone": -1.30, "Line_x": 0.0, "Line_y": 1.30}
    arriba = {"n-gone": True, "Line_x": False, "Line_y": True}

    for formacion in C.FORMACIONES:

        cabe = formacion in candidatas
        color = COLOR[formacion] if cabe else NO_CABE

        centro = (px + desplazamiento[formacion], py)

        for qx, qy in posiciones_formacion(formacion, centro):
            eje.add_patch(Circle((qx, qy), RADIO_ROBOT_M,
                                 facecolor=color if cabe else "white",
                                 edgecolor=color, linewidth=trazo(1.5),
                                 alpha=0.95, zorder=4))

        ancho, alto = C.huella(formacion)

        pide_x = ancho + C.MARGEN_FACTIBILIDAD_M
        pide_y = alto + C.MARGEN_FACTIBILIDAD_M

        eje.add_patch(Rectangle((centro[0] - pide_x / 2.0, centro[1] - pide_y / 2.0),
                                pide_x, pide_y, facecolor="none", edgecolor=color,
                                linestyle="--", linewidth=trazo(1.2), zorder=3))

        y_texto = py + 1.20 if arriba[formacion] else py - 1.20

        eje.text(centro[0], y_texto,
                 "%s\n%s\nneeds %.2f × %.2f m"
                 % (NOMBRE[formacion], "fits" if cabe else "does not fit", pide_x, pide_y),
                 ha="center", va="center", fontsize=tam(7.6), color=color, zorder=6,
                 bbox=dict(facecolor="white", edgecolor=color, linewidth=0.8,
                           alpha=0.95, boxstyle="round,pad=0.30"))

    eje.text(px, py - 2.15,
             r"A:  $x_{\mathrm{max}}$ = %.2f m,  $y_{\mathrm{max}}$ = %.2f m" % (vano_x, vano_y),
             ha="center", va="center", fontsize=tam(7.6), color="black", zorder=6,
             bbox=dict(facecolor="white", edgecolor="0.5", linewidth=0.8,
                       alpha=0.95, boxstyle="round,pad=0.30"))

    eje.set_xlim(px - 2.5, px + 2.5)
    eje.set_ylim(py - 2.5, py + 2.5)
    eje.set_aspect("equal")
    titulo_panel(eje, "(d)  Admissibility test at A")
    eje.set_xlabel("X (m)", fontsize=tam(TAM_EJES))
    eje.set_ylabel("Y (m)", fontsize=tam(TAM_EJES))
    eje.tick_params(labelsize=tam(TAM_EJES))

    pie(eje, "Each formation is drawn to scale inside its footprint enlarged by a "
             "clearance of %.3f m, two robot diameters. The %.2f m corridor admits "
             "Line-x and rules out the n-gon and Line-y."
             % (C.MARGEN_FACTIBILIDAD_M, vano_y))


def panel_etiquetas(eje, rectangulos, libres):
    """(e) the label of every free point."""

    dibujar_escena(eje, rectangulos, alpha=0.3)

    porclase = {f: [] for f in C.FORMACIONES}

    for qx, qy in libres:
        _a, vx, vy = EL.descriptores(qx, qy, rectangulos)
        adm = C.admisibles(vx, vy)
        if adm:
            porclase[adm[0]].append((qx, qy))

    for formacion in C.FORMACIONES:
        pts = porclase[formacion]
        eje.scatter([p[0] for p in pts], [p[1] for p in pts],
                    s=trazo(24), c=COLOR[formacion], zorder=3,
                    label="%s (%d)" % (NOMBRE[formacion], len(pts)))

    marco(eje, "(e)  Label of every kept point")

    ### Above the drawing, in one row: every part of this layout carries points,
    ### so a legend inside the axes would hide some of them.

    eje.legend(fontsize=tam(7.6), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, frameon=False, handletextpad=0.15, columnspacing=0.8,
               borderaxespad=0.2)

    pie(eje, "The label is the first admissible formation in the order "
             "n-gon > Line-x > Line-y.")


def panel_rejilla_etiquetas(eje, rectangulos, libres, ocupados):
    """
    (a) of the article figure: the grid and the labels in one drawing. The kept
    points are exactly the labelled ones, so separate panels for the geometry,
    the grid and the labels repeat the same map three times.
    """
    dibujar_escena(eje, rectangulos, alpha=0.3)

    porclase = {f: [] for f in C.FORMACIONES}
    descartados = list(ocupados)

    for qx, qy in libres:
        _a, vx, vy = EL.descriptores(qx, qy, rectangulos)
        adm = C.admisibles(vx, vy)
        if adm:
            porclase[adm[0]].append((qx, qy))
        else:
            descartados.append((qx, qy))

    eje.scatter([p[0] for p in descartados], [p[1] for p in descartados],
                s=trazo(6), c="0.72", marker="x", linewidths=trazo(0.6), zorder=3)

    for formacion in C.FORMACIONES:
        pts = porclase[formacion]
        eje.scatter([p[0] for p in pts], [p[1] for p in pts],
                    s=trazo(24), c=COLOR[formacion], zorder=3,
                    label="%s (%d)" % (NOMBRE[formacion], len(pts)))

    for nombre, (qx, qy) in (("A", PUNTO_A), ("B", PUNTO_B)):

        eje.scatter([qx], [qy], s=trazo(150), facecolor="none", edgecolor=MARCA,
                    linewidths=trazo(2.0), zorder=4)

        eje.text(qx + 0.30, qy + 0.42, nombre, fontsize=tam(10), weight="bold",
                 color=MARCA, zorder=6, ha="left", va="bottom",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5))

    ### No legend: the caption names the colours and the text gives the counts ###

    marco(eje, "(a)  Sampling grid and labels")


def panel_filas(eje, escena, punto):
    """(f) the rows this becomes."""

    eje.axis("off")
    eje.set_title("(f)  Rows written to the dataset", fontsize=tam(10.5),
                  loc="left", pad=8)

    filas = C.generar([escena])

    px, py = punto

    elegidas = [f for f in filas if abs(f["x"] - px) < 1e-6 and abs(f["y"] - py) < 1e-6]

    vistas = set(f["formacion"] for f in elegidas)

    for f in filas:
        if f["formacion"] not in vistas:
            vistas.add(f["formacion"])
            elegidas.append(f)

    lineas = ["%-6s %-6s %-8s %-7s %-7s %-6s %s"
              % ("x", "y", "area", "x_max", "y_max", "label", "class"),
              "-" * 56]

    for f in elegidas:
        lineas.append("%-6.2f %-6.2f %-8.3f %-7.2f %-7.2f %-6d %s"
                      % (f["x"], f["y"], f["area"], f["x_max"], f["y_max"],
                         f["etiqueta"], NOMBRE[f["formacion"]]))

    eje.text(0.0, 0.93, "\n".join(lineas), family="monospace", fontsize=tam(9),
             va="top", transform=eje.transAxes)

    nota = ("%d rows come from this scenario. The first is point A; the other two "
            "are one per remaining class. The three descriptors are the network "
            "inputs and the label is its target." % len(filas))

    eje.text(0.0, 0.55, textwrap.fill(nota, 58), fontsize=tam(8.6), va="top",
             color="0.2", transform=eje.transAxes, linespacing=1.6)


def construir(escena):
    """Draws the six panels on one overview sheet."""

    rectangulos = EL.rectangulos_de_escena(escena)

    libres, ocupados = puntos_de_rejilla(rectangulos)

    figura, ejes = plt.subplots(2, 3, figsize=(16.0, 11.0))

    panel_geometria(ejes[0][0], rectangulos)
    panel_rejilla(ejes[0][1], rectangulos, libres, ocupados)
    panel_descriptores(ejes[0][2], rectangulos, PUNTO_B)
    panel_admisibilidad(ejes[1][0], rectangulos, PUNTO_A)
    panel_etiquetas(ejes[1][1], rectangulos, libres)
    panel_filas(ejes[1][2], escena, PUNTO_A)

    figura.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.10,
                           wspace=0.22, hspace=0.45)

    guardar(figura, os.path.dirname(SALIDA), os.path.basename(SALIDA), dpi=160)


def construir_separadas(escena, carpeta=CARPETA_SEPARADAS):
    """
    Writes the three panels of the article figure, which LaTeX sets in a single
    row as subfigures.

    The grid and the labels share one drawing, because the kept points are the
    labelled ones. No letter or legend is drawn: the subfigure captions and the
    figure caption carry them. The three files have the same size and margins,
    so their axes line up in the row.
    """
    global SIN_TEXTO_FUERA, ESCALA_TEXTO

    if not os.path.isdir(carpeta):
        os.makedirs(carpeta)

    rectangulos = EL.rectangulos_de_escena(escena)

    libres, ocupados = puntos_de_rejilla(rectangulos)

    anterior = SIN_TEXTO_FUERA
    anterior_escala = ESCALA_TEXTO

    SIN_TEXTO_FUERA = True
    ESCALA_TEXTO = TAM_ARTICULO / TAM_ANOTACION

    lado = 6.2 * 1.95

    margenes = dict(left=0.17, right=0.98, top=0.98, bottom=0.13)

    paneles = [
        ("1_grid_and_labels",
         lambda eje: panel_rejilla_etiquetas(eje, rectangulos, libres, ocupados)),
        ("2_descriptors",
         lambda eje: panel_descriptores(eje, rectangulos, PUNTO_B)),
        ("3_admissibility",
         lambda eje: panel_admisibilidad(eje, rectangulos, PUNTO_A)),
    ]

    try:

        for nombre, dibujar in paneles:

            figura, eje = plt.subplots(figsize=(lado, lado))
            dibujar(eje)
            figura.subplots_adjust(**margenes)
            guardar(figura, carpeta, nombre)

    finally:
        SIN_TEXTO_FUERA = anterior
        ESCALA_TEXTO = anterior_escala


def guardar(figura, carpeta, nombre, dpi=200, cerrar=True):
    """
    Writes one figure in both formats. A file open in a viewer cannot be
    overwritten on Windows; that is reported and the rest are still written.
    """
    for extension in ("png", "pdf"):

        ruta = os.path.join(carpeta, "%s.%s" % (nombre, extension))

        try:
            figura.savefig(ruta, dpi=dpi)
            print("escrito", ruta)
        except PermissionError:
            print("NO escrito (abierto en otro programa):", ruta)

    if cerrar:
        plt.close(figura)


if __name__ == "__main__":

    rectangulos = EL.rectangulos_de_escena(ESCENA)

    for nombre, (qx, qy) in (("A", PUNTO_A), ("B", PUNTO_B)):
        area, vx, vy = EL.descriptores(qx, qy, rectangulos)
        print("%s (%.2f, %.2f): area %.2f  x_max %.2f  y_max %.2f  fraccion libre %.2f  admisibles %s"
              % (nombre, qx, qy, area, vx, vy, area / (vx * vy), C.admisibles(vx, vy)))

    construir(ESCENA)

    print()

    construir_separadas(ESCENA)
