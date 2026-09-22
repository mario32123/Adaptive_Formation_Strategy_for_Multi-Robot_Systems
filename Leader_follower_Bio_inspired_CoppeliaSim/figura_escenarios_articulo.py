"""
@file figura_escenarios_articulo.py
@brief Figures 8 and 9 of the article: training and test layouts of the Formation Selector.

Why they are regenerated
------------------------
The figures in the article showed layouts that are no longer used. The training
layouts were redesigned on 2026-09-12 around aisles and graduated passages whose
widths bracket the decision thresholds of the selector, and they carry no machines,
since the selector depends only on free space. The test layouts kept their machines
but had their obstacles enlarged, so that the passages are narrow enough to require
the three formations. Both are drawn here with the plotting code of Scenery.py, so
the article shows exactly the rectangles the dataset and the simulations use.

Output, straight into the article folder:

    8.Fig_Scenario_Industry_13.pdf   ...  11.Fig_Scenario_Industry_14.pdf    training
    12.Fig_Scenario_Industry_1_v2.pdf ... 15.Fig_Scenario_Industry_8_v2.pdf   test

The test files carry _v2 so the previous figures stay in place until the article
points at the new ones. PNG previews go to figures/.

Usage:
    python figura_escenarios_articulo.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import Libraries.Scenery as sc


CARPETA_ARTICULO = os.path.join("..", "IEEE_Access_Swarm_Cut_NoAlg")
CARPETA_VISTAS = "figures"

### (figure prefix, scenario number, suffix), in the order of the subfigures ###

### The fourth test panel shows the unseen aisle layout (scenario 15) instead of  ###
### scenario 8, which was withdrawn from the article on 2026-09-14.             ###

FIGURAS = [
    (8, 13, ""), (9, 16, ""), (10, 17, ""), (11, 14, ""),
    (12, 1, "_v2"), (13, 9, "_v2"), (14, 6, "_v2"), (15, 15, ""),
]

### Type sizes of the figures they replace, which are shown at quarter width ###

TAM_EJES = 18
TAM_MARCAS = 12


if __name__ == "__main__":

    os.makedirs(CARPETA_VISTAS, exist_ok=True)

    escenario = sc.Scenary()

    for prefijo, numero, sufijo in FIGURAS:

        ### plot_scenario = 1 draws the layout; plt.show() does nothing under Agg,
        ### so the figure is still the current one afterwards.

        getattr(escenario, "scenario_test_factory_%d" % numero)(1)

        figura = plt.gcf()
        eje = figura.gca()

        eje.set_title("")
        eje.set_xlabel("X (m)", fontsize=TAM_EJES)
        eje.set_ylabel("Y (m)", fontsize=TAM_EJES)
        eje.tick_params(labelsize=TAM_MARCAS)
        eje.set_aspect("equal")

        leyenda = eje.get_legend()

        if leyenda is not None:
            leyenda.remove()

        nombre = "%d.Fig_Scenario_Industry_%d%s" % (prefijo, numero, sufijo)

        figura.savefig(os.path.join(CARPETA_ARTICULO, nombre + ".pdf"), bbox_inches="tight")
        figura.savefig(os.path.join(CARPETA_VISTAS, nombre + ".png"), dpi=150, bbox_inches="tight")

        plt.close(figura)

        print("escrito", nombre)
