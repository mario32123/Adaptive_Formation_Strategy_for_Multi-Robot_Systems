"""
@file figure_paper_scenarios.py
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
    python figure_paper_scenarios.py

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import Libraries.Scenery as sc


FOLDER_PAPER = os.path.join("..", "IEEE_Access_Swarm_Cut_NoAlg")
FOLDER_SEEN = "figures"

### (figure prefix, scenario number, suffix), in the order of the subfigures ###

### The fourth test panel shows the unseen aisle layout (scenario 15) instead of  ###
### scenario 8, which was withdrawn from the article on 2026-09-14.             ###

FIGURES = [
    (8, 13, ""), (9, 16, ""), (10, 17, ""), (11, 14, ""),
    (12, 1, "_v2"), (13, 9, "_v2"), (14, 6, "_v2"), (15, 15, ""),
]

### Type sizes of the figures they replace, which are shown at quarter width ###

SIZE_AXES = 18
SIZE_MARKS = 12


if __name__ == "__main__":

    os.makedirs(FOLDER_SEEN, exist_ok=True)

    scenario = sc.Scenery()

    for prefix, number, suffix in FIGURES:

        ### plot_scenario = 1 draws the layout; plt.show() does nothing under Agg,
        ### so the figure is still the current one afterwards.

        getattr(scenario, "scenario_test_factory_%d" % number)(1)

        figure = plt.gcf()
        axis = figure.gca()

        axis.set_title("")
        axis.set_xlabel("X (m)", fontsize=SIZE_AXES)
        axis.set_ylabel("Y (m)", fontsize=SIZE_AXES)
        axis.tick_params(labelsize=SIZE_MARKS)
        axis.set_aspect("equal")

        legend = axis.get_legend()

        if legend is not None:
            legend.remove()

        name = "%d.Fig_Scenario_Industry_%d%s" % (prefix, number, suffix)

        figure.savefig(os.path.join(FOLDER_PAPER, name + ".pdf"), bbox_inches="tight")
        figure.savefig(os.path.join(FOLDER_SEEN, name + ".png"), dpi=150, bbox_inches="tight")

        plt.close(figure)

        print("escrito", name)
