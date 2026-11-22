"""
evaluate_selector.py

Scores a trained Formation Selector on the sets it was not trained on.

Why the accuracy alone is not the answer
----------------------------------------
Two of the three datasets are unbalanced on purpose, and each one answers a
different question:

    entrenamiento       the four redesigned training layouts, a third of the
                        samples per formation. Accuracy here is resubstitution:
                        it says the search converged, not that the network
                        generalises.

    prueba_inspeccion   the four inspection scenarios of figure 9, never seen.
                        They are open factory floors, so 96 % of their samples are
                        'n-gone' and a network answering 'n-gone' everywhere would
                        score 96 %. Read the macro recall and the confusion matrix
                        here, never the plain accuracy.

    prueba_pasillos     one unseen aisle layout whose aisles are 0.80 m and 0.65 m
                        instead of the 0.90 m and 0.70 m of the training layouts.
                        Both pairs sit inside the same admissibility windows, so
                        the correct labels are unchanged while the descriptor
                        values are new. This is the set that separates a network
                        that learnt the rule from one that memorised two numbers.

Usage:
    python evaluate_selector.py                        # PSO
    python evaluate_selector.py --algorithm GOAT
    python evaluate_selector.py --curves               # convergence comparison

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import ast
import os

import numpy as np
import pandas as pd

import Selector_Data as DS
from train_selector import ALGORITHMS, FOLDER_RESULTS, PREFIX


### Datasets reported by a run. Overridable from the command line because the  ###
### simulated campaign and the Pioneer one have different ones, and reproducing ###
### either must not mean editing this file.                                     ###

COLLECTIONS = ["entrenamiento", "prueba_inspeccion", "prueba_pasillos"]


def load_campaign(key):
    """
    Reads one training CSV.

    Arguments:

        key (String) = key used in the file and column names

    Return:

        (DataFrame) = one row per run
    """
    path = os.path.join(FOLDER_RESULTS, "%s_%s.csv" % (PREFIX, key))

    if not os.path.isfile(path):
        raise SystemExit("No existe %s. Entrena first con train_selector.py"
                         % path)

    return pd.read_csv(path)


def best_weights(key):
    """
    Weight vector of the best run of a campaign.

    Arguments:

        key (String) = key used in the file and column names

    Return:

        (Array, Float) = the 17 parameters and the loss they reached
    """
    data = load_campaign(key)

    row = data.loc[data["Min_value_exp_%s" % key].idxmin()]

    weights = ast.literal_eval(row["Weights_and_biases_%s" % key])

    return np.array(weights, dtype=float), float(row["Min_value_exp_%s" % key])


def evaluate(key):
    """Scores the best weight vector of a campaign on the three datasets."""

    weights, loss = best_weights(key)

    data = load_campaign(key)

    losses = data["Min_value_exp_%s" % key].values

    print("=" * 68)
    print("ALGORITMO %s" % key)
    print("   runs                : %d" % len(losses))
    print("   loss median     : %.6f" % float(np.median(losses)))
    print("   loss best/worst  : %.6f / %.6f"
          % (losses.min(), losses.max()))
    print("   vector evaluated    : the one of the best run, loss %.6f"
          % loss)
    print()

    for collection in COLLECTIONS:

        entries, labels = DS.load(collection)

        result = DS.report(labels, DS.predecir(weights, entries))

        DS.print_out_report(collection, result)


def matrices(key):
    """
    Draws one confusion matrix per dataset and writes them to disc.

    Cells are counted, and coloured by row-normalized value so that the diagonal
    of a small class reads as strongly as that of a large one. On
    prueba_inspeccion the classes differ by two orders of magnitude in size, and
    a matrix coloured by raw counts would show nothing but the 'n-gone' row.

    Arguments:

        key (String) = key used in the file and column names
    """
    import matplotlib.pyplot as plt

    weights, _loss = best_weights(key)

    figure, axes = plt.subplots(1, len(COLLECTIONS),
                                figsize=(4.1 * len(COLLECTIONS), 4.0))

    for axis, collection in zip(axes, COLLECTIONS):

        entries, labels = DS.load(collection)

        predichas = DS.predecir(weights, entries)

        result = DS.report(labels, predichas)

        matrix = result["matrix"]

        ### Row-normalized, so each row shows the recall of its class ###

        rows = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, np.where(rows == 0, 1, rows),
                                dtype=float)

        axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)

        for i in range(len(DS.CLASSES)):
            for j in range(len(DS.CLASSES)):
                axis.text(j, i, "%d" % matrix[i, j],
                         ha="center", va="center",
                         color="white" if normalized[i, j] > 0.5 else "black")

        axis.set_xticks(range(len(DS.CLASSES)))
        axis.set_yticks(range(len(DS.CLASSES)))
        axis.set_xticklabels(DS.CLASSES, rotation=20)
        axis.set_yticklabels(DS.CLASSES)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")

        axis.set_title("%s\nn=%d, acc %.3f, macro rec %.3f\nbaseline %.3f"
                      % (collection, result["n"], result["accuracy"],
                         result["recuerdo_macro"], result["linea_base"]),
                      fontsize=9)

    figure.tight_layout()

    for extension in ("png", "pdf"):

        path = os.path.join(FOLDER_RESULTS,
                            "matrices_confusion_%s.%s" % (key, extension))

        figure.savefig(path, dpi=150, bbox_inches="tight")

        print("   matrices de confusion -> %s" % path)


def curves():
    """Median convergence curve of every campaign found on disc."""

    import matplotlib.pyplot as plt

    keys = []

    for name in ALGORITHMS:
        key = ALGORITHMS[name][2]
        if key not in keys:
            keys.append(key)

    figure, axis = plt.subplots()

    for key in keys:

        path = os.path.join(FOLDER_RESULTS, "%s_%s.csv" % (PREFIX, key))

        if not os.path.isfile(path):
            print("   no data for %s" % key)
            continue

        data = pd.read_csv(path)

        all = [ast.literal_eval(c)
                 for c in data["convergence_curve%s" % key]]

        ### Runs may stop at different lengths, so compare over the shortest ###

        length = min(len(c) for c in all)

        matrix = np.array([c[:length] for c in all])

        median = np.median(matrix, axis=0)

        axis.plot(median, label="%s (n=%d)" % (key, len(all)))

        axis.fill_between(range(length),
                         np.percentile(matrix, 25, axis=0),
                         np.percentile(matrix, 75, axis=0),
                         alpha=0.2)

    axis.set_xlabel("Iteration")
    axis.set_ylabel("Categorical cross entropy")
    axis.set_yscale("log")
    axis.grid(True)
    axis.legend()

    path_figure = os.path.join(FOLDER_RESULTS, "convergence.pdf")

    figure.savefig(path_figure, bbox_inches="tight")

    print("   curve de convergence -> %s" % path_figure)


if __name__ == "__main__":

    analyzer = argparse.ArgumentParser(
        description="Evalua el Formation Selector entrenado.")

    analyzer.add_argument("--algorithm", default="PSO",
                            choices=sorted(ALGORITHMS),
                            help="optimizer a evaluate (por default PSO)")

    analyzer.add_argument("--tag", default="",
                            help="suffix of the campaign to read, e.g. 2robots. "
                                 "Must match the one train_selector.py was given, "
                                 "or a set of weights is evaluated against the "
                                 "rule it was not trained on, which scores badly "
                                 "for a reason that has nothing to do with the "
                                 "network.")
    analyzer.add_argument("--collections", nargs="+", default=None,
                            help="datasets to report, by file name without .csv")
    analyzer.add_argument("--curves", action="store_true",
                            help="draws the comparison of convergence")

    analyzer.add_argument("--matrices", action="store_true",
                            help="draws the confusion matrices of the three datasets")

    arguments = analyzer.parse_args()

    key_of_campaign = ALGORITHMS[arguments.algorithm][2]
    if arguments.tag:
        key_of_campaign = "%s_%s" % (key_of_campaign, arguments.tag)

    if arguments.collections:
        globals()["COLLECTIONS"] = arguments.collections

    if arguments.curves:
        curves()
    elif arguments.matrices:
        matrices(key_of_campaign)
    else:
        evaluate(key_of_campaign)
