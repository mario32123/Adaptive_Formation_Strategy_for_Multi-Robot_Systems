"""
train_selector.py

Training driver for the Formation Selector.

What it replaces
----------------
Training used to be a block at the bottom of Bioinspired_Algorithm.py with two
variables to edit by hand, an algorithm name and a mode number. That made a
campaign impossible to reproduce: nothing recorded which budget had been used,
and the runs were not seeded, so a result could not be repeated even on the same
machine.

Here the algorithm, the number of independent runs and the search budget are
command-line arguments, every run is seeded from its index, and the header of the
output names the configuration it was produced with.

Usage:
    python train_selector.py                                   # PSO, 32 runs
    python train_selector.py --algorithm MFO
    python train_selector.py --algorithm GOAT --runs 32
    python train_selector.py --algorithm CPO --agents 30 --iterations 500

The four optimizers live in Bioinspired_Algorithm.py and are used as they are:
this module only chooses one, sets the shared budget and records the outcome, so
a comparison between algorithms is a comparison of the algorithms and not of the
budgets they happened to be given.

Output, in results_bio_inspired_selector_controller/Formation_Selector_<ALG>.csv,
one row per run and the same six columns the previous driver wrote, so the
existing evaluation code reads it unchanged:

    Weights_and_biases_<ALG>   the 17 weights and biases of that run
    Min_value_global<ALG>      best loss over the runs completed so far
    Min_value_exp_<ALG>        loss of this run
    Best_experiment<ALG>       index of the best run so far
    Experiment                 index of this run
    convergence_curve<ALG>     loss per iteration

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import os
import time

import numpy as np

import Bioinspired_Algorithm as bio
import Selector_Data as DS


### Command-line name -> class, method and the key used in file and column     ###
### names. 'GOAT' and 'MESSI' are the same algorithm: the class is called      ###
### MESSI and the article calls it GOAT, and the stored key stays MESSI so the ###
### CSVs already on disc and Evaluation_Formation_Selector.py keep working.    ###

ALGORITHMS = {
    "PSO": (bio.PSO, "PSO_Formation_Controller", "PSO"),
    "MFO": (bio.MFO, "MFO_Formation_Controller", "MFO"),
    "CPO": (bio.CPO, "CPO_Formation_Controller", "CPO"),
    "GOAT": (bio.MESSI, "GOAT_Formation_Controller", "MESSI"),
    "MESSI": (bio.MESSI, "GOAT_Formation_Controller", "MESSI"),
}

FOLDER_RESULTS = "results_bio_inspired_selector_controller"

PREFIX = "Formation_Selector"

### Runs are seeded from this base plus the run index, so a campaign repeats    ###
### exactly while the runs stay independent of each other.                      ###

SEED_BASE = 1000


def train(name_algorithm, runs, agents, iterations, collection, tag=""):
    """
    Runs one training campaign and writes its CSV.

    Arguments:

        name_algorithm (String)  = key of ALGORITHMS
        corridas         (Integer) = number of independent runs
        agents          (Integer) = population size given to the optimizer
        iterations      (Integer) = iterations given to the optimizer
        collection         (String)  = dataset the fitness is computed on

    Return:

        (Array, Float) = best weight vector of the campaign and its loss
    """
    class_of, method, key = ALGORITHMS[name_algorithm]

    ### A tag keeps campaigns that differ in something other than the algorithm
    ### from overwriting each other, and puts the difference in the file name
    ### where it can be seen. The weights for two robots and for three are
    ### trained by the same PSO on different thresholds, and reading the wrong
    ### one is a silent mistake: the selector answers, just by the wrong rule.
    ###
    ### Every column inside the file is named from this key as well, so a reader
    ### asking for the tagged key gets a consistent file.

    if tag:
        key = "%s_%s" % (key, tag)

    ### One place sets the budget for whichever optimizer is chosen ###

    bio.CONFIG["agents"] = agents
    bio.CONFIG["iterations"] = iterations
    bio.CONFIG["collection"] = collection

    if not os.path.isdir(FOLDER_RESULTS):
        os.makedirs(FOLDER_RESULTS)

    path = os.path.join(FOLDER_RESULTS, "%s_%s.csv" % (PREFIX, key))

    entries, labels = DS.load(collection)

    print("algorithm    : %s%s" % (name_algorithm,
                                   "  (guardado como MESSI)"
                                   if key != name_algorithm else ""))
    print("collection     : %s, %d samples, %d weights"
          % (collection, len(labels), bio.CONFIG["dimensiones"]))
    print("budget       : %d agents x %d iterations x %d runs"
          % (agents, iterations, runs))
    print("output       : %s" % path)
    print()

    best_global = float("inf")
    best_run = 0
    best_weights = None

    times = []
    losses = []

    with open(path, "w", newline='') as fh:

        writer = csv.writer(fh)

        writer.writerow(["Weights_and_biases_%s" % key,
                           "Min_value_global%s" % key,
                           "Min_value_exp_%s" % key,
                           "Best_experiment%s" % key,
                           "Experiment",
                           "convergence_curve%s" % key])

        for run in range(runs):

            ### Seeded per run: the campaign repeats, the runs stay independent ###

            np.random.seed(SEED_BASE + run)

            ### A fresh instance every run: the optimizers append to their own  ###
            ### convergence list, so reusing one would concatenate the curves.  ###

            optimizer = class_of()

            start = time.time()

            weights, curve = getattr(optimizer, method)()

            times.append(time.time() - start)

            loss = float(curve[-1])
            losses.append(loss)

            if loss < best_global:
                best_global = loss
                best_run = run
                best_weights = np.array(weights, dtype=float)

            writer.writerow([[float(v) for v in weights],
                               best_global,
                               loss,
                               best_run,
                               run,
                               [float(v) for v in curve]])

            hits = DS.predecir(weights, entries) == labels

            print("   run %2d/%d   loss %.6f   accuracy %.4f   %.1f s"
                  % (run + 1, runs, loss, hits.mean(),
                     times[-1]))

    print()
    print("mean time per run        : %.2f s" % (sum(times) / len(times)))
    print("loss  median         : %.6f" % float(np.median(losses)))
    print("loss  best / worst    : %.6f / %.6f"
          % (min(losses), max(losses)))
    print("best run                : %d" % best_run)
    print()

    result = DS.report(labels, DS.predecir(best_weights, entries))

    DS.print_out_report("BEST VECTOR on the training dataset",
                        result)

    return best_weights, best_global


if __name__ == "__main__":

    analyzer = argparse.ArgumentParser(
        description="Trains the Formation Selector with a bioinspired algorithm.")

    analyzer.add_argument("--algorithm", default="PSO",
                            choices=sorted(ALGORITHMS),
                            help="optimizer a usar (por default PSO)")

    analyzer.add_argument("--runs", type=int, default=32,
                            help="independent runs, 32 by default")

    analyzer.add_argument("--agents", type=int, default=20,
                            help="population size, 20 by default")

    analyzer.add_argument("--iterations", type=int, default=1000,
                            help="iterations per run, 1000 by default")

    analyzer.add_argument("--tag", default="",
                            help="suffix for the output file, e.g. 2robots")
    analyzer.add_argument("--dataset", default="entrenamiento",
                            help="dataset, entrenamiento by default")

    arguments = analyzer.parse_args()

    train(arguments.algorithm, arguments.runs, arguments.agents,
             arguments.iterations, arguments.dataset, arguments.tag)
