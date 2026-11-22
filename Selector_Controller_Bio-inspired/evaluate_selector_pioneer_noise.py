#!/usr/bin/env python3
"""
The Formation Selector against the labeling rule, on the Pioneer platform.

The counterpart for this platform of the comparison the two simulated ones
already carry. Both mechanisms decide the same inputs, and the inputs are then
perturbed, because the question the comparison exists to answer is not which of
the two is right on exact descriptors -- the rule is the oracle the labels were
drawn from, so it cannot be anything but right -- but which of the two survives
spans that are measured rather than known.

What is perturbed, and what is not
----------------------------------
Zero-mean Gaussian noise of standard deviation sigma is added to each free
span, as the caption of the table states, and to nothing else: the area is left
as measured. A span is clamped at zero, since a negative opening is not a
reading a sensor can produce. The truth against which both are scored stays the
label of the unperturbed sample, so what the table reports is how much of the
exact answer each mechanism recovers from an inexact input.

The rule can also fail to answer. A sample whose perturbed spans admit no
formation at all is counted as an error of the rule, which is what it is: the
mechanism returns nothing where the swarm needs a decision. How often that
happens is printed beside the accuracy rather than hidden inside it.

Nothing here is reimplemented. The forward pass and the deployed weights come
from evaluate_selector_pioneer.py and the thresholds and the admissibility test
from build_selector_dataset_pioneer.py, so this script cannot disagree with the
network the robots carry or with the rule the labels were drawn from. The check
that it does not is the sigma = 0 row, where the rule has to score exactly one.

Usage:
    python3 evaluate_selector_pioneer_noise.py
    python3 evaluate_selector_pioneer_noise.py --key PSO_2robots --robots 2

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDERS = os.path.join(os.path.dirname(HERE),
                        "Leader_follower_Bio_inspired_CoppeliaSim")

sys.path.insert(0, HERE)
sys.path.insert(0, BUILDERS)

import evaluate_selector_pioneer as pioneer          # noqa: E402
import build_selector_dataset_pioneer as builder     # noqa: E402

SIGMAS = [0.00, 0.01, 0.02, 0.05, 0.10, 0.20]
REALISATIONS = 100
SEED = 20261117


def rule(x_max, y_max):
    """The label the geometric rule returns, or None when nothing fits."""
    candidates = builder.admissible(x_max, y_max)
    return candidates[0] if candidates else None


def sweep(rows, weights, sigma, draws, seed):
    """Accuracy of both mechanisms over repeated realisations of one sigma."""
    random.seed(seed)

    hits_network = hits_rule = silent = 0
    total = 0

    for _ in range(draws):
        for area, x_max, y_max, truth in rows:
            if sigma > 0.0:
                x = max(0.0, x_max + random.gauss(0.0, sigma))
                y = max(0.0, y_max + random.gauss(0.0, sigma))
            else:
                x, y = x_max, y_max

            if pioneer.selector(weights, area, x, y)[0] == truth:
                hits_network += 1

            answer = rule(x, y)

            if answer is None:
                silent += 1
            elif answer == truth:
                hits_rule += 1

            total += 1

        if sigma == 0.0:
            break

    return (hits_network / total, hits_rule / total, silent / total, total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", default="PSO_3robots")
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("--draws", type=int, default=REALISATIONS)
    args = parser.parse_args()

    campaign = os.path.join(HERE, "results_bio_inspired_selector_controller",
                            "Formation_Selector_%s.csv" % args.key)

    weights, cost = pioneer.weights_from(campaign, args.key)

    print("weights   %s" % os.path.basename(campaign))
    print("          best of the campaign, final cost %.6f" % cost)
    print("rule      thresholds %s"
          % {builder.PRETTY.get(f, f) if hasattr(builder, "PRETTY") else f:
             tuple(round(v, 3) for v in builder.THRESHOLDS[f])
             for f in builder.FORMATIONS})

    data = os.path.join(HERE, "selector_data")
    sets = [("Synthetic training set",
             "entrenamiento_sintetico_pioneer_%drobots.csv" % args.robots),
            ("Laboratory map, held out",
             "prueba_mapa_real_pioneer_%drobots.csv" % args.robots)]

    pooled = []

    print("\nexact descriptors, per set")

    for name, filename in sets:
        path = os.path.join(data, filename)

        if not os.path.isfile(path):
            raise SystemExit("missing dataset: %s" % path)

        rows = pioneer.load(path)
        pooled += rows

        net, oracle, _, total = sweep(rows, weights, 0.0, 1, SEED)
        print("  %-26s %5d samples   selector %.4f   rule %.4f"
              % (name, total, net, oracle))

    print("\nperturbed spans, %d samples pooled, %d realisations each"
          % (len(pooled), args.draws))
    print("  %-8s %-10s %-10s %s" % ("sigma", "selector", "rule",
                                     "rule had no answer"))

    for sigma in SIGMAS:
        net, oracle, silent, _ = sweep(pooled, weights, sigma, args.draws,
                                       SEED + int(sigma * 1000))
        print("  %-8.2f %-10.4f %-10.4f %6.2f %%"
              % (sigma, net, oracle, 100.0 * silent))


if __name__ == "__main__":
    main()
