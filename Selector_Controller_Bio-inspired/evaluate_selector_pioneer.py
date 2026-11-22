#!/usr/bin/env python3
"""
Classification performance of the Formation Selector on the Pioneer platform.

The network evaluated here is the one the robots carry, not a retraining of it:
the weights are read from the campaign file the mission loads at launch, and the
forward pass is the one formation_pilot.py runs, copied rather than reimported
because that module needs ROS to import at all. Any change to either has to be
mirrored here, which is why both are quoted in full below.

Reported on both sets:

    accuracy, macro-averaged F1, Cohen's kappa and the Matthews correlation
    coefficient, with the per-class figures and the confusion matrix.

The majority-class rate is printed beside them, because a three-class problem
whose test set is 59 % one class is not described by accuracy alone.

Usage:

    python3 evaluate_selector_pioneer.py
    python3 evaluate_selector_pioneer.py --key PSO_2robots --robots 2
"""

import argparse
import ast
import csv
import math
import os


HERE = os.path.dirname(os.path.abspath(__file__))

### The same normalisers the deployed node uses: the arena, not the dataset, so
### that the input scaling of the network does not depend on the layout it
### happens to be reading.

AREA_MAX_M2 = 625.5
OPENING_MAX_M = 26.45

FORMATIONS = ["n-gone", "Line_x", "Line_y"]

PRETTY = {"n-gone": "n-gon", "Line_x": "Line-x", "Line_y": "Line-y"}


def weights_from(path, key):
    """
    The parameters of the best experiment of a campaign file.

    The best experiment is the one whose final cost is the lowest, which is how
    the deployed node chooses it too.
    """
    csv.field_size_limit(10 ** 9)

    best, best_cost = None, None

    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cost = float(row["Min_value_exp_%s" % key])

            if best_cost is None or cost < best_cost:
                best_cost = cost
                best = ast.literal_eval(row["Weights_and_biases_%s" % key])

    if best is None:
        raise RuntimeError("no rows in %s" % path)

    return [float(v) for v in best], best_cost


def selector(weights, area, x_max, y_max):
    """Forward pass of the 3-2-3 Formation Selector."""
    w = weights
    a, x, y = (area / AREA_MAX_M2, x_max / OPENING_MAX_M,
               y_max / OPENING_MAX_M)

    h1 = 1.0 / (1.0 + math.exp(-max(-60.0, min(
        60.0, w[0] * a + w[1] * x + w[2] * y + w[3]))))
    h2 = 1.0 / (1.0 + math.exp(-max(-60.0, min(
        60.0, w[4] * a + w[5] * x + w[6] * y + w[7]))))

    logits = [w[8] * h1 + w[9] * h2 + w[10],
              w[11] * h1 + w[12] * h2 + w[13],
              w[14] * h1 + w[15] * h2 + w[16]]

    top = max(logits)
    exponentials = [math.exp(v - top) for v in logits]
    total = sum(exponentials)

    probabilities = [v / total for v in exponentials]

    return FORMATIONS[probabilities.index(max(probabilities))], probabilities


def confusion(truth, predicted):
    """Counts indexed [true][predicted], in the order of FORMATIONS."""
    size = len(FORMATIONS)
    table = [[0] * size for _ in range(size)]

    for a, b in zip(truth, predicted):
        table[FORMATIONS.index(a)][FORMATIONS.index(b)] += 1

    return table


def scores(table):
    """
    Accuracy, the per-class rates, macro F1, Cohen's kappa and the MCC.

    Written out rather than imported: the environment that runs the robots has
    no scikit-learn, and a metric nobody can recompute on the machine that
    produced it is a metric that will not be checked.
    """
    size = len(FORMATIONS)
    total = sum(sum(row) for row in table)

    if total == 0:
        raise ValueError("empty confusion table")

    correct = sum(table[k][k] for k in range(size))
    accuracy = correct / float(total)

    ### Per class, with the convention that a class never predicted scores a
    ### precision of zero rather than being skipped, which would quietly raise
    ### the macro average by dropping the class the network failed on.

    per_class = []

    for k in range(size):
        true_k = sum(table[k])                       # support
        pred_k = sum(table[i][k] for i in range(size))
        hit = table[k][k]

        precision = hit / float(pred_k) if pred_k else 0.0
        recall = hit / float(true_k) if true_k else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)
              if precision + recall else 0.0)

        per_class.append({"formation": FORMATIONS[k], "support": true_k,
                          "precision": precision, "recall": recall, "f1": f1})

    macro_f1 = sum(c["f1"] for c in per_class) / float(size)

    ### Cohen's kappa: the agreement above what the two marginals would give
    ### by chance.

    chance = sum(sum(table[k]) * sum(table[i][k] for i in range(size))
                 for k in range(size)) / float(total * total)
    kappa = ((accuracy - chance) / (1.0 - chance)
             if abs(1.0 - chance) > 1e-12 else 0.0)

    ### Matthews, in its multiclass form.

    true_counts = [sum(table[k]) for k in range(size)]
    pred_counts = [sum(table[i][k] for i in range(size)) for k in range(size)]

    covariance = (total * correct
                  - sum(t * p for t, p in zip(true_counts, pred_counts)))
    spread_true = total * total - sum(t * t for t in true_counts)
    spread_pred = total * total - sum(p * p for p in pred_counts)
    denominator = math.sqrt(float(spread_true) * float(spread_pred))

    mcc = covariance / denominator if denominator > 0 else 0.0

    majority = max(true_counts) / float(total)

    return {"accuracy": accuracy, "macro_f1": macro_f1, "kappa": kappa,
            "mcc": mcc, "majority": majority, "samples": total,
            "per_class": per_class}


def load(path):
    """The three descriptors and the label of every sample of one dataset."""
    rows = []

    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append((float(row["area"]), float(row["x_max"]),
                         float(row["y_max"]), row["formacion"]))

    return rows


def report(name, rows, weights):
    """Scores one dataset and prints it."""
    truth = [r[3] for r in rows]
    predicted = [selector(weights, r[0], r[1], r[2])[0] for r in rows]

    table = confusion(truth, predicted)
    result = scores(table)

    print("\n%s  (n = %d)" % (name, result["samples"]))
    print("  %-10s %9s %9s %9s %9s" % ("class", "support", "precision",
                                       "recall", "F1"))

    for row in result["per_class"]:
        print("  %-10s %9d %9.3f %9.3f %9.3f"
              % (PRETTY[row["formation"]], row["support"], row["precision"],
                 row["recall"], row["f1"]))

    print("  accuracy %.4f   macro F1 %.4f   kappa %.4f   MCC %.4f"
          % (result["accuracy"], result["macro_f1"], result["kappa"],
             result["mcc"]))
    print("  majority class %.1f %%, which is the rate to beat"
          % (100.0 * result["majority"]))

    print("  confusion, rows are the label and columns the prediction:")
    print("      %-9s %-9s %-9s" % tuple(PRETTY[f] for f in FORMATIONS))

    for k, row in enumerate(table):
        print("  %-9s %-9d %-9d %-9d" % tuple([PRETTY[FORMATIONS[k]]] + row))

    result["set"] = name
    result["table"] = table

    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", default="PSO_3robots",
                        help="algorithm and swarm size, as the columns name it")
    parser.add_argument("--robots", type=int, default=3)
    parser.add_argument("-o", "--out", default=None)
    args = parser.parse_args()

    weights_path = os.path.join(
        HERE, "results_bio_inspired_selector_controller",
        "Formation_Selector_%s.csv" % args.key)

    weights, cost = weights_from(weights_path, args.key)

    print("weights: %s" % weights_path)
    print("  best experiment, final cost %.6f, %d parameters"
          % (cost, len(weights)))

    data = os.path.join(HERE, "selector_data")
    sets = [("Synthetic training set",
             "entrenamiento_sintetico_pioneer_%drobots.csv" % args.robots),
            ("Laboratory map, held out",
             "prueba_mapa_real_pioneer_%drobots.csv" % args.robots)]

    results = []

    for name, filename in sets:
        path = os.path.join(data, filename)

        if not os.path.isfile(path):
            print("\n  missing: %s" % path)
            continue

        results.append(report(name, load(path), weights))

    if not results:
        raise SystemExit("no dataset was scored")

    out = args.out or os.path.join(
        HERE, "results_evaluation_selector_controller",
        "metrics_pioneer_%s.csv" % args.key)

    fields = ["set", "samples", "accuracy", "macro_f1", "kappa", "mcc",
              "majority"]

    for formation in FORMATIONS:
        for metric in ("support", "precision", "recall", "f1"):
            fields.append("%s_%s" % (PRETTY[formation], metric))

    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()

        for result in results:
            row = {k: result[k] for k in
                   ("set", "samples", "accuracy", "macro_f1", "kappa", "mcc",
                    "majority")}

            for entry in result["per_class"]:
                for metric in ("support", "precision", "recall", "f1"):
                    row["%s_%s" % (PRETTY[entry["formation"]], metric)] = \
                        entry[metric]

            writer.writerow(row)

    print("\n  wrote %s" % out)


if __name__ == "__main__":
    main()
