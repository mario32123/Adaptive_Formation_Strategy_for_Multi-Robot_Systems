"""
deployed_network.py

The two Formation Selectors deployed in the article, one for the EVA robots in CoppeliaSim and
one for the three Pioneer 3-AT robots, with their 17 weights and biases read from
deployed_networks.csv.

Each network is a multilayer perceptron with three inputs, two sigmoid hidden neurons and
three outputs, one per formation. The inputs are the free area and the two free spans at the
position of the leader, divided by the area and the span given for each robot in the CSV file.

    a = Area / area_divisor_m2,  x = x_max / span_divisor_m,  y = y_max / span_divisor_m

    u1 = w0 a + w1 x + w2 y + w3        h1 = 1 / (1 + exp(-u1))
    u2 = w4 a + w5 x + w6 y + w7        h2 = 1 / (1 + exp(-u2))

    z1 = w8  h1 + w9  h2 + w10          n-gon
    z2 = w11 h1 + w12 h2 + w13          Line-x
    z3 = w14 h1 + w15 h2 + w16          Line-y

The chosen formation is the output with the largest value, and a softmax of z gives the
probabilities.

Usage:

    python deployed_network.py --network eva --area 40 --x-max 1.2 --y-max 3.0
    python deployed_network.py --equations          # the equations with three decimals
    python deployed_network.py --check              # accuracy of the EVA network on its sets
"""

import argparse
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SELECTOR = os.path.dirname(HERE)
NETWORKS = os.path.join(HERE, "deployed_networks.csv")
FORMATIONS = ["n-gon", "Line-x", "Line-y"]


def networks():
    """The rows of deployed_networks.csv, with the weights as a list of 17 floats."""
    out = {}
    with open(NETWORKS, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row["weights"] = [float(row["w%d" % k]) for k in range(17)]
            for key in ("area_divisor_m2", "span_divisor_m", "final_loss", "spacing_m"):
                row[key] = float(row[key])
            out[row["network"]] = row
    return out


def classify(net, area, x_max, y_max):
    """Formation and probabilities for one point, with area in m2 and spans in m."""
    w = net["weights"]
    a = area / net["area_divisor_m2"]
    x = x_max / net["span_divisor_m"]
    y = y_max / net["span_divisor_m"]

    def sigmoid(u):
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, u))))

    h1 = sigmoid(w[0] * a + w[1] * x + w[2] * y + w[3])
    h2 = sigmoid(w[4] * a + w[5] * x + w[6] * y + w[7])
    z = [w[8] * h1 + w[9] * h2 + w[10], w[11] * h1 + w[12] * h2 + w[13], w[14] * h1 + w[15] * h2 + w[16]]
    top = max(z)
    e = [math.exp(v - top) for v in z]
    p = [v / sum(e) for v in e]
    return FORMATIONS[z.index(top)], p


def equations(net):
    """The equations of the network with three decimals, as printed in the article."""
    w = net["weights"]

    def term(c, var, first=False):
        sign = "-" if c < 0 else ("" if first else "+")
        return "%s %.3f %s" % (sign, abs(c), var) if not first else "%s%.3f %s" % (sign, abs(c), var)

    def bias(c):
        return "%s %.3f" % ("-" if c < 0 else "+", abs(c))

    lines = ["u1 = " + term(w[0], "a", True) + " " + term(w[1], "x") + " " + term(w[2], "y") + " " + bias(w[3]),
             "u2 = " + term(w[4], "a", True) + " " + term(w[5], "x") + " " + term(w[6], "y") + " " + bias(w[7])]
    for k, name in enumerate(FORMATIONS):
        b = 8 + 3 * k
        lines.append("z%d = " % (k + 1) + term(w[b], "h1", True) + " " + term(w[b + 1], "h2") + " "
                     + bias(w[b + 2]) + "   (%s)" % name)
    return lines


def accuracy(net, path, label_column):
    """Share of the samples of one CSV file for which the network gives the labeled formation."""
    hits = total = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            formation, _ = classify(net, float(row["area"]), float(row["x_max"]), float(row["y_max"]))
            hits += FORMATIONS.index(formation) == int(row[label_column])
            total += 1
    return hits, total


def check():
    """Accuracy of the EVA network on the training set, the test scenarios and the test set."""
    eva = networks()["eva"]
    data = os.path.join(SELECTOR, "selector_data")
    generalization = os.path.join(SELECTOR, "generalization_test")
    sets = [("training set", [(os.path.join(data, "entrenamiento.csv"), "etiqueta")], 0.971),
            ("three test scenarios", [(os.path.join(data, "prueba_inspeccion.csv"), "etiqueta")], 0.978),
            ("test set of the article", [(os.path.join(data, "prueba_inspeccion.csv"), "etiqueta"),
                                         (os.path.join(generalization, "random_layouts_samples.csv"), "label"),
                                         (os.path.join(generalization, "designed_layouts_samples.csv"), "label")],
             0.961)]
    for name, files, article in sets:
        hits = total = 0
        for path, column in files:
            h, t = accuracy(eva, path, column)
            hits += h
            total += t
        print("EVA, %-24s %6d samples   accuracy %.3f   (article %.3f)" % (name, total, hits / total, article))
        if abs(hits / total - article) > 5e-4:
            raise SystemExit("ERROR: the accuracy does not match the article")
    print("The test set of the Pioneer network, the map of the laboratory, is in the branch")
    print("Pioneer_implementation, where evaluate_selector_pioneer.py gives an accuracy of 0.981.")


def main():
    parser = argparse.ArgumentParser(description="The deployed Formation Selectors of the article.")
    parser.add_argument("--network", choices=["eva", "pioneer_3robots"], default="eva")
    parser.add_argument("--area", type=float, help="free area, m2")
    parser.add_argument("--x-max", type=float, help="free span along x, m")
    parser.add_argument("--y-max", type=float, help="free span along y, m")
    parser.add_argument("--equations", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        check()
        return
    nets = networks()
    if args.equations:
        for key, net in nets.items():
            print("%s (%s), a = Area / %g m2, x = x_max / %g m, y = y_max / %g m"
                  % (key, net["robot"], net["area_divisor_m2"], net["span_divisor_m"], net["span_divisor_m"]))
            for line in equations(net):
                print("   " + line)
        return
    if None in (args.area, args.x_max, args.y_max):
        parser.error("give --area, --x-max and --y-max, or use --equations or --check")
    formation, p = classify(nets[args.network], args.area, args.x_max, args.y_max)
    print("%s: %s   (probabilities n-gon %.3f, Line-x %.3f, Line-y %.3f)" % (args.network, formation, *p))


if __name__ == "__main__":
    main()
