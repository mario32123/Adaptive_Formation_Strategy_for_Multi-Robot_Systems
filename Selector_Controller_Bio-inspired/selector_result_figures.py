"""
@file selector_result_figures.py
@brief Figures and numbers of the Formation Selector results (section IV-A of the article).

What it produces
----------------
From the PSO training campaign (Formation_Selector_PSO.csv, 32 runs) and the three
datasets of selector_data:

    convergence       median cross-entropy of the 32 runs with its interquartile band
                      and every run in grey; the loss of a uniform classifier over
                      three classes is drawn for reference.

    confusion_<set>   one confusion matrix per dataset, without title, so that each
                      one is placed as a subfigure and described by its subcaption.

    resumen.json      every number quoted in the article: loss statistics, the
                      deployed weight vector, the classification metrics of each set
                      and the descriptors of the misclassified samples.

The convergence figure that was in the results folder before this script was drawn
from an earlier campaign on other data: its median reached 1e-13, which the current
training set cannot produce, since 18 of its samples are misclassified by every run.

Output:
    results_bio_inspired_selector_controller/figuras_articulo/

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import ast
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import Selector_Data as DS


CAMPAIGN = os.path.join("results_bio_inspired_selector_controller", "Formation_Selector_PSO.csv")
OUTPUT = os.path.join("results_bio_inspired_selector_controller", "figuras_articulo")

COLLECTIONS = [("entrenamiento", "training"),
             ("prueba_inspeccion", "test_scenarios"),
             ("prueba_pasillos", "unseen_corridors")]

NAMES = ["n-gon", "Line-x", "Line-y"]

INK = "#1A1A1A"
MEDIAN = "#1F4E79"
BAND = "#9DB9D3"


def metrics(real, predichas, k=3):
    """Confusion matrix and the agreement metrics reported in the article."""

    m = np.zeros((k, k))
    for a, b in zip(real, predichas):
        m[a, b] += 1

    n = m.sum()
    accuracy = np.trace(m) / n
    prec = np.divide(np.diag(m), m.sum(0), out=np.zeros(k), where=m.sum(0) > 0)
    rec = np.divide(np.diag(m), m.sum(1), out=np.zeros(k), where=m.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    expected = (m.sum(0) * m.sum(1)).sum() / n ** 2
    kappa = (accuracy - expected) / (1 - expected)
    pk, tk = m.sum(0), m.sum(1)
    mcc = (np.trace(m) * n - (pk * tk).sum()) / math.sqrt((n ** 2 - (pk ** 2).sum()) * (n ** 2 - (tk ** 2).sum()))

    return {
        "matrix": m.astype(int).tolist(),
        "n": int(n),
        "por_clase": m.sum(1).astype(int).tolist(),
        "linea_base": float(m.sum(1).max() / n),
        "accuracy": float(accuracy),
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "f1": f1.tolist(),
        "f1_macro": float(f1.mean()),
        "kappa": float(kappa),
        "mcc": float(mcc),
    }


def descriptors(name):
    """Raw descriptors, in metres, of every sample of a dataset."""

    with open(os.path.join(DS.FOLDER_DATA, "%s.csv" % name), newline="") as fh:
        return [(float(f["area"]), float(f["x_max"]), float(f["y_max"]), int(f["etiqueta"]))
                for f in csv.DictReader(fh)]


def figure_convergence(curves):
    matrix = np.array(curves)
    median = np.median(matrix, axis=0)
    q1, q3 = np.percentile(matrix, [25, 75], axis=0)
    it = np.arange(1, matrix.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(3.5, 2.45), constrained_layout=True)

    for c in matrix:
        ax.plot(it, c, color="0.72", linewidth=0.45, zorder=1)

    ax.fill_between(it, q1, q3, color=BAND, alpha=0.55, linewidth=0, zorder=2,
                    label="interquartile range")
    ax.plot(it, median, color=MEDIAN, linewidth=1.8, zorder=3, label="median of 32 runs")
    ax.plot([], [], color="0.72", linewidth=0.8, label="individual runs")

    uniform = math.log(3.0)
    ax.axhline(uniform, color=INK, linestyle="--", linewidth=0.8, zorder=2)
    ax.text(it[-1], uniform * 1.12, "uniform classifier", ha="right", va="bottom",
            fontsize=7, color=INK)

    ax.set_yscale("log")
    ax.set_xlim(1, it[-1])
    ax.set_xlabel("Iteration", fontsize=9)
    ax.set_ylabel("Cross-entropy loss", fontsize=9)
    ax.tick_params(labelsize=8, direction="in", which="both")
    ax.grid(alpha=0.25, linewidth=0.5, which="major")
    ### Lower left is the only empty corner: the upper right holds the reference label ###

    ax.legend(fontsize=7, loc="lower left", framealpha=0.95)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTPUT, "convergence.%s" % ext), dpi=400)
    plt.close(fig)


def figure_confusion(matrix, file):
    m = np.array(matrix, dtype=float)
    rows = m.sum(axis=1, keepdims=True)
    normal = np.divide(m, np.where(rows == 0, 1, rows))

    fig, ax = plt.subplots(figsize=(2.35, 2.2), constrained_layout=True)
    ax.imshow(normal, cmap="Blues", vmin=0.0, vmax=1.0)

    for i in range(3):
        for j in range(3):
            ax.text(j, i, "%d" % m[i, j], ha="center", va="center", fontsize=9,
                    color="white" if normal[i, j] > 0.5 else INK)

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(NAMES, fontsize=8)
    ax.set_yticklabels(NAMES, fontsize=8, rotation=90, va="center")
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    ax.tick_params(length=0)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTPUT, "%s.%s" % (file, ext)), dpi=400)
    plt.close(fig)


if __name__ == "__main__":

    plt.rcParams.update({"font.family": "serif"})
    os.makedirs(OUTPUT, exist_ok=True)

    campaign = pd.read_csv(CAMPAIGN)
    losses = campaign["Min_value_exp_PSO"].values.astype(float)
    curves = [ast.literal_eval(c) for c in campaign["convergence_curvePSO"]]
    best = int(np.argmin(losses))
    weights = np.array(ast.literal_eval(campaign["Weights_and_biases_PSO"].iloc[best]), dtype=float)

    median_curve = np.median(np.array(curves), axis=0)
    final = float(median_curve[-1])
    plateau = int(np.argmax(median_curve <= 1.05 * final)) + 1

    summary = {
        "corridas": int(len(losses)),
        "iterations": int(len(curves[0])),
        "loss": {
            "media": float(losses.mean()),
            "median": float(np.median(losses)),
            "desviacion": float(losses.std(ddof=1)),
            "q1": float(np.percentile(losses, 25)),
            "q3": float(np.percentile(losses, 75)),
            "minimum": float(losses.min()),
            "maximo": float(losses.max()),
            "corrida_minimo": int(campaign["Experiment"].iloc[best]),
            "mediana_inicial": float(np.median([c[0] for c in curves])),
            "iteracion_meseta_5pct": plateau,
            "uniform": math.log(3.0),
            "corridas_bajo_uniforme": int(np.sum(losses < math.log(3.0))),
        },
        "weights": weights.tolist(),
        "collections": {},
    }

    figure_convergence(curves)

    for name, file in COLLECTIONS:
        entries, labels = DS.load(name)
        predichas = np.asarray(DS.predecir(weights, entries))
        res = metrics(labels, predichas)

        raw = descriptors(name)
        res["pares_distintos"] = len({(round(c[1], 3), round(c[2], 3)) for c in raw})

        errors = {}
        for (area, xm, ym, real), pred in zip(raw, predichas):
            if real != int(pred):
                key = (round(xm, 3), round(ym, 3), NAMES[real], NAMES[int(pred)])
                errors.setdefault(key, []).append(area)
        res["errors"] = [{"x_max": k[0], "y_max": k[1], "real": k[2], "predicha": k[3],
                           "muestras": len(v), "area_min": min(v), "area_max": max(v)}
                          for k, v in sorted(errors.items())]

        summary["collections"][name] = res
        figure_confusion(res["matrix"], "confusion_%s" % file)

    with open(os.path.join(OUTPUT, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    p = summary["loss"]
    print("loss: median %.4f  IQR %.4f-%.4f  min %.4f (run %d)  max %.4f  initial %.3f  plateau %d  low uniform %d/32"
          % (p["median"], p["q1"], p["q3"], p["minimum"], p["corrida_minimo"], p["maximo"],
             p["mediana_inicial"], p["iteracion_meseta_5pct"], p["corridas_bajo_uniforme"]))
    for name, _ in COLLECTIONS:
        r = summary["collections"][name]
        print("%s: n=%d por class_of %s pares %d | acc %.3f base %.3f F1m %.3f kappa %.3f MCC %.3f"
              % (name, r["n"], r["por_clase"], r["pares_distintos"], r["accuracy"],
                 r["linea_base"], r["f1_macro"], r["kappa"], r["mcc"]))
        for e in r["errors"]:
            print("    error: x_max %.3f  y_max %.3f  %s -> %s  (%d samples, area %.2f-%.2f)"
                  % (e["x_max"], e["y_max"], e["real"], e["predicha"], e["muestras"],
                     e["area_min"], e["area_max"]))
    print("guardado en", OUTPUT)
