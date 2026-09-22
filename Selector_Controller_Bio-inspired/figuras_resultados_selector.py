"""
@file figuras_resultados_selector.py
@brief Figures and numbers of the Formation Selector results (section IV-A of the article).

What it produces
----------------
From the PSO training campaign (Formation_Selector_PSO.csv, 32 runs) and the three
datasets of datos_selector:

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

import Datos_Selector as DS


CAMPANA = os.path.join("results_bio_inspired_selector_controller", "Formation_Selector_PSO.csv")
SALIDA = os.path.join("results_bio_inspired_selector_controller", "figuras_articulo")

CONJUNTOS = [("entrenamiento", "training"),
             ("prueba_inspeccion", "test_scenarios"),
             ("prueba_pasillos", "unseen_corridors")]

NOMBRES = ["n-gon", "Line-x", "Line-y"]

TINTA = "#1A1A1A"
MEDIANA = "#1F4E79"
BANDA = "#9DB9D3"


def metricas(reales, predichas, k=3):
    """Confusion matrix and the agreement metrics reported in the article."""

    m = np.zeros((k, k))
    for a, b in zip(reales, predichas):
        m[a, b] += 1

    n = m.sum()
    exactitud = np.trace(m) / n
    prec = np.divide(np.diag(m), m.sum(0), out=np.zeros(k), where=m.sum(0) > 0)
    rec = np.divide(np.diag(m), m.sum(1), out=np.zeros(k), where=m.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    esperado = (m.sum(0) * m.sum(1)).sum() / n ** 2
    kappa = (exactitud - esperado) / (1 - esperado)
    pk, tk = m.sum(0), m.sum(1)
    mcc = (np.trace(m) * n - (pk * tk).sum()) / math.sqrt((n ** 2 - (pk ** 2).sum()) * (n ** 2 - (tk ** 2).sum()))

    return {
        "matriz": m.astype(int).tolist(),
        "n": int(n),
        "por_clase": m.sum(1).astype(int).tolist(),
        "linea_base": float(m.sum(1).max() / n),
        "exactitud": float(exactitud),
        "precision": prec.tolist(),
        "recall": rec.tolist(),
        "f1": f1.tolist(),
        "f1_macro": float(f1.mean()),
        "kappa": float(kappa),
        "mcc": float(mcc),
    }


def descriptores(nombre):
    """Raw descriptors, in metres, of every sample of a dataset."""

    with open(os.path.join(DS.CARPETA_DATOS, "%s.csv" % nombre), newline="") as fh:
        return [(float(f["area"]), float(f["x_max"]), float(f["y_max"]), int(f["etiqueta"]))
                for f in csv.DictReader(fh)]


def figura_convergencia(curvas):
    matriz = np.array(curvas)
    mediana = np.median(matriz, axis=0)
    q1, q3 = np.percentile(matriz, [25, 75], axis=0)
    it = np.arange(1, matriz.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(3.5, 2.45), constrained_layout=True)

    for c in matriz:
        ax.plot(it, c, color="0.72", linewidth=0.45, zorder=1)

    ax.fill_between(it, q1, q3, color=BANDA, alpha=0.55, linewidth=0, zorder=2,
                    label="interquartile range")
    ax.plot(it, mediana, color=MEDIANA, linewidth=1.8, zorder=3, label="median of 32 runs")
    ax.plot([], [], color="0.72", linewidth=0.8, label="individual runs")

    uniforme = math.log(3.0)
    ax.axhline(uniforme, color=TINTA, linestyle="--", linewidth=0.8, zorder=2)
    ax.text(it[-1], uniforme * 1.12, "uniform classifier", ha="right", va="bottom",
            fontsize=7, color=TINTA)

    ax.set_yscale("log")
    ax.set_xlim(1, it[-1])
    ax.set_xlabel("Iteration", fontsize=9)
    ax.set_ylabel("Cross-entropy loss", fontsize=9)
    ax.tick_params(labelsize=8, direction="in", which="both")
    ax.grid(alpha=0.25, linewidth=0.5, which="major")
    ### Lower left is the only empty corner: the upper right holds the reference label ###

    ax.legend(fontsize=7, loc="lower left", framealpha=0.95)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(SALIDA, "convergence.%s" % ext), dpi=400)
    plt.close(fig)


def figura_confusion(matriz, archivo):
    m = np.array(matriz, dtype=float)
    filas = m.sum(axis=1, keepdims=True)
    normal = np.divide(m, np.where(filas == 0, 1, filas))

    fig, ax = plt.subplots(figsize=(2.35, 2.2), constrained_layout=True)
    ax.imshow(normal, cmap="Blues", vmin=0.0, vmax=1.0)

    for i in range(3):
        for j in range(3):
            ax.text(j, i, "%d" % m[i, j], ha="center", va="center", fontsize=9,
                    color="white" if normal[i, j] > 0.5 else TINTA)

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(NOMBRES, fontsize=8)
    ax.set_yticklabels(NOMBRES, fontsize=8, rotation=90, va="center")
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    ax.tick_params(length=0)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(SALIDA, "%s.%s" % (archivo, ext)), dpi=400)
    plt.close(fig)


if __name__ == "__main__":

    plt.rcParams.update({"font.family": "serif"})
    os.makedirs(SALIDA, exist_ok=True)

    campana = pd.read_csv(CAMPANA)
    perdidas = campana["Min_value_exp_PSO"].values.astype(float)
    curvas = [ast.literal_eval(c) for c in campana["convergence_curvePSO"]]
    mejor = int(np.argmin(perdidas))
    pesos = np.array(ast.literal_eval(campana["Weights_and_biases_PSO"].iloc[mejor]), dtype=float)

    mediana_curva = np.median(np.array(curvas), axis=0)
    final = float(mediana_curva[-1])
    meseta = int(np.argmax(mediana_curva <= 1.05 * final)) + 1

    resumen = {
        "corridas": int(len(perdidas)),
        "iteraciones": int(len(curvas[0])),
        "perdida": {
            "media": float(perdidas.mean()),
            "mediana": float(np.median(perdidas)),
            "desviacion": float(perdidas.std(ddof=1)),
            "q1": float(np.percentile(perdidas, 25)),
            "q3": float(np.percentile(perdidas, 75)),
            "minimo": float(perdidas.min()),
            "maximo": float(perdidas.max()),
            "corrida_minimo": int(campana["Experiment"].iloc[mejor]),
            "mediana_inicial": float(np.median([c[0] for c in curvas])),
            "iteracion_meseta_5pct": meseta,
            "uniforme": math.log(3.0),
            "corridas_bajo_uniforme": int(np.sum(perdidas < math.log(3.0))),
        },
        "pesos": pesos.tolist(),
        "conjuntos": {},
    }

    figura_convergencia(curvas)

    for nombre, archivo in CONJUNTOS:
        entradas, etiquetas = DS.cargar(nombre)
        predichas = np.asarray(DS.predecir(pesos, entradas))
        res = metricas(etiquetas, predichas)

        crudos = descriptores(nombre)
        res["pares_distintos"] = len({(round(c[1], 3), round(c[2], 3)) for c in crudos})

        errores = {}
        for (area, xm, ym, real), pred in zip(crudos, predichas):
            if real != int(pred):
                clave = (round(xm, 3), round(ym, 3), NOMBRES[real], NOMBRES[int(pred)])
                errores.setdefault(clave, []).append(area)
        res["errores"] = [{"x_max": k[0], "y_max": k[1], "real": k[2], "predicha": k[3],
                           "muestras": len(v), "area_min": min(v), "area_max": max(v)}
                          for k, v in sorted(errores.items())]

        resumen["conjuntos"][nombre] = res
        figura_confusion(res["matriz"], "confusion_%s" % archivo)

    with open(os.path.join(SALIDA, "resumen.json"), "w", encoding="utf-8") as fh:
        json.dump(resumen, fh, indent=2)

    p = resumen["perdida"]
    print("perdida: mediana %.4f  IQR %.4f-%.4f  min %.4f (corrida %d)  max %.4f  inicial %.3f  meseta %d  bajo uniforme %d/32"
          % (p["mediana"], p["q1"], p["q3"], p["minimo"], p["corrida_minimo"], p["maximo"],
             p["mediana_inicial"], p["iteracion_meseta_5pct"], p["corridas_bajo_uniforme"]))
    for nombre, _ in CONJUNTOS:
        r = resumen["conjuntos"][nombre]
        print("%s: n=%d por clase %s pares %d | acc %.3f base %.3f F1m %.3f kappa %.3f MCC %.3f"
              % (nombre, r["n"], r["por_clase"], r["pares_distintos"], r["exactitud"],
                 r["linea_base"], r["f1_macro"], r["kappa"], r["mcc"]))
        for e in r["errores"]:
            print("    error: x_max %.3f  y_max %.3f  %s -> %s  (%d muestras, area %.2f-%.2f)"
                  % (e["x_max"], e["y_max"], e["real"], e["predicha"], e["muestras"],
                     e["area_min"], e["area_max"]))
    print("guardado en", SALIDA)
