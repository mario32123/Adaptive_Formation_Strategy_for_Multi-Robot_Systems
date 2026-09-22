"""
evaluar_selector.py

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
    python evaluar_selector.py                        # PSO
    python evaluar_selector.py --algoritmo GOAT
    python evaluar_selector.py --curvas               # convergence comparison

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import ast
import os

import numpy as np
import pandas as pd

import Datos_Selector as DS
from entrenar_selector import ALGORITMOS, CARPETA_RESULTADOS, PREFIJO


CONJUNTOS = ["entrenamiento", "prueba_inspeccion", "prueba_pasillos"]


def cargar_campana(clave):
    """
    Reads one training CSV.

    Arguments:

        clave (String) = key used in the file and column names

    Return:

        (DataFrame) = one row per run
    """
    ruta = os.path.join(CARPETA_RESULTADOS, "%s_%s.csv" % (PREFIJO, clave))

    if not os.path.isfile(ruta):
        raise SystemExit("No existe %s. Entrena primero con entrenar_selector.py"
                         % ruta)

    return pd.read_csv(ruta)


def mejores_pesos(clave):
    """
    Weight vector of the best run of a campaign.

    Arguments:

        clave (String) = key used in the file and column names

    Return:

        (Array, Float) = the 17 parameters and the loss they reached
    """
    datos = cargar_campana(clave)

    fila = datos.loc[datos["Min_value_exp_%s" % clave].idxmin()]

    pesos = ast.literal_eval(fila["Weights_and_biases_%s" % clave])

    return np.array(pesos, dtype=float), float(fila["Min_value_exp_%s" % clave])


def evaluar(clave):
    """Scores the best weight vector of a campaign on the three datasets."""

    pesos, perdida = mejores_pesos(clave)

    datos = cargar_campana(clave)

    perdidas = datos["Min_value_exp_%s" % clave].values

    print("=" * 68)
    print("ALGORITMO %s" % clave)
    print("   corridas            : %d" % len(perdidas))
    print("   perdida mediana     : %.6f" % float(np.median(perdidas)))
    print("   perdida mejor/peor  : %.6f / %.6f"
          % (perdidas.min(), perdidas.max()))
    print("   vector evaluado     : el de la mejor corrida, perdida %.6f"
          % perdida)
    print()

    for conjunto in CONJUNTOS:

        entradas, etiquetas = DS.cargar(conjunto)

        resultado = DS.informe(etiquetas, DS.predecir(pesos, entradas))

        DS.imprimir_informe(conjunto, resultado)


def matrices(clave):
    """
    Draws one confusion matrix per dataset and writes them to disc.

    Cells are counted, and coloured by row-normalised value so that the diagonal
    of a small class reads as strongly as that of a large one. On
    prueba_inspeccion the classes differ by two orders of magnitude in size, and
    a matrix coloured by raw counts would show nothing but the 'n-gone' row.

    Arguments:

        clave (String) = key used in the file and column names
    """
    import matplotlib.pyplot as plt

    pesos, _perdida = mejores_pesos(clave)

    figura, ejes = plt.subplots(1, len(CONJUNTOS),
                                figsize=(4.1 * len(CONJUNTOS), 4.0))

    for eje, conjunto in zip(ejes, CONJUNTOS):

        entradas, etiquetas = DS.cargar(conjunto)

        predichas = DS.predecir(pesos, entradas)

        resultado = DS.informe(etiquetas, predichas)

        matriz = resultado["matriz"]

        ### Row-normalised, so each row shows the recall of its class ###

        filas = matriz.sum(axis=1, keepdims=True)
        normalizada = np.divide(matriz, np.where(filas == 0, 1, filas),
                                dtype=float)

        eje.imshow(normalizada, cmap="Blues", vmin=0.0, vmax=1.0)

        for i in range(len(DS.CLASES)):
            for j in range(len(DS.CLASES)):
                eje.text(j, i, "%d" % matriz[i, j],
                         ha="center", va="center",
                         color="white" if normalizada[i, j] > 0.5 else "black")

        eje.set_xticks(range(len(DS.CLASES)))
        eje.set_yticks(range(len(DS.CLASES)))
        eje.set_xticklabels(DS.CLASES, rotation=20)
        eje.set_yticklabels(DS.CLASES)
        eje.set_xlabel("Predicted")
        eje.set_ylabel("True")

        eje.set_title("%s\nn=%d, acc %.3f, macro rec %.3f\nbaseline %.3f"
                      % (conjunto, resultado["n"], resultado["exactitud"],
                         resultado["recuerdo_macro"], resultado["linea_base"]),
                      fontsize=9)

    figura.tight_layout()

    for extension in ("png", "pdf"):

        ruta = os.path.join(CARPETA_RESULTADOS,
                            "matrices_confusion_%s.%s" % (clave, extension))

        figura.savefig(ruta, dpi=150, bbox_inches="tight")

        print("   matrices de confusion -> %s" % ruta)


def curvas():
    """Median convergence curve of every campaign found on disc."""

    import matplotlib.pyplot as plt

    claves = []

    for nombre in ALGORITMOS:
        clave = ALGORITMOS[nombre][2]
        if clave not in claves:
            claves.append(clave)

    figura, eje = plt.subplots()

    for clave in claves:

        ruta = os.path.join(CARPETA_RESULTADOS, "%s_%s.csv" % (PREFIJO, clave))

        if not os.path.isfile(ruta):
            print("   sin datos para %s" % clave)
            continue

        datos = pd.read_csv(ruta)

        todas = [ast.literal_eval(c)
                 for c in datos["convergence_curve%s" % clave]]

        ### Runs may stop at different lengths, so compare over the shortest ###

        largo = min(len(c) for c in todas)

        matriz = np.array([c[:largo] for c in todas])

        mediana = np.median(matriz, axis=0)

        eje.plot(mediana, label="%s (n=%d)" % (clave, len(todas)))

        eje.fill_between(range(largo),
                         np.percentile(matriz, 25, axis=0),
                         np.percentile(matriz, 75, axis=0),
                         alpha=0.2)

    eje.set_xlabel("Iteration")
    eje.set_ylabel("Categorical cross entropy")
    eje.set_yscale("log")
    eje.grid(True)
    eje.legend()

    ruta_figura = os.path.join(CARPETA_RESULTADOS, "convergencia.pdf")

    figura.savefig(ruta_figura, bbox_inches="tight")

    print("   curva de convergencia -> %s" % ruta_figura)


if __name__ == "__main__":

    analizador = argparse.ArgumentParser(
        description="Evalua el Formation Selector entrenado.")

    analizador.add_argument("--algoritmo", default="PSO",
                            choices=sorted(ALGORITMOS),
                            help="optimizador a evaluar (por defecto PSO)")

    analizador.add_argument("--curvas", action="store_true",
                            help="dibuja la comparacion de convergencia")

    analizador.add_argument("--matrices", action="store_true",
                            help="dibuja las matrices de confusion de los tres conjuntos")

    argumentos = analizador.parse_args()

    if argumentos.curvas:
        curvas()
    elif argumentos.matrices:
        matrices(ALGORITMOS[argumentos.algoritmo][2])
    else:
        evaluar(ALGORITMOS[argumentos.algoritmo][2])
