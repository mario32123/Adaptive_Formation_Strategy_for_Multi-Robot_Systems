"""
Datos_Selector.py

Dataset and neural network of the Formation Selector, kept apart from the
optimizers so that the search algorithms and the model they train do not depend
on each other.

Why this module exists
----------------------
The fitness function used to carry the dataset inside its own body: ten samples of
three integers, written by hand, plus a second copy of the same ten inside the
test routine. That made three things impossible at once: adding data without
editing the optimizer, checking the network on samples it had not been trained on,
and knowing whether training and execution agreed on what a descriptor is.

Here the data comes from a CSV computed from the scenario geometry
(construir_datos_selector.py, in the Leader_follower folder) and the forward pass
is written once and reused by training, testing and evaluation.

The network
-----------
Three inputs, two sigmoid hidden units, three softmax outputs: 17 parameters, the
same architecture the article describes and the same layout the deployed
controller expects, so a weight vector trained here can be dropped into
Swarm_controller_coppeliasim.py unchanged.

    Particles[0:8]   hidden layer, two units of (3 weights + 1 bias)
    Particles[8:17]  output layer, three units of (2 weights + 1 bias)

The class order is fixed by the controller, whose argmax indexes its formation
table directly: 0 = n-gone, 1 = Line_x, 2 = Line_y.

Normalisation
-------------
The three inputs are divided by constants taken from the arena, not from the data:
the floor is 10 m by 10 m, so a span cannot exceed 10 m and the free area cannot
exceed 100 m squared. Using the arena rather than the sample maximum keeps the
test sets out of the normalisation, which would otherwise leak.

Everything is vectorised over the whole dataset. With 487 training samples, 20
agents, 1000 iterations and 32 runs the optimizers ask for 640 000 fitness
evaluations; one Python loop per sample inside each of them would take hours.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import os

import numpy as np


CARPETA_DATOS = "datos_selector"

### Order fixed by the deployed controller: argmax indexes its formation table ###

CLASES = ["n-gone", "Line_x", "Line_y"]

### Arena dimensions, used as normalisers so that no test sample influences the ###
### scaling of the inputs                                                       ###

AREA_MAX_M2 = 100.0
VANO_MAX_M = 10.0

### Network shape ###

N_ENTRADAS = 3
N_OCULTAS = 2
N_SALIDAS = 3

N_PESOS = N_OCULTAS * (N_ENTRADAS + 1) + N_SALIDAS * (N_OCULTAS + 1)

### Guard for the logarithm in the cross entropy ###

EPS = 1e-9


def cargar(nombre, carpeta=CARPETA_DATOS):
    """
    Reads one dataset and returns it ready for the network.

    Arguments:

        nombre  (String) = 'entrenamiento', 'prueba_inspeccion' or 'prueba_pasillos'
        carpeta (String) = folder holding the CSV files

    Return:

        (Array, Array) = inputs normalised, shape (n, 3), and labels, shape (n,)
    """
    ruta = os.path.join(carpeta, "%s.csv" % nombre)

    entradas = []
    etiquetas = []

    with open(ruta, newline='') as fh:

        for fila in csv.DictReader(fh):

            entradas.append([float(fila["area"]) / AREA_MAX_M2,
                             float(fila["x_max"]) / VANO_MAX_M,
                             float(fila["y_max"]) / VANO_MAX_M])

            etiquetas.append(int(fila["etiqueta"]))

    return np.array(entradas, dtype=float), np.array(etiquetas, dtype=int)


def probabilidades(pesos, entradas):
    """
    Forward pass of the whole dataset at once.

    Arguments:

        pesos    (Array) = the 17 weights and biases
        entradas (Array) = inputs, shape (n, 3)

    Return:

        (Array) = class probabilities, shape (n, 3)
    """
    pesos = np.asarray(pesos, dtype=float)

    ### Hidden layer: the eight first parameters, two units of three weights   ###
    ### and one bias, laid out exactly as the scalar version read them.        ###

    w_oculta = np.array([[pesos[0], pesos[1], pesos[2]],
                         [pesos[4], pesos[5], pesos[6]]])

    b_oculta = np.array([pesos[3], pesos[7]])

    ### The scalar version clipped the argument to +-60 before the exponential ###

    z = np.clip(entradas.dot(w_oculta.T) + b_oculta, -60.0, 60.0)

    oculta = 1.0 / (1.0 + np.exp(-z))

    ### Output layer: three units of two weights and one bias ###

    w_salida = np.array([[pesos[8], pesos[9]],
                         [pesos[11], pesos[12]],
                         [pesos[14], pesos[15]]])

    b_salida = np.array([pesos[10], pesos[13], pesos[16]])

    logits = oculta.dot(w_salida.T) + b_salida

    ### Softmax, shifted by the row maximum so the exponential cannot overflow ###

    logits = logits - logits.max(axis=1, keepdims=True)

    exponenciales = np.exp(logits)

    return exponenciales / exponenciales.sum(axis=1, keepdims=True)


def entropia_cruzada(pesos, entradas, etiquetas):
    """
    Mean categorical cross entropy, which is what the optimizers minimise.

    No class weighting: the training set was designed so the three formations get
    a third of the samples each, so the plain mean is already balanced.

    Arguments:

        pesos     (Array) = the 17 weights and biases
        entradas  (Array) = inputs, shape (n, 3)
        etiquetas (Array) = labels, shape (n,)

    Return:

        (Float) = loss
    """
    probs = probabilidades(pesos, entradas)

    aciertos = probs[np.arange(len(etiquetas)), etiquetas]

    ### The guard clamps the probability from below instead of being added to   ###
    ### it. Adding it made the loss reach -1e-9 for a perfectly confident        ###
    ### network, a negative cross entropy, which is not a value the quantity can ###
    ### take and which breaks a logarithmic convergence axis.                    ###

    return float(-np.mean(np.log(np.maximum(aciertos, EPS))))


def predecir(pesos, entradas):
    """
    Class predicted for every sample.

    Arguments:

        pesos    (Array) = the 17 weights and biases
        entradas (Array) = inputs, shape (n, 3)

    Return:

        (Array) = predicted class indices, shape (n,)
    """
    return np.argmax(probabilidades(pesos, entradas), axis=1)


def matriz_confusion(reales, predichas):
    """
    Confusion matrix with true classes on rows.

    Arguments:

        reales, predichas (Array) = label arrays of equal length

    Return:

        (Array) = integer matrix, shape (3, 3)
    """
    matriz = np.zeros((len(CLASES), len(CLASES)), dtype=int)

    for real, predicha in zip(reales, predichas):
        matriz[real, predicha] += 1

    return matriz


def informe(reales, predichas):
    """
    Accuracy, majority baseline and per-class recall and precision.

    The baseline matters more than the accuracy on these sets: the inspection
    scenarios are 96 % 'n-gone', so an accuracy of 96 % there means nothing on its
    own.

    Arguments:

        reales, predichas (Array) = label arrays of equal length

    Return:

        (Dict) = the figures, ready to print
    """
    matriz = matriz_confusion(reales, predichas)

    total = matriz.sum()

    conteo = np.bincount(reales, minlength=len(CLASES))

    salida = {
        "n": int(total),
        "exactitud": float(np.trace(matriz)) / total if total else 0.0,
        "linea_base": float(conteo.max()) / total if total else 0.0,
        "matriz": matriz,
        "por_clase": {},
    }

    recuerdos = []

    for i, clase in enumerate(CLASES):

        soporte = matriz[i, :].sum()
        predichas_i = matriz[:, i].sum()

        recuerdo = float(matriz[i, i]) / soporte if soporte else float("nan")
        precision = float(matriz[i, i]) / predichas_i if predichas_i else float("nan")

        salida["por_clase"][clase] = {"soporte": int(soporte),
                                      "recuerdo": recuerdo,
                                      "precision": precision}

        if soporte:
            recuerdos.append(recuerdo)

    ### Macro recall: every class weighs the same, so a majority-class answer   ###
    ### cannot hide behind an unbalanced test set.                              ###

    salida["recuerdo_macro"] = float(np.mean(recuerdos)) if recuerdos else 0.0

    return salida


def imprimir_informe(titulo, resultado):
    """Prints what informe() produced."""

    print("=" * 68)
    print("%s   (%d muestras)" % (titulo, resultado["n"]))
    print("   exactitud      %.4f" % resultado["exactitud"])
    print("   linea base     %.4f   (responder siempre la clase mayoritaria)"
          % resultado["linea_base"])
    print("   recuerdo macro %.4f" % resultado["recuerdo_macro"])
    print()
    print("   %-8s %8s %9s %10s" % ("clase", "soporte", "recuerdo", "precision"))

    for clase in CLASES:
        d = resultado["por_clase"][clase]
        print("   %-8s %8d %9.4f %10.4f"
              % (clase, d["soporte"], d["recuerdo"], d["precision"]))

    print()
    print("   matriz de confusion (filas = clase real)")
    print("   %-8s %8s %8s %8s"
          % ("real/pred", CLASES[0], CLASES[1], CLASES[2]))

    for i, clase in enumerate(CLASES):
        print("   %-8s %8d %8d %8d"
              % (clase, resultado["matriz"][i, 0], resultado["matriz"][i, 1],
                 resultado["matriz"][i, 2]))

    print()
