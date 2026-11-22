"""
Selector_Data.py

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
(build_selector_dataset.py, in the Leader_follower folder) and the forward pass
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


FOLDER_DATA = "selector_data"

### Order fixed by the deployed controller: argmax indexes its formation table ###

CLASSES = ["n-gone", "Line_x", "Line_y"]

### Arena dimensions, used as normalisers so that no test sample influences the ###
### scaling of the inputs.                                                      ###
###                                                                             ###
### These now describe the real building mapped with SLAM, 23.65 by 26.45 m, not ###
### the 10 by 10 m simulated floor. A span cannot exceed the longer side of the  ###
### map and the free area cannot exceed its area, which is the same reasoning as ###
### before applied to the arena the swarm actually runs in.                      ###
###                                                                             ###
### The simulated values were AREA_MAX_M2 = 100.0 and OPENING_MAX_M = 10.0. To   ###
### reproduce the published simulation results, put them back: a network trained ###
### on one scale and executed on another selects the wrong formation silently.   ###

AREA_MAX_M2 = 625.5
OPENING_MAX_M = 26.45

### Network shape ###

N_ENTRIES = 3
N_HIDDEN = 2
N_OUTPUTS = 3

N_WEIGHTS = N_HIDDEN * (N_ENTRIES + 1) + N_OUTPUTS * (N_HIDDEN + 1)

### Guard for the logarithm in the cross entropy ###

EPS = 1e-9


def load(name, folder=FOLDER_DATA):
    """
    Reads one dataset and returns it ready for the network.

    Arguments:

        name    (String) = 'entrenamiento', 'prueba_inspeccion' or 'prueba_pasillos'
        carpeta (String) = folder holding the CSV files

    Return:

        (Array, Array) = inputs normalized, shape (n, 3), and labels, shape (n,)
    """
    path = os.path.join(folder, "%s.csv" % name)

    entries = []
    labels = []

    with open(path, newline='') as fh:

        for row in csv.DictReader(fh):

            entries.append([float(row["area"]) / AREA_MAX_M2,
                             float(row["x_max"]) / OPENING_MAX_M,
                             float(row["y_max"]) / OPENING_MAX_M])

            labels.append(int(row["etiqueta"]))

    return np.array(entries, dtype=float), np.array(labels, dtype=int)


def probabilities(weights, entries):
    """
    Forward pass of the whole dataset at once.

    Arguments:

        weights    (Array) = the 17 weights and biases
        entries (Array) = inputs, shape (n, 3)

    Return:

        (Array) = class probabilities, shape (n, 3)
    """
    weights = np.asarray(weights, dtype=float)

    ### Hidden layer: the eight first parameters, two units of three weights   ###
    ### and one bias, laid out exactly as the scalar version read them.        ###

    w_hidden = np.array([[weights[0], weights[1], weights[2]],
                         [weights[4], weights[5], weights[6]]])

    b_hidden = np.array([weights[3], weights[7]])

    ### The scalar version clipped the argument to +-60 before the exponential ###

    z = np.clip(entries.dot(w_hidden.T) + b_hidden, -60.0, 60.0)

    hidden = 1.0 / (1.0 + np.exp(-z))

    ### Output layer: three units of two weights and one bias ###

    w_output = np.array([[weights[8], weights[9]],
                         [weights[11], weights[12]],
                         [weights[14], weights[15]]])

    b_output = np.array([weights[10], weights[13], weights[16]])

    logits = hidden.dot(w_output.T) + b_output

    ### Softmax, shifted by the row maximum so the exponential cannot overflow ###

    logits = logits - logits.max(axis=1, keepdims=True)

    exponential = np.exp(logits)

    return exponential / exponential.sum(axis=1, keepdims=True)


def entropy_cross(weights, entries, labels):
    """
    Mean categorical cross entropy, which is what the optimizers minimise.

    No class weighting: the training set was designed so the three formations get
    a third of the samples each, so the plain mean is already balanced.

    Arguments:

        weights     (Array) = the 17 weights and biases
        entries  (Array) = inputs, shape (n, 3)
        labels (Array) = labels, shape (n,)

    Return:

        (Float) = loss
    """
    probs = probabilities(weights, entries)

    hits = probs[np.arange(len(labels)), labels]

    ### The guard clamps the probability from below instead of being added to   ###
    ### it. Adding it made the loss reach -1e-9 for a perfectly confident        ###
    ### network, a negative cross entropy, which is not a value the quantity can ###
    ### take and which breaks a logarithmic convergence axis.                    ###

    return float(-np.mean(np.log(np.maximum(hits, EPS))))


def predecir(weights, entries):
    """
    Class predicted for every sample.

    Arguments:

        weights    (Array) = the 17 weights and biases
        entries (Array) = inputs, shape (n, 3)

    Return:

        (Array) = predicted class indices, shape (n,)
    """
    return np.argmax(probabilities(weights, entries), axis=1)


def matrix_confusion(true_labels, predicted):
    """
    Confusion matrix with true classes on rows.

    Arguments:

        true_labels, predicted (Array) = label arrays of equal length

    Return:

        (Array) = integer matrix, shape (3, 3)
    """
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)

    for true_label, prediction in zip(true_labels, predicted):
        matrix[true_label, prediction] += 1

    return matrix


def report(true_labels, predicted):
    """
    Accuracy, majority baseline and per-class recall and precision.

    The baseline matters more than the accuracy on these sets: the inspection
    scenarios are 96 % 'n-gone', so an accuracy of 96 % there means nothing on its
    own.

    Arguments:

        true_labels, predicted (Array) = label arrays of equal length

    Return:

        (Dict) = the figures, ready to print
    """
    matrix = matrix_confusion(true_labels, predicted)

    total = matrix.sum()

    count = np.bincount(true_labels, minlength=len(CLASSES))

    output = {
        "n": int(total),
        "accuracy": float(np.trace(matrix)) / total if total else 0.0,
        "linea_base": float(count.max()) / total if total else 0.0,
        "matrix": matrix,
        "por_clase": {},
    }

    memories = []

    for i, class_of in enumerate(CLASSES):

        support = matrix[i, :].sum()
        predichas_i = matrix[:, i].sum()

        memory = float(matrix[i, i]) / support if support else float("nan")
        precision = float(matrix[i, i]) / predichas_i if predichas_i else float("nan")

        output["por_clase"][class_of] = {"soporte": int(support),
                                      "memory": memory,
                                      "precision": precision}

        if support:
            memories.append(memory)

    ### Macro recall: every class weighs the same, so a majority-class answer   ###
    ### cannot hide behind an unbalanced test set.                              ###

    output["recuerdo_macro"] = float(np.mean(memories)) if memories else 0.0

    return output


def print_out_report(title, result):
    """Prints what report() produced."""

    print("=" * 68)
    print("%s   (%d samples)" % (title, result["n"]))
    print("   accuracy      %.4f" % result["accuracy"])
    print("   line base     %.4f   (responder siempre la class_of majority)"
          % result["linea_base"])
    print("   memory macro %.4f" % result["recuerdo_macro"])
    print()
    print("   %-8s %8s %9s %10s" % ("class_of", "soporte", "memory", "precision"))

    for class_of in CLASSES:
        d = result["por_clase"][class_of]
        print("   %-8s %8d %9.4f %10.4f"
              % (class_of, d["soporte"], d["memory"], d["precision"]))

    print()
    print("   matrix de confusion (rows = class_of real)")
    print("   %-8s %8s %8s %8s"
          % ("real/pred", CLASSES[0], CLASSES[1], CLASSES[2]))

    for i, class_of in enumerate(CLASSES):
        print("   %-8s %8d %8d %8d"
              % (class_of, result["matrix"][i, 0], result["matrix"][i, 1],
                 result["matrix"][i, 2]))

    print()
