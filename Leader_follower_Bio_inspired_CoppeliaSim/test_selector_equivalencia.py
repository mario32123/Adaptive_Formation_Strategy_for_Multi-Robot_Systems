"""
@file test_selector_equivalencia.py
@brief Checks that the deployed Formation Selector matches the trained one.

The neural network is trained in Selector_Controller_Bio-inspired and executed in
Libraries/Swarm_controller_coppeliasim.py. This test feeds the same free-space
descriptors to both implementations and verifies that they select the same
formation. It does NOT need CoppeliaSim.

Run:
    python test_selector_equivalencia.py
"""

import math
import sys

import numpy as np

import Libraries.Swarm_controller_coppeliasim as SW


### Trained weights currently deployed in Swarm_positions (PSO) ###

PESOS_PSO = [27.45919047, 10.41507053, 20.764943, -33.66224887, 1.458495831,
             -22.63667195, 32.5472212, -10.89646506, -28.86469005, -38.88045827,
             39.45384907, 29.72225493, -24.86245503, 23.50015573, 12.68475034,
             26.61561633, 16.36080667]

### Order must match CLASS_NAMES in Evaluation_Formation_Selector.py ###

FORMACIONES = ['n-gone', 'Line_x', 'Line_y']

### Free-space descriptors per scene, copied from Formation_controller ###

ESCENAS = {
    "scenario_test_factory_1":  ([15, 6, 2, 20],      [3, 3, 2, 4],   [5, 2, 1, 5]),
    "scenario_test_free":       ([100],               [10],           [10]),
    "scenario_test_factory_3":  ([12, 6.75, 2.25, 15],[6, 1.5, 1.5, 3],[2, 4.5, 1.5, 5]),
    "scenario_test_factory_4":  ([9, 12, 12],         [3, 4, 3],      [3, 3, 4]),
    "scenario_test_factory_5":  ([8.75, 30],          [3.5, 3],       [2.5, 10]),
    "scenario_test_factory_6":  ([16, 4],             [4, 2],         [4, 2]),
    "scenario_test_factory_7":  ([7.5, 13.5, 28],     [3, 3, 4],      [2.5, 4.5, 7]),
    "scenario_test_factory_8":  ([100],               [10],           [10]),
    "scenario_test_factory_9":  ([16, 1, 20, 6],      [4, 2, 4, 2],   [4, 0.5, 5, 3]),
    "scenario_test_factory_10": ([100],               [10],           [10]),
}


def referencia_entrenamiento(pesos, area, x_max, y_max):
    """"
    Reference implementation, identical to forward() + predict() in
    Selector_Controller_Bio-inspired/Evaluation_Formation_Selector.py:
    inputs normalised by [20, 10, 10], softmax over the logits, argmax as decision.

    Return:
        (Integer, List Float) = chosen class index and the three probabilities
    """""
    w = pesos
    a, x, y = area / 20.0, x_max / 10.0, y_max / 10.0

    h1 = 1.0 / (1.0 + math.exp(-max(-60, min(60, w[0] * a + w[1] * x + w[2] * y + w[3]))))
    h2 = 1.0 / (1.0 + math.exp(-max(-60, min(60, w[4] * a + w[5] * x + w[6] * y + w[7]))))

    logits = np.array([w[8] * h1 + w[9] * h2 + w[10],
                       w[11] * h1 + w[12] * h2 + w[13],
                       w[14] * h1 + w[15] * h2 + w[16]])
    logits = logits - logits.max()
    e = np.exp(logits)
    probs = e / e.sum()

    return int(np.argmax(probs)), probs


if __name__ == "__main__":

    print(f"SELECTOR_SOFTMAX      = {SW.SELECTOR_SOFTMAX}")
    print(f"NORMALIZACION_ENTRADAS = {SW.NORMALIZACION_ENTRADAS}")
    print()

    if not SW.SELECTOR_SOFTMAX:
        print("AVISO: SELECTOR_SOFTMAX esta en False, asi que el modulo de ejecucion")
        print("       usa el esquema antiguo. El test mostrara las discrepancias.")
        print()

    controlador = SW.Swarm_Controller()

    total = 0
    coincidencias = 0
    fallos = []

    print(f"{'escena':<26} {'zona':>5} {'ejecucion':<9} {'entrenamiento':<14} {'p(argmax)':>10}  ok")
    print("-" * 78)

    for escena, (area, x_max, y_max) in ESCENAS.items():

        for zona in range(len(area)):

            desplegado = controlador.Formation_controller(
                PESOS_PSO, Scene=escena, number_inputs=zona)

            esperado, probs = referencia_entrenamiento(
                PESOS_PSO, area[zona], x_max[zona], y_max[zona])

            ### Translate both outputs into a formation name ###

            if SW.SELECTOR_SOFTMAX:
                nombre_desplegado = (FORMACIONES[desplegado]
                                     if desplegado < len(FORMACIONES) else f"IDX{desplegado}!")
            else:
                tabla = {0: 0, 1: 1, 3: 1, 2: 2, 4: 4}
                idx = tabla.get(desplegado, 0)
                nombre_desplegado = (FORMACIONES[idx]
                                     if idx < len(FORMACIONES) else f"IDX{idx}!")

            nombre_esperado = FORMACIONES[esperado]

            total += 1
            ok = nombre_desplegado == nombre_esperado
            if ok:
                coincidencias += 1
            else:
                fallos.append((escena, zona, nombre_desplegado, nombre_esperado))

            print(f"{escena:<26} {zona:>5} {nombre_desplegado:<9} {nombre_esperado:<14} "
                  f"{probs[esperado]:>10.4f}  {'si' if ok else '*** NO ***'}")

    print("-" * 78)
    print(f"Coincidencias: {coincidencias}/{total}  ({100.0 * coincidencias / total:.1f}%)")

    if fallos:
        print()
        print("Discrepancias:")
        for escena, zona, dep, esp in fallos:
            print(f"   {escena} zona {zona}: ejecucion={dep}  entrenamiento={esp}")
        sys.exit(1)

    print()
    print("OK: el selector desplegado reproduce exactamente el entrenado.")
