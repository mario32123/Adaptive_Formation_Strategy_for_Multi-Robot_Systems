"""
@file test_selector_equivalence.py
@brief Checks that the deployed Formation Selector matches the trained one.

The neural network is trained in Selector_Controller_Bio-inspired and executed in
Libraries/Swarm_controller_coppeliasim.py. This test feeds the same free-space
descriptors to both implementations and verifies that they select the same
formation. It does NOT need CoppeliaSim.

Run:
    python test_selector_equivalence.py
"""

import math
import sys

import numpy as np

import Libraries.Swarm_controller_coppeliasim as SW


### Trained weights currently deployed in Swarm_positions (PSO) ###

WEIGHTS_PSO = [27.45919047, 10.41507053, 20.764943, -33.66224887, 1.458495831,
             -22.63667195, 32.5472212, -10.89646506, -28.86469005, -38.88045827,
             39.45384907, 29.72225493, -24.86245503, 23.50015573, 12.68475034,
             26.61561633, 16.36080667]

### Order must match CLASS_NAMES in Evaluation_Formation_Selector.py ###

FORMATIONS = ['n-gone', 'Line_x', 'Line_y']

### Free-space descriptors per scene, copied from Formation_controller ###

SCENES = {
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


def reference_training(weights, area, x_max, y_max):
    """"
    Reference implementation, identical to forward() + predict() in
    Selector_Controller_Bio-inspired/Evaluation_Formation_Selector.py:
    inputs normalized by [20, 10, 10], softmax over the logits, argmax as decision.

    Return:
        (Integer, List Float) = chosen class index and the three probabilities
    """""
    w = weights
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
    print(f"NORMALIZACION_ENTRADAS = {SW.NORMALIZATION_ENTRIES}")
    print()

    if not SW.SELECTOR_SOFTMAX:
        print("WARNING, SELECTOR_SOFTMAX is False, so the module that runs the swarm")
        print("       uses the old scheme. The test will show the discrepancies.")
        print()

    controller = SW.Swarm_Controller()

    total = 0
    matches = 0
    failures = []

    print(f"{'escena':<26} {'zone':>5} {'ejecucion':<9} {'entrenamiento':<14} {'p(argmax)':>10}  ok")
    print("-" * 78)

    for scene, (area, x_max, y_max) in SCENES.items():

        for zone in range(len(area)):

            deployed = controller.Formation_controller(
                WEIGHTS_PSO, Scene=scene, number_inputs=zone)

            expected, probs = reference_training(
                WEIGHTS_PSO, area[zone], x_max[zone], y_max[zone])

            ### Translate both outputs into a formation name ###

            if SW.SELECTOR_SOFTMAX:
                name_deployed = (FORMATIONS[deployed]
                                     if deployed < len(FORMATIONS) else f"IDX{deployed}!")
            else:
                table = {0: 0, 1: 1, 3: 1, 2: 2, 4: 4}
                idx = table.get(deployed, 0)
                name_deployed = (FORMATIONS[idx]
                                     if idx < len(FORMATIONS) else f"IDX{idx}!")

            name_expected = FORMATIONS[expected]

            total += 1
            ok = name_deployed == name_expected
            if ok:
                matches += 1
            else:
                failures.append((scene, zone, name_deployed, name_expected))

            print(f"{scene:<26} {zone:>5} {name_deployed:<9} {name_expected:<14} "
                  f"{probs[expected]:>10.4f}  {'si' if ok else '*** NO ***'}")

    print("-" * 78)
    print(f"Coincidencias: {matches}/{total}  ({100.0 * matches / total:.1f}%)")

    if failures:
        print()
        print("Discrepancias:")
        for scene, zone, dep, esp in failures:
            print(f"   {scene} zona {zone}: ejecucion={dep}  entrenamiento={esp}")
        sys.exit(1)

    print()
    print("OK, the deployed selector reproduces the trained one exactly.")
