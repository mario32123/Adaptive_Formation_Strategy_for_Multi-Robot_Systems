"""
entrenar_selector.py

Training driver for the Formation Selector.

What it replaces
----------------
Training used to be a block at the bottom of Bioinspired_Algorithm.py with two
variables to edit by hand, an algorithm name and a mode number. That made a
campaign impossible to reproduce: nothing recorded which budget had been used,
and the runs were not seeded, so a result could not be repeated even on the same
machine.

Here the algorithm, the number of independent runs and the search budget are
command-line arguments, every run is seeded from its index, and the header of the
output names the configuration it was produced with.

Usage:
    python entrenar_selector.py                                   # PSO, 32 runs
    python entrenar_selector.py --algoritmo MFO
    python entrenar_selector.py --algoritmo GOAT --corridas 32
    python entrenar_selector.py --algoritmo CPO --agentes 30 --iteraciones 500

The four optimizers live in Bioinspired_Algorithm.py and are used as they are:
this module only chooses one, sets the shared budget and records the outcome, so
a comparison between algorithms is a comparison of the algorithms and not of the
budgets they happened to be given.

Output, in results_bio_inspired_selector_controller/Formation_Selector_<ALG>.csv,
one row per run and the same six columns the previous driver wrote, so the
existing evaluation code reads it unchanged:

    Weights_and_biases_<ALG>   the 17 weights and biases of that run
    Min_value_global<ALG>      best loss over the runs completed so far
    Min_value_exp_<ALG>        loss of this run
    Best_experiment<ALG>       index of the best run so far
    Experiment                 index of this run
    convergence_curve<ALG>     loss per iteration

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import os
import time

import numpy as np

import Bioinspired_Algorithm as bio
import Datos_Selector as DS


### Command-line name -> class, method and the key used in file and column     ###
### names. 'GOAT' and 'MESSI' are the same algorithm: the class is called      ###
### MESSI and the article calls it GOAT, and the stored key stays MESSI so the ###
### CSVs already on disc and Evaluation_Formation_Selector.py keep working.    ###

ALGORITMOS = {
    "PSO": (bio.PSO, "PSO_Formation_Controller", "PSO"),
    "MFO": (bio.MFO, "MFO_Formation_Controller", "MFO"),
    "CPO": (bio.CPO, "CPO_Formation_Controller", "CPO"),
    "GOAT": (bio.MESSI, "GOAT_Formation_Controller", "MESSI"),
    "MESSI": (bio.MESSI, "GOAT_Formation_Controller", "MESSI"),
}

CARPETA_RESULTADOS = "results_bio_inspired_selector_controller"

PREFIJO = "Formation_Selector"

### Runs are seeded from this base plus the run index, so a campaign repeats    ###
### exactly while the runs stay independent of each other.                      ###

SEMILLA_BASE = 1000


def entrenar(nombre_algoritmo, corridas, agentes, iteraciones, conjunto):
    """
    Runs one training campaign and writes its CSV.

    Arguments:

        nombre_algoritmo (String)  = key of ALGORITMOS
        corridas         (Integer) = number of independent runs
        agentes          (Integer) = population size given to the optimizer
        iteraciones      (Integer) = iterations given to the optimizer
        conjunto         (String)  = dataset the fitness is computed on

    Return:

        (Array, Float) = best weight vector of the campaign and its loss
    """
    clase, metodo, clave = ALGORITMOS[nombre_algoritmo]

    ### One place sets the budget for whichever optimizer is chosen ###

    bio.CONFIGURACION["agentes"] = agentes
    bio.CONFIGURACION["iteraciones"] = iteraciones
    bio.CONFIGURACION["conjunto"] = conjunto

    if not os.path.isdir(CARPETA_RESULTADOS):
        os.makedirs(CARPETA_RESULTADOS)

    ruta = os.path.join(CARPETA_RESULTADOS, "%s_%s.csv" % (PREFIJO, clave))

    entradas, etiquetas = DS.cargar(conjunto)

    print("algoritmo    : %s%s" % (nombre_algoritmo,
                                   "  (guardado como MESSI)"
                                   if clave != nombre_algoritmo else ""))
    print("conjunto     : %s, %d muestras, %d pesos"
          % (conjunto, len(etiquetas), bio.CONFIGURACION["dimensiones"]))
    print("presupuesto  : %d agentes x %d iteraciones x %d corridas"
          % (agentes, iteraciones, corridas))
    print("salida       : %s" % ruta)
    print()

    mejor_global = float("inf")
    mejor_corrida = 0
    mejores_pesos = None

    tiempos = []
    perdidas = []

    with open(ruta, "w", newline='') as fh:

        escritor = csv.writer(fh)

        escritor.writerow(["Weights_and_biases_%s" % clave,
                           "Min_value_global%s" % clave,
                           "Min_value_exp_%s" % clave,
                           "Best_experiment%s" % clave,
                           "Experiment",
                           "convergence_curve%s" % clave])

        for corrida in range(corridas):

            ### Seeded per run: the campaign repeats, the runs stay independent ###

            np.random.seed(SEMILLA_BASE + corrida)

            ### A fresh instance every run: the optimizers append to their own  ###
            ### convergence list, so reusing one would concatenate the curves.  ###

            optimizador = clase()

            inicio = time.time()

            pesos, curva = getattr(optimizador, metodo)()

            tiempos.append(time.time() - inicio)

            perdida = float(curva[-1])
            perdidas.append(perdida)

            if perdida < mejor_global:
                mejor_global = perdida
                mejor_corrida = corrida
                mejores_pesos = np.array(pesos, dtype=float)

            escritor.writerow([[float(v) for v in pesos],
                               mejor_global,
                               perdida,
                               mejor_corrida,
                               corrida,
                               [float(v) for v in curva]])

            aciertos = DS.predecir(pesos, entradas) == etiquetas

            print("   corrida %2d/%d   perdida %.6f   exactitud %.4f   %.1f s"
                  % (corrida + 1, corridas, perdida, aciertos.mean(),
                     tiempos[-1]))

    print()
    print("tiempo medio por corrida : %.2f s" % (sum(tiempos) / len(tiempos)))
    print("perdida  mediana         : %.6f" % float(np.median(perdidas)))
    print("perdida  mejor / peor    : %.6f / %.6f"
          % (min(perdidas), max(perdidas)))
    print("mejor corrida            : %d" % mejor_corrida)
    print()

    resultado = DS.informe(etiquetas, DS.predecir(mejores_pesos, entradas))

    DS.imprimir_informe("MEJOR VECTOR sobre el conjunto de entrenamiento",
                        resultado)

    return mejores_pesos, mejor_global


if __name__ == "__main__":

    analizador = argparse.ArgumentParser(
        description="Entrena el Formation Selector con un algoritmo bioinspirado.")

    analizador.add_argument("--algoritmo", default="PSO",
                            choices=sorted(ALGORITMOS),
                            help="optimizador a usar (por defecto PSO)")

    analizador.add_argument("--corridas", type=int, default=32,
                            help="corridas independientes (por defecto 32)")

    analizador.add_argument("--agentes", type=int, default=20,
                            help="tamano de la poblacion (por defecto 20)")

    analizador.add_argument("--iteraciones", type=int, default=1000,
                            help="iteraciones por corrida (por defecto 1000)")

    analizador.add_argument("--conjunto", default="entrenamiento",
                            help="conjunto de datos (por defecto entrenamiento)")

    argumentos = analizador.parse_args()

    entrenar(argumentos.algoritmo, argumentos.corridas, argumentos.agentes,
             argumentos.iteraciones, argumentos.conjunto)
