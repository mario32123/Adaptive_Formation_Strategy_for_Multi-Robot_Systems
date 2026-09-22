""""
Bioinspired_Algorithm.py

This code have a several bioisnpired algorithms_class (today only the PSO , MFO, PCO and MESSI) to training the formation selector based on 
artificial neural networks, the output of this code is a csv file with the best weights and bias for the neural network to switch the best formation for the swarm robots, also the csv file have a column with the convergence curve of the algorithm.


Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)

Release Date:
    MAR, 2026
    
Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)
    
"""""

import ast
import math
import numpy as np
import matplotlib.pyplot as plt
import csv
import time
import os
import pandas as pd

import Datos_Selector as DS


### Search configuration shared by the four optimizers. It used to be repeated
### as literals inside each of them, which is why they could silently drift
### apart; a comparison between algorithms is only meaningful when every one of
### them gets the same budget. entrenar_selector.py overwrites these entries
### before calling an optimizer, so the budget is set in one place.

CONFIGURACION = {

    ### Population size, identical for particles, moths, goats and porcupines ###

    "agentes": 20,

    ### 17: two hidden units of (3 weights + 1 bias) and three output units of ###
    ### (2 weights + 1 bias). Taken from the network so the two cannot drift.  ###

    "dimensiones": DS.N_PESOS,

    "iteraciones": 1000,

    ### Weight range. Wide enough that the sigmoid can saturate, which a        ###
    ### classifier needs in order to output confident probabilities.           ###

    "limite_inferior": -40.0,
    "limite_superior": 40.0,

    ### Dataset the fitness function is computed on                            ###

    "conjunto": "entrenamiento",
}


class MESSI:

    def __init__(self):

        """
            Initializations global variables
            self.fitVector  = Is a vector with best position 
            self.ys         = Best solution of the particles
            self.position_y = Is a list with the best position in the PSO_PP lagorithm in the Y axis
            self.position_x = Is a list with the best position in the PSO_PP lagorithm in the X axis
            self.Tolerance  = Tolerance factor between the objects in meters
        """""

        self.fitVector = []
        self.fitVector_Topology_Controller = []
        self.ys = []
        self.position_y = []
        self.position_x = []
        self.Tolerance = 0.3
        self.Object_function = functions()

    
    def GOAT_Formation_Controller(self):

        """"
         optimize_GOAT_Formation_Topology, this function train the neural netwotk to switch the best formation for the swarm
         robots.

        Arguments:

            Scene (Float)                 = Scenario used

        Init Variables:
        
            num_goats          = Number of goats
            dim                = Number of dimensions
            max_iter           = Number of iterations
            n_foragin          = Inertial Factor init
            jump_prob          = jump probability
            filter_ratio       = filter ratio

        Return:

            self.ys (Float) = Best weights and bias for the neural network to switch the best formation for the swarm robots.

        """""

        num_goats = CONFIGURACION["agentes"]
        dim = CONFIGURACION["dimensiones"]
        max_iter = CONFIGURACION["iteraciones"]
        n_foragin = 20
        lower_limit = CONFIGURACION["limite_inferior"]
        upper_limit = CONFIGURACION["limite_superior"]
        ub = np.array([upper_limit] * dim)
        lb = np.array([lower_limit] * dim)
        alpha = 0.005
        beta = 0.5
        jump_prob = 0.1
        filter_ratio = 0.2

        X = np.random.uniform(lb, ub, (num_goats, dim))
        fitness = np.array([self.Object_function.function_neural_network_TC(ind) for ind in X])
        best_idx = np.argmin(fitness)
        X_best = X[best_idx].copy()
        best_fitness = fitness[best_idx]
        # history = [(X_best.copy(), best_fitness)]
        history = [best_fitness]

        for _ in range(max_iter):

            porcentaje = (n_foragin / 100) * max_iter
            if _ <= porcentaje:
                # Step 1: Foraging (Exploration)
                R = np.random.normal(0, 1, X.shape)
                X = X + alpha * R * (ub - lb)
                X = np.clip(X, lb, ub)

            else:

                # Step 2: Exploitation (Move to Best)
                X = X + beta * (X_best - X)
                X = np.clip(X, lb, ub)

            # Step 3: Jump (Escape local optima)
            new_X = X.copy()
            for i in range(X.shape[0]):
                if np.random.rand() < jump_prob:
                    r = np.random.randint(0, X.shape[0])
                    new_X[i] = X[i] + jump_prob * (X[r] - X[i])  # J assumed to be 1
            X = new_X
            X = np.clip(X, lb, ub)

            # Step 4: Evaluation
            fitness = np.array([self.Object_function.function_neural_network_TC(ind) for ind in X])

            # Step 5: Parasite Filtering
            # Replace worst-performing solutions
            num_replace = int(filter_ratio * num_goats)
            worst_idx = np.argsort(fitness)[-num_replace:]
            X[worst_idx] = np.random.uniform(lb, ub, (num_replace, dim))

            # Step 6: Update Best
            best_idx = np.argmin(fitness)
            if fitness[best_idx] < best_fitness:
                X_best = X[best_idx].copy()
                best_fitness = fitness[best_idx]

            # history.append((X_best.copy(), best_fitness))
            history.append(best_fitness)

        self.ys = X_best
        self.fitVector_Topology_Controller = history
        return self.ys, self.fitVector_Topology_Controller

class PSO:

    """""
    Class PSO have tree differents functions the first function is PSO_PP that obtain the best path planing for the
    EVA-MARIA robot; the second funtion is PSO_Controller, this function obtain the best position to keep the ideal
    position; Finally, the function_swarm_controller_line and fitness_function_PP are the fitness function to 
    PSO_Controller and the PSO_PP respectivelly.
    """""

    def __init__(self):

        """
            Initializations global variables
            self.fitVector  = Is a vector with best position 
            self.ys         = Best solution of the particles
            self.position_y = Is a list with the best position in the PSO_PP lagorithm in the Y axis
            self.position_x = Is a list with the best position in the PSO_PP lagorithm in the X axis
            self.Tolerance  = Tolerance factor between the objects in meters
        """""

        self.fitVector = []
        self.fitVector_Topology_Controller = []
        self.ys = []
        self.position_y = []
        self.position_x = []
        self.Tolerance = 0.3
        self.Object_function = functions()

    
    def PSO_Formation_Controller(self):

        """"
         PSO_Formation_Controller, this function train the neural netwotk to switch the best formation for the swarm
         robots.

        Arguments:

            Scene (Float)                 = Scenario used

        Init Variables:

            S           = Number of particles
            N           = Number of dimensions
            maxIter     = Number of iterations
            w0          = Inertial Factor init
            wf          = Inertial Factor final
            c1          = cognitive component
            c2          = social component
            vMax        = Maximum speed of the particles
            vInit       = Init speed of the particles
            xMax        = Init search space top
            xMin        = Init search space bottom

        Return:

            self.ys (Float) = Best weights and bias for the neural network to switch the best formation for the swarm robots.

        """""

        S = CONFIGURACION["agentes"]
        N = CONFIGURACION["dimensiones"]
        maxIter = CONFIGURACION["iteraciones"]
        w0 = 0.9
        wf = 0.1
        c1 = 2.05
        c2 = 2.05
        vMax = 0.01
        vIni = vMax / 10
        xMax = CONFIGURACION["limite_superior"]
        xMin = CONFIGURACION["limite_inferior"]

        ### PSO Initializations ###

        w, dw = w0, (wf - w0) / maxIter
        x = xMin + (xMax - xMin) * np.random.rand(S, N)
        y, v = 1e10 * np.ones((S, N)), vIni * np.ones((S, N))
        fInd, k = 1e10 * np.ones(S), 1

        ### PSO Main Loop ###

        while k <= maxIter:

            ### Loop to find the best individual particle ###

            for i in range(S):

                fx = self.Object_function.function_neural_network_TC( x[i, :])

                if fx < fInd[i]:
                    y[i, :] = x[i, :]
                    fInd[i] = fx

            ### Find the best overall particle from the swarm ###

            bestFit = min(fInd)
            self.fitVector_Topology_Controller.append(bestFit)
            p = np.where(fInd == bestFit)[0][0]
            self.ys = y[p, :]

            ### Particles' speed update using inertia factor. ###

            for j in range(N):
                for i in range(S):
                    u1, u2 = np.random.rand(), np.random.rand()
                    v[i, j] = w * v[i, j] + c1 * u1 * (y[i, j] - x[i, j]) + c2 * u2 * (self.ys[j] - x[i, j])
                    x[i, j] += v[i, j]

                    if x[i, j] > xMax: x[i, j] = xMax - (np.random.rand() * (xMax - xMin))
                    if x[i, j] < xMin: x[i, j] = xMin + (np.random.rand() * (xMax - xMin))
                    if v[i, j] > vMax: v[i, j] = vMax - (np.random.rand() * vMax)
                    if v[i, j] < -vMax: v[i, j] = -vMax + (np.random.rand() * vMax)

            ### Update several variables in the PSO algorithm ###

            k += 1
            w += dw

        ### Return the best position in the X or Y axis

        return self.ys, self.fitVector_Topology_Controller

class MFO:
    """""
    Class MFO have tree differents functions the first function is MFO_PP that obtain the best path planing for the
    EVA-MARIA robot; the second funtion is MFO_Controller, this function obtain the best position to keep the ideal
    position; Finally, the function_swarm_controller_line and fitness_function_PP are the fitness function to 
    PSO_Controller and the MFO_PP respectivelly.
    """""

    def __init__(self):
        """
            Initializations global variables
            self.fitVector  = Is a vector with best position 
            self.ys         = Best solution of the particles
            self.position_y = Is a list with the best position in the PSO_PP lagorithm in the Y axis
            self.position_x = Is a list with the best position in the PSO_PP lagorithm in the X axis
            self.Tolerance  = Tolerance factor between the objects in meters
        """""

        self.fitVector = []
        self.fitVector_MFO_Topology_controller = []
        self.ys = []
        self.position_y = []
        self.position_x = []
        self.Tolerance = 0.3
        self.Object_function = functions()

    def initialization(self, SearchAgents_no, dim, ub, lb):

        Boundary_no = 1  # number of boundaries

        # If the boundaries of all variables are equal and user enters a single number for both ub and lb
        if Boundary_no == 1:
            X = np.random.rand(SearchAgents_no, dim) * (ub - lb) + lb

        # If each variable has a different lb and ub
        if Boundary_no > 1:
            X = np.zeros((SearchAgents_no, dim))
            for i in range(dim):
                ub_i = ub[i]
                lb_i = lb[i]
                X[:, i] = np.random.rand(SearchAgents_no) * (ub_i - lb_i) + lb_i

        return X

    def MFO_Formation_Controller(self):
        """"
        MFO_Controller, this function train the neural netwotk to switch the best formation for the swarm
         robots.

        Arguments:

            position_robot (Float)        = Current position robot in the X or Y axis
            ideal_distance (Float)        = ideal position robot in the X or Y axis
            actual_robot   (Integer)      = current robot
            neighbor_final (Integer)      = Neighbot of the current robot

        Init Variables:

            N               = Number of particles
            dim             = Number of dimensions
            Max_iteration   = Number of iterations
            lb              = Init search space top
            ub              = Init search space bottom

        Return:

            self.ys[0] (Float) = Best postion in the X or Y axis

        """""

        ### Init MFO variables ###

        N = CONFIGURACION["agentes"]
        dim = CONFIGURACION["dimensiones"]
        Max_iteration = CONFIGURACION["iteraciones"]
        ub = CONFIGURACION["limite_superior"]
        lb = CONFIGURACION["limite_inferior"]
        Moth_pos = self.initialization(N, dim, ub, lb)
        Convergence_curve = np.zeros(Max_iteration)
        Iteration = 1
        Moth_fitness = np.zeros(Moth_pos.shape[0])

        ### Main MFO loop ###

        while Iteration <= Max_iteration:

            # Number of flames Eq. (3.14) in the paper
            Flame_no = round(N - Iteration * ((N - 1) / Max_iteration))

            for i in range(Moth_pos.shape[0]):
                # Check if moths go out of the search space and bring it back
                Flag4ub = Moth_pos[i, :] > ub
                Flag4lb = Moth_pos[i, :] < lb
                Moth_pos[i, :] = (
                        Moth_pos[i, :] * (~(Flag4ub + Flag4lb)) + ub * Flag4ub + lb * Flag4lb
                )

                # Moth_fitness[i] = SISOFunct.EVA_Dynamic_PID(Moth_pos[i, :], time_simulation, Sample_time, sp)
                Moth_fitness[i] = self.Object_function.function_neural_network_TC(Moth_pos[i, :])

            if Iteration == 1:
                # Sort the first population of moths
                fitness_sorted, I = np.sort(Moth_fitness), np.argsort(Moth_fitness)
                sorted_population = Moth_pos[I, :]

                # Update the flames
                best_flames = sorted_population
                best_flame_fitness = fitness_sorted
            else:
                # Sort the moths
                double_population = np.concatenate((previous_population, best_flames), axis=0)
                double_fitness = np.concatenate((previous_fitness, best_flame_fitness))
                I = np.argsort(double_fitness)
                double_sorted_population = double_population[I, :]

                fitness_sorted = double_fitness[I[:N]]
                sorted_population = double_sorted_population[:N, :]

                # Update the flames
                best_flames = sorted_population
                best_flame_fitness = fitness_sorted

            # Update the position best flame obtained so far
            Best_flame_score = fitness_sorted[0]
            Best_flame_pos = sorted_population[0, :]

            previous_population = Moth_pos
            previous_fitness = Moth_fitness

            # A linearly dicreases from -1 to -2 to calculate t in Eq. (3.12)
            a = -1 + Iteration * ((-1) / Max_iteration)

            for i in range(Moth_pos.shape[0]):
                for j in range(Moth_pos.shape[1]):
                    if i <= Flame_no:  # Update the position of the moth with respect to its corresponsing flame
                        # D in Eq. (3.13)
                        distance_to_flame = abs(sorted_population[i, j] - Moth_pos[i, j])
                        b = 1
                        t = (a - 1) * np.random.rand() + 1

                        # Eq. (3.12)
                        Moth_pos[i, j] = (
                                distance_to_flame * np.exp(b * t) * np.cos(t * 2 * np.pi)
                                + sorted_population[i, j]
                        )
                    if i > Flame_no:  # Update the position of the moth with respct to one flame
                        # Eq. (3.13)
                        distance_to_flame = abs(sorted_population[i, j] - Moth_pos[i, j])
                        b = 1
                        t = (a - 1) * np.random.rand() + 1

                        # Eq. (3.12)
                        Moth_pos[i, j] = (
                                distance_to_flame * np.exp(b * t) * np.cos(t * 2 * np.pi)
                                + sorted_population[Flame_no, j]
                        )

            Convergence_curve[Iteration - 1] = Best_flame_score
            self.fitVector_MFO_Topology_controller.append(Best_flame_score)
            Iteration += 1
            # print(f"Iteration ==> {Iteration}")
            self.ys = Best_flame_pos

        return self.ys, self.fitVector_MFO_Topology_controller

class CPO:

    def __init__(self):

        """
            Initializations global variables
            self.fitVector  = Is a vector with best position 
            self.ys         = Best solution of the particles
            self.position_y = Is a list with the best position in the PSO_PP lagorithm in the Y axis
            self.position_x = Is a list with the best position in the PSO_PP lagorithm in the X axis
            self.Tolerance  = Tolerance factor between the objects in meters
        """""

        self.fitVector = []
        self.fitVector_Topology_Controller = []
        self.ys = []
        self.position_y = []
        self.position_x = []
        self.Tolerance = 0.3
        self.Object_function = functions()

    def _levy_flight(self, dim, beta=1.5):
        """
        @brief Generate a step using Lévy flight.
        @param beta Lévy exponent (commonly 1.5).
        @return Step value.
        """
        sigma = (math.gamma(1 + beta) * np.sin(np.pi * beta / 2) /
                 (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
        u = np.random.randn(dim) * sigma
        v = np.random.randn(dim)
        step = u / (np.abs(v) ** (1 / beta))
        return step

    def CPO_Formation_Controller(self):
        """"
        CPO_Controller, this function train the neural netwotk to switch the best formation for the swarm
         robots.

        Arguments:

            Scene (Float)                 = Scenario used to train the neural network

        Init Variables:

            num_agents               = Number of particles
            dim                      = Number of dimensions
            max_iter                 = Number of iterations
            lower_limit              = Init search space top
            uupper_limit             = Init search space bottom

        Return:

            self.ys[0] (Float) = Best postion in the X or Y axis

        """""

        num_agents = CONFIGURACION["agentes"]
        dim = CONFIGURACION["dimensiones"]
        max_iter = CONFIGURACION["iteraciones"]
        lower_limit = CONFIGURACION["limite_inferior"]
        upper_limit = CONFIGURACION["limite_superior"]
        bounds = [(lower_limit, upper_limit)] * dim  # 30-dimensional Sphere
        bounds = np.array(bounds)
        """
        @brief Runs the CPO optimization algorithm.
        @return Best solution and its fitness value.
        """
        # Initialize population
        X = np.random.uniform(bounds[:, 0], bounds[:, 1], (num_agents, dim))
        fitness = np.array([self.Object_function.function_neural_network_TC(ind) for ind in X])

        best_idx = np.argmin(fitness)
        best_pos = X[best_idx].copy()
        best_fit = fitness[best_idx]
        history = []

        for t in range(max_iter):

            CM = (100 / (2 * (2 + np.random.rand()) * (50 - 10 * t / max_iter) *
                         (np.sin(np.pi * t / max_iter) + 40 * np.exp(-t / max_iter) -
                          10 * np.log(np.pi * t / max_iter + 1e-10))))

            for i in range(num_agents):
                r = np.random.rand()
                current = X[i].copy()

                if CM >= 0.2 and r <= 0.5:  # Luring behavior
                    # Attraction & Capture stage
                    ant_pos = current + np.random.randn(dim)
                    fatigue = np.log((t * 0.1 + max_iter) / max_iter)
                    energy = np.exp(-0.1 * 0.2 * t * (1 + fatigue))
                    A1 = 2 * energy * np.random.rand() - energy
                    direction = np.linalg.norm(ant_pos - current)
                    new_pos = current + ant_pos - A1 * direction

                elif CM < 0.7 or r > 0.5:  # Predation behavior
                    # Search and rapid approach using Lévy flight
                    levy_step = self._levy_flight(dim)
                    A1 = 2 * np.exp(-0.1 * 0.2 * t) * np.random.rand() - 1
                    C1 = 2 - t * (2 / max_iter)
                    direction = np.linalg.norm(current - best_pos)
                    new_pos = best_pos - A1 * np.abs(
                        current - np.exp(-1) * np.sin(np.random.rand() * np.pi) * direction)

                else:
                    # Move toward the best solution
                    A1 = 2 * np.exp(-0.1 * 0.2 * t) * np.random.rand() - 1
                    direction = np.linalg.norm(current - best_pos)
                    new_pos = best_pos + A1 * direction

                # Bound control
                new_pos = np.clip(new_pos, bounds[:, 0], bounds[:, 1])

                new_fit = self.Object_function.function_neural_network_TC(new_pos)

                if new_fit < fitness[i]:
                    X[i] = new_pos
                    fitness[i] = new_fit

                    if new_fit < best_fit:
                        best_fit = new_fit
                        best_pos = new_pos.copy()
            history.append(best_fit)

        self.ys = best_pos
        self.fitVector_Topology_Controller = history
        return self.ys, self.fitVector_Topology_Controller


class functions():

    """
    Fitness of the Formation Selector: the loss the optimizers minimise.

    The dataset used to live inside this method as ten hand-written samples, and
    a second copy of the same ten lived inside test_training below. Both now read
    the CSV that construir_datos_selector.py computes from the scenario geometry,
    so there is one definition of what a descriptor is, and adding scenarios no
    longer means editing the optimizer.
    """

    def __init__(self, conjunto=None):

        """
        Arguments:

            conjunto (String) = dataset to train on; defaults to the one named in
                                CONFIGURACION, which is 'entrenamiento'
        """

        self.Tolerance = 0.2

        if conjunto is None:
            conjunto = CONFIGURACION["conjunto"]

        self.conjunto = conjunto
        self.entradas, self.etiquetas = DS.cargar(conjunto)

    def function_neural_network_TC(self, Particles):

        """"
        Fitness function to train the neural network (formation selector)

        Mean categorical cross entropy over the whole dataset. No class weighting:
        the training layouts were designed so that the three formations get a
        third of the samples each, so the plain mean is already balanced.

        Arguments:

            Particles (Float list) = the 17 weights and biases

        Return:

            (Float) = value of the fitness function

        """""

        return DS.entropia_cruzada(Particles, self.entradas, self.etiquetas)

    def Sigmoid(self, s):

        """"
        Sigmoid function, kept for callers outside this module.

        Arguments:

            s (float) : input function

        Return:

            (float) = output function

        """""

        s = max(-60, min(60, s))

        return 1 / (1 + math.exp(-s))


class test_training():

    """
    Prediction side of the same network, used to score a trained weight vector.
    """

    def __init__(self, conjunto=None):

        """
        Arguments:

            conjunto (String) = dataset to predict on; defaults to the training set
        """

        if conjunto is None:
            conjunto = CONFIGURACION["conjunto"]

        self.conjunto = conjunto
        self.entradas, self.etiquetas = DS.cargar(conjunto)

    def function_neural_network_TC(self, Particles):

        """"
        Classes the trained network predicts for every sample of the dataset.

        Arguments:

            Particles (Float list) = the 17 weights and biases

        Return:

            (List, List) = predicted classes and the softmax outputs behind them

        """""

        probs = DS.probabilidades(Particles, self.entradas)

        return list(np.argmax(probs, axis=1)), probs.tolist()

    def Sigmoid(self, s):

        """"
        Sigmoid function, kept for callers outside this module.

        Arguments:

            s (float) : input function

        Return:

            (float) = output function

        """""

        s = max(-60, min(60, s))

        return 1 / (1 + math.exp(-s))


if __name__ == "__main__":

    ### The training driver used to live here, with the algorithm and the mode
    ### selected by editing two variables. It now lives in entrenar_selector.py,
    ### which takes them as command-line arguments, and the scoring lives in
    ### evaluar_selector.py. This module is the optimizer library only.

    print("Este modulo es la libreria de optimizadores.")
    print()
    print("   entrenar  ->  python entrenar_selector.py --algoritmo PSO --corridas 32")
    print("   evaluar   ->  python evaluar_selector.py --algoritmo PSO")
