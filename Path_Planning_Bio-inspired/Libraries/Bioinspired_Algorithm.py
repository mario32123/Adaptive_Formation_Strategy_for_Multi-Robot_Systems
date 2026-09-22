""""
Bioinspired_Algorithm.py

This code have a several bioisnpired algorithms_class (today only the PSO and MFO) to create of optimum path planing and 
swarm position controller. This file have two class with six functions, the PSO_PP and MFO_PP that created the suboptimal path 
planning for the leader robot; The PSO and MFO controller create the best step in the X or Y axis, this function is executed
two times for get the best value in X and Y axis; Finally, function_swarm_controller_line is the fitness function used
in the PSO_Controller and MFO_Controller Functions

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)

Release Date:
    MAY 17, 2024
    
Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)
    
"""""

import math
import numpy as np
import matplotlib.pyplot as plt
import csv
from scipy.special import gamma
import time

class MESSI:
    def __init__(self):

        """
            Initializations global variables
            self.fitVector  = Is a vector with best position 
            self.ys         = Best solution of the particles
            self.position_y = Is a list with the best position in the PSO_PP lagorithm in the Y axis
            self.position_x = Is a list with the best position in the PSO_PP lagorithm in the X axis
            self.Tolerance  = Tolerance factor between the objects in meters (m)
        """""

        self.fitVector = []
        self.fitVector_Topology_Controller = []
        self.ys = []
        self.position_y = []
        self.position_x = []
        self.Tolerance = 0.3
        self.Object_function = functions()

    def GOAT_PP(self, x_init, y_init, xend, yend, objects_x, objects_y, upper_limit, lower_limit, select_function):
        """"
        The GOAT_PP that obtain the best path planing for the EVA-MARIA robot
        
        Arguments:
            
            x_init (Integer)        = Init position of the robot leader in the X axis
            y_init (Integer)        = Init position of the robot leader in the Y axis
            xend   (Integer)        = End position of the robot leader in the X axis
            yend   (Integer)        = End position of the robot leader in the Y axis
            objects_x (Float list)  = List with all the objects positions in the X axis
            objects_y (Float list)  = List with all the objects positions in the Y axis
            upper_limit    (Integer)       = Init search space top
            lower_limit    (Integer)       = Init search space bottom
            
        Init Variables:
        
            num_goats          = Number of goats
            dim                = Number of dimensions
            max_iter           = Number of iterations
            n_foragin          = Inertial Factor init
            jump_prob          = jump probability
            filter_ratio       = filter ratio
            H_new       = Distance between the robot and the end point
            
        Return:
            
            self.position_x (Float List) = Best path in the X axis
            self.position_y (Float List) = Best path in the Y axis
            
        """""
        ### Init PSO variables ###
        print('GOAT')
        # time.sleep(1)
        num_goats = 10
        dim = 2
        max_iter = 20
        n_foragin = 20
        ub = np.array([upper_limit] * dim)
        lb = np.array([lower_limit] * dim)
        alpha = 0.005
        beta = 0.4
        jump_prob = 0.2
        filter_ratio = 0.2
        H_new = 100
        self.position_y.append(y_init)
        self.position_x.append(x_init)

        while H_new >= 0.1:

            lock_G4 = 0
            fitness_aux = []
            X = np.random.uniform(lb, ub, (num_goats, dim))
            ### Fitness Function to use within the factory scenes ###

            for i in range(num_goats):

                if select_function == "PP":

                    fx, lock_G4, H_new = self.Object_function.fitness_function_PP(X[i, :], x_init, y_init, objects_x,
                                                                                  objects_y, xend, yend, lock_G4)

                elif select_function == "COMPARE":

                    ### Fitness Function to compared with the paper Graph-based robot optimal path planning with bio-inspired algorithms ###

                    fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polinomica(X[i, :], x_init, y_init,
                                                                                             objects_x, xend, yend, lock_G4)

                fitness_aux.append(fx)

            fitness = np.array(fitness_aux)
            best_idx = np.argmin(fitness)
            X_best = X[best_idx].copy()
            best_fitness = fitness[best_idx]
            # history = [(X_best.copy(), best_fitness)]
            history = [best_fitness]


            for _ in range(max_iter):

                fitness_aux = []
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
                for i in range(num_goats):

                    if select_function == "PP":

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP(X[i, :], x_init, y_init,
                                                                                      objects_x,
                                                                                      objects_y, xend, yend, lock_G4)

                    elif select_function == "COMPARE":

                        ### Fitness Function to compared with the paper Graph-based robot optimal path planning with bio-inspired algorithms ###

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polinomica(X[i, :], x_init,
                                                                                                 y_init,
                                                                                                 objects_x, xend, yend,
                                                                                                 lock_G4)

                    fitness_aux.append(fx)

                fitness = np.array(fitness_aux)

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
            x_init = self.ys[0] + x_init
            y_init = self.ys[1] + y_init
            self.position_y.append(y_init)
            self.position_x.append(x_init)
            # print(Max_experiment)

        ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y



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

    def PSO_PP(self, x_init, y_init, xend, yend, objects_x, objects_y, xMax, xMin, select_function):

        """"
        The PSO_PP that obtain the best path planing for the EVA-MARIA robot
        
        Arguments:
            
            x_init (Integer)        = Init position of the robot leader in the X axis
            y_init (Integer)        = Init position of the robot leader in the Y axis
            xend   (Integer)        = End position of the robot leader in the X axis
            yedn   (Integer)        = End position of the robot leader in the Y axis
            objects_x (Float list)  = List with all the objects positions in the X axis
            objects_y (Float list)  = List with all the objects positions in the Y axis
            xMax    (Integer)       = Init search space top
            xMin    (Integer)       = Init search space bottom
            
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
            H_new       = Distance between the robot and the end point
            
        Return:
            
            self.position_x (Float List) = Best path in the X axis
            self.position_y (Float List) = Best path in the Y axis
            
        """""

        ### Init PSO variables ###
        print('PSO')
        S = 10
        N = 2
        maxIter = 20
        w0 = 0.4
        wf = 0.001
        c1 = 2.05
        c2 = 2.05
        vMax = 0.01
        vIni = vMax / 10
        w = w0
        dw = (wf - w0) / maxIter
        H_new = 100
        self.position_y.append(y_init)
        self.position_x.append(x_init)

        ### While the distance betwen the robot and the end point is more that 0.2 meters ###
        ### When use the compared scenario use the following H_new >= 1 ###

        while H_new >= 0.1:

            ### Init parameers used in the PSO algorithm ###
            #
            # print(f'H_new == {H_new}')
            # print(H_new)
            x = xMin + (xMax - xMin) * np.random.rand(S, N)
            y, v = 1e10 * np.ones((S, N)), vIni * np.ones((S, N))
            bestFit = 10000
            fInd, k = bestFit * np.ones(S), 1
            lock_G4 = 0
            count_PSO = 0
            # print(H_new)
            # print(f'posicion x == {x_init}, posicion y == {y_init}')
            ### Main PSO loop ###

            while count_PSO <= maxIter:


                ### Loop to find the best individual particle ###

                for i in range(S):

                    ### Fitness Function to use within the factory scenes ###

                    if select_function == "PP":

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP(x[i,:], x_init, y_init, objects_x, objects_y, xend, yend, lock_G4)

                    elif select_function == "COMPARE":

                    ### Fitness Function to compared with the paper Graph-based robot optimal path planning with bio-inspired algorithms ###

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polinomica(x[i, :], x_init, y_init, objects_x, xend, yend, lock_G4)

                    if fx < fInd[i]:
                        y[i, :] = x[i, :]
                        fInd[i] = fx

                ### Save the best values ###

                bestFit = min(fInd)
                self.fitVector.append(bestFit)
                p = np.where(fInd == bestFit)[0][0]
                self.ys = y[p, :]

                ### Particles' speed update using inertia factor. ###

                for j in range(N):
                    for i in range(S):
                        u1, u2 = np.random.rand(), np.random.rand()
                        v[i, j] = w * v[i, j] + c1 * u1 * (y[i, j] - x[i, j]) + c2 * u2 * (self.ys[j] - x[i, j])
                        x[i, j] += v[i, j]

                        if x[i, j] > xMax: x[i, j] = xMax - np.random.rand() * (xMax - xMin)
                        if x[i, j] < xMin: x[i, j] = xMin + np.random.rand() * (xMax - xMin)
                        if v[i, j] > vMax: v[i, j] = vMax - np.random.rand() * (vMax - vIni)
                        if v[i, j] < 0: v[i, j] = vIni

                ### Update several variables in the PSO algorithm ###

                count_PSO = count_PSO + 1
                w += dw
                # print(count_PSO)

            x_init = self.ys[0] + x_init
            y_init = self.ys[1] + y_init
            self.position_y.append(y_init)
            self.position_x.append(x_init)
            # print(Max_experiment)

        ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y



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

    def MFO_PP(self, x_init, y_init, xend, yend, objects_x, objects_y, ub, lb, select_function):

        """"
       The MFO_PP that obtain the best path planing for the EVA-MARIA robot

       Arguments:

           x_init (Integer)        = Init position of the robot leader in the X axis
           y_init (Integer)        = Init position of the robot leader in the Y axis
           xend   (Integer)        = End position of the robot leader in the X axis
           yedn   (Integer)        = End position of the robot leader in the Y axis
           objects_x (Float list)  = List with all the objects positions in the X axis
           objects_y (Float list)  = List with all the objects positions in the Y axis
           ub    (Integer)       = Init search space top
           lb    (Integer)       = Init search space bottom

       Init Variables:

            N               = Number of particles
            dim             = Number of dimensions
            Max_iteration   = Number of iterations
            lb              = Init search space top
            ub              = Init search space bottom
            H_new           = Distance between the robot and the end point

       Return:

           self.position_x (Float List) = Best path in the X axis
           self.position_y (Float List) = Best path in the Y axis

       """""

        ### Init MFO variables ###

        N = 10
        print('MFO')
        dim = 2
        Max_iteration = 20
        H_new = 100
        self.position_y.append(y_init)
        self.position_x.append(x_init)

        ### When use the compared scenario use the following H_new >= 1 ###

        while H_new >= 0.1:

            Moth_pos = self.initialization(N, dim, ub, lb)
            Convergence_curve = np.zeros(Max_iteration)
            Iteration = 1
            lock_G4 = 0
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

                    ### Function to use

                    if select_function == "PP":

                        Moth_fitness[i], lock_G4, H_new = self.Object_function.fitness_function_PP(Moth_pos[i, :], x_init, y_init, objects_x, objects_y, xend,
                                                                      yend, lock_G4)

                    #### Function to compared the PP create ###

                    elif select_function == "COMPARE":

                        Moth_fitness[i], lock_G4, H_new = self.Object_function.fitness_function_PP_polinomica(Moth_pos[i, :], x_init,
                                                                                                   y_init, objects_x,xend,
                                                                                                   yend, lock_G4)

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

                Iteration += 1
                # print(f"Iteration ==> {Iteration}")
                self.ys = Best_flame_pos
                self.fitVector = Convergence_curve

            x_init = self.ys[0] + x_init
            y_init = self.ys[1] + y_init
            self.position_y.append(y_init)
            self.position_x.append(x_init)
            # print(Max_experiment)

            ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y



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
        sigma = (gamma(1 + beta) * np.sin(np.pi * beta / 2) /
                 (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
        u = np.random.randn(dim) * sigma
        v = np.random.randn(dim)
        step = u / (np.abs(v) ** (1 / beta))
        return step

    def CPO_PP(self, x_init, y_init, xend, yend, objects_x, objects_y, upper_limit, lower_limit, select_function):
        """"
       The CPO_PP that obtain the best path planing for the EVA-MARIA robot

       Arguments:

           x_init (Integer)        = Init position of the robot leader in the X axis
           y_init (Integer)        = Init position of the robot leader in the Y axis
           xend   (Integer)        = End position of the robot leader in the X axis
           yend   (Integer)        = End position of the robot leader in the Y axis
           objects_x (Float list)  = List with all the objects positions in the X axis
           objects_y (Float list)  = List with all the objects positions in the Y axis
           upper_limit    (Integer)       = Init search space top
           lower_limit    (Integer)       = Init search space bottom

       Init Variables:

            num_agents      = Number of pangolines
            dim             = Number of dimensions
            max_iter   = Number of iterations
            H_new       = Distance between the robot and the end point

       Return:

           self.position_x (Float List) = Best path in the X axis
           self.position_y (Float List) = Best path in the Y axis

       """""
        print('CPO')
        num_agents = 10
        dim = 2
        max_iter = 20
        bounds = [(lower_limit, upper_limit)] * dim  # 30-dimensional Sphere
        bounds = np.array(bounds)
        H_new = 100
        """
        @brief Runs the CPO optimization algorithm.
        @return Best solution and its fitness value.
        """

        while H_new >= 0.1:

            lock_G4 = 0
            fitness_aux = []
            # Initialize population
            X = np.random.uniform(bounds[:, 0], bounds[:, 1], (num_agents, dim))
            ### Fitness Function to use within the factory scenes ###
            # print(H_new)

            for i in range(num_agents):

                if select_function == "PP":

                    fx, lock_G4, H_new = self.Object_function.fitness_function_PP(X[i, :], x_init, y_init, objects_x,
                                                                                  objects_y, xend, yend, lock_G4)

                elif select_function == "COMPARE":

                    ### Fitness Function to compared with the paper Graph-based robot optimal path planning with bio-inspired algorithms ###

                    fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polinomica(X[i, :], x_init, y_init,
                                                                                             objects_x, xend, yend, lock_G4)

                fitness_aux.append(fx)
            fitness = np.array(fitness_aux)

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

                    if select_function == "PP":

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP(new_pos, x_init, y_init,
                                                                                      objects_x,
                                                                                      objects_y, xend, yend,
                                                                                      lock_G4)

                    elif select_function == "COMPARE":

                        ### Fitness Function to compared with the paper Graph-based robot optimal path planning with bio-inspired algorithms ###

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polinomica(new_pos, x_init,
                                                                                                 y_init,
                                                                                                 objects_x, xend,
                                                                                                 yend,
                                                                                                 lock_G4)


                    new_fit = fx

                    if new_fit < fitness[i]:
                        X[i] = new_pos
                        fitness[i] = new_fit

                        if new_fit < best_fit:
                            best_fit = new_fit
                            best_pos = new_pos.copy()
                history.append(best_fit)
            self.ys = best_pos

            x_init = self.ys[0] + x_init
            y_init = self.ys[1] + y_init
            self.position_y.append(y_init)
            self.position_x.append(x_init)
            # print(Max_experiment)

            ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y




class functions():

    def __init__(self):
        """
            Initializations global variables
            self.Tolerance  = Tolerance factor between the objects in meters
        """""
        self.Tolerance = 0.2

    def fitness_function_PP(self, x, x_init, y_init, objects_x, objects_y, xend, yend, lock_G4):

        """"
        The ffitness_function_PP is the fitness function to PSO_PP.

        Arguments:

            x                   (Float)        = movement in the X and Y axis positions
            x_init              (Float)        = Init position of the robot in the X axis
            y_init              (Float)        = Init position of the robot in the Y axis
            objects_x           (Float List)   = List with all the position in the X axis of the objects
            objects_y           (Float List)   = List with all the position in the Y axis of the objects
            xend                (Float)        = End point of the robot in the X axis
            yend                (Float)        = End point of the robot in the Y axis
            lock_G4             (Integer)      = Lock for the PSO algorithm

        Return:

            f (Float)      = fitness function value
            lock_G4 (Integer) = Lock in the PSO algorithm 
            H_new (Float)  = Distance between the robot and the end point

        """""

        ### Possible new position ###

        xnew = x_init + x[0]
        ynew = y_init + x[1]

        ### Read all the objects in the enviroment ####

        for k in range(len(objects_x)):

            ### If the posible new position is within the objects in the enviroment ###

            if ((xnew >= min(objects_x[k]) - self.Tolerance and xnew <= max(objects_x[k]) + self.Tolerance) and (
                    ynew >= min(objects_y[k]) - self.Tolerance and ynew <= max(objects_y[k]) + self.Tolerance)):
                G = 10000
                lock_G4 = 1

            ### If the posible new position is not within the $objects in the enviroment ###

            else:
                if lock_G4 == 0:
                    G = 10
                else:
                    pass

        ### Calculate the fitness function f ###

        lock_G4 = 0
        distance = math.sqrt((xnew - xend) ** 2 + (ynew - yend) ** 2)
        H_new = (((distance * 3.1416) / 2) + distance)
        f = G + H_new - 10

        ### Return fitness function and the new distance between the robot and the end point ###

        return f, lock_G4, H_new

    def is_point_in_polygon(self, x, y, poly_x, poly_y):
        """""
        Function based on the ray-casting algorithm
            Arguments:
                
            x                   (Float)        = movement in the X axis positions
            y                   (Float)        = movement in the Y axis positions
            poly_x           (Float List)   = List with all the position in the X axis of the objects
            poly_y           (Float List)   = List with all the position in the Y axis of the objects
            
            Return:
            
            inside          (Bool) = inside of objects
        """""
        num_aux = len(poly_x)

        menor_x = min(poly_x)
        mayor_x = max(poly_x)

        menor_y = min(poly_y)
        mayor_y = max(poly_y)

        valor = 0.2 # Safe factor
        # Crear una nueva lista con modificaciones
        nueva_lista_x = []
        nueva_lista_y = []

        for num in poly_x:
            if num == menor_x:
                nueva_lista_x.append(num - valor)
            elif num == mayor_x:
                nueva_lista_x.append(num + valor)
            else:
                nueva_lista_x.append(num)

        for num in poly_y:
            if num == menor_y:
                nueva_lista_y.append(num - valor)
            elif num > menor_y:
                nueva_lista_y.append(num + valor)
            else:
                nueva_lista_y.append(num)

        poly_x = nueva_lista_x
        poly_y = nueva_lista_y
        j = num_aux - 1
        inside = False

        for i in range(num_aux):
            if ((poly_y[i] > y) != (poly_y[j] > y)) and (x < (poly_x[j] - poly_x[i]) * (y - poly_y[i]) / (poly_y[j] - poly_y[i]) + poly_x[i]):
                inside = not inside
            j = i

        return inside

    def fitness_function_PP_polinomica(self, x, x_init, y_init, objects, xend, yend, lock_G4):

        """"
        The ffitness_function_PP is the fitness function to PSO_PP this function is used when several polynomials are 
        present in the scene

        Arguments:

            x                   (Float)        = movement in the X and Y axis positions
            x_init              (Float)        = Init position of the robot in the X axis
            y_init              (Float)        = Init position of the robot in the Y axis
            objects             (Float List)   = List with all the position in the X-Y axis of the objects
            xend                (Float)        = End point of the robot in the X axis
            yend                (Float)        = End point of the robot in the Y axis
            lock_G4             (Integer)      = Lock for the PSO algorithm

        Return:

            f (Float)      = fitness function value
            lock_G4 (Integer) = Lock in the PSO algorithm 
            H_new (Float)  = Distance between the robot and the end point

        """""

        ### Psoible new position ###

        xnew = x_init + x[0]
        ynew = y_init + x[1]

        is_inside_any = False

        ### Read all the objects in the enviroment ####

        for poly_x, poly_y in objects:

            if self.is_point_in_polygon(xnew, ynew, poly_x, poly_y):
                is_inside_any = True
                break

        if is_inside_any == True:
            G = 10000
            lock_G4 = 1
        ### If the posible new position is not within the objects in the enviroment ###

        else:
            if lock_G4 == 0:
                G = 10
            else:
                pass

        # print(inside)
        ### Calculate the fitness function f ###

        lock_G4 = 0
        distance = math.sqrt((xnew - xend[0][0]) ** 2 + (ynew - yend[0][0]) ** 2)
        H_new = (((distance * 3.1416) / 2) + distance)
        f = G + H_new - 10

        ### Return fitness function and the new distance between the robot and the end point ###

        return f, lock_G4, H_new

