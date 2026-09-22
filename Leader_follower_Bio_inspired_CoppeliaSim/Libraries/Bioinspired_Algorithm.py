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
    Dear reader, for now the right way to run this code is known to Mario, to God, to the Virgin Mary and to the saints
    let us hope that Mario goes on knowing how to run it, and that more people join in so that
    the knowledge left here can grow in the best way.
    Let's go started =)
    
"""""

import math
import numpy as np
import matplotlib.pyplot as plt
import csv
import time

### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

### Search space of the position controller: it is the MAXIMUM STEP a follower  ###
### may take in one iteration, and therefore the upper bound of the ideal-real  ###
### difference stored in the results. Python simulator: 0.1 / CoppeliaSim: 0.4  ###
### Anything beyond this in either axis is outside the factory and can only be  ###
### a numerical runaway: the scenes span roughly 0 to 10.5 m.                    ###

LIMIT_ARENA_M = 50.0

STEP_MAX_FOLLOWER_M = 0.4

### Clearance the obstacle barrier blows up at: the robot must never plan a step ###
### that leaves less than this in front of it. Kept well inside the infrared      ###
### threshold, which is only the distance at which an obstacle starts to matter.  ###

DISTANCE_SAFE_OBSTACLE_M = 0.08

### Flat cost of a step that would break the safety distance. Large enough that  ###
### no cohesion pull can buy its way through, finite so the optimizer can still   ###
### rank two infeasible candidates and walk out of an infeasible region.          ###

PENALTY_STEP_INFEASIBLE = 1.0e3

### Search space used when training the formation selector neural network ###
LIMIT_WEIGHTS_NN = 40

### Safety margin added around every obstacle in the fitness function (m) ###
MARGIN_OBSTACLE_M = 0.2

### Safety limit: the path planning while-loop has no natural bound, so an     ###
### unreachable goal (for instance inside an inflated obstacle) would spin     ###
### forever. This is a guard, not an operating limit: normal paths need ~50.   ###
### Steps the path planning may take before it is declared stuck.
###
### This is a guard against a genuinely unreachable goal, NOT a performance
### budget, and it was originally set to 2000 without measuring what a legitimate
### run needs. That was far too low: the descent is greedy, so a wide obstacle
### puts it in a local minimum it can only leave by random perturbation, and
### leaving takes time. Measured on the stage-4 crossing of the central bar of
### Scenario_Factory_1, where it must round the left edge:
###
###     from (3.0, 7.0)   6908 steps   22 s   reaches the goal
###     from (2.5, 7.0)  24137 steps   77 s   reaches the goal
###     from (2.0, 7.0)    269 steps    1 s   reaches the goal
###
### Cutting at 2000 aborted a planner that was working, which then handed the
### robots an incomplete route and left one parked. The original code had no cap
### at all and completed these scenes; 50000 keeps the protection against an
### infinite loop while leaving twice the worst legitimate case measured.

MAX_STEPS_PP = 50000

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

        ### Init GOAT variables ###
        
        print('GOAT')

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

        steps_pp = 0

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

                    fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polynomial(X[i, :], x_init, y_init,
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
                percent = (n_foragin / 100) * max_iter
                if _ <= percent:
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

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polynomial(X[i, :], x_init,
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

            ### Safety limit: an unreachable goal would keep this loop spinning forever ###

            steps_pp = steps_pp + 1

            if steps_pp >= MAX_STEPS_PP:
                ### H_new is NOT the distance: the fitness scales it by
                ### (pi/2 + 1), so printing it raw overstates the gap by 2.57x
                ### and sent an earlier diagnosis chasing the wrong part of the map.

                distance_real = H_new / (math.pi / 2.0 + 1.0)

                print(f"WARNING: path planning stopped after {MAX_STEPS_PP} steps "
                      f"without reaching the goal ({distance_real:.3f} m short). "
                      f"The returned route is INCOMPLETE.", flush=True)
                break

            ### Divergence guard.
            ###
            ### The descent can run away instead of merely stalling: one run reached
            ### 2.8e13 m, and those coordinates then broke best_neighbor downstream
            ### and crashed a 33-minute run. Better to stop the moment the route
            ### leaves the arena, while the partial route is still meaningful.

            if not (math.isfinite(x_init) and math.isfinite(y_init))                     or abs(x_init) > LIMIT_ARENA_M or abs(y_init) > LIMIT_ARENA_M:

                print(f"WARNING: path planning diverged to "
                      f"({x_init:.1f}, {y_init:.1f}), outside the arena. "
                      f"The returned route is INCOMPLETE.", flush=True)
                break

        ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y

    def GOAT_Controller(self, position_robot, ideal_distance, current_robot, neighbor_final):

        """"
         GOAT_Controller, this function obtain the best position to keep the ideal position
        
        Arguments:
            
            position_robot (Float)        = Current position robot in the X or Y axis
            ideal_distance (Float)        = ideal position robot in the X or Y axis
            current_robot   (Integer)      = current robot
            neighbor_final (Integer)      = Neighbot of the current robot
            
        Init Variables:
        
            num_goats          = Number of goats
            dim                = Number of dimensions
            max_iter           = Number of iterations
            n_foragin          = Inertial Factor init
            jump_prob          = jump probability
            filter_ratio       = filter ratio
            
        Return:
            
            self.ys[0] (Float) = Best postion in the X or Y axis
            
        """""
        
        num_goats = 5
        dim = 1
        max_iter = 50
        n_foragin = 20
        lower_limit = -STEP_MAX_FOLLOWER_M
        upper_limit = STEP_MAX_FOLLOWER_M
        ub = np.array([upper_limit] * dim)
        lb = np.array([lower_limit] * dim)
        alpha = 0.005
        beta = 0.4
        jump_prob = 0.2
        filter_ratio = 0.2

        X = np.random.uniform(lb, ub, (num_goats, dim))
        fitness = np.array([self.Object_function.function_swarm_controller_line(position_robot,
                                                                            ideal_distance, current_robot, ind,
                                                                            neighbor_final) for ind in X])
        best_idx = np.argmin(fitness)
        X_best = X[best_idx].copy()
        best_fitness = fitness[best_idx]
        # history = [(X_best.copy(), best_fitness)]
        history = [best_fitness]

        for _ in range(max_iter):

            percent = (n_foragin / 100) * max_iter
            if _ <= percent:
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
            fitness = np.array([self.Object_function.function_swarm_controller_line(position_robot,
                                                                                ideal_distance, current_robot, ind,
                                                                                neighbor_final) for ind in X])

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

        return self.ys[0], best_fitness
    
    def GOAT_Formation_Controller(self, Scene):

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

        num_goats = 20
        dim = 17
        max_iter = 1000
        n_foragin = 20
        lower_limit = -LIMIT_WEIGHTS_NN
        upper_limit = LIMIT_WEIGHTS_NN
        ub = np.array([upper_limit] * dim)
        lb = np.array([lower_limit] * dim)
        alpha = 0.005
        beta = 0.5
        jump_prob = 0.1
        filter_ratio = 0.2

        X = np.random.uniform(lb, ub, (num_goats, dim))
        fitness = np.array([self.Object_function.function_neural_network_TC(ind, Scene) for ind in X])
        best_idx = np.argmin(fitness)
        X_best = X[best_idx].copy()
        best_fitness = fitness[best_idx]
        # history = [(X_best.copy(), best_fitness)]
        history = [best_fitness]

        for _ in range(max_iter):

            percent = (n_foragin / 100) * max_iter
            if _ <= percent:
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
            fitness = np.array([self.Object_function.function_neural_network_TC(ind, Scene) for ind in X])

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

        steps_pp = 0

        while H_new >= 0.2:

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
            # print(f'position x == {x_init}, position y == {y_init}')
            ### Main PSO loop ###

            while count_PSO <= maxIter:


                ### Loop to find the best individual particle ###

                for i in range(S):

                    ### Fitness Function to use within the factory scenes ###

                    if select_function == "PP":

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP(x[i,:], x_init, y_init, objects_x, objects_y, xend, yend, lock_G4)

                    elif select_function == "COMPARE":

                    ### Fitness Function to compared with the paper Graph-based robot optimal path planning with bio-inspired algorithms ###

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polynomial(x[i, :], x_init, y_init, objects_x, xend, yend, lock_G4)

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

            ### Safety limit: an unreachable goal would keep this loop spinning forever ###

            steps_pp = steps_pp + 1

            if steps_pp >= MAX_STEPS_PP:
                ### H_new is NOT the distance: the fitness scales it by
                ### (pi/2 + 1), so printing it raw overstates the gap by 2.57x
                ### and sent an earlier diagnosis chasing the wrong part of the map.

                distance_real = H_new / (math.pi / 2.0 + 1.0)

                print(f"WARNING: path planning stopped after {MAX_STEPS_PP} steps "
                      f"without reaching the goal ({distance_real:.3f} m short). "
                      f"The returned route is INCOMPLETE.", flush=True)

                self.path_incomplete = True
                break

            ### Divergence guard.
            ###
            ### The descent can run away instead of merely stalling: one run reached
            ### 2.8e13 m, and those coordinates then broke best_neighbor downstream
            ### and crashed a 33-minute run. Better to stop the moment the route
            ### leaves the arena, while the partial route is still meaningful.

            if not (math.isfinite(x_init) and math.isfinite(y_init))                     or abs(x_init) > LIMIT_ARENA_M or abs(y_init) > LIMIT_ARENA_M:

                print(f"WARNING: path planning diverged to "
                      f"({x_init:.1f}, {y_init:.1f}), outside the arena. "
                      f"The returned route is INCOMPLETE.", flush=True)

                self.path_incomplete = True
                break

        ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y

    def PSO_Controller(self, position_robot, ideal_distance, current_robot, neighbor_final):

        """"
         PSO_Controller, this function obtain the best position to keep the ideal position
        
        Arguments:
            
            position_robot (Float)        = Current position robot in the X or Y axis
            ideal_distance (Float)        = ideal position robot in the X or Y axis
            current_robot   (Integer)      = current robot
            neighbor_final (Integer)      = Neighbot of the current robot
            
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
            
            self.ys[0] (Float) = Best postion in the X or Y axis
            
        """""

        S = 5
        N = 1
        maxIter = 50
        w0 = 0.9
        wf = 0.1
        c1 = 2.05
        c2 = 2.05
        vMax = 0.01
        vIni = vMax / 10
        xMax = STEP_MAX_FOLLOWER_M   # See STEP_MAX_FOLLOWER_M, 0.1 in the Python simulator and 0.4 in CoppeliaSim
        xMin = -STEP_MAX_FOLLOWER_M

        ### PSO Initializations ###

        w, dw = w0, (wf - w0) / maxIter
        x = xMin + (xMax - xMin) * np.random.rand(S, N)
        y, v = 1e10 * np.ones((S, N)), vIni * np.ones((S, N))
        fInd, k = 1e10 * np.ones(S), 1

        ### PSO Main Loop ###

        while k <= maxIter:


            ### Loop to find the best individual particle ###

            for i in range(S):

                fx = self.Object_function.function_swarm_controller_line(position_robot, ideal_distance, current_robot, x[i,:], neighbor_final)

                if fx < fInd[i]:
                    y[i, :] = x[i, :]
                    fInd[i] = fx


            ### Find the best overall particle from the swarm ###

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

                    if x[i, j] > xMax: x[i, j] = xMax - (np.random.rand() * (xMax - xMin))
                    if x[i, j] < xMin: x[i, j] = xMin + (np.random.rand() * (xMax - xMin))
                    if v[i, j] > vMax: v[i, j] = vMax - (np.random.rand() * vMax)
                    if v[i, j] < -vMax: v[i, j] = -vMax + (np.random.rand() * vMax)

            ### Update several variables in the PSO algorithm ###

            k += 1
            w += dw

        ### Return the best position in the X or Y axis

        return self.ys[0], bestFit

    def PSO_Controller_2D(self, x_robots, y_robots, k, targets,
                          weight_cohesion=1.0, weight_collision=0.0,
                          distance_safety=0.0, step_max=STEP_MAX_FOLLOWER_M,
                          weight_obstacles=0.0, weight_turn=0.0, phi_robot=0.0,
                          readings_ir=None, angles_ir=None, threshold_ir=0.0,
                          sign_angle_ir=1.0):

        """"
        Two-dimensional version of PSO_Controller.

        Searches the displacement (dx, dy) that minimises
        functions.function_swarm_controller_2D. Both axes are optimised together
        because the terms that make the problem interesting -- distance to several
        neighbours and inter-agent repulsion -- are two-dimensional and cannot be
        separated per axis.

        Arguments:

            x_robots, y_robots  (List Float) = current positions of every robot
            k                   (Integer)    = robot being controlled
            targets           (List Tuple) = target (x, y) imposed by each neighbour
            weight_cohesion       (Float)      = weight of the formation term
            weight_collision       (Float)      = weight of the repulsion term
            distance_safety (Float)      = distance below which agents repel (m)
            step_max            (Float)      = search-space bound, same meaning as
                                               xMax/xMin in PSO_Controller

        Return:

            (Float, Float, Float) = best dx, best dy and the fitness reached
        """""

        ### Same PSO parameters as the one-axis controller, with N = 2 ###

        S = 5
        N = 2
        maxIter = 50
        w0 = 0.9
        wf = 0.1
        c1 = 2.05
        c2 = 2.05
        vMax = 0.01
        vIni = vMax / 10
        xMax = step_max
        xMin = -step_max

        ### PSO initialisations ###

        w, dw = w0, (wf - w0) / maxIter
        x = xMin + (xMax - xMin) * np.random.rand(S, N)
        y, v = 1e10 * np.ones((S, N)), vIni * np.ones((S, N))
        fInd = 1e10 * np.ones(S)
        iteration = 1
        bestFit = 1e10
        ys = np.zeros(N)

        ### PSO main loop ###

        while iteration <= maxIter:

            for i in range(S):

                fx = self.Object_function.function_swarm_controller_2D(
                    x_robots, y_robots, k, x[i, :], targets,
                    weight_cohesion, weight_collision, distance_safety,
                    weight_obstacles, weight_turn, phi_robot,
                    readings_ir, angles_ir, threshold_ir, sign_angle_ir)

                if fx < fInd[i]:
                    y[i, :] = x[i, :]
                    fInd[i] = fx

            ### Best particle of the swarm so far ###

            bestFit = min(fInd)
            self.fitVector_Topology_Controller.append(bestFit)
            p = np.where(fInd == bestFit)[0][0]
            ys = y[p, :]

            ### Velocity update with inertia factor ###

            for j in range(N):
                for i in range(S):
                    u1, u2 = np.random.rand(), np.random.rand()
                    v[i, j] = w * v[i, j] + c1 * u1 * (y[i, j] - x[i, j]) + c2 * u2 * (ys[j] - x[i, j])
                    x[i, j] += v[i, j]

                    if x[i, j] > xMax: x[i, j] = xMax - (np.random.rand() * (xMax - xMin))
                    if x[i, j] < xMin: x[i, j] = xMin + (np.random.rand() * (xMax - xMin))
                    if v[i, j] > vMax: v[i, j] = vMax - (np.random.rand() * vMax)
                    if v[i, j] < -vMax: v[i, j] = -vMax + (np.random.rand() * vMax)

            iteration += 1
            w += dw

        ### Return both components of the displacement ###

        return ys[0], ys[1], bestFit

    def PSO_Formation_Controller(self, Scene):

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

        S = 20
        N = 17
        maxIter = 1000
        w0 = 0.9
        wf = 0.1
        c1 = 2.05
        c2 = 2.05
        vMax = 0.01
        vIni = vMax / 10
        xMax = 40
        xMin = -40

        ### PSO Initializations ###

        w, dw = w0, (wf - w0) / maxIter
        x = xMin + (xMax - xMin) * np.random.rand(S, N)
        y, v = 1e10 * np.ones((S, N)), vIni * np.ones((S, N))
        fInd, k = 1e10 * np.ones(S), 1

        ### PSO Main Loop ###

        while k <= maxIter:

            ### Loop to find the best individual particle ###

            for i in range(S):

                fx = self.Object_function.function_neural_network_TC( x[i, :], Scene)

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
            H_new       = Distance between the robot and the end point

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

        steps_pp = 0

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

                        Moth_fitness[i], lock_G4, H_new = self.Object_function.fitness_function_PP_polynomial(Moth_pos[i, :], x_init,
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

            ### Safety limit: an unreachable goal would keep this loop spinning forever ###

            steps_pp = steps_pp + 1

            if steps_pp >= MAX_STEPS_PP:
                ### H_new is NOT the distance: the fitness scales it by
                ### (pi/2 + 1), so printing it raw overstates the gap by 2.57x
                ### and sent an earlier diagnosis chasing the wrong part of the map.

                distance_real = H_new / (math.pi / 2.0 + 1.0)

                print(f"WARNING: path planning stopped after {MAX_STEPS_PP} steps "
                      f"without reaching the goal ({distance_real:.3f} m short). "
                      f"The returned route is INCOMPLETE.", flush=True)
                break

            ### Divergence guard.
            ###
            ### The descent can run away instead of merely stalling: one run reached
            ### 2.8e13 m, and those coordinates then broke best_neighbor downstream
            ### and crashed a 33-minute run. Better to stop the moment the route
            ### leaves the arena, while the partial route is still meaningful.

            if not (math.isfinite(x_init) and math.isfinite(y_init))                     or abs(x_init) > LIMIT_ARENA_M or abs(y_init) > LIMIT_ARENA_M:

                print(f"WARNING: path planning diverged to "
                      f"({x_init:.1f}, {y_init:.1f}), outside the arena. "
                      f"The returned route is INCOMPLETE.", flush=True)
                break

            ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y

    def MFO_Controller(self, position_robot, ideal_distance, current_robot, neighbor_final):

        """"
        MFO_Controller, this function obtain the best position to keep the ideal position
        
        Arguments:
        
            position_robot (Float)        = Current position robot in the X or Y axis
            ideal_distance (Float)        = ideal position robot in the X or Y axis
            current_robot   (Integer)      = current robot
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

        N = 5
        dim = 1
        Max_iteration = 50
        ub = 0.1
        lb = -0.1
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
                Moth_fitness[i] = self.Object_function.function_swarm_controller_line(position_robot, ideal_distance, current_robot, Moth_pos[i, :], neighbor_final)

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

        return self.ys[0], Convergence_curve[-1]

    def MFO_Formation_Controller(self, Scene):
        """"
        MFO_Controller, this function train the neural netwotk to switch the best formation for the swarm
         robots.

        Arguments:

            position_robot (Float)        = Current position robot in the X or Y axis
            ideal_distance (Float)        = ideal position robot in the X or Y axis
            current_robot   (Integer)      = current robot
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

        N = 20
        dim = 17
        Max_iteration = 1000
        ub = 40
        lb = -40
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
                Moth_fitness[i] = self.Object_function.function_neural_network_TC(Moth_pos[i, :], Scene)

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

        steps_pp = 0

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

                    fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polynomial(X[i, :], x_init, y_init,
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

                        fx, lock_G4, H_new = self.Object_function.fitness_function_PP_polynomial(new_pos, x_init,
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

            ### Safety limit: an unreachable goal would keep this loop spinning forever ###

            steps_pp = steps_pp + 1

            if steps_pp >= MAX_STEPS_PP:
                ### H_new is NOT the distance: the fitness scales it by
                ### (pi/2 + 1), so printing it raw overstates the gap by 2.57x
                ### and sent an earlier diagnosis chasing the wrong part of the map.

                distance_real = H_new / (math.pi / 2.0 + 1.0)

                print(f"WARNING: path planning stopped after {MAX_STEPS_PP} steps "
                      f"without reaching the goal ({distance_real:.3f} m short). "
                      f"The returned route is INCOMPLETE.", flush=True)
                break

            ### Divergence guard.
            ###
            ### The descent can run away instead of merely stalling: one run reached
            ### 2.8e13 m, and those coordinates then broke best_neighbor downstream
            ### and crashed a 33-minute run. Better to stop the moment the route
            ### leaves the arena, while the partial route is still meaningful.

            if not (math.isfinite(x_init) and math.isfinite(y_init))                     or abs(x_init) > LIMIT_ARENA_M or abs(y_init) > LIMIT_ARENA_M:

                print(f"WARNING: path planning diverged to "
                      f"({x_init:.1f}, {y_init:.1f}), outside the arena. "
                      f"The returned route is INCOMPLETE.", flush=True)
                break

            ### Return the best position on the axis Y and X ###

        return self.position_x, self.position_y

    def CPO_controller(self,position_robot, ideal_distance, current_robot, neighbor_final):

        """"
        CPO_Controller, this function obtain the best position to keep the ideal position
        
        Arguments:
        
            position_robot (Float)        = Current position robot in the X or Y axis
            ideal_distance (Float)        = ideal position robot in the X or Y axis
            current_robot   (Integer)      = current robot
            neighbor_final (Integer)      = Neighbot of the current robot
        
        Init Variables:
        
            num_agents               = Number of particles
            dim                      = Number of dimensions
            max_iter                 = Number of iterations
            lower_limit              = Init search space top
            upper_limit              = Init search space bottom
        
        Return:
        
            self.ys[0] (Float)  = Best postion in the X or Y axis
            best_fit    (Float) = Minimun error finded with the CPO algorithm
        
        """""

        num_agents = 5
        dim = 1
        max_iter = 50
        lower_limit = -STEP_MAX_FOLLOWER_M
        upper_limit = STEP_MAX_FOLLOWER_M
        bounds = [(lower_limit, upper_limit)] * dim  # 30-dimensional Sphere
        bounds = np.array(bounds)
        """
        @brief Runs the CPO optimization algorithm.
        @return Best solution and its fitness value.
        """
        # Initialize population
        X = np.random.uniform(bounds[:, 0], bounds[:, 1], (num_agents, dim))
        fitness = np.array([self.Object_function.function_swarm_controller_line(position_robot,
                                                                                ideal_distance, current_robot, ind,
                                                                                neighbor_final) for ind in X])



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

                new_fit = self.Object_function.function_swarm_controller_line(position_robot, ideal_distance,
                                                                              current_robot, new_pos, neighbor_final)

                if new_fit < fitness[i]:
                    X[i] = new_pos
                    fitness[i] = new_fit

                    if new_fit < best_fit:
                        best_fit = new_fit
                        best_pos = new_pos.copy()
            history.append(best_fit)

        self.ys = best_pos
        self.fitVector = history

        self.ys = best_pos
        self.fitVector_Topology_Controller = history

        return self.ys[0], best_fit

    def CPO_Formation_Controller(self, Scene):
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

        num_agents = 20
        dim = 17
        max_iter = 1000
        lower_limit = -LIMIT_WEIGHTS_NN
        upper_limit = LIMIT_WEIGHTS_NN
        bounds = [(lower_limit, upper_limit)] * dim  # 30-dimensional Sphere
        bounds = np.array(bounds)
        """
        @brief Runs the CPO optimization algorithm.
        @return Best solution and its fitness value.
        """
        # Initialize population
        X = np.random.uniform(bounds[:, 0], bounds[:, 1], (num_agents, dim))
        fitness = np.array([self.Object_function.function_neural_network_TC(ind, Scene) for ind in X])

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

                new_fit = self.Object_function.function_neural_network_TC(new_pos, Scene)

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

    def __init__(self):
        """
            Initializations global variables
            self.Tolerance  = Tolerance factor between the objects in meters
        """""
        self.Tolerance = MARGIN_OBSTACLE_M
   
    def fitness_function_PP(self, x, x_init, y_init, objects_x, objects_y, xend, yend, lock_G4):

        """"
        The ffitness_function_PP is the fitness function to bioinspired_PP.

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

        smaller_x = min(poly_x)
        larger_x = max(poly_x)

        smaller_y = min(poly_y)
        larger_y = max(poly_y)

        value = 0.2 # Safe factor
        # Build a new list with the changes
        new_items_x = []
        new_items_y = []

        for num in poly_x:
            if num == smaller_x:
                new_items_x.append(num - value)
            elif num == larger_x:
                new_items_x.append(num + value)
            else:
                new_items_x.append(num)

        for num in poly_y:
            if num == smaller_y:
                new_items_y.append(num - value)
            elif num > smaller_y:
                new_items_y.append(num + value)
            else:
                new_items_y.append(num)

        poly_x = new_items_x
        poly_y = new_items_y
        j = num_aux - 1
        inside = False

        for i in range(num_aux):
            if ((poly_y[i] > y) != (poly_y[j] > y)) and (x < (poly_x[j] - poly_x[i]) * (y - poly_y[i]) / (poly_y[j] - poly_y[i]) + poly_x[i]):
                inside = not inside
            j = i

        return inside

    def fitness_function_PP_polynomial(self, x, x_init, y_init, objects, xend, yend, lock_G4):

        """"
        The ffitness_function_PP is the fitness function to use in bioinspired_PP this function is used when several polynomials are 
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
        distance = math.sqrt((xnew - xend) ** 2 + (ynew - yend) ** 2)
        H_new = (((distance * 3.1416) / 2) + distance)
        f = G + H_new - 10

        ### Return fitness function and the new distance between the robot and the end point ###

        return f, lock_G4, H_new

    def function_swarm_controller_line(self, robots, ideal, k, x, neighbor_final):

        """"
        The function_swarm_controller_line is the fitness function to bioinspired_Controller. This function deserves a closer look

        Arguments:

            robots          (Integer)        = Position of the current robot in the X or Y axis
            ideal           (Float)          = End ideal position for the current robot in the X or Y axis
            k               (Integer)        = Current robot
            x               (Float list)     = Posible new position in the X or Y axis
            neighbor_final  (Float list)     = Neighbor to the current robot

        Return:

            f (Float) = Error between the posible new position and the ideal distance

        """""

        if k+1 == len(robots):
            pass
        else:
            ideal_distance_x = robots[k + neighbor_final + 1] - ideal
            distance_now_x = (robots[k] + x[0])
            sum_distances = (ideal_distance_x - distance_now_x)

        f = abs(sum_distances)

        return f

    def cost_obstacles_ir(self, step, phi_robot, readings_ir, angles_ir,
                            distance_threshold, sign_angle=1.0):

        """"
        Cost of a candidate step given what the infrared ring is measuring.

        The robots carry four proximity sensors in a frontal fan. Each one reports
        the free distance along its own direction, so a candidate step is penalised
        by how much of that free distance it consumes: the component of the step
        along the sensor axis is subtracted from the measured range, and anything
        left below distance_threshold is charged quadratically.

        This works on PERCEPTION, not on a map: the controller only needs what the
        robot itself measures, which is what a physical deployment would have.

        Arguments:

            paso             (List Float) = candidate displacement [dx, dy]
            phi_robot        (Float)      = robot heading in the world frame (rad)
            readings_ir      (List Float) = free distance per sensor (m); None or a
                                            value above the threshold means "clear"
            angles_ir       (List Float) = mounting angle of each sensor (rad),
                                            relative to the robot heading
            distance_threshold (Float)      = distance below which an obstacle is charged
            sign_angle     (Float)      = +1 or -1, fixes the sign convention of the
                                            mounting angles against the simulator

        Return:

            (Float) = obstacle cost of the candidate step
        """""

        cost = 0.0

        for distance, angle in zip(readings_ir, angles_ir):

            if distance is None or distance >= distance_threshold:
                continue

            ### Direction this sensor is looking at, in world coordinates ###

            theta = phi_robot + sign_angle * angle
            ux = math.cos(theta)
            uy = math.sin(theta)

            ### How much of the free distance the step consumes ###

            advance = step[0] * ux + step[1] * uy

            ### Only closing on the obstacle is charged.
            ###
            ### Penalising the absolute clearance instead makes standing still
            ### expensive and retreating free, so a robot that meets a wall walks
            ### backwards away from its formation: measured head-on against a wall,
            ### a stationary robot was charged 0.42 while the whole cohesion term of
            ### a 0.30 m step is 0.10, and the optimizer chose to retreat from
            ### 0.15 m inwards. Charging the APPROACH keeps the barrier where it is
            ### needed and leaves every step that holds or gains clearance free,
            ### so cohesion still decides which of those the robot takes.

            if advance <= 0.0:
                continue

            distance_remaining = distance - advance

            if distance_remaining < distance_threshold:

                ### Safety is a constraint, smoothness is a cost.
                ###
                ### Mixing the two in one term does not work here. A bounded
                ### quadratic saturates, so a follower far enough behind is pulled
                ### through the wall by cohesion alone: with a 1.4 m lag it chose to
                ### advance 0.136 m into an obstacle 0.05 m ahead. Replacing it with
                ### a diverging barrier fixes that but couples safety to the weight,
                ### and the weight then has to be around 5e-5 to stay comparable
                ### with cohesion, which makes the balance fragile.
                ###
                ### So the two jobs are separated. Any step that would leave less
                ### than SAFE_DISTANCE_OBSTACLE_M in front is infeasible and
                ### takes a flat, large penalty, which no finite cohesion pull can
                ### outbid. Inside the feasible set the cost is the smooth quadratic
                ### that only charges the approach, and WEIGHT_OBSTACLES keeps an
                ### interpretable O(1) scale.

                if distance_remaining < DISTANCE_SAFE_OBSTACLE_M:
                    cost = cost + PENALTY_STEP_INFEASIBLE
                    continue

                cost = cost + ((distance_threshold - distance_remaining) ** 2
                                 - (distance_threshold - distance) ** 2)

        return cost

    def cost_turn(self, step, phi_robot):

        """"
        Cost of the heading change a candidate step demands.

        A differential-drive robot cannot move sideways: reaching a point that sits
        across its current heading forces it to rotate in place first, which costs
        time and leaves the formation momentarily broken. This term prefers steps
        aligned with where the robot is already pointing.

        Arguments:

            paso      (List Float) = candidate displacement [dx, dy]
            phi_robot (Float)      = robot heading in the world frame (rad)

        Return:

            (Float) = normalized turning cost, 0 straight ahead and 1 straight back
        """""

        module = math.sqrt(step[0] ** 2 + step[1] ** 2)

        ### A step of zero length demands no rotation ###

        if module < 1e-9:
            return 0.0

        direction_step = math.atan2(step[1], step[0])

        ### Signed difference wrapped to [-pi, pi] ###

        difference = math.atan2(math.sin(direction_step - phi_robot),
                                math.cos(direction_step - phi_robot))

        return abs(difference) / math.pi

    def function_swarm_controller_2D(self, x_robots, y_robots, k, step, targets,
                                     weight_cohesion=1.0, weight_collision=0.0,
                                     distance_safety=0.0,
                                     weight_obstacles=0.0, weight_turn=0.0,
                                     phi_robot=0.0, readings_ir=None, angles_ir=None,
                                     threshold_ir=0.0, sign_angle_ir=1.0):

        """"
        Two-dimensional fitness function of the formation controller.

        Unlike function_swarm_controller_line, which handles one axis at a time and
        only looks at the first neighbour, this one evaluates a candidate step in
        (x, y) against EVERY neighbour that constrains the robot, and can penalise
        getting too close to any other agent.

        That second term is what makes the problem non-convex: the collision
        penalty is zero beyond distance_safety and grows quadratically inside
        it, so the landscape has flat regions and barriers instead of the single V
        of the one-axis version. There is no closed-form solution for it.

        Arguments:

            x_robots  (List Float)  = current X position of every robot
            y_robots  (List Float)  = current Y position of every robot
            k         (Integer)     = robot being controlled
            paso      (List Float)  = candidate displacement [dx, dy]
            targets (List Tuple)  = one (x, y) target per neighbour: where robot k
                                      should be so that the formation holds with
                                      respect to that neighbour
            weight_cohesion       (Float) = weight of the formation term
            weight_collision       (Float) = weight of the inter-agent repulsion term
            distance_safety (Float) = distance below which agents repel (m)

        Return:

            f (Float) = weighted cost of the candidate step
        """""

        ### Candidate position ###

        xnew = x_robots[k] + step[0]
        ynew = y_robots[k] + step[1]

        ### Term 1: formation error against every constraining neighbour ###

        cost_cohesion = 0.0

        if targets:

            for target_x, target_y in targets:
                cost_cohesion = cost_cohesion + math.sqrt(
                    (xnew - target_x) ** 2 + (ynew - target_y) ** 2)

            cost_cohesion = cost_cohesion / len(targets)

        ### Term 2: repulsion from any agent closer than the safety distance ###

        cost_collision = 0.0

        if weight_collision > 0.0 and distance_safety > 0.0:

            for j in range(len(x_robots)):

                if j == k:
                    continue

                distance = math.sqrt((xnew - x_robots[j]) ** 2 + (ynew - y_robots[j]) ** 2)

                if distance < distance_safety:

                    ### Two robots may not overlap, and that is a constraint, not a
                    ### preference. A soft quadratic can always be outbid by a
                    ### strong enough cohesion pull, which is how the swarm reached
                    ### separations of 0.136 m while the bodies of the EVA platform
                    ### circumscribe a disc of 0.219 m.
                    ###
                    ### This term is also what makes the complete problem
                    ### non-convex: the region excluded around each teammate is a
                    ### disc, so the feasible set is the search box minus discs.
                    ### The cohesion and infrared terms on their own are convex,
                    ### verified numerically over several thousand random segments.

                    cost_collision = cost_collision + PENALTY_STEP_INFEASIBLE
                    break

        ### Term 3: obstacles, from the infrared ring (perception, not a map) ###

        cost_obstacles = 0.0

        if weight_obstacles > 0.0 and readings_ir and angles_ir:
            cost_obstacles = self.cost_obstacles_ir(
                step, phi_robot, readings_ir, angles_ir, threshold_ir, sign_angle_ir)

        ### Term 4: heading change demanded by the step ###

        cost_of_turn = 0.0

        if weight_turn > 0.0:
            cost_of_turn = self.cost_turn(step, phi_robot)

        f = (weight_cohesion * cost_cohesion
             + weight_collision * cost_collision
             + weight_obstacles * cost_obstacles
             + weight_turn * cost_of_turn)

        return f

    def function_neural_network_TC(self,Particles, Scene):

        """"
        Fitness function to train the neural network (central controller)

        Arguments:

            Particles (Float list)  =  particles
            Scene (Integer)         = Scene to train

        Return:

            fitness_scene (Float List) = value fitness function

        """""

        if Scene == 1:

            ### scenes used to training 1-4-5-7  program paper 1,2,3,4 ###

            area_inputs = [[12, 8, 4], [18, 12, 6], [12, 16], [14, 24]]
            x_max_input = [[6, 2, 1], [6, 4, 2], [6, 8], [7, 4]]
            y_max_input = [[2, 4, 4], [3, 3, 3], [2, 2], [2, 6]]
            Inputs = [area_inputs, x_max_input, y_max_input]
            Output = [[0, 0, 2], [1, 0, 0], [0, 1], [0, 2]]

        fitness_scene = 0

        ### error calculate ###

        for number_scene in range(len(Output)):
            area = Inputs[0][number_scene]
            x_max = Inputs[1][number_scene]
            y_max = Inputs[2][number_scene]
            fitness_inputs = 0

            for number_inputs in range(len(Output[number_scene])):
                # === Entradas ===
                a = area[number_inputs]
                x = x_max[number_inputs]
                y = y_max[number_inputs]

                # === Capa hidden (2 neuronas) ===
                H1 = self.Sigmoid(Particles[0] * a + Particles[1] * x + Particles[2] * y + Particles[3])
                H2 = self.Sigmoid(Particles[4] * a + Particles[5] * x + Particles[6] * y + Particles[7])

                # === Capa de output (3 neuronas) ===
                NN_1 = self.Sigmoid(Particles[8] * H1 + Particles[9] * H2 + Particles[10])  # class_of 0
                NN_2 = self.Sigmoid(Particles[11] * H1 + Particles[12] * H2 + Particles[13])  # class_of 1
                NN_3 = self.Sigmoid(Particles[14] * H1 + Particles[15] * H2 + Particles[16])  # class_of 2

                R_NN_1 = round(NN_1)
                R_NN_2 = round(NN_2)
                R_NN_3 = round(NN_3)

                if (R_NN_1 == 0) and (R_NN_2 == 0) and (R_NN_3 == 0):
                    output_NN = 0

                elif (R_NN_1 == 1) and (R_NN_2 == 0) and (R_NN_3 == 0):
                    output_NN = 3

                elif (R_NN_1 == 0) and (R_NN_2 == 1) and (R_NN_3 == 0):
                    output_NN = 4

                elif (R_NN_1 == 0) and (R_NN_2 == 0) and (R_NN_3 == 1):
                    output_NN = 1

                elif (R_NN_1 == 1) and (R_NN_2 == 1) and (R_NN_3 == 1):
                    output_NN = 2
                else:
                    output_NN = 0

                fitness_inputs = abs(output_NN - Output[number_scene][number_inputs])**2 + fitness_inputs
            fitness_inputs = fitness_inputs/len(Output[number_scene])

            fitness_scene = fitness_scene + fitness_inputs

        fitness_scene = fitness_scene/len(Output)

        # print(f'Fitness ==> {fitness_scene}')

        return fitness_scene

    def Sigmoid(self, s):
        """"
        Sigmoid function

        Arguments:

            s   (float) : input function

        Return:

            return  (float) = output function

        """""
        s = max(-60, min(60, s))
        return 1 / (1 + math.exp(-s))


class test_training():

    def function_neural_network_TC(self,Particles, Scene):

        """"
        Fitness function to train the neural network (central controller)

        Arguments:

            Particles (Float list)  =  particles
            Scene (Integer)         = Scene to train

        Return:

            fitness_scene (Float List) = value fitness function

        """""

        if Scene == 1:

            ### scenes used to training 1-4-5-7 ###

            area_inputs = [[12, 8, 4], [18, 12, 6], [12, 16], [14, 24]]
            x_max_input = [[6, 2, 1], [6, 4, 2], [6, 8], [7, 4]]
            y_max_input = [[2, 4, 4], [3, 3, 3], [2, 2], [2, 6]]
            Inputs = [area_inputs, x_max_input, y_max_input]
            # Output = [[0.1, 1, 2, 0.1], [0.1, 1, 2], [1, 2], [1, 0.1, 2]]
            output_training = []

        fitness_scene = 0

        ### error calculate ###

        for number_scene in range(len(area_inputs)):

            area = Inputs[0][number_scene]
            x_max = Inputs[1][number_scene]
            y_max = Inputs[2][number_scene]

            for number_of_areas in range(len(area)):

                # === Entradas ===
                a = area[number_of_areas]
                x = x_max[number_of_areas]
                y = y_max[number_of_areas]

                # === Capa hidden (2 neuronas) ===
                H1 = self.Sigmoid(Particles[0] * a + Particles[1] * x + Particles[2] * y + Particles[3])
                H2 = self.Sigmoid(Particles[4] * a + Particles[5] * x + Particles[6] * y + Particles[7])

                # === Capa de output (3 neuronas) ===
                NN_1 = self.Sigmoid(Particles[8] * H1 + Particles[9] * H2 + Particles[10])  # class_of 0
                NN_2 = self.Sigmoid(Particles[11] * H1 + Particles[12] * H2 + Particles[13])  # class_of 1
                NN_3 = self.Sigmoid(Particles[14] * H1 + Particles[15] * H2 + Particles[16])  # class_of 2

                R_NN_1 = round(NN_1)
                R_NN_2 = round(NN_2)
                R_NN_3 = round(NN_3)

                if (R_NN_1 == 0) and (R_NN_2 == 0) and (R_NN_3 == 0):
                    output_NN = 0

                elif (R_NN_1 == 1) and (R_NN_2 == 0) and (R_NN_3 == 0):
                    output_NN = 3

                elif (R_NN_1 == 0) and (R_NN_2 == 1) and (R_NN_3 == 0):
                    output_NN = 4

                elif (R_NN_1 == 0) and (R_NN_2 == 0) and (R_NN_3 == 1):
                    output_NN = 1

                elif (R_NN_1 == 1) and (R_NN_2 == 1) and (R_NN_3 == 1):
                    output_NN = 2
                else:
                    output_NN = 0

                output_training.append(round(output_NN))
        # print(output_training)

    def Sigmoid(self, s):
        """"
        Sigmoid function

        Arguments:

            s   (float) : input function

        Return:

            return  (float) = output function

        """""
        s = max(-60, min(60, s))
        return 1 / (1 + math.exp(-s))



if __name__ == "__main__":

    Algorithm = "PSO"

    if Algorithm == "MFO":
        Algorithm_train = "MFO"

    elif Algorithm == "PSO":
        Algorithm_train = "PSO"

    elif Algorithm == "MESSI":
        Algorithm_train = "MESSI"

    elif Algorithm == "CPO":
        Algorithm_train = "CPO"

    select_mode = 1 # 0 to train 1 to view

    object_test = test_training()

    if select_mode == 0:

        with open(f'variables_{Algorithm_train}.csv', 'w', newline='') as csvfile:

            number_of_exp = 64
            best_min = 1000
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(
                [f'Weights_1_{Algorithm_train}', f'Weights_2_{Algorithm_train}', f'Weights_3_{Algorithm_train}',
                 f'Weights_4_{Algorithm_train}', f'Weights_5_{Algorithm_train}', f'Weights_6_{Algorithm_train}',
                 f'Weights_7_{Algorithm_train}', f'Weights_8_{Algorithm_train}', f'Weights_9_{Algorithm_train}',
                 f'Weights_10_{Algorithm_train}', f'Weights_11_{Algorithm_train}', f'Weights_12_{Algorithm_train}',
                 f'Weights_13_{Algorithm_train}', f'Weights_14_{Algorithm_train}', f'Weights_15_{Algorithm_train}',
                 f'Weights_16_{Algorithm_train}', f'Weights_17_{Algorithm_train}', f'Min_value_global{Algorithm_train}',
                 f'Min_value_exp_{Algorithm_train}', f'Best_experiment{Algorithm_train}', f'Experiment',
                 f'convergence_curve{Algorithm_train}'])
            times = []

            for i in range(number_of_exp):

                print(f'Experiment {i} of the algorithm {Algorithm_train}')

                if Algorithm_train == "MFO":

                    object_bioinspired_training = MFO()
                    start = time.time()
                    weights, plot_fitness = object_bioinspired_training.MFO_Formation_Controller(1)
                    end = time.time()
                    duration = end - start
                    times.append(duration)

                elif Algorithm_train == "PSO":
                    object_bioinspired_training = PSO()
                    start = time.time()
                    weights, plot_fitness = object_bioinspired_training.PSO_Formation_Controller(1)
                    end = time.time()
                    duration = end - start
                    times.append(duration)
                elif Algorithm_train == "MESSI":
                    object_bioinspired_training = MESSI()
                    start = time.time()
                    weights, plot_fitness = object_bioinspired_training.optimize_GOAT_Formation_Topology(1)
                    end = time.time()
                    duration = end - start
                    times.append(duration)

                elif Algorithm_train == "CPO":
                    object_bioinspired_training = CPO()
                    start = time.time()
                    weights, plot_fitness = object_bioinspired_training.CPO_optimize_Formation_controller(1)
                    end = time.time()
                    duration = end - start
                    times.append(duration)

                Min_global = plot_fitness[-1]
                if Min_global < best_min:
                    best_exp = i
                    best_min = Min_global

                csv_writer.writerow([weights[0], weights[1], weights[2], weights[3], weights[4], weights[5], weights[6], weights[7],
                                     weights[8], weights[9], weights[10], weights[11], weights[12], weights[13], weights[14], weights[15],
                                     weights[16], best_min, Min_global, best_exp, i, plot_fitness])

                # fig, ax = plt.subplots()
                # ax.plot(plot_fitness, label='Wall_right', color='blue')
                # plt.xlabel('Iterations')
                # plt.ylabel('MSE')
                # plt.grid(True)
                # plt.show()

            time_average = sum(times) / len(times)

            print(f"\nAverage time of the {Algorithm_train} algorithm: {time_average:.6f} seconds")

    else:
        # pesos_test_PSO = [-0.2333, -9.6979, 13.3069, -33.0435, -12.6840, 13.3316, 23.6659, 37.9702, 36.0798, -19.8683, -4.6860, 25.2537, 6.2009, -3.9437, -10.4310, 12.9277, 18.0982]
        # pesos_test_MFO = [-10.5019, 15.0042, 21.7354, -32.6804, -8.2202, 37.3939, -6.4299, 40.0, 24.0436, -40.0, 40.0, 40.0, -40.0, 5.7467, 14.29711, -39.7589, 40.0]
        # Pesos_test_MESSI = [-10.6833, 12.7932, 18.9261, 25.4896, 13.0091, 7.4920, -19.0836, 0.7319, -6.7585, -12.5710, 8.6049, 12.3535, 2.0185, -8.2206, 13.3766, 16.0522, 6.9435]
        Weights_test_CPO = [0.4196, -2.6616, 0.3425, -2.0730, -0.9000, 40.0, -0.0781, -1.3872, -0.4704, 40.0, -1.1827, 40.0, -4.0871,	-1.3323, 40.0, 34.5661, 10.9082]
        object_test.function_neural_network_TC(Weights_test_CPO, 1)
        # print(weights)

        Curve_Messi = [0.625, 0.625, 0.625, 0.625, 0.625, 0.625, 0.625, 0.5416666666666666, 0.5416666666666666, 0.5416666666666666, 0.5416666666666666, 0.5416666666666666, 0.5416666666666666, 0.5416666666666666, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]
        curve_PSO = [0.625, 0.5, 0.29166666666666663, 0.29166666666666663, 0.25, 0.20833333333333331, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        curve_MFO = [0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.4583333333333333, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.29166666666666663, 0.29166666666666663, 0.29166666666666663, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.08333333333333333, 0.08333333333333333, 0.08333333333333333, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        curve_CPO = [0.5833333333333333, 0.5833333333333333, 0.5833333333333333, 0.5416666666666666, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.41666666666666663, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331, 0.20833333333333331]
        # One single plot
        plt.figure()
        plt.plot(Curve_Messi, label='GOAT', color='blue')
        plt.plot(curve_PSO, label='PSO', color='green')
        plt.plot(curve_MFO, label='MFO', color='red')
        plt.plot(curve_CPO, label='CPO', color='magenta')

        plt.xlabel('Iterations', fontsize=16)
        plt.ylabel('MSE', fontsize=16)

        plt.legend(fontsize=16)

        plt.grid(True)
        plt.tight_layout()
        plt.show()