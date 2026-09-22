""""
@file Histogram_Neighbor.py
@brief Module for refining path planning using histogram and neighbor-based optimization.

This module provides functions to refine path planning solutions using histogram analysis
and best neighbor selection. Includes best_value_bioinspired_histograma for histogram computation,
best_neighbor for refined path planning, and Path_followers for follower trajectories.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)

Release Date:
    MAR 19, 2025

Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)

"""""
import matplotlib.pyplot as plt
import math
import Libraries.Bioinspired_Algorithm as Bioinspired_Algorithm
import Libraries.Scenery as Scenery
import random

### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

### Maximum number of points allowed inside one histogram cell before the path  ###
### is rejected and re-planned. NOTE: with the current value the refinement     ###
### loop never triggers, because a whole path has around 50 points. LOWER this  ###
### value to actually enable the histogram refinement.                          ###
UMBRAL_HISTOGRAMA = 50
INCREMENTO_UMBRAL = 5      # Threshold relaxation applied after each rejected path

CELDA_HISTOGRAMA_X_M = 1   # Histogram cell size along X (m)
CELDA_HISTOGRAMA_Y_M = 1   # Histogram cell size along Y (m)

### Search space of the followers path planning inside Path_followers ###
PASO_MAX_PP_SEGUIDOR_M = 0.1

### Safety limit: the refinement loop re-plans until the histogram accepts the  ###
### path; an impossible scene would make it loop forever.                       ###
MAX_REINTENTOS_HISTOGRAMA = 50

### Abandonment criterion. A route whose planner stops short of the goal three
### times in a row for the same goal is taken as impossible, and the run ends with
### that stage failed instead of retrying for hours. It happens when a robot is left
### blocked where no route leaves it, as with a fixed n-gon in the 0.90 m corridor of
### scenario 1; the 15 runs of the closed campaign never returned an incomplete route.

MAX_FALLOS_PLANIFICADOR = 3


class RutaNoEncontrada(RuntimeError):
    """No route to the goal after MAX_FALLOS_PLANIFICADOR attempts in a row."""

class Histograma_Neighbor:
    """
    @brief Class for refining path planning with histogram and neighbor optimization.

    This class refines path planning from PSO algorithm using two functions:
    best_value_bioinspired_histograma for histogram in specific space,
    best_neighbor for refined path planning and follower trajectories.
    """

    def best_value_bioinspired_histograma(self, x_position, y_position):

        """"
        The best_value_bioinspired_histograma is used to find the histogram in a specific space
        
        Arguments:
            
            x_position (Float List)        = Position path planning in the X axis
            y_position (Float List)        = Position path planning in the Y axis
            
        Init Variables:
        
            min_x_value                 = Minimun value in the X axis
            min_y_value                 = inimun value in the Y axis
            delta_x                     = Space for find the histogram in X axis
            delta_y                     = Space for find the histogram in Y axis
            count_history_x             = Number of points in the search space in the X axis
            count_history_y             = Number of points in the search space in the Y axis
            cons_x_value                = sum of delta_x
            cons_y_value                = sum of delta_y
            histograma_x                = Frequency in each search space in the X axis
            histograma_y                = Frequency in each search space in the Y axis
            plot_histograma_value_x     = Variable to plot the histogram in the X axis
            plot_histograma_value_y     = Variable to plot the histogram in the Y axis
            
        Return:
            
            histograma_x (Float List) = List with the histogram in the X axis
            histograma_y (Float List) = List with the histogram in the Y axis
            
        """""

        ### Init variables ###

        min_x_value = min(x_position)
        min_y_value = min(y_position)

        ### Delta value is modified to xMin and xMax ###

        delta_x = CELDA_HISTOGRAMA_X_M
        delta_y = CELDA_HISTOGRAMA_Y_M
        count_history_x = 0
        count_history_y = 0
        cons_x_value = delta_x
        cons_y_value = delta_y
        histograma_x = []
        histograma_y = []
        plot_histograma_value_x = [min_x_value]
        plot_histograma_value_y = [min_y_value]

        ### Read all the X positions ###

        for k in x_position:

            ### If the position in X axis is <= that search space ###

            if k <= min_x_value + cons_x_value:

                count_history_x = count_history_x + 1

            else:

                histograma_x.append(count_history_x)
                plot_histograma_value_x.append(min_x_value + cons_x_value)
                cons_x_value = cons_x_value + delta_x
                count_history_x = 1

        ### Read al the Y positions ###

        for k in y_position:

            ### If the position in X axis is <= that search space ###

            if k <= min_y_value + cons_y_value:

                count_history_y = count_history_y + 1

            else:

                histograma_y.append(count_history_y)
                plot_histograma_value_y.append(min_y_value + cons_y_value)
                cons_y_value = cons_y_value + delta_y
                count_history_y = 1

        ### Update histogram values ###

        histograma_x.append(count_history_x)
        plot_histograma_value_x.append(min_x_value + cons_x_value)
        histograma_y.append(count_history_y)
        plot_histograma_value_y.append(min_y_value + cons_y_value)

        ### Return two list with histogram values ###

        return histograma_x, histograma_y

    def best_neighbor(self, x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k_value, AU, xMax, xMin, select_function, select_scene, max_janela = 6):

        """"
        The best_neighbor find the refined path planing PSO.

        Arguments:

            x_init_aux     (Float) = Init position path planning in the X axis
            y_init_aux     (Float) = Init position path planning in the Y axis
            x_end          (Float) = Final position path planning in the X axis
            y_end          (float) = Final position path planning in the Y axis
            square_value_x (List Float) = List with all object position in X axis
            square_value_y (List Float) = List with all object position in Y axis
            k_value        (Integer) = current robot.
            AU             (string)  = Algorithm to use PSO or MFO (now)
            xMax           (float)   = up search space for the bio-inspired algorithm
            xMin           (float)   = Lower search space for the bio-inspired algorithm
            select_function (string) = Used to select the fitness function in bio-inspired algorithm 

        Init Variables:

            BIO_ALgorithm_object    = Bioisnpired object
            criterio_stop           = Variable to stop this function
            cadjanela               = Lock janela
            janela                  = Windows to optimize the path planing using neighbor
            max_janela              = Maximum windows to optimize the path planning using neighbor
            min_janela              = Minimum windows to optimize the path planning using neighbor
            umbral_histograma       = Threshold Histogram (important variable)

        Return:

            best_neig_x_send (Float List) = Best path planning points in the X axis
            best_neig_y_send (Float List) = Best path planning points in the Y axis

        """""

        ### Init variables ###
        if AU == 'PSO':
            BIO_ALgorithm_object = Bioinspired_Algorithm.PSO()
        elif AU == 'MFO':
            BIO_ALgorithm_object = Bioinspired_Algorithm.MFO()
        elif AU == 'MESSI':
            BIO_ALgorithm_object = Bioinspired_Algorithm.MESSI()
        elif AU == 'CPO':
            BIO_ALgorithm_object = Bioinspired_Algorithm.CPO()

        criterio_stop = 1
        cadjanela = 0
        janela = 3
        min_janela = 2
        delta_x = 1 # Histogram area
        delta_y = 1 # Histogram area

        if select_scene == "scenario_compared_1":
            x_map = 110
            y_map = 70

        elif select_scene == "scenario_compared_5":
            x_map = 20
            y_map = 20

        elif select_scene == "scenario_compared_6":
            x_map = 30
            y_map = 30

        elif select_scene == "scenario_compared_7":
            x_map = 20
            y_map = 20

        elif select_scene == "scenario_compared_8":
            x_map = 20
            y_map = 20

        else:
            x_map = 10
            y_map = 10

        # umbral_histograma = ((delta_x * delta_y) / xMax) * (x_map + y_map)
        umbral_histograma = UMBRAL_HISTOGRAMA # LOWER this value to enable the refinement (see the constant)
        reintentos_histograma = 0

        ### Loop to find the best path planning ###

        fallos_seguidos = 0

        while criterio_stop == 1:

            ### Get the first path planning using the bioinspired algorithms ###

            if AU == 'PSO':

                BIO_ALgorithm_object.ruta_incompleta = False

                x_position, y_position = BIO_ALgorithm_object.PSO_PP(x_init_aux[-1], y_init_aux[-1], x_end[k_value][0], y_end[k_value][0], square_value_x, square_value_y, xMax, xMin, select_function)

                ### Abandonment criterion (see MAX_FALLOS_PLANIFICADOR) ###

                if getattr(BIO_ALgorithm_object, 'ruta_incompleta', False):

                    fallos_seguidos = fallos_seguidos + 1

                    if fallos_seguidos >= MAX_FALLOS_PLANIFICADOR:
                        raise RutaNoEncontrada(
                            f"no route from ({x_init_aux[-1]:.2f}, {y_init_aux[-1]:.2f}) to "
                            f"({x_end[k_value][0]:.2f}, {y_end[k_value][0]:.2f}) after "
                            f"{MAX_FALLOS_PLANIFICADOR} planner attempts in a row; the robot is stuck")
                else:
                    fallos_seguidos = 0

            elif AU == 'MFO':

                x_position, y_position = BIO_ALgorithm_object.MFO_PP(x_init_aux[-1], y_init_aux[-1], x_end[k_value][0],
                                                                 y_end[k_value][0], square_value_x, square_value_y, xMax, xMin, select_function)

            elif AU == 'MESSI':

                x_position, y_position = BIO_ALgorithm_object.GOAT_PP(x_init_aux[-1], y_init_aux[-1], x_end[k_value][0],
                                                                 y_end[k_value][0], square_value_x, square_value_y, xMax, xMin, select_function)

            elif AU == 'CPO':

                x_position, y_position = BIO_ALgorithm_object.CPO_PP(x_init_aux[-1], y_init_aux[-1], x_end[k_value][0],
                                                                 y_end[k_value][0], square_value_x, square_value_y, xMax, xMin, select_function)

            # plt.plot(x_position,y_position)
            # plt.show()
            ### Get the init and end path ###

            end_y = y_position[-1]
            end_x = x_position[-1]
            init_y = y_position[0]
            init_x = x_position[0]
            fitnees_function = 10000

            best_neig_x = [end_x]
            best_neig_y = [end_y]
            const_janela = 0
            cont_optimization = 0

            ### Find the best path start in the end and end in the init ####

            while fitnees_function >= 0.7:

                best_neig = 1000

                ### Start them on the current point, so that a window where nothing
                ### improves leaves the loop cleanly instead of raising.
                ###
                ### It used to raise: best_neig starts at 1000, and when the path
                ### planning diverges numerically the candidate distances are far
                ### larger than that, so no candidate ever wins and end_x_next stays
                ### unbound. That killed a whole 33-minute run and threw away the
                ### metrics of the three stages that HAD completed.

                end_x_next = end_x
                end_y_next = end_y
                mejoro = False

                ### For each value in the windows ###

                for k in range(janela):

                    indice = -k - 2 + const_janela

                    ### The window is a fixed 24 points, but the route may be
                    ### shorter than that, and a negative index far enough past the
                    ### start stops wrapping and raises instead. This cost two runs
                    ### of the campaign their fourth stage.

                    if indice < -len(x_position) or indice >= len(x_position):
                        continue

                    ### calculate the distance between the current point and the neighborns

                    distance_neigh = math.sqrt((end_x - x_position[indice]) ** 2 + (
                                end_y - y_position[indice]) ** 2)

                    ### The minimum distance is stored ###

                    if distance_neigh < best_neig:

                        end_x_next = x_position[indice]
                        end_y_next = y_position[indice]
                        best_neig = distance_neigh
                        mejoro = True

                ### No candidate improved: the window holds nothing usable, so the
                ### route is returned as it stands rather than looping on itself.

                if not mejoro:
                    print("WARNING: best_neighbor found no better point in the "
                          "window; the route is returned incomplete.", flush=True)
                    break

                ### Update the constant values ###

                fitnees_function = math.sqrt((init_x - end_x_next) ** 2 + (init_y - end_y_next) ** 2)
                const_janela = x_position.index(end_x_next)
                best_neig_x.append(end_x_next)
                best_neig_y.append(end_y_next)
                end_x = end_x_next
                end_y = end_y_next
                cont_optimization = cont_optimization + 1

                ### Guarantor the end of While ###

                if cont_optimization >= len(x_position) - max_janela:
                    break

            ### Update the optimum path ###

            best_neig_x.append(init_x)
            best_neig_y.append(init_y)

            ### Check the number of points in certain area (Histogram) ###

            hist_x, hist_y = self.best_value_bioinspired_histograma(best_neig_x, best_neig_y)

            ### If the Histogram value is more thath Threshold ###

            if max(hist_x) >= umbral_histograma or max(hist_y) >= umbral_histograma:

                ### Not stop ###

                criterio_stop = 1
                umbral_histograma = umbral_histograma + INCREMENTO_UMBRAL
                ### largest windows ###

                if janela <= max_janela and cadjanela == 0:

                    janela = janela + 1

                    if janela == max_janela:

                        cadjanela = 1

                ### Lowest windows ###

                elif cadjanela == 1:

                    janela = janela - 1

                    if janela == min_janela:

                        cadjanela = 0

                ### Safety limit: stop re-planning if the histogram never accepts the path ###

                reintentos_histograma = reintentos_histograma + 1

                if reintentos_histograma >= MAX_REINTENTOS_HISTOGRAMA:
                    print(f"WARNING: the histogram refinement did not converge after "
                          f"{MAX_REINTENTOS_HISTOGRAMA} retries. The last route is accepted "
                          f"(threshold reached = {umbral_histograma}).", flush=True)
                    criterio_stop = 0

            ### If the Histogram value is lower thath Threshold ###

            else:

                criterio_stop = 0


            ### Get the sub optimal path in X and Y axis ###

        best_neig_x_send = best_neig_x[::-1]
        best_neig_y_send = best_neig_y[::-1]


            ### Send the suboptimal path ###

        return best_neig_x_send, best_neig_y_send, x_position, y_position

    def Path_followers(self, Historic_particles_x, Historic_particles_y, path_leader_extended_x, path_leader_extended_y,
                       x_end_inspection, y_end_inspection, square_value_x, square_value_y, x_init_aux, y_init_aux,
                       x_init, y_init, AU, select_function, select_scene,  coppeliasim_active=0):

        """"
        The Path planning for each follower robot

        Arguments:

            Historic_particles_x    (Matriz Float) = Matrix with all position for each robot in the X axis
            Historic_particles_y    (Matriz Float) = Matrix with all position for each robot in the Y axis
            path_leader_extended_x  (List Float)   = List with all position for the leader robot in the X axis
            path_leader_extended_y  (List Float)   = List with all position for the leader robot in the Y axis
            x_end_inspection        (List Float)   = List with all end positions ponts for each robot in X axis
            y_end_inspection        (List Float)   = List with all end positions ponts for each robot in Y axis
            square_value_x          (Matriz Float) = All the objects in the scenario in X axis
            square_value_y          (Matriz Float) = All the objects in the scenario in Y axis
            x_init_aux              (List float)   = List with initial position for each robot in the X axis
            y_init_aux              (List float)   = List with initial position for each robot in the Y axis
            x_init                  (List float)   = List with initial position for each robot in the X axis
            y_init                  (List float)   = List with initial position for each robot in the Y axis
            AU                      (String)       = Algorithm to use PSO or MFO (now)
            select_function         (string)       = Used to select the fitness function in bio-inspired algorithm 
            coppeliasim_active      (int)          = on or off coppelia function

        Return:

            Historic_particles_x    (Matriz Float) = Matrix with all position for each robot in the X axis
            Historic_particles_y    (Matriz Float) = Matrix with all position for each robot in the Y axis
            path_leader_extended_x  (List Float)   = List with all position for the leader robot in the X axis
            path_leader_extended_y  (List Float)   = List with all position for the leader robot in the Y axis
            x_init_aux              (List float)   = List with initial position for each robot in the X axis
            y_init_aux              (List float)   = List with initial position for each robot in the Y axis
            x_init                  (List float)   = List with initial position for each robot in the X axis
            y_init                  (List float)   = List with initial position for each robot in the Y axis
            simple_History_x        (List float)   = List path to inspection simplified in the x axis
            simple_history_y        (List float)   = List path to inspection simplified in the y axis

        """""

        ### Create the Scenary object ###

        object_SC = Scenery.Scenary()
        xMax = PASO_MAX_PP_SEGUIDOR_M
        xMin = -PASO_MAX_PP_SEGUIDOR_M
        simple_History_x = []
        simple_History_y = []

        ### Read each history robot ###

        for robots_number in range(len(Historic_particles_x)):

            ### Use the final point as init point for each robot ###

            x_init_robot = [Historic_particles_x[robots_number][-1]]
            y_init_robot = [Historic_particles_y[robots_number][-1]]



            ### Get the new path planning for each robot this PP is for arrive to the machine ###

            x_best_neighbor_robot, y_best_neighbor_robot, x_bioinspirados, y_bioinspirados = self.best_neighbor(x_init_robot, y_init_robot, x_end_inspection[robots_number], y_end_inspection[robots_number], square_value_x, square_value_y, 0, AU, xMax, xMin, select_function, select_scene, max_janela = 24)

            if coppeliasim_active == 1:
                path_robot_extended_x = x_best_neighbor_robot
                path_robot_extended_y = y_best_neighbor_robot
            else:
                path_robot_extended_x, path_robot_extended_y = object_SC.generar_puntos(x_best_neighbor_robot, y_best_neighbor_robot, espacio=0.03)

            simple_History_y.append(y_best_neighbor_robot)
            simple_History_x.append(x_best_neighbor_robot)

            ### Update the variables ###

            Historic_particles_x[robots_number].extend(path_robot_extended_x)
            Historic_particles_y[robots_number].extend(path_robot_extended_y)
            x_init[robots_number] = Historic_particles_x[robots_number][-1]
            y_init[robots_number] = Historic_particles_y[robots_number][-1]

            ### When read the leader robot ###

            if robots_number == len(Historic_particles_x) - 1:

                path_leader_extended_x.extend(path_robot_extended_x)
                path_leader_extended_y.extend(path_robot_extended_y)
                x_init_aux[-1] = Historic_particles_x[robots_number][-1]
                y_init_aux[-1] = Historic_particles_y[robots_number][-1]

            ### Send the news values for each variable ###

        return Historic_particles_x, Historic_particles_y, path_leader_extended_x, path_leader_extended_y, x_init_aux, y_init_aux, x_init, y_init, simple_History_x, simple_History_y