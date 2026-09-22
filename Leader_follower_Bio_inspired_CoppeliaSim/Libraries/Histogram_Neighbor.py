""""
@file Histogram_Neighbor.py
@brief Module for refining path planning using histogram and neighbor-based optimization.

This module provides functions to refine path planning solutions using histogram analysis
and best neighbor selection. Includes best_value_bioinspired_histogram for histogram computation,
best_neighbor for refined path planning, and Path_followers for follower trajectories.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)

Release Date:
    MAR 19, 2025

Finally comment:
    Dear reader, for now the right way to run this code is known to Mario, to God, to the Virgin Mary and to the saints
    let us hope that Mario goes on knowing how to run it, and that more people join in so that
    the knowledge left here can grow in the best way.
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
THRESHOLD_HISTOGRAM = 50
INCREMENT_THRESHOLD = 5      # Threshold relaxation applied after each rejected path

CELL_HISTOGRAM_X_M = 1   # Histogram cell size along X (m)
CELL_HISTOGRAM_Y_M = 1   # Histogram cell size along Y (m)

### Search space of the followers path planning inside Path_followers ###
STEP_MAX_PP_FOLLOWER_M = 0.1

### Safety limit: the refinement loop re-plans until the histogram accepts the  ###
### path; an impossible scene would make it loop forever.                       ###
MAX_RETRIES_HISTOGRAM = 50

### Abandonment criterion. A route whose planner stops short of the goal three
### times in a row for the same goal is taken as impossible, and the run ends with
### that stage failed instead of retrying for hours. It happens when a robot is left
### blocked where no route leaves it, as with a fixed n-gon in the 0.90 m corridor of
### scenario 1; the 15 runs of the closed campaign never returned an incomplete route.

MAX_FAILURES_PLANNER = 3


class PathNoFound(RuntimeError):
    """No route to the goal after MAX_FAILURES_PLANNER attempts in a row."""

class Histogram_Neighbor:
    """
    @brief Class for refining path planning with histogram and neighbor optimization.

    This class refines path planning from PSO algorithm using two functions:
    best_value_bioinspired_histogram for histogram in specific space,
    best_neighbor for refined path planning and follower trajectories.
    """

    def best_value_bioinspired_histogram(self, x_position, y_position):

        """"
        The best_value_bioinspired_histogram is used to find the histogram in a specific space
        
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
            histogram_x                = Frequency in each search space in the X axis
            histogram_y                = Frequency in each search space in the Y axis
            plot_histogram_value_x     = Variable to plot the histogram in the X axis
            plot_histogram_value_y     = Variable to plot the histogram in the Y axis
            
        Return:
            
            histogram_x (Float List) = List with the histogram in the X axis
            histogram_y (Float List) = List with the histogram in the Y axis
            
        """""

        ### Init variables ###

        min_x_value = min(x_position)
        min_y_value = min(y_position)

        ### Delta value is modified to xMin and xMax ###

        delta_x = CELL_HISTOGRAM_X_M
        delta_y = CELL_HISTOGRAM_Y_M
        count_history_x = 0
        count_history_y = 0
        cons_x_value = delta_x
        cons_y_value = delta_y
        histogram_x = []
        histogram_y = []
        plot_histogram_value_x = [min_x_value]
        plot_histogram_value_y = [min_y_value]

        ### Read all the X positions ###

        for k in x_position:

            ### If the position in X axis is <= that search space ###

            if k <= min_x_value + cons_x_value:

                count_history_x = count_history_x + 1

            else:

                histogram_x.append(count_history_x)
                plot_histogram_value_x.append(min_x_value + cons_x_value)
                cons_x_value = cons_x_value + delta_x
                count_history_x = 1

        ### Read all the Y positions ###

        for k in y_position:

            ### If the position in X axis is <= that search space ###

            if k <= min_y_value + cons_y_value:

                count_history_y = count_history_y + 1

            else:

                histogram_y.append(count_history_y)
                plot_histogram_value_y.append(min_y_value + cons_y_value)
                cons_y_value = cons_y_value + delta_y
                count_history_y = 1

        ### Update histogram values ###

        histogram_x.append(count_history_x)
        plot_histogram_value_x.append(min_x_value + cons_x_value)
        histogram_y.append(count_history_y)
        plot_histogram_value_y.append(min_y_value + cons_y_value)

        ### Return two list with histogram values ###

        return histogram_x, histogram_y

    def best_neighbor(self, x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k_value, AU, xMax, xMin, select_function, select_scene, max_window = 6):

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
            criterion_stop           = Variable to stop this function
            cadjanela               = Lock window
            window                  = Windows to optimize the path planing using neighbor
            max_window              = Maximum windows to optimize the path planning using neighbor
            min_window              = Minimum windows to optimize the path planning using neighbor
            threshold_histogram       = Threshold Histogram (important variable)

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

        criterion_stop = 1
        cadjanela = 0
        window = 3
        min_window = 2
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

        # histogram_threshold = ((delta_x * delta_y) / xMax) * (x_map + y_map)
        threshold_histogram = THRESHOLD_HISTOGRAM # LOWER this value to enable the refinement (see the constant)
        retries_histogram = 0

        ### Loop to find the best path planning ###

        failures_consecutive = 0

        while criterion_stop == 1:

            ### Get the first path planning using the bioinspired algorithms ###

            if AU == 'PSO':

                BIO_ALgorithm_object.path_incomplete = False

                x_position, y_position = BIO_ALgorithm_object.PSO_PP(x_init_aux[-1], y_init_aux[-1], x_end[k_value][0], y_end[k_value][0], square_value_x, square_value_y, xMax, xMin, select_function)

                ### Abandonment criterion (see MAX_FAILURES_PLANNER) ###

                if getattr(BIO_ALgorithm_object, 'incomplete_path', False):

                    failures_consecutive = failures_consecutive + 1

                    if failures_consecutive >= MAX_FAILURES_PLANNER:
                        raise PathNoFound(
                            f"no route from ({x_init_aux[-1]:.2f}, {y_init_aux[-1]:.2f}) to "
                            f"({x_end[k_value][0]:.2f}, {y_end[k_value][0]:.2f}) after "
                            f"{MAX_FAILURES_PLANNER} planner attempts in a row; the robot is stuck")
                else:
                    failures_consecutive = 0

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
            const_window = 0
            count_optimization = 0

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
                improved = False

                ### For each value in the windows ###

                for k in range(window):

                    index = -k - 2 + const_window

                    ### The window is a fixed 24 points, but the route may be
                    ### shorter than that, and a negative index far enough past the
                    ### start stops wrapping and raises instead. This cost two runs
                    ### of the campaign their fourth stage.

                    if index < -len(x_position) or index >= len(x_position):
                        continue

                    ### calculate the distance between the current point and the neighborns

                    distance_neigh = math.sqrt((end_x - x_position[index]) ** 2 + (
                                end_y - y_position[index]) ** 2)

                    ### The minimum distance is stored ###

                    if distance_neigh < best_neig:

                        end_x_next = x_position[index]
                        end_y_next = y_position[index]
                        best_neig = distance_neigh
                        improved = True

                ### No candidate improved: the window holds nothing usable, so the
                ### route is returned as it stands rather than looping on itself.

                if not improved:
                    print("WARNING: best_neighbor found no better point in the "
                          "window; the route is returned incomplete.", flush=True)
                    break

                ### Update the constant values ###

                fitnees_function = math.sqrt((init_x - end_x_next) ** 2 + (init_y - end_y_next) ** 2)
                const_window = x_position.index(end_x_next)
                best_neig_x.append(end_x_next)
                best_neig_y.append(end_y_next)
                end_x = end_x_next
                end_y = end_y_next
                count_optimization = count_optimization + 1

                ### Guarantor the end of While ###

                if count_optimization >= len(x_position) - max_window:
                    break

            ### Update the optimum path ###

            best_neig_x.append(init_x)
            best_neig_y.append(init_y)

            ### Check the number of points in certain area (Histogram) ###

            hist_x, hist_y = self.best_value_bioinspired_histogram(best_neig_x, best_neig_y)

            ### If the Histogram value is more thath Threshold ###

            if max(hist_x) >= threshold_histogram or max(hist_y) >= threshold_histogram:

                ### Not stop ###

                criterion_stop = 1
                threshold_histogram = threshold_histogram + INCREMENT_THRESHOLD
                ### largest windows ###

                if window <= max_window and cadjanela == 0:

                    window = window + 1

                    if window == max_window:

                        cadjanela = 1

                ### Lowest windows ###

                elif cadjanela == 1:

                    window = window - 1

                    if window == min_window:

                        cadjanela = 0

                ### Safety limit: stop re-planning if the histogram never accepts the path ###

                retries_histogram = retries_histogram + 1

                if retries_histogram >= MAX_RETRIES_HISTOGRAM:
                    print(f"WARNING: the histogram refinement did not converge after "
                          f"{MAX_RETRIES_HISTOGRAM} retries. The last route is accepted "
                          f"(threshold reached = {threshold_histogram}).", flush=True)
                    criterion_stop = 0

            ### If the Histogram value is lower thath Threshold ###

            else:

                criterion_stop = 0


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

        ### Create the Scenery object ###

        object_SC = Scenery.Scenery()
        xMax = STEP_MAX_PP_FOLLOWER_M
        xMin = -STEP_MAX_PP_FOLLOWER_M
        simple_History_x = []
        simple_History_y = []

        ### Read each history robot ###

        for robots_number in range(len(Historic_particles_x)):

            ### Use the final point as init point for each robot ###

            x_init_robot = [Historic_particles_x[robots_number][-1]]
            y_init_robot = [Historic_particles_y[robots_number][-1]]



            ### Get the new path planning for each robot this PP is for arrive to the machine ###

            x_best_neighbor_robot, y_best_neighbor_robot, x_bioinspired, y_bioinspired = self.best_neighbor(x_init_robot, y_init_robot, x_end_inspection[robots_number], y_end_inspection[robots_number], square_value_x, square_value_y, 0, AU, xMax, xMin, select_function, select_scene, max_window = 24)

            if coppeliasim_active == 1:
                path_robot_extended_x = x_best_neighbor_robot
                path_robot_extended_y = y_best_neighbor_robot
            else:
                path_robot_extended_x, path_robot_extended_y = object_SC.generate_points(x_best_neighbor_robot, y_best_neighbor_robot, space=0.03)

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