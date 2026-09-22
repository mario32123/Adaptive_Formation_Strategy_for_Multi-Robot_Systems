""""
Scenery.py

This code present the scenarios used on the EVA-MARIA project in the class Scenery, now just ten scenes are implemented called 
scenario_test_factory from 1 to 10 function, the generar_puntos function is used to obtain more points between line and the scenes to compared with three paper
This scene are scenario_compared from 1 to 8. Finally, this code present an animation in circles for each robot and scenary.

On the class select_scene_class, four functions are implemented, this functions are select_ends_square, select_scene, select_animation and 
select_inspection_values. The first function (select_ends_square) present the end point in the swarm formation, select_scene present the path
for the swarm formation, select_animation present the swarm animation on the scene and the select_inspection_values are the points machine to 
make inspection.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)

Release Date:
    JUL 04, 2024

Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)

"""""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from typing import List, Sequence, Tuple, Iterable, Optional

class Scenary:

    """"
    The Scenary class implement the scenarios used on the EVA-MARIA project. This class just only one scenary called
    scenario_test_factory and the generar_puntos that create more artificial point to simulated the robots.
    """""

    def scenario_test_free(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], point_color_hist = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 1

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""
        ### Used to plot the leader path (0) or not (1) ###

        only_plot = 0

        ### First object on the scenary ###

        min_object_1_x = 0
        max_object_1_x = 1.8
        min_object_1_y = 6.2
        max_object_1_y = 10

        ### Second object on the scenary ###

        min_object_2_x = 4.2
        max_object_2_x = 6.8
        min_object_2_y = 6.2
        max_object_2_y = 10

        ### Third object on the scenary ###

        min_object_3_x = 0
        max_object_3_x = 6.8
        min_object_3_y = 0.5
        max_object_3_y = 3.8

        ### Machine object on the scenary ###

        min_object_1_machine_x = 9.3
        max_object_1_machine_x = 10
        min_object_1_machine_y = 4
        max_object_1_machine_y = 8

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, max_object_2_y, min_object_2_y]

        ### Machine object on the scenary in a list ###

        object_x8 = [min_object_1_machine_x, max_object_1_machine_x, max_object_1_machine_x, min_object_1_machine_x, min_object_1_machine_x]
        object_y8 = [min_object_1_machine_y, min_object_1_machine_y, max_object_1_machine_y, max_object_1_machine_y, min_object_1_machine_y]

        ### Third object on the scenary in a list ###

        object_x7 = [min_object_3_x, max_object_3_x, max_object_3_x, min_object_3_x, min_object_3_x]
        object_y7 = [min_object_3_y, min_object_3_y, max_object_3_y, max_object_3_y, min_object_3_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x],
                          [min_object_3_x, max_object_3_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_object_1_machine_x, max_object_1_machine_x]]
        square_value_y = [[min_rigth_object_y, max_rigth_object_y], [min_up_object_y, max_up_object_y],
                          [min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y],
                          [min_object_3_y, max_object_3_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_object_1_machine_y, max_object_1_machine_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_x1, object_y1, label='Object_1', color='red')
            ax.plot(object_x2, object_y2, label='Object_2', color='red')
            ax.plot(object_x7, object_y7, label='Object_3', color='red')
            ax.plot(object_x8, object_y8, label='Object_3', color='cyan')

            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)

            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                # Asegurar que point_color_hist tenga la misma cantidad de sublistas
                while len(point_color_hist) < len(Historic_particles_x):
                    point_color_hist.append([])

                for i in range(len(Historic_particles_x)):
                    expected_len = len(Historic_particles_x[i])
                    current_len = len(point_color_hist[i])

                    # Determinar cuántos valores faltan
                    missing = expected_len - current_len

                    if missing > 0:
                        # Rellenar con 'r' para todos menos el último
                        fill_value = 'b' if i == len(Historic_particles_x) - 1 else 'r'
                        point_color_hist[i].extend([fill_value] * missing)

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]
                            color = point_color_hist[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]
                            color = point_color_hist[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circle_aux.set_color(color)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)


            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_1(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], point_color_hist = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 1

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""
        ### Used to plot the leader path (0) or not (1) ###

        only_plot = 0

        ### First object on the scenary ###

        min_object_1_x = 3
        max_object_1_x = 6
        min_object_1_y = 0.5
        max_object_1_y = 3

        ### Second object on the scenary ###

        min_object_2_x = 2
        max_object_2_x = 8
        min_object_2_y = 5
        max_object_2_y = 6

        ### Third object on the scenary ###

        min_object_3_x = 3
        max_object_3_x = 6
        min_object_3_y = 8
        max_object_3_y = 10

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 1 ###

        min_machine_1_x = 7
        max_machine_1_x = 7.5
        min_machine_1_y = 2.5
        max_machine_1_y = 3

        ### Machine 2 ###

        min_machine_2_x = 9
        max_machine_2_x = 9.5
        min_machine_2_y = 2.5
        max_machine_2_y = 3

        ### Machine 3 ###

        min_machine_3_x = 8
        max_machine_3_x = 8.5
        min_machine_3_y = 1
        max_machine_3_y = 1.5

        ### Machine 4 ###

        min_machine_4_x = 7
        max_machine_4_x = 7.5
        min_machine_4_y = 9
        max_machine_4_y = 9.5

        ### Machine 5 ###

        min_machine_5_x = 8
        max_machine_5_x = 8.5
        min_machine_5_y = 9
        max_machine_5_y = 9.5

        ### Machine 6 ###

        min_machine_6_x = 9
        max_machine_6_x = 9.5
        min_machine_6_y = 9
        max_machine_6_y = 9.5

        ### Machine 7 ###

        min_machine_7_x = 2
        max_machine_7_x = 2.5
        min_machine_7_y = 9
        max_machine_7_y = 9.5

        ### Machine 8 ###

        min_machine_8_x = 0.5
        max_machine_8_x = 1
        min_machine_8_y = 9
        max_machine_8_y = 9.5

        ### Machine 9 ###

        min_machine_9_x = 0.5
        max_machine_9_x = 1
        min_machine_9_y = 7
        max_machine_9_y = 7.5

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, max_object_2_y, min_object_2_y]

        ### Third object on the scenary in a list ###

        object_x7 = [min_object_3_x, max_object_3_x, max_object_3_x, min_object_3_x, min_object_3_x]
        object_y7 = [min_object_3_y, min_object_3_y, max_object_3_y, max_object_3_y, min_object_3_y]

        ### Machine 1 object on the scenario in a list ###

        object_machine_1_x = [min_machine_1_x, max_machine_1_x, max_machine_1_x, min_machine_1_x, min_machine_1_x]
        object_machine_1_y = [min_machine_1_y, min_machine_1_y, max_machine_1_y, max_machine_1_y, min_machine_1_y]

        ### Machine 2 object on the scenario in a list ###

        object_machine_2_x = [min_machine_2_x, max_machine_2_x, max_machine_2_x, min_machine_2_x, min_machine_2_x]
        object_machine_2_y = [min_machine_2_y, min_machine_2_y, max_machine_2_y, max_machine_2_y, min_machine_2_y]

        ### Machine 3 object on the scenario in a list ###

        object_machine_3_x = [min_machine_3_x, max_machine_3_x, max_machine_3_x, min_machine_3_x, min_machine_3_x]
        object_machine_3_y = [min_machine_3_y, min_machine_3_y, max_machine_3_y, max_machine_3_y, min_machine_3_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_object_3_x, max_object_3_x], [min_machine_1_x, max_machine_1_x],
                          [min_machine_2_x, max_machine_2_x], [min_machine_3_x, max_machine_3_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_object_3_y, max_object_3_y], [min_machine_1_y, max_machine_1_y],
                          [min_machine_2_y, max_machine_2_y], [min_machine_3_y, max_machine_3_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x2, object_y2, label='Object_2', color='blue')
            ax.plot(object_x7, object_y7, label='Object_3', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_1_x, object_machine_1_y, label='machine_1', color='cyan')
            ax.plot(object_machine_2_x, object_machine_2_y, label='machine_2', color='cyan')
            ax.plot(object_machine_3_x, object_machine_3_y, label='machine_3', color='cyan')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')

            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)

            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                # Asegurar que point_color_hist tenga la misma cantidad de sublistas
                while len(point_color_hist) < len(Historic_particles_x):
                    point_color_hist.append([])

                for i in range(len(Historic_particles_x)):
                    expected_len = len(Historic_particles_x[i])
                    current_len = len(point_color_hist[i])

                    # Determinar cuántos valores faltan
                    missing = expected_len - current_len

                    if missing > 0:
                        # Rellenar con 'r' para todos menos el último
                        fill_value = 'b' if i == len(Historic_particles_x) - 1 else 'r'
                        point_color_hist[i].extend([fill_value] * missing)

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]
                            color = point_color_hist[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]
                            color = point_color_hist[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circle_aux.set_color(color)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)


            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_2(self, plot_scenario = 0,  best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 2

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 1

        ### First object on the scenary ###

        min_object_1_x = 2.5
        max_object_1_x = 6.5
        min_object_1_y = 4
        max_object_1_y = 7.5

        ### Second object on the scenary ###

        min_object_2_x = 4
        max_object_2_x = 8
        min_object_2_y = 2.5
        max_object_2_y = 6

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 4 ###

        min_machine_4_x = 7
        max_machine_4_x = 7.5
        min_machine_4_y = 0.5
        max_machine_4_y = 1

        ### Machine 5 ###

        min_machine_5_x = 8
        max_machine_5_x = 8.5
        min_machine_5_y = 0.5
        max_machine_5_y = 1

        ### Machine 6 ###

        min_machine_6_x = 9
        max_machine_6_x = 9.5
        min_machine_6_y = 0.5
        max_machine_6_y = 1

        ### Machine 7 ###

        min_machine_7_x = 7
        max_machine_7_x = 7.5
        min_machine_7_y = 8.5
        max_machine_7_y = 9

        ### Machine 8 ###

        min_machine_8_x = 8.5
        max_machine_8_x = 9
        min_machine_8_y = 9
        max_machine_8_y = 9.5

        ### Machine 9 ###

        min_machine_9_x = 9
        max_machine_9_x = 9.5
        min_machine_9_y = 7.5
        max_machine_9_y = 8

        ### Machine 10 ###

        min_machine_10_x = 0.5
        max_machine_10_x = 1
        min_machine_10_y = 9
        max_machine_10_y = 9.5

        ### Machine 11 ###

        min_machine_11_x = 2
        max_machine_11_x = 2.5
        min_machine_11_y = 9
        max_machine_11_y = 9.5

        ### Machine 12 ###

        min_machine_12_x = 0.5
        max_machine_12_x = 1
        min_machine_12_y = 7.5
        max_machine_12_y = 8

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, min_object_2_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Machine 10 object on the scenario in a list ###

        object_machine_10_x = [min_machine_10_x, max_machine_10_x, max_machine_10_x, min_machine_10_x, min_machine_10_x]
        object_machine_10_y = [min_machine_10_y, min_machine_10_y, max_machine_10_y, max_machine_10_y, min_machine_10_y]

        ### Machine 11 object on the scenario in a list ###

        object_machine_11_x = [min_machine_11_x, max_machine_11_x, max_machine_11_x, min_machine_11_x, min_machine_11_x]
        object_machine_11_y = [min_machine_11_y, min_machine_11_y, max_machine_11_y, max_machine_11_y, min_machine_11_y]

        ### Machine 12 object on the scenario in a list ###

        object_machine_12_x = [min_machine_12_x, max_machine_12_x, max_machine_12_x, min_machine_12_x, min_machine_12_x]
        object_machine_12_y = [min_machine_12_y, min_machine_12_y, max_machine_12_y, max_machine_12_y, min_machine_12_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x], [min_machine_10_x, max_machine_10_x],
                          [min_machine_11_x, max_machine_11_x], [min_machine_12_x, max_machine_12_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y], [min_machine_10_y, max_machine_10_y],
                          [min_machine_11_y, max_machine_11_y], [min_machine_12_y, max_machine_12_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x2, object_y2, label='Object_2', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')
            ax.plot(object_machine_10_x, object_machine_10_y, label='machine_10', color='cyan')
            ax.plot(object_machine_11_x, object_machine_11_y, label='machine_11', color='cyan')
            ax.plot(object_machine_12_x, object_machine_12_y, label='machine_12', color='cyan')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_3(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 3

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### First object on the scenary ###

        min_object_1_x = 2.5
        max_object_1_x = 4
        min_object_1_y = 5
        max_object_1_y = 6.5

        ### Second object on the scenary ###

        min_object_2_x = 5.5
        max_object_2_x = 7
        min_object_2_y = 5
        max_object_2_y = 6.5

        ### Third object on the scenary ###

        min_object_3_x = 2.5
        max_object_3_x = 4
        min_object_3_y = 2
        max_object_3_y = 3.5

        ### 4 object on the scenary ###

        min_object_4_x = 5.5
        max_object_4_x = 7
        min_object_4_y = 2
        max_object_4_y = 3.5

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 4 ###

        min_machine_4_x = 7
        max_machine_4_x = 7.5
        min_machine_4_y = 0.5
        max_machine_4_y = 1

        ### Machine 5 ###

        min_machine_5_x = 8
        max_machine_5_x = 8.5
        min_machine_5_y = 0.5
        max_machine_5_y = 1

        ### Machine 6 ###

        min_machine_6_x = 9
        max_machine_6_x = 9.5
        min_machine_6_y = 0.5
        max_machine_6_y = 1

        ### Machine 7 ###

        min_machine_7_x = 7
        max_machine_7_x = 7.5
        min_machine_7_y = 8.5
        max_machine_7_y = 9

        ### Machine 8 ###

        min_machine_8_x = 8.5
        max_machine_8_x = 9
        min_machine_8_y = 9
        max_machine_8_y = 9.5

        ### Machine 9 ###

        min_machine_9_x = 9
        max_machine_9_x = 9.5
        min_machine_9_y = 7.5
        max_machine_9_y = 8

        ### Machine 10 ###

        min_machine_10_x = 0.5
        max_machine_10_x = 1
        min_machine_10_y = 9
        max_machine_10_y = 9.5

        ### Machine 11 ###

        min_machine_11_x = 2
        max_machine_11_x = 2.5
        min_machine_11_y = 9
        max_machine_11_y = 9.5

        ### Machine 12 ###

        min_machine_12_x = 0.5
        max_machine_12_x = 1
        min_machine_12_y = 7.5
        max_machine_12_y = 8

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, max_object_2_y, min_object_2_y]

        ### Third object on the scenary in a list ###

        object_x7 = [min_object_3_x, max_object_3_x, max_object_3_x, min_object_3_x, min_object_3_x]
        object_y7 = [min_object_3_y, min_object_3_y, max_object_3_y, max_object_3_y, min_object_3_y]

        ### 8 object on the scenary in a list ###

        object_x8 = [min_object_4_x, max_object_4_x, max_object_4_x, min_object_4_x, min_object_4_x]
        object_y8 = [min_object_4_y, min_object_4_y, max_object_4_y, max_object_4_y, min_object_4_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Machine 10 object on the scenario in a list ###

        object_machine_10_x = [min_machine_10_x, max_machine_10_x, max_machine_10_x, min_machine_10_x, min_machine_10_x]
        object_machine_10_y = [min_machine_10_y, min_machine_10_y, max_machine_10_y, max_machine_10_y, min_machine_10_y]

        ### Machine 11 object on the scenario in a list ###

        object_machine_11_x = [min_machine_11_x, max_machine_11_x, max_machine_11_x, min_machine_11_x, min_machine_11_x]
        object_machine_11_y = [min_machine_11_y, min_machine_11_y, max_machine_11_y, max_machine_11_y, min_machine_11_y]

        ### Machine 12 object on the scenario in a list ###

        object_machine_12_x = [min_machine_12_x, max_machine_12_x, max_machine_12_x, min_machine_12_x, min_machine_12_x]
        object_machine_12_y = [min_machine_12_y, min_machine_12_y, max_machine_12_y, max_machine_12_y, min_machine_12_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_object_3_x, max_object_3_x], [min_object_4_x, max_object_4_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x], [min_machine_10_x, max_machine_10_x],
                          [min_machine_11_x, max_machine_11_x], [min_machine_12_x, max_machine_12_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_object_3_y, max_object_3_y], [min_object_4_y, max_object_4_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y], [min_machine_10_y, max_machine_10_y],
                          [min_machine_11_y, max_machine_11_y], [min_machine_12_y, max_machine_12_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x2, object_y2, label='Object_2', color='blue')
            ax.plot(object_x7, object_y7, label='Object_3', color='blue')
            ax.plot(object_x8, object_y8, label='Object_4', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')
            ax.plot(object_machine_10_x, object_machine_10_y, label='machine_10', color='cyan')
            ax.plot(object_machine_11_x, object_machine_11_y, label='machine_11', color='cyan')
            ax.plot(object_machine_12_x, object_machine_12_y, label='machine_12', color='cyan')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_4(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 4

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""
        only_plot = 1

        ### First object on the scenary ###

        min_object_1_x = 3
        max_object_1_x = 7
        min_object_1_y = 3
        max_object_1_y = 7

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5


        ### Machine 4 ###

        min_machine_4_x = 7
        max_machine_4_x = 7.5
        min_machine_4_y = 0.5
        max_machine_4_y = 1

        ### Machine 5 ###

        min_machine_5_x = 8
        max_machine_5_x = 8.5
        min_machine_5_y = 0.5
        max_machine_5_y = 1

        ### Machine 6 ###

        min_machine_6_x = 9
        max_machine_6_x = 9.5
        min_machine_6_y = 0.5
        max_machine_6_y = 1

        ### Machine 7 ###

        min_machine_7_x = 7
        max_machine_7_x = 7.5
        min_machine_7_y = 8.5
        max_machine_7_y = 9

        ### Machine 8 ###

        min_machine_8_x = 8.5
        max_machine_8_x = 9
        min_machine_8_y = 9
        max_machine_8_y = 9.5

        ### Machine 9 ###

        min_machine_9_x = 9
        max_machine_9_x = 9.5
        min_machine_9_y = 7.5
        max_machine_9_y = 8

        ### Machine 10 ###

        min_machine_10_x = 0.5
        max_machine_10_x = 1
        min_machine_10_y = 9
        max_machine_10_y = 9.5

        ### Machine 11 ###

        min_machine_11_x = 2
        max_machine_11_x = 2.5
        min_machine_11_y = 9
        max_machine_11_y = 9.5

        ### Machine 12 ###

        min_machine_12_x = 0.5
        max_machine_12_x = 1
        min_machine_12_y = 7.5
        max_machine_12_y = 8

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Machine 10 object on the scenario in a list ###

        object_machine_10_x = [min_machine_10_x, max_machine_10_x, max_machine_10_x, min_machine_10_x, min_machine_10_x]
        object_machine_10_y = [min_machine_10_y, min_machine_10_y, max_machine_10_y, max_machine_10_y, min_machine_10_y]

        ### Machine 11 object on the scenario in a list ###

        object_machine_11_x = [min_machine_11_x, max_machine_11_x, max_machine_11_x, min_machine_11_x, min_machine_11_x]
        object_machine_11_y = [min_machine_11_y, min_machine_11_y, max_machine_11_y, max_machine_11_y, min_machine_11_y]

        ### Machine 12 object on the scenario in a list ###

        object_machine_12_x = [min_machine_12_x, max_machine_12_x, max_machine_12_x, min_machine_12_x, min_machine_12_x]
        object_machine_12_y = [min_machine_12_y, min_machine_12_y, max_machine_12_y, max_machine_12_y, min_machine_12_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x], [min_machine_10_x, max_machine_10_x],
                          [min_machine_11_x, max_machine_11_x], [min_machine_12_x, max_machine_12_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y], [min_machine_10_y, max_machine_10_y],
                          [min_machine_11_y, max_machine_11_y], [min_machine_12_y, max_machine_12_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')
            ax.plot(object_machine_10_x, object_machine_10_y, label='machine_10', color='cyan')
            ax.plot(object_machine_11_x, object_machine_11_y, label='machine_11', color='cyan')
            ax.plot(object_machine_12_x, object_machine_12_y, label='machine_12', color='cyan')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_5(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 5

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 1

        ### First object on the scenary ###

        min_object_1_x = 0
        max_object_1_x = 3.5
        min_object_1_y = 2.5
        max_object_1_y = 7.5

        ### Second object on the scenary ###

        min_object_2_x = 6.5
        max_object_2_x = 10
        min_object_2_y = 2.5
        max_object_2_y = 7.5

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 4 ###

        min_machine_4_x = 7
        max_machine_4_x = 7.5
        min_machine_4_y = 0.5
        max_machine_4_y = 1

        ### Machine 5 ###

        min_machine_5_x = 8
        max_machine_5_x = 8.5
        min_machine_5_y = 0.5
        max_machine_5_y = 1

        ### Machine 6 ###

        min_machine_6_x = 9
        max_machine_6_x = 9.5
        min_machine_6_y = 0.5
        max_machine_6_y = 1

        ### Machine 7 ###

        min_machine_7_x = 9
        max_machine_7_x = 9.5
        min_machine_7_y = 9.5
        max_machine_7_y = 10

        ### Machine 8 ###

        min_machine_8_x = 8
        max_machine_8_x = 8.5
        min_machine_8_y = 9.5
        max_machine_8_y = 10

        ### Machine 9 ###

        min_machine_9_x = 7
        max_machine_9_x = 7.5
        min_machine_9_y = 9.5
        max_machine_9_y = 10

        ### Machine 10 ###

        min_machine_10_x = 0.5
        max_machine_10_x = 1
        min_machine_10_y = 9.5
        max_machine_10_y = 10

        ### Machine 11 ###

        min_machine_11_x = 1.5
        max_machine_11_x = 2
        min_machine_11_y = 9.5
        max_machine_11_y = 10

        ### Machine 12 ###

        min_machine_12_x = 2.5
        max_machine_12_x = 3
        min_machine_12_y = 9.5
        max_machine_12_y = 10

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, max_object_2_y, min_object_2_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Machine 10 object on the scenario in a list ###

        object_machine_10_x = [min_machine_10_x, max_machine_10_x, max_machine_10_x, min_machine_10_x, min_machine_10_x]
        object_machine_10_y = [min_machine_10_y, min_machine_10_y, max_machine_10_y, max_machine_10_y, min_machine_10_y]

        ### Machine 11 object on the scenario in a list ###

        object_machine_11_x = [min_machine_11_x, max_machine_11_x, max_machine_11_x, min_machine_11_x, min_machine_11_x]
        object_machine_11_y = [min_machine_11_y, min_machine_11_y, max_machine_11_y, max_machine_11_y, min_machine_11_y]

        ### Machine 12 object on the scenario in a list ###

        object_machine_12_x = [min_machine_12_x, max_machine_12_x, max_machine_12_x, min_machine_12_x, min_machine_12_x]
        object_machine_12_y = [min_machine_12_y, min_machine_12_y, max_machine_12_y, max_machine_12_y, min_machine_12_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x], [min_machine_10_x, max_machine_10_x],
                          [min_machine_11_x, max_machine_11_x], [min_machine_12_x, max_machine_12_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y], [min_machine_10_y, max_machine_10_y],
                          [min_machine_11_y, max_machine_11_y], [min_machine_12_y, max_machine_12_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x2, object_y2, label='Object_2', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')
            ax.plot(object_machine_10_x, object_machine_10_y, label='machine_10', color='cyan')
            ax.plot(object_machine_11_x, object_machine_11_y, label='machine_11', color='cyan')
            ax.plot(object_machine_12_x, object_machine_12_y, label='machine_12', color='cyan')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_6(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 6

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### First object on the scenary ###

        min_object_1_x = 4
        max_object_1_x = 6
        min_object_1_y = 2
        max_object_1_y = 8

        ### Second object on the scenary ###

        min_object_2_x = 2
        max_object_2_x = 4
        min_object_2_y = 4
        max_object_2_y = 6

        ### Third object on the scenary ###

        min_object_3_x = 6
        max_object_3_x = 8
        min_object_3_y = 4
        max_object_3_y = 6

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 1 ###

        min_machine_1_x = 9.5
        max_machine_1_x = 10
        min_machine_1_y = 2.5
        max_machine_1_y = 3

        ### Machine 2 ###

        min_machine_2_x = 9.5
        max_machine_2_x = 10
        min_machine_2_y = 1.5
        max_machine_2_y = 2

        ### Machine 3 ###

        min_machine_3_x = 9.5
        max_machine_3_x = 10
        min_machine_3_y = 0.5
        max_machine_3_y = 1

        ### Machine 4 ###

        min_machine_4_x = 7
        max_machine_4_x = 7.5
        min_machine_4_y = 9.5
        max_machine_4_y = 10

        ### Machine 5 ###

        min_machine_5_x = 8
        max_machine_5_x = 8.5
        min_machine_5_y = 9.5
        max_machine_5_y = 10

        ### Machine 6 ###

        min_machine_6_x = 9
        max_machine_6_x = 9.5
        min_machine_6_y = 9.5
        max_machine_6_y = 10

        ### Machine 7 ###

        min_machine_7_x = 2
        max_machine_7_x = 2.5
        min_machine_7_y = 9
        max_machine_7_y = 9.5

        ### Machine 8 ###

        min_machine_8_x = 0.5
        max_machine_8_x = 1
        min_machine_8_y = 9
        max_machine_8_y = 9.5

        ### Machine 9 ###

        min_machine_9_x = 0.5
        max_machine_9_x = 1
        min_machine_9_y = 7
        max_machine_9_y = 7.5

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, max_object_2_y, min_object_2_y]

        ### Third object on the scenary in a list ###

        object_x7 = [min_object_3_x, max_object_3_x, max_object_3_x, min_object_3_x, min_object_3_x]
        object_y7 = [min_object_3_y, min_object_3_y, max_object_3_y, max_object_3_y, min_object_3_y]

        ### Machine 1 object on the scenario in a list ###

        object_machine_1_x = [min_machine_1_x, max_machine_1_x, max_machine_1_x, min_machine_1_x, min_machine_1_x]
        object_machine_1_y = [min_machine_1_y, min_machine_1_y, max_machine_1_y, max_machine_1_y, min_machine_1_y]

        ### Machine 2 object on the scenario in a list ###

        object_machine_2_x = [min_machine_2_x, max_machine_2_x, max_machine_2_x, min_machine_2_x, min_machine_2_x]
        object_machine_2_y = [min_machine_2_y, min_machine_2_y, max_machine_2_y, max_machine_2_y, min_machine_2_y]

        ### Machine 3 object on the scenario in a list ###

        object_machine_3_x = [min_machine_3_x, max_machine_3_x, max_machine_3_x, min_machine_3_x, min_machine_3_x]
        object_machine_3_y = [min_machine_3_y, min_machine_3_y, max_machine_3_y, max_machine_3_y, min_machine_3_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_object_3_x, max_object_3_x], [min_machine_1_x, max_machine_1_x],
                          [min_machine_2_x, max_machine_2_x], [min_machine_3_x, max_machine_3_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_object_3_y, max_object_3_y], [min_machine_1_y, max_machine_1_y],
                          [min_machine_2_y, max_machine_2_y], [min_machine_3_y, max_machine_3_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x2, object_y2, label='Object_2', color='blue')
            ax.plot(object_x7, object_y7, label='Object_3', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_1_x, object_machine_1_y, label='machine_1', color='cyan')
            ax.plot(object_machine_2_x, object_machine_2_y, label='machine_2', color='cyan')
            ax.plot(object_machine_3_x, object_machine_3_y, label='machine_3', color='cyan')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')
            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_7(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 7
        
        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 1

        ### First object on the scenary ###

        min_object_1_x = 0
        max_object_1_x = 3
        min_object_1_y = 2.5
        max_object_1_y = 5.5

        ### Second object on the scenary ###

        min_object_2_x = 7
        max_object_2_x = 10
        min_object_2_y = 2.5
        max_object_2_y = 5.5

        ### Third object on the scenary ###

        min_object_3_x = 3
        max_object_3_x = 7
        min_object_3_y = 7
        max_object_3_y = 10

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 1 ###

        min_machine_1_x = 7.5
        max_machine_1_x = 8
        min_machine_1_y = 0.5
        max_machine_1_y = 1

        ### Machine 2 ###

        min_machine_2_x = 8.5
        max_machine_2_x = 9
        min_machine_2_y = 0.5
        max_machine_2_y = 1

        ### Machine 3 ###

        min_machine_3_x = 9.5
        max_machine_3_x = 10
        min_machine_3_y = 0.5
        max_machine_3_y = 1

        ### Machine 4 ###

        min_machine_4_x = 9.5
        max_machine_4_x = 10
        min_machine_4_y = 9
        max_machine_4_y = 9.5

        ### Machine 5 ###

        min_machine_5_x = 9.5
        max_machine_5_x = 10
        min_machine_5_y = 8
        max_machine_5_y = 8.5

        ### Machine 6 ###

        min_machine_6_x = 9.5
        max_machine_6_x = 10
        min_machine_6_y = 7
        max_machine_6_y = 7.5

        ### Machine 7 ###

        min_machine_7_x = 2
        max_machine_7_x = 2.5
        min_machine_7_y = 9
        max_machine_7_y = 9.5

        ### Machine 8 ###

        min_machine_8_x = 0.5
        max_machine_8_x = 1
        min_machine_8_y = 9
        max_machine_8_y = 9.5

        ### Machine 9 ###

        min_machine_9_x = 0.5
        max_machine_9_x = 1
        min_machine_9_y = 7
        max_machine_9_y = 7.5

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, max_object_2_y, min_object_2_y]

        ### Third object on the scenary in a list ###

        object_x7 = [min_object_3_x, max_object_3_x, max_object_3_x, min_object_3_x, min_object_3_x]
        object_y7 = [min_object_3_y, min_object_3_y, max_object_3_y, max_object_3_y, min_object_3_y]

        ### Machine 1 object on the scenario in a list ###

        object_machine_1_x = [min_machine_1_x, max_machine_1_x, max_machine_1_x, min_machine_1_x, min_machine_1_x]
        object_machine_1_y = [min_machine_1_y, min_machine_1_y, max_machine_1_y, max_machine_1_y, min_machine_1_y]

        ### Machine 2 object on the scenario in a list ###

        object_machine_2_x = [min_machine_2_x, max_machine_2_x, max_machine_2_x, min_machine_2_x, min_machine_2_x]
        object_machine_2_y = [min_machine_2_y, min_machine_2_y, max_machine_2_y, max_machine_2_y, min_machine_2_y]

        ### Machine 3 object on the scenario in a list ###

        object_machine_3_x = [min_machine_3_x, max_machine_3_x, max_machine_3_x, min_machine_3_x, min_machine_3_x]
        object_machine_3_y = [min_machine_3_y, min_machine_3_y, max_machine_3_y, max_machine_3_y, min_machine_3_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_object_3_x, max_object_3_x], [min_machine_1_x, max_machine_1_x],
                          [min_machine_2_x, max_machine_2_x], [min_machine_3_x, max_machine_3_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_object_3_y, max_object_3_y], [min_machine_1_y, max_machine_1_y],
                          [min_machine_2_y, max_machine_2_y], [min_machine_3_y, max_machine_3_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x2, object_y2, label='Object_2', color='blue')
            ax.plot(object_x7, object_y7, label='Object_3', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_1_x, object_machine_1_y, label='machine_1', color='cyan')
            ax.plot(object_machine_2_x, object_machine_2_y, label='machine_2', color='cyan')
            ax.plot(object_machine_3_x, object_machine_3_y, label='machine_3', color='cyan')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_8(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 8

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### First object on the scenary ###

        min_object_1_x = 3.5
        max_object_1_x = 6.5
        min_object_1_y = 4
        max_object_1_y = 6

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 4 ###

        min_machine_4_x = 7
        max_machine_4_x = 7.5
        min_machine_4_y = 0.5
        max_machine_4_y = 1

        ### Machine 5 ###

        min_machine_5_x = 8
        max_machine_5_x = 8.5
        min_machine_5_y = 0.5
        max_machine_5_y = 1

        ### Machine 6 ###

        min_machine_6_x = 9
        max_machine_6_x = 9.5
        min_machine_6_y = 0.5
        max_machine_6_y = 1

        ### Machine 10 ###

        min_machine_10_x = 0.5
        max_machine_10_x = 1
        min_machine_10_y = 9
        max_machine_10_y = 9.5

        ### Machine 11 ###

        min_machine_11_x = 2
        max_machine_11_x = 2.5
        min_machine_11_y = 9
        max_machine_11_y = 9.5

        ### Machine 12 ###

        min_machine_12_x = 0.5
        max_machine_12_x = 1
        min_machine_12_y = 7.5
        max_machine_12_y = 8

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 10 object on the scenario in a list ###

        object_machine_10_x = [min_machine_10_x, max_machine_10_x, max_machine_10_x, min_machine_10_x, min_machine_10_x]
        object_machine_10_y = [min_machine_10_y, min_machine_10_y, max_machine_10_y, max_machine_10_y, min_machine_10_y]

        ### Machine 11 object on the scenario in a list ###

        object_machine_11_x = [min_machine_11_x, max_machine_11_x, max_machine_11_x, min_machine_11_x, min_machine_11_x]
        object_machine_11_y = [min_machine_11_y, min_machine_11_y, max_machine_11_y, max_machine_11_y, min_machine_11_y]

        ### Machine 12 object on the scenario in a list ###

        object_machine_12_x = [min_machine_12_x, max_machine_12_x, max_machine_12_x, min_machine_12_x, min_machine_12_x]
        object_machine_12_y = [min_machine_12_y, min_machine_12_y, max_machine_12_y, max_machine_12_y, min_machine_12_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_10_x, max_machine_10_x],
                          [min_machine_11_x, max_machine_11_x], [min_machine_12_x, max_machine_12_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_10_y, max_machine_10_y],
                          [min_machine_11_y, max_machine_11_y], [min_machine_12_y, max_machine_12_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='cyan')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_10_x, object_machine_10_y, label='machine_10', color='cyan')
            ax.plot(object_machine_11_x, object_machine_11_y, label='machine_11', color='cyan')
            ax.plot(object_machine_12_x, object_machine_12_y, label='machine_12', color='cyan')
            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_9(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 9

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### First object on the scenary ###

        min_object_1_x = 4
        max_object_1_x = 6
        min_object_1_y = 0.5
        max_object_1_y = 7

        ### Second object on the scenary ###

        min_object_2_x = 0
        max_object_2_x = 2
        min_object_2_y = 4.5
        max_object_2_y = 5

        ### Third object on the scenary ###

        min_object_3_x = 8
        max_object_3_x = 10
        min_object_3_y = 4.5
        max_object_3_y = 5

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 1 ###

        min_machine_1_x = 7.5
        max_machine_1_x = 8
        min_machine_1_y = 0.5
        max_machine_1_y = 1

        ### Machine 2 ###

        min_machine_2_x = 8.5
        max_machine_2_x = 9
        min_machine_2_y = 0.5
        max_machine_2_y = 1

        ### Machine 3 ###

        min_machine_3_x = 9.5
        max_machine_3_x = 10
        min_machine_3_y = 0.5
        max_machine_3_y = 1

        ### Machine 4 ###

        min_machine_4_x = 9.5
        max_machine_4_x = 10
        min_machine_4_y = 9
        max_machine_4_y = 9.5

        ### Machine 5 ###

        min_machine_5_x = 9.5
        max_machine_5_x = 10
        min_machine_5_y = 8
        max_machine_5_y = 8.5

        ### Machine 6 ###

        min_machine_6_x = 9.5
        max_machine_6_x = 10
        min_machine_6_y = 7
        max_machine_6_y = 7.5

        ### Machine 7 ###

        min_machine_7_x = 2
        max_machine_7_x = 2.5
        min_machine_7_y = 9
        max_machine_7_y = 9.5

        ### Machine 8 ###

        min_machine_8_x = 0.5
        max_machine_8_x = 1
        min_machine_8_y = 9
        max_machine_8_y = 9.5

        ### Machine 9 ###

        min_machine_9_x = 0.5
        max_machine_9_x = 1
        min_machine_9_y = 7
        max_machine_9_y = 7.5

        ### First object on the scenary in a list ###

        object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
        object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

        ### Second object on the scenary in a list ###

        object_x2 = [min_object_2_x, max_object_2_x, max_object_2_x, min_object_2_x, min_object_2_x]
        object_y2 = [min_object_2_y, min_object_2_y, max_object_2_y, max_object_2_y, min_object_2_y]

        ### Third object on the scenary in a list ###

        object_x7 = [min_object_3_x, max_object_3_x, max_object_3_x, min_object_3_x, min_object_3_x]
        object_y7 = [min_object_3_y, min_object_3_y, max_object_3_y, max_object_3_y, min_object_3_y]

        ### Machine 1 object on the scenario in a list ###

        object_machine_1_x = [min_machine_1_x, max_machine_1_x, max_machine_1_x, min_machine_1_x, min_machine_1_x]
        object_machine_1_y = [min_machine_1_y, min_machine_1_y, max_machine_1_y, max_machine_1_y, min_machine_1_y]

        ### Machine 2 object on the scenario in a list ###

        object_machine_2_x = [min_machine_2_x, max_machine_2_x, max_machine_2_x, min_machine_2_x, min_machine_2_x]
        object_machine_2_y = [min_machine_2_y, min_machine_2_y, max_machine_2_y, max_machine_2_y, min_machine_2_y]

        ### Machine 3 object on the scenario in a list ###

        object_machine_3_x = [min_machine_3_x, max_machine_3_x, max_machine_3_x, min_machine_3_x, min_machine_3_x]
        object_machine_3_y = [min_machine_3_y, min_machine_3_y, max_machine_3_y, max_machine_3_y, min_machine_3_y]

        ### Machine 4 object on the scenario in a list ###

        object_machine_4_x = [min_machine_4_x, max_machine_4_x, max_machine_4_x, min_machine_4_x, min_machine_4_x]
        object_machine_4_y = [min_machine_4_y, min_machine_4_y, max_machine_4_y, max_machine_4_y, min_machine_4_y]

        ### Machine 5 object on the scenario in a list ###

        object_machine_5_x = [min_machine_5_x, max_machine_5_x, max_machine_5_x, min_machine_5_x, min_machine_5_x]
        object_machine_5_y = [min_machine_5_y, min_machine_5_y, max_machine_5_y, max_machine_5_y, min_machine_5_y]

        ### Machine 6 object on the scenario in a list ###

        object_machine_6_x = [min_machine_6_x, max_machine_6_x, max_machine_6_x, min_machine_6_x, min_machine_6_x]
        object_machine_6_y = [min_machine_6_y, min_machine_6_y, max_machine_6_y, max_machine_6_y, min_machine_6_y]

        ### Machine 7 object on the scenario in a list ###

        object_machine_7_x = [min_machine_7_x, max_machine_7_x, max_machine_7_x, min_machine_7_x, min_machine_7_x]
        object_machine_7_y = [min_machine_7_y, min_machine_7_y, max_machine_7_y, max_machine_7_y, min_machine_7_y]

        ### Machine 8 object on the scenario in a list ###

        object_machine_8_x = [min_machine_8_x, max_machine_8_x, max_machine_8_x, min_machine_8_x, min_machine_8_x]
        object_machine_8_y = [min_machine_8_y, min_machine_8_y, max_machine_8_y, max_machine_8_y, min_machine_8_y]

        ### Machine 9 object on the scenario in a list ###

        object_machine_9_x = [min_machine_9_x, max_machine_9_x, max_machine_9_x, min_machine_9_x, min_machine_9_x]
        object_machine_9_y = [min_machine_9_y, min_machine_9_y, max_machine_9_y, max_machine_9_y, min_machine_9_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_object_1_x, max_object_1_x], [min_object_2_x, max_object_2_x], [min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_object_3_x, max_object_3_x], [min_machine_1_x, max_machine_1_x],
                          [min_machine_2_x, max_machine_2_x], [min_machine_3_x, max_machine_3_x], [min_machine_4_x, max_machine_4_x],
                          [min_machine_5_x, max_machine_5_x], [min_machine_6_x, max_machine_6_x], [min_machine_7_x, max_machine_7_x],
                          [min_machine_8_x, max_machine_8_x], [min_machine_9_x, max_machine_9_x]]
        square_value_y = [[min_object_1_y, max_object_1_y], [min_object_2_y, max_object_2_y], [min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_object_3_y, max_object_3_y], [min_machine_1_y, max_machine_1_y],
                          [min_machine_2_y, max_machine_2_y], [min_machine_3_y, max_machine_3_y], [min_machine_4_y, max_machine_4_y],
                          [min_machine_5_y, max_machine_5_y], [min_machine_6_y, max_machine_6_y], [min_machine_7_y, max_machine_7_y],
                          [min_machine_8_y, max_machine_8_y], [min_machine_9_y, max_machine_9_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x1, object_y1, label='Object_1', color='blue')
            ax.plot(object_x2, object_y2, label='Object_2', color='blue')
            ax.plot(object_x7, object_y7, label='Object_3', color='blue')
            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_1_x, object_machine_1_y, label='machine_1', color='cyan')
            ax.plot(object_machine_2_x, object_machine_2_y, label='machine_2', color='cyan')
            ax.plot(object_machine_3_x, object_machine_3_y, label='machine_3', color='cyan')
            ax.plot(object_machine_4_x, object_machine_4_y, label='machine_4', color='cyan')
            ax.plot(object_machine_5_x, object_machine_5_y, label='machine_5', color='cyan')
            ax.plot(object_machine_6_x, object_machine_6_y, label='machine_6', color='cyan')
            ax.plot(object_machine_7_x, object_machine_7_y, label='machine_7', color='cyan')
            ax.plot(object_machine_8_x, object_machine_8_y, label='machine_8', color='cyan')
            ax.plot(object_machine_9_x, object_machine_9_y, label='machine_9', color='cyan')
            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_10(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 10

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 1

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Machine 1 ###

        min_machine_1_x = 1.5
        max_machine_1_x = 3
        min_machine_1_y = 7.5
        max_machine_1_y = 9

        ### Machine 2 ###

        min_machine_2_x = 4.5
        max_machine_2_x = 6
        min_machine_2_y = 5
        max_machine_2_y = 6.5

        ### Machine 3 ###

        min_machine_3_x = 7.5
        max_machine_3_x = 9
        min_machine_3_y = 7.5
        max_machine_3_y = 9

        ### Machine 1 object on the scenario in a list ###

        object_machine_1_x = [min_machine_1_x, max_machine_1_x, max_machine_1_x, min_machine_1_x, min_machine_1_x]
        object_machine_1_y = [min_machine_1_y, min_machine_1_y, max_machine_1_y, max_machine_1_y, min_machine_1_y]

        ### Machine 2 object on the scenario in a list ###

        object_machine_2_x = [min_machine_2_x, max_machine_2_x, max_machine_2_x, min_machine_2_x, min_machine_2_x]
        object_machine_2_y = [min_machine_2_y, min_machine_2_y, max_machine_2_y, max_machine_2_y, min_machine_2_y]

        ### Machine 3 object on the scenario in a list ###

        object_machine_3_x = [min_machine_3_x, max_machine_3_x, max_machine_3_x, min_machine_3_x, min_machine_3_x]
        object_machine_3_y = [min_machine_3_y, min_machine_3_y, max_machine_3_y, max_machine_3_y, min_machine_3_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_machine_1_x, max_machine_1_x],
                          [min_machine_2_x, max_machine_2_x], [min_machine_3_x, max_machine_3_x]]
        square_value_y = [[min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_machine_1_y, max_machine_1_y],
                          [min_machine_2_y, max_machine_2_y], [min_machine_3_y, max_machine_3_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(object_machine_1_x, object_machine_1_y, label='machine_1', color='cyan')
            ax.plot(object_machine_2_x, object_machine_2_y, label='machine_2', color='cyan')
            ax.plot(object_machine_3_x, object_machine_3_y, label='machine_3', color='cyan')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_test_factory_add_agent(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene factory 10

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 1

        ### Right Wall ###

        min_rigth_object_x = 10
        max_rigth_object_x = 10.5
        min_rigth_object_y = 0
        max_rigth_object_y = 10

        ### Top Wall ###

        min_up_object_x = 0
        max_up_object_x = 10.5
        min_up_object_y = 10
        max_up_object_y = 10.5

        ### Left Wall ###

        min_left_object_x = -0.5
        max_left_object_x = 0
        min_left_object_y = 0
        max_left_object_y = 10.5

        ### Bottom Wall ###

        min_down_object_x = 0
        max_down_object_x = 10.5
        min_down_object_y = 0
        max_down_object_y = 0.5

        ### Wall 1 obstacle ###

        min_wall_1_object_x = 0
        max_wall_1_object_x = 10
        min_wall_1_object_y = 2
        max_wall_1_object_y = 2.5

        ### Wall 2 obstacle ###

        min_wall_2_object_x = 0
        max_wall_2_object_x = 3
        min_wall_2_object_y = 5
        max_wall_2_object_y = 5.5

        ### Wall 3 obstacle ###

        min_wall_3_object_x = 5.5
        max_wall_3_object_x = 10
        min_wall_3_object_y = 5
        max_wall_3_object_y = 5.5

        ### Wall 4 obstacle ###

        min_wall_4_object_x = 2.5
        max_wall_4_object_x = 3
        min_wall_4_object_y = 5.5
        max_wall_4_object_y = 10

        ### Wall 5 obstacle ###

        min_wall_5_object_x = 5.5
        max_wall_5_object_x = 6
        min_wall_5_object_y = 5.5
        max_wall_5_object_y = 10


        ### wall 1 object on the scenario in a list ###

        wall_object_1_x = [min_wall_1_object_x, max_wall_1_object_x, max_wall_1_object_x, min_wall_1_object_x, min_wall_1_object_x]
        wall_object_1_y = [min_wall_1_object_y, min_wall_1_object_y, max_wall_1_object_y, max_wall_1_object_y, min_wall_1_object_y]

        ### wall 2 object on the scenario in a list ###

        wall_object_2_x = [min_wall_2_object_x, max_wall_2_object_x, max_wall_2_object_x, min_wall_2_object_x, min_wall_2_object_x]
        wall_object_2_y = [min_wall_2_object_y, min_wall_2_object_y, max_wall_2_object_y, max_wall_2_object_y, min_wall_2_object_y]

        ### wall 3 object on the scenario in a list ###

        wall_object_3_x = [min_wall_3_object_x, max_wall_3_object_x, max_wall_3_object_x, min_wall_3_object_x, min_wall_3_object_x]
        wall_object_3_y = [min_wall_3_object_y, min_wall_3_object_y, max_wall_3_object_y, max_wall_3_object_y, min_wall_3_object_y]

        ### wall 4 object on the scenario in a list ###

        wall_object_4_x = [min_wall_4_object_x, max_wall_4_object_x, max_wall_4_object_x, min_wall_4_object_x,
                           min_wall_4_object_x]
        wall_object_4_y = [min_wall_4_object_y, min_wall_4_object_y, max_wall_4_object_y, max_wall_4_object_y,
                           min_wall_4_object_y]

        ### wall 5 object on the scenario in a list ###

        wall_object_5_x = [min_wall_5_object_x, max_wall_5_object_x, max_wall_5_object_x, min_wall_5_object_x,
                           min_wall_5_object_x]
        wall_object_5_y = [min_wall_5_object_y, min_wall_5_object_y, max_wall_5_object_y, max_wall_5_object_y,
                           min_wall_5_object_y]

        ### Right Wall in a list ###

        object_x3 = [min_rigth_object_x, max_rigth_object_x, max_rigth_object_x, min_rigth_object_x, min_rigth_object_x]
        object_y3 = [min_rigth_object_y, min_rigth_object_y, max_rigth_object_y, max_rigth_object_y, min_rigth_object_y]

        ### Top Wall in a list ###

        object_x4 = [min_up_object_x, max_up_object_x, max_up_object_x, min_up_object_x, min_up_object_x]
        object_y4 = [min_up_object_y, min_up_object_y, max_up_object_y, max_up_object_y, min_up_object_y]

        ### Left Wall in a list ###

        object_x5 = [min_left_object_x, max_left_object_x, max_left_object_x, min_left_object_x, min_left_object_x]
        object_y5 = [min_left_object_y, min_left_object_y, max_left_object_y, max_left_object_y, min_left_object_y]

        ### Bottom Wall in a list ###

        object_x6 = [min_down_object_x, max_down_object_x, max_down_object_x, min_down_object_x, min_down_object_x]
        object_y6 = [min_down_object_y, min_down_object_y, max_down_object_y, max_down_object_y, min_down_object_y]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [[min_rigth_object_x, max_rigth_object_x],
                          [min_up_object_x, max_up_object_x], [min_left_object_x, max_left_object_x],
                          [min_down_object_x, max_down_object_x], [min_wall_1_object_x, max_wall_1_object_x],
                          [min_wall_2_object_x, max_wall_2_object_x], [min_wall_3_object_x, max_wall_3_object_x],
                          [min_wall_4_object_x, max_wall_4_object_x], [min_wall_5_object_x, max_wall_5_object_x]]
        square_value_y = [[min_rigth_object_y, max_rigth_object_y],
                          [min_up_object_y, max_up_object_y], [min_left_object_y, max_left_object_y],
                          [min_down_object_y, max_down_object_y], [min_wall_1_object_y, max_wall_1_object_y],
                          [min_wall_2_object_y, max_wall_2_object_y], [min_wall_3_object_y, max_wall_3_object_y],
                          [min_wall_4_object_y, max_wall_4_object_y], [min_wall_5_object_y, max_wall_5_object_y]]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(object_x3, object_y3, label='Wall_right', color='red')
            ax.plot(object_x4, object_y4, label='Wall_up', color='red')
            ax.plot(object_x5, object_y5, label='Wall_left', color='red')
            ax.plot(object_x6, object_y6, label='Wall_down', color='red')
            ax.plot(wall_object_1_x, wall_object_1_y, label='wall_1', color='red')
            ax.plot(wall_object_2_x, wall_object_2_y, label='wall_2', color='red')
            ax.plot(wall_object_3_x, wall_object_3_y, label='wall_3', color='red')
            ax.plot(wall_object_4_x, wall_object_4_y, label='wall_4', color='red')
            ax.plot(wall_object_5_x, wall_object_5_y, label='wall_5', color='red')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, square_value_y

    def scenario_compared_1(self, bio_inspired_algorithm_path_planning = None, bio_inspired_algorithm_path_planning_implementation = None, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 1 paper "Graph-based robot optimal path planning with bio-inspired algorithms"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [0, 5, 5, 0, 0]
        object_1_y = [60, 63, 70, 70, 60]

        ### 2 object on the scenary ###

        object_2_x = [0, 4, 15, 12, 0, 0]
        object_2_y = [55, 57, 43, 37, 39, 55]

        ### 3 object on the scenary ###

        object_3_x = [0, 4, 13, 10, 0, 0]
        object_3_y = [33, 33, 21, 15, 10, 33]

        ### 4 object on the scenary ###

        object_4_x = [11, 11, 25, 30, 30, 29]
        object_4_y = [70, 54, 49, 51, 58, 70]

        ### 5 object on the scenary ###

        object_5_x = [24, 12, 15, 33, 40, 38, 24]
        object_5_y = [43, 31, 27, 25, 37, 40, 43]

        ### 6 object on the scenary ###

        object_6_x = [14, 15, 34, 35, 18, 14]
        object_6_y = [18, 14, 10, 20, 22, 18]

        ### 7 object on the scenary ###

        object_7_x = [33, 33, 68, 68, 33]
        object_7_y = [70, 58, 58, 70, 70]

        ### 8 object on the scenary ###

        object_8_x = [38, 40, 52, 58, 56, 43, 38]
        object_8_y = [50, 46, 40, 40, 46, 55, 50]

        ### 9 object on the scenary ###

        object_9_x = [43, 38, 41, 55, 66, 60, 43]
        object_9_y = [37, 22, 15, 9, 22, 35, 37]

        ### 10 object on the scenary ###

        object_10_x = [59, 65, 71, 75, 62, 59]
        object_10_y = [53, 35, 35, 52, 56, 53]

        ### 11 object on the scenary ###

        object_11_x = [70, 68, 71, 78, 78, 70]
        object_11_y = [29, 15, 10, 12, 29, 29]

        ### 12 object on the scenary ###

        object_12_x = [78, 80, 85, 97, 84, 78]
        object_12_y = [45, 28, 26, 35, 48, 45]

        ### 13 object on the scenary ###

        object_13_x = [84, 86, 100, 103, 97, 95, 84]
        object_13_y = [18, 10, 10, 15, 25, 27, 18]

        ### 14 object on the scenary ###

        object_14_x = [100, 103, 110, 110, 105, 100]
        object_14_y = [35, 20, 15, 32, 38, 35]

        ### Right Wall ###

        rigth_object_x = [110, 110.5, 110.5, 110, 110]
        rigth_object_y = [0, 0, 70, 70, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 110.5, 110.5, -0.5, -0.5]
        up_object_y = [70, 70, 70.5, 70.5, 70]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 70, 70, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 110.5, 110.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y), (object_8_x, object_8_y),
                          (object_9_x, object_9_y), (object_10_x, object_10_y), (object_11_x, object_11_y), (object_12_x, object_12_y), (object_13_x, object_13_y),
                          (object_14_x, object_14_y)]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y,  color='red')
            ax.plot(up_object_x, up_object_y,  color='red')
            ax.plot(left_object_x, left_object_y,  color='red')
            ax.plot(down_object_x, down_object_y,  color='red')
            ax.plot(object_1_x, object_1_y,  color='blue')
            ax.plot(object_2_x, object_2_y,  color='blue')
            ax.plot(object_3_x, object_3_y,  color='blue')
            ax.plot(object_4_x, object_4_y,  color='blue')
            ax.plot(object_5_x, object_5_y,  color='blue')
            ax.plot(object_6_x, object_6_y,  color='blue')
            ax.plot(object_7_x, object_7_y,  color='blue')
            ax.plot(object_8_x, object_8_y,  color='blue')
            ax.plot(object_9_x, object_9_y,  color='blue')
            ax.plot(object_10_x, object_10_y,  color='blue')
            ax.plot(object_11_x, object_11_y,  color='blue')
            ax.plot(object_12_x, object_12_y,  color='blue')
            ax.plot(object_13_x, object_13_y,  color='blue')
            ax.plot(object_14_x, object_14_y,  color='blue')

            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)

            if only_plot == 0:
                ax.plot(best_neighbor[0][0], best_neighbor[1][0], label=bio_inspired_algorithm_path_planning, color='green')
                if len(best_neighbor[0]) > 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label='MFO', color='magenta')
                    ax.plot(best_neighbor[0][2], best_neighbor[1][2], label='GOAT', color='red')
                    ax.plot(best_neighbor[0][3], best_neighbor[1][3], label='CPO', color='blue')
                elif len(best_neighbor[0]) > 1 and len(best_neighbor[0]) <= 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label=f'{bio_inspired_algorithm_path_planning_implementation}_VSSS', color='red')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
                plt.legend(fontsize=16)

            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0

    def scenario_compared_2(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 2 easy paper "Path Planning for Mobile Robot Navigation in Unknown Indoor Environments Using Hybrid PSOFS Algorithm"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [2, 3, 3, 2, 2]
        object_1_y = [6, 6, 8, 8, 6]

        ### 2 object on the scenary ###

        object_2_x = [2, 3, 3, 2, 2]
        object_2_y = [2, 2, 4, 4, 2]

        ### 3 object on the scenary ###

        object_3_x = [8, 9, 9, 8, 8]
        object_3_y = [6, 6, 8, 8, 6]

        ### 4 object on the scenary ###

        object_4_x = [8, 9, 9, 8, 8]
        object_4_y = [2, 2, 4, 4, 2]

        ### 5 object on the scenary ###

        object_5_x = [1.8, 3.2, 3.2, 1.8, 1.8]
        object_5_y = [5.8, 5.8, 8.2, 8.2, 5.8]

        ### 6 object on the scenary ###

        object_6_x = [1.8, 3.2, 3.2, 1.8, 1.8]
        object_6_y = [1.8, 1.8, 4.2, 4.2, 1.8]

        ### 7 object on the scenary ###

        object_7_x = [7.8, 9.2, 9.2, 7.8, 7.8]
        object_7_y = [5.8, 5.8, 8.2, 8.2, 5.8]

        ### 8 object on the scenary ###

        object_8_x = [7.8, 9.2, 9.2, 7.8, 7.8]
        object_8_y = [1.8, 1.8, 4.2, 4.2, 1.8]

        ### Right Wall ###

        rigth_object_x = [10, 10.5, 10.5, 10, 10]
        rigth_object_y = [0, 0, 10, 10, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 10.5, 10.5, -0.5, -0.5]
        up_object_y = [10, 10, 10.5, 10.5, 10]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 10, 10, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 10.5, 10.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y),
                          (object_8_x, object_8_y)]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y, label='Wall_right', color='red')
            ax.plot(up_object_x, up_object_y, label='Wall_right', color='red')
            ax.plot(left_object_x, left_object_y, label='Wall_right', color='red')
            ax.plot(down_object_x, down_object_y, label='Wall_right', color='red')
            ax.plot(object_1_x, object_1_y, label='object_1', color='blue')
            ax.plot(object_2_x, object_2_y, label='object_1', color='blue')
            ax.plot(object_3_x, object_3_y, label='object_1', color='blue')
            ax.plot(object_4_x, object_4_y, label='object_1', color='blue')
            ax.plot(object_5_x, object_5_y, label='object_1', color='cyan')
            ax.plot(object_6_x, object_6_y, label='object_1', color='cyan')
            ax.plot(object_7_x, object_7_y, label='object_1', color='cyan')
            ax.plot(object_8_x, object_8_y, label='object_1', color='cyan')

            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0

    def scenario_compared_3(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 3 medium paper "Path Planning for Mobile Robot Navigation in Unknown Indoor Environments Using Hybrid PSOFS Algorithm"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [2, 3, 3, 2, 2]
        object_1_y = [6, 6, 8, 8, 6]

        ### 2 object on the scenary ###

        object_2_x = [2, 3, 3, 2, 2]
        object_2_y = [2, 2, 4, 4, 2]

        ### 3 object on the scenary ###

        object_3_x = [8, 9, 9, 8, 8]
        object_3_y = [6, 6, 8, 8, 6]

        ### 4 object on the scenary ###

        object_4_x = [8, 9, 9, 8, 8]
        object_4_y = [2, 2, 4, 4, 2]

        ### 5 object on the scenary ###

        object_5_x = [1.8, 3.2, 3.2, 1.8, 1.8]
        object_5_y = [5.8, 5.8, 8.2, 8.2, 5.8]

        ### 6 object on the scenary ###

        object_6_x = [1.8, 3.2, 3.2, 1.8, 1.8]
        object_6_y = [1.8, 1.8, 4.2, 4.2, 1.8]

        ### 7 object on the scenary ###

        object_7_x = [7.8, 9.2, 9.2, 7.8, 7.8]
        object_7_y = [5.8, 5.8, 8.2, 8.2, 5.8]

        ### 8 object on the scenary ###

        object_8_x = [7.8, 9.2, 9.2, 7.8, 7.8]
        object_8_y = [1.8, 1.8, 4.2, 4.2, 1.8]

        ### 9 object on the scenary ###

        object_9_x = [5, 6, 6, 5, 5]
        object_9_y = [8, 8, 10, 10, 8]

        ### 10 object on the scenary ###

        object_10_x = [5, 6, 6, 5, 5]
        object_10_y = [0, 0, 2, 2, 0]

        ### 11 object on the scenary ###

        object_11_x = [4.8, 6.2, 6.2, 4.8, 4.8]
        object_11_y = [7.8, 7.8, 10, 10, 7.8]

        ### 12 object on the scenary ###

        object_12_x = [4.8, 6.2, 6.2, 4.8, 4.8]
        object_12_y = [0, 0, 2.2, 2.2, 0]

        ### Right Wall ###

        rigth_object_x = [10, 10.5, 10.5, 10, 10]
        rigth_object_y = [0, 0, 10, 10, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 10.5, 10.5, -0.5, -0.5]
        up_object_y = [10, 10, 10.5, 10.5, 10]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 10, 10, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 10.5, 10.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y),
                          (object_8_x, object_8_y), (object_9_x, object_9_y), (object_10_x, object_10_y), (object_11_x, object_11_y),
                          (object_12_x, object_12_y)]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y, label='Wall_right', color='red')
            ax.plot(up_object_x, up_object_y, label='Wall_right', color='red')
            ax.plot(left_object_x, left_object_y, label='Wall_right', color='red')
            ax.plot(down_object_x, down_object_y, label='Wall_right', color='red')
            ax.plot(object_1_x, object_1_y, label='object_1', color='blue')
            ax.plot(object_2_x, object_2_y, label='object_1', color='blue')
            ax.plot(object_3_x, object_3_y, label='object_1', color='blue')
            ax.plot(object_4_x, object_4_y, label='object_1', color='blue')
            ax.plot(object_5_x, object_5_y, label='object_1', color='cyan')
            ax.plot(object_6_x, object_6_y, label='object_1', color='cyan')
            ax.plot(object_7_x, object_7_y, label='object_1', color='cyan')
            ax.plot(object_8_x, object_8_y, label='object_1', color='cyan')
            ax.plot(object_9_x, object_9_y, label='object_1', color='blue')
            ax.plot(object_10_x, object_10_y, label='object_1', color='blue')
            ax.plot(object_11_x, object_11_y, label='object_1', color='cyan')
            ax.plot(object_12_x, object_12_y, label='object_1', color='cyan')

            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0

    def scenario_compared_4(self, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 4 hard paper "Path Planning for Mobile Robot Navigation in Unknown Indoor Environments Using Hybrid PSOFS Algorithm"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [2, 3, 3, 2, 2]
        object_1_y = [6, 6, 8, 8, 6]

        ### 2 object on the scenary ###

        object_2_x = [2, 3, 3, 2, 2]
        object_2_y = [2, 2, 4, 4, 2]

        ### 3 object on the scenary ###

        object_3_x = [8, 9, 9, 8, 8]
        object_3_y = [6, 6, 8, 8, 6]

        ### 4 object on the scenary ###

        object_4_x = [8, 9, 9, 8, 8]
        object_4_y = [2, 2, 4, 4, 2]

        ### 5 object on the scenary ###

        object_5_x = [1.8, 3.2, 3.2, 1.8, 1.8]
        object_5_y = [5.8, 5.8, 8.2, 8.2, 5.8]

        ### 6 object on the scenary ###

        object_6_x = [1.8, 3.2, 3.2, 1.8, 1.8]
        object_6_y = [1.8, 1.8, 4.2, 4.2, 1.8]

        ### 7 object on the scenary ###

        object_7_x = [7.8, 9.2, 9.2, 7.8, 7.8]
        object_7_y = [5.8, 5.8, 8.2, 8.2, 5.8]

        ### 8 object on the scenary ###

        object_8_x = [7.8, 9.2, 9.2, 7.8, 7.8]
        object_8_y = [1.8, 1.8, 4.2, 4.2, 1.8]

        ### 9 object on the scenary ###

        object_9_x = [5, 6, 6, 5, 5]
        object_9_y = [8, 8, 10, 10, 8]

        ### 10 object on the scenary ###

        object_10_x = [5, 6, 6, 5, 5]
        object_10_y = [0, 0, 2, 2, 0]

        ### 11 object on the scenary ###

        object_11_x = [4.8, 6.2, 6.2, 4.8, 4.8]
        object_11_y = [7.8, 7.8, 10, 10, 7.8]

        ### 12 object on the scenary ###

        object_12_x = [4.8, 6.2, 6.2, 4.8, 4.8]
        object_12_y = [0, 0, 2.2, 2.2, 0]

        ### 13 object on the scenary ###

        object_13_x = [5, 6, 6, 5, 5]
        object_13_y = [4, 4, 6, 6, 4]

        ### 14 object on the scenary ###

        object_14_x = [4.8, 6.2, 6.2, 4.8, 4.8]
        object_14_y = [3.8, 3.8, 6.2, 6.2, 3.8]

        ### Right Wall ###

        rigth_object_x = [10, 10.5, 10.5, 10, 10]
        rigth_object_y = [0, 0, 10, 10, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 10.5, 10.5, -0.5, -0.5]
        up_object_y = [10, 10, 10.5, 10.5, 10]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 10, 10, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 10.5, 10.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y),
                          (object_8_x, object_8_y), (object_9_x, object_9_y), (object_10_x, object_10_y), (object_11_x, object_11_y),
                          (object_12_x, object_12_y), (object_13_x, object_13_y),
                          (object_14_x, object_14_y)]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y, label='Wall_right', color='red')
            ax.plot(up_object_x, up_object_y, label='Wall_right', color='red')
            ax.plot(left_object_x, left_object_y, label='Wall_right', color='red')
            ax.plot(down_object_x, down_object_y, label='Wall_right', color='red')
            ax.plot(object_1_x, object_1_y, label='object_1', color='blue')
            ax.plot(object_2_x, object_2_y, label='object_1', color='blue')
            ax.plot(object_3_x, object_3_y, label='object_1', color='blue')
            ax.plot(object_4_x, object_4_y, label='object_1', color='blue')
            ax.plot(object_5_x, object_5_y, label='object_1', color='cyan')
            ax.plot(object_6_x, object_6_y, label='object_1', color='cyan')
            ax.plot(object_7_x, object_7_y, label='object_1', color='cyan')
            ax.plot(object_8_x, object_8_y, label='object_1', color='cyan')
            ax.plot(object_9_x, object_9_y, label='object_1', color='blue')
            ax.plot(object_10_x, object_10_y, label='object_1', color='blue')
            ax.plot(object_11_x, object_11_y, label='object_1', color='cyan')
            ax.plot(object_12_x, object_12_y, label='object_1', color='cyan')
            ax.plot(object_13_x, object_13_y, label='object_1', color='blue')
            ax.plot(object_14_x, object_14_y, label='object_1', color='cyan')

            if only_plot == 0:
                ax.plot(best_neighbor[0], best_neighbor[1], color='green')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0

    def scenario_compared_5(self, bio_inspired_algorithm_path_planning = None, bio_inspired_algorithm_path_planning_implementation = None, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 5 simulation experiment 1 paper "Modified adaptive ant colony optimization algorithm and its application for solving path planning of mobile robot"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [1, 3, 3, 2, 2, 1, 1]
        object_1_y = [16, 16, 17, 17, 18, 18, 16]

        ### 2 object on the scenary ###

        object_2_x = [0, 3, 3, 1, 1, 0, 0]
        object_2_y = [13, 13, 15, 15, 14, 14, 13]

        ### 3 object on the scenary ###

        object_3_x = [1, 2, 2, 4, 4, 1, 1]
        object_3_y = [10, 10, 8, 8, 12, 12, 10]

        ### 4 object on the scenary ###

        object_4_x = [0, 1, 1, 0, 0]
        object_4_y = [6, 6, 8, 8, 6]

        ### 5 object on the scenary ###

        object_5_x = [2, 4, 4, 2, 2]
        object_5_y = [4, 4, 6, 6, 4]

        ### 6 object on the scenary ###

        object_6_x = [4, 6, 6, 4, 4]
        object_6_y = [19, 19, 20, 20, 19]

        ### 7 object on the scenary ###

        object_7_x = [5, 6, 6, 9, 9, 5, 5]
        object_7_y = [16, 16, 15, 15, 18, 18, 16]

        ### 8 object on the scenary ###

        object_8_x = [6, 7, 7, 9, 9, 6, 6]
        object_8_y = [13, 13, 12, 12, 14, 14, 13]

        ### 9 object on the scenary ###

        object_9_x = [6, 7, 7, 9, 9, 6, 6]
        object_9_y = [9, 9, 8, 8, 10, 10, 9]

        ### 10 object on the scenary ###

        object_10_x = [5, 6, 6, 9, 9, 8, 8, 7, 7, 5, 5]
        object_10_y = [6, 6, 3, 3, 5, 5, 6, 6, 7, 7, 6]

        ### 11 object on the scenary ###

        object_11_x = [12, 15, 15, 12, 12]
        object_11_y = [16, 16, 19, 19, 16]

        ### 12 object on the scenary ###

        object_12_x = [11, 14, 14, 11, 11]
        object_12_y = [14, 14, 15, 15, 14]

        ### 13 object on the scenary ###

        object_13_x = [10, 14, 14, 10, 10]
        object_13_y = [11, 11, 13, 13, 11]

        ### 14 object on the scenary ###

        object_14_x = [16, 18, 18, 16, 16]
        object_14_y = [13, 13, 16, 16, 13]

        ### 15 object on the scenary ###

        object_15_x = [14, 15, 15, 18, 18, 17, 17, 14, 14]
        object_15_y = [9, 9, 8, 8, 9, 9, 10, 10, 9]

        ### 16 object on the scenary ###

        object_16_x = [11, 12, 12, 18, 18, 16, 16, 14, 14, 11, 11]
        object_16_y = [7, 7, 5, 5, 6, 6, 7, 7, 8, 8, 7]

        ### 17 object on the scenary ###

        object_17_x = [11, 13, 13, 15, 15, 11, 11]
        object_17_y = [2, 2, 1, 1, 3, 3, 2]

        ### 18 object on the scenary ###

        object_18_x = [17, 18, 18, 19, 19, 17, 17]
        object_18_y = [2, 2, 1, 1, 4, 4, 2]

        ### Right Wall ###

        rigth_object_x = [20, 20.5, 20.5, 20, 20]
        rigth_object_y = [0, 0, 20, 20, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 20.5, 20.5, -0.5, -0.5]
        up_object_y = [20, 20, 20.5, 20.5, 20]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 20, 20, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 20.5, 20.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y),
                          (object_8_x, object_8_y), (object_9_x, object_9_y), (object_10_x, object_10_y), (object_11_x, object_11_y),
                          (object_12_x, object_12_y), (object_13_x, object_13_y), (object_14_x, object_14_y), (object_15_x, object_15_y),
                          (object_16_x, object_16_y), (object_17_x, object_17_y), (object_18_x, object_18_y)]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y, color='red')
            ax.plot(up_object_x, up_object_y,  color='red')
            ax.plot(left_object_x, left_object_y,  color='red')
            ax.plot(down_object_x, down_object_y,  color='red')
            ax.plot(object_1_x, object_1_y,  color='blue')
            ax.plot(object_2_x, object_2_y, color='blue')
            ax.plot(object_3_x, object_3_y,  color='blue')
            ax.plot(object_4_x, object_4_y,  color='blue')
            ax.plot(object_5_x, object_5_y,  color='blue')
            ax.plot(object_6_x, object_6_y,  color='blue')
            ax.plot(object_7_x, object_7_y,  color='blue')
            ax.plot(object_8_x, object_8_y,  color='blue')
            ax.plot(object_9_x, object_9_y,  color='blue')
            ax.plot(object_10_x, object_10_y,  color='blue')
            ax.plot(object_11_x, object_11_y,  color='blue')
            ax.plot(object_12_x, object_12_y,  color='blue')
            ax.plot(object_13_x, object_13_y,  color='blue')
            ax.plot(object_14_x, object_14_y,  color='blue')
            ax.plot(object_15_x, object_15_y,  color='blue')
            ax.plot(object_16_x, object_16_y,  color='blue')
            ax.plot(object_17_x, object_17_y, color='blue')
            ax.plot(object_18_x, object_18_y,  color='blue')
            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)



            if only_plot == 0:
                # Graficar cada curva con color diferente
                ax.plot(best_neighbor[0][0], best_neighbor[1][0], label=bio_inspired_algorithm_path_planning, color='green')
                if len(best_neighbor[0]) >= 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label='MFO', color='magenta')
                    ax.plot(best_neighbor[0][2], best_neighbor[1][2], label='GOAT', color='red')
                    ax.plot(best_neighbor[0][3], best_neighbor[1][3], label='CPO', color='blue')
                elif len(best_neighbor[0]) > 1 and len(best_neighbor[0]) <= 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label=f'{bio_inspired_algorithm_path_planning_implementation}_VSSS', color='red')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
                plt.legend(fontsize=16)

            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0

    def scenario_compared_6(self, bio_inspired_algorithm_path_planning = None, bio_inspired_algorithm_path_planning_implementation = None, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 6 simulation experiment 2 paper "Modified adaptive ant colony optimization algorithm and its application for solving path planning of mobile robot"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [0, 1, 1, 0, 0]
        object_1_y = [25, 25, 26, 26, 25]

        ### 2 object on the scenary ###

        object_2_x = [0, 1, 1, 0, 0]
        object_2_y = [22, 22, 23, 23, 22]

        ### 3 object on the scenary ###

        object_3_x = [0, 2, 2, 0, 0]
        object_3_y = [19, 19, 20, 20, 19]

        ### 4 object on the scenary ###

        object_4_x = [0, 3, 3, 0, 0]
        object_4_y = [16, 16, 18, 18, 16]

        ### 5 object on the scenary ###

        object_5_x = [1, 2, 2, 4, 4, 3, 3, 2, 2, 1, 1]
        object_5_y = [11, 11, 10, 10, 11, 11, 12, 12, 13, 13, 11]

        ### 6 object on the scenary ###

        object_6_x = [0, 1, 1, 0, 0]
        object_6_y = [5, 5, 7, 7, 5]

        ### 7 object on the scenary ###

        object_7_x = [4, 5, 5, 4, 4]
        object_7_y = [6, 6, 8, 8, 6]

        ### 8 object on the scenary ###

        object_8_x = [0, 1, 1, 3, 3, 0, 0]
        object_8_y = [2, 2, 0, 0, 3, 3, 2]

        ### 9 object on the scenary ###

        object_9_x = [2, 6, 6, 2, 2]
        object_9_y = [29, 29, 30, 30, 29]

        ### 10 object on the scenary ###

        object_10_x = [2, 4, 4, 2, 2]
        object_10_y = [26, 26, 27, 27, 26]

        ### 11 object on the scenary ###

        object_11_x = [3, 4, 4, 3, 3]
        object_11_y = [23, 23, 24, 24, 23]

        ### 12 object on the scenary ###

        object_12_x = [3, 4, 4, 5, 5, 3, 3]
        object_12_y = [20, 20, 21, 21, 22, 22, 20]

        ### 13 object on the scenary ###

        object_13_x = [4, 6, 6, 5, 5, 4, 4]
        object_13_y = [17, 17, 20, 20, 19, 19, 17]

        ### 14 object on the scenary ###

        object_14_x = [5, 8, 8, 9, 9, 8, 8, 7, 7, 5, 5]
        object_14_y = [14, 14, 13, 13, 14, 14, 16, 16, 15, 15, 14]

        ### 15 object on the scenary ###

        object_15_x = [5, 6, 6, 7, 7, 6, 6, 5, 5]
        object_15_y = [1, 1, 0, 0, 1, 1, 4, 4, 1]

        ### 16 object on the scenary ###

        object_16_x = [5, 6, 6, 8, 8, 7, 7, 5, 5]
        object_16_y = [24, 24, 22, 22, 24, 24, 25, 25, 24]

        ### 17 object on the scenary ###

        object_17_x = [7, 9, 9, 7, 7]
        object_17_y = [19, 19, 21, 21, 19]

        ### 18 object on the scenary ###

        object_18_x = [9, 10, 10, 12, 12, 11, 11, 9, 9]
        object_18_y = [15, 15, 14, 14, 15, 15, 17, 17, 15]

        ### 19 object on the scenary ###

        object_19_x = [7, 8, 8, 9, 9, 10, 10, 12, 12, 11, 11, 10, 10, 8, 8, 7, 7]
        object_19_y = [4, 4, 2, 2, 1, 1, 2, 2, 4, 4, 7, 7, 6, 6, 5, 5, 4]

        ### 20 object on the scenary ###

        object_20_x = [14, 15, 15, 14, 14]
        object_20_y = [5, 5, 6, 6, 5]

        ### 21 object on the scenary ###

        object_21_x = [15, 17, 17, 16, 16, 15, 15]
        object_21_y = [0, 0, 2, 2, 1, 1, 0]

        ### 22 object on the scenary ###

        object_22_x = [18, 19, 19, 20, 20, 19, 19, 18, 18]
        object_22_y = [9, 9, 8, 8, 9, 9, 10, 10, 9]

        ### 23 object on the scenary ###

        object_23_x = [17, 18, 18, 19, 19, 18, 18, 17, 17]
        object_23_y = [6, 6, 5, 5, 6, 6, 7, 7, 6]

        ### 24 object on the scenary ###

        object_24_x = [19, 20, 20, 19, 19]
        object_24_y = [2, 2, 3, 3, 2]

        ### 25 object on the scenary ###

        object_25_x = [21, 22, 22, 21, 21]
        object_25_y = [3, 3, 4, 4, 3]

        ### 26 object on the scenary ###

        object_26_x = [26, 27, 27, 26, 26]
        object_26_y = [0, 0, 1, 1, 0]

        ### 27 object on the scenary ###

        object_27_x = [27, 28, 28, 29, 29, 28, 28, 27, 27]
        object_27_y = [3, 3, 2, 2, 3, 3, 4, 4, 3]

        ### 28 object on the scenary ###

        object_28_x = [28, 29, 29, 30, 30, 29, 29, 28, 28]
        object_28_y = [5, 5, 4, 4, 7, 7, 6, 6, 5]

        ### 29 object on the scenary ###

        object_29_x = [10, 12, 12, 13, 13, 10, 10]
        object_29_y = [24, 24, 25, 25, 26, 26, 24]

        ### 30 object on the scenary ###

        object_30_x = [11, 13, 13, 14, 14, 13, 13, 11, 11]
        object_30_y = [20, 20, 21, 21, 24, 24, 23, 23, 20]

        ### 31 object on the scenary ###

        object_31_x = [13, 15, 15, 16, 16, 15, 15, 13, 13]
        object_31_y = [16, 16, 17, 17, 18, 18, 19, 19, 16]

        ### 32 object on the scenary ###

        object_32_x = [21, 22, 22, 26, 26, 28, 28, 27, 27, 25, 25, 23, 23, 21, 21]
        object_32_y = [9, 9, 7, 7, 8, 8, 11, 11, 13, 13, 12, 12, 11, 11, 9]

        ### 33 object on the scenary ###

        object_33_x = [17, 19, 19, 17, 17]
        object_33_y = [28, 28, 29, 29, 28]

        ### 34 object on the scenary ###

        object_34_x = [21, 23, 23, 21, 21]
        object_34_y = [29, 29, 30, 30, 29]

        ### 35 object on the scenary ###

        object_35_x = [29, 30, 30, 29, 29]
        object_35_y = [29, 29, 30, 30, 29]

        ### 36 object on the scenary ###

        object_36_x = [15, 16, 16, 18, 18, 20, 20, 21, 21, 15, 15]
        object_36_y = [24, 24, 22, 22, 23, 23, 24, 24, 26, 26, 24]

        ### 37 object on the scenary ###

        object_37_x = [23, 24, 24, 27, 27, 23, 23]
        object_37_y = [25, 25, 26, 26, 27, 27, 25]

        ### 38 object on the scenary ###

        object_38_x = [25, 26, 26, 29, 29, 27, 27, 25, 25]
        object_38_y = [21, 21, 22, 22, 25, 25, 24, 24, 21]

        ### 39 object on the scenary ###

        object_39_x = [17, 18, 18, 19, 19, 18, 18, 17, 17]
        object_39_y = [19, 19, 18, 18, 21, 21, 20, 20, 19]

        ### 40 object on the scenary ###

        object_40_x = [20, 23, 23, 22, 22, 21, 21]
        object_40_y = [20, 20, 22, 22, 21, 21, 20]

        ### 41 object on the scenary ###

        object_41_x = [27, 28, 28, 29, 29, 30, 30, 29, 29, 27, 27]
        object_41_y = [17, 17, 16, 16, 17, 17, 21, 21, 20, 20, 17]

        ### 42 object on the scenary ###

        object_42_x = [19, 20, 20, 22, 22, 21, 21, 19, 19]
        object_42_y = [14, 14, 13, 13, 14, 14, 17, 17, 14]

        ### 43 object on the scenary ###

        object_43_x = [22, 24, 24, 25, 25, 22, 22]
        object_43_y = [15, 15, 16, 16, 18, 18, 15]

        ### 44 object on the scenary ###

        object_44_x = [29, 30, 30, 29, 29]
        object_44_y = [13, 13, 14, 14, 13]

        ### Right Wall ###

        rigth_object_x = [30, 30.5, 30.5, 30, 30]
        rigth_object_y = [0, 0, 30, 30, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 30.5, 30.5, -0.5, -0.5]
        up_object_y = [30, 30, 30.5, 30.5, 30]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 30, 30, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 30.5, 30.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y),
                          (object_8_x, object_8_y), (object_9_x, object_9_y), (object_10_x, object_10_y), (object_11_x, object_11_y),
                          (object_12_x, object_12_y), (object_13_x, object_13_y), (object_14_x, object_14_y), (object_15_x, object_15_y),
                          (object_16_x, object_16_y), (object_17_x, object_17_y), (object_18_x, object_18_y), (object_19_x, object_19_y), (object_20_x, object_20_y),
                          (object_21_x, object_21_y), (object_22_x, object_22_y), (object_23_x, object_23_y), (object_24_x, object_24_y),
                          (object_25_x, object_25_y), (object_26_x, object_26_y), (object_27_x, object_27_y), (object_28_x, object_28_y),
                          (object_29_x, object_29_y), (object_30_x, object_30_y), (object_31_x, object_31_y), (object_32_x, object_32_y),
                          (object_33_x, object_33_y), (object_34_x, object_34_y), (object_35_x, object_35_y),(object_36_x, object_36_y),
                          (object_37_x, object_37_y), (object_38_x, object_38_y), (object_39_x, object_39_y), (object_40_x, object_40_y),
                          (object_41_x, object_41_y),(object_42_x, object_42_y), (object_43_x, object_43_y), (object_44_x, object_44_y)]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y,  color='red')
            ax.plot(up_object_x, up_object_y,  color='red')
            ax.plot(left_object_x, left_object_y,  color='red')
            ax.plot(down_object_x, down_object_y,  color='red')
            ax.plot(object_1_x, object_1_y,  color='blue')
            ax.plot(object_2_x, object_2_y,  color='blue')
            ax.plot(object_3_x, object_3_y,  color='blue')
            ax.plot(object_4_x, object_4_y,  color='blue')
            ax.plot(object_5_x, object_5_y,  color='blue')
            ax.plot(object_6_x, object_6_y,  color='blue')
            ax.plot(object_7_x, object_7_y,  color='blue')
            ax.plot(object_8_x, object_8_y,  color='blue')
            ax.plot(object_9_x, object_9_y,  color='blue')
            ax.plot(object_10_x, object_10_y,  color='blue')
            ax.plot(object_11_x, object_11_y,  color='blue')
            ax.plot(object_12_x, object_12_y,  color='blue')
            ax.plot(object_13_x, object_13_y, color='blue')
            ax.plot(object_14_x, object_14_y, color='blue')
            ax.plot(object_15_x, object_15_y,  color='blue')
            ax.plot(object_16_x, object_16_y,  color='blue')
            ax.plot(object_17_x, object_17_y,  color='blue')
            ax.plot(object_18_x, object_18_y,  color='blue')
            ax.plot(object_19_x, object_19_y,  color='blue')
            ax.plot(object_20_x, object_20_y,  color='blue')
            ax.plot(object_21_x, object_21_y,  color='blue')
            ax.plot(object_22_x, object_22_y,  color='blue')
            ax.plot(object_23_x, object_23_y,  color='blue')
            ax.plot(object_24_x, object_24_y,  color='blue')
            ax.plot(object_25_x, object_25_y, color='blue')
            ax.plot(object_26_x, object_26_y,  color='blue')
            ax.plot(object_27_x, object_27_y,  color='blue')
            ax.plot(object_28_x, object_28_y,  color='blue')
            ax.plot(object_29_x, object_29_y,  color='blue')
            ax.plot(object_30_x, object_30_y,  color='blue')
            ax.plot(object_31_x, object_31_y,  color='blue')
            ax.plot(object_32_x, object_32_y,  color='blue')
            ax.plot(object_33_x, object_33_y,  color='blue')
            ax.plot(object_34_x, object_34_y,  color='blue')
            ax.plot(object_35_x, object_35_y,  color='blue')
            ax.plot(object_36_x, object_36_y,  color='blue')
            ax.plot(object_37_x, object_37_y,  color='blue')
            ax.plot(object_38_x, object_38_y,  color='blue')
            ax.plot(object_39_x, object_39_y,  color='blue')
            ax.plot(object_40_x, object_40_y,  color='blue')
            ax.plot(object_41_x, object_41_y,  color='blue')
            ax.plot(object_42_x, object_42_y,  color='blue')
            ax.plot(object_43_x, object_43_y,  color='blue')
            ax.plot(object_44_x, object_44_y,  color='blue')

            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)

            if only_plot == 0:
                ax.plot(best_neighbor[0][0], best_neighbor[1][0], label=bio_inspired_algorithm_path_planning, color='green')
                if len(best_neighbor[0]) > 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label='MFO', color='magenta')
                    ax.plot(best_neighbor[0][2], best_neighbor[1][2], label='GOAT', color='red')
                    ax.plot(best_neighbor[0][3], best_neighbor[1][3], label='CPO', color='blue')
                elif len(best_neighbor[0]) > 1 and len(best_neighbor[0]) <= 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label=f'{bio_inspired_algorithm_path_planning_implementation}_VSSS', color='red')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
                plt.legend(fontsize=16)

            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0


    def scenario_compared_7(self, bio_inspired_algorithm_path_planning = None, bio_inspired_algorithm_path_planning_implementation = None, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 7 simulation experiment 3 paper "Modified adaptive ant colony optimization algorithm and its application for solving path planning of mobile robot"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [0, 1, 1, 2, 2, 0, 0]
        object_1_y = [14, 14, 15, 15, 16, 16, 14]

        ### 2 object on the scenary ###

        object_2_x = [0, 1, 1, 0, 0]
        object_2_y = [11, 11, 12, 12, 11]

        ### 3 object on the scenary ###

        object_3_x = [0, 1, 1, 0, 0]
        object_3_y = [6, 6, 9, 9, 6]

        ### 4 object on the scenary ###

        object_4_x = [0, 1, 1, 0, 0]
        object_4_y = [0, 0, 1, 1, 0]

        ### 5 object on the scenary ###

        object_5_x = [2, 3, 3, 4, 4, 3, 3, 2, 2]
        object_5_y = [12, 12, 11, 11, 13, 13, 14, 14, 12]

        ### 6 object on the scenary ###

        object_6_x = [3, 4, 4, 3, 3]
        object_6_y = [9, 9, 10, 10, 9]

        ### 7 object on the scenary ###

        object_7_x = [2, 4, 4, 2, 2]
        object_7_y = [7, 7, 8, 8, 7]

        ### 8 object on the scenary ###

        object_8_x = [2, 3, 3, 4, 4, 5, 5, 4, 4, 6, 6, 8, 8, 7, 7, 8, 8, 9, 9, 12, 12, 13, 13, 14, 14, 13, 13, 12, 12, 13, 13, 11, 11, 9, 9, 6, 6, 3, 3, 2, 2]
        object_8_y = [2, 2, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 1, 1, 0, 0, 1, 1, 2, 2, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4, 3, 3, 4, 4, 2]

        ### 9 object on the scenary ###

        object_9_x = [5, 6, 6,  7, 7, 8, 8, 7, 7, 6, 6, 5, 5]
        object_9_y = [10, 10, 9, 9, 10, 10, 11, 11, 12, 12, 11, 11, 10]

        ### 10 object on the scenary ###

        object_10_x = [4, 7, 7, 6, 6, 5, 5, 4, 4]
        object_10_y = [5, 5, 6, 6, 7, 7, 6, 6, 5]

        ### 11 object on the scenary ###

        object_11_x = [7, 9, 9, 7, 7]
        object_11_y = [7, 7, 8, 8, 7]

        ### 12 object on the scenary ###

        object_12_x = [10, 11, 11, 10, 10]
        object_12_y = [8, 8, 10, 10, 8]

        ### 13 object on the scenary ###

        object_13_x = [11, 14, 14, 11, 11]
        object_13_y = [5, 5, 6, 6, 5]

        ### 14 object on the scenary ###

        object_14_x = [12, 13, 13, 14, 14, 12, 12]
        object_14_y = [8, 8, 7, 7, 9, 9, 8]

        ### 15 object on the scenary ###

        object_15_x = [14, 16, 16, 17, 17, 18, 18, 15, 15, 14, 14]
        object_15_y = [2, 2, 0, 0, 2, 2, 4, 4, 5, 5, 2]

        ### 16 object on the scenary ###

        object_16_x = [2, 4, 4, 3, 3, 2, 2]
        object_16_y = [18, 18, 20, 20, 19, 19, 18]

        ### 17 object on the scenary ###

        object_17_x = [5, 6, 6, 5, 5]
        object_17_y = [19, 19, 20, 20, 19]

        ### 18 object on the scenary ###

        object_18_x = [4, 7, 7, 9, 9, 7, 7, 4, 4]
        object_18_y = [15, 15, 17, 17, 18, 18, 17, 17, 15]

        ### 19 object on the scenary ###

        object_19_x = [6, 8, 8, 6, 6]
        object_19_y = [13, 13, 14, 14, 13]

        ### 20 object on the scenary ###

        object_20_x = [9, 10, 10, 9, 9]
        object_20_y = [15, 15, 16, 16, 15]

        ### 21 object on the scenary ###

        object_21_x = [9, 10, 10, 9, 9]
        object_21_y = [13, 13, 14, 14, 13]

        ### 22 object on the scenary ###

        object_22_x = [10, 11, 11, 10, 10]
        object_22_y = [19, 19, 20, 20, 19]

        ### 23 object on the scenary ###

        object_23_x = [12, 13, 13, 12, 12]
        object_23_y = [19, 19, 20, 20, 19]

        ### 24 object on the scenary ###

        object_24_x = [11, 13, 13, 11, 11]
        object_24_y = [17, 17, 18, 18, 17]

        ### 25 object on the scenary ###

        object_25_x = [11, 12, 12, 11, 11]
        object_25_y = [15, 15, 16, 16, 15]

        ### 26 object on the scenary ###

        object_26_x = [11, 13, 13, 12, 12, 11, 11]
        object_26_y = [12, 12, 13, 13, 14, 14, 12]

        ### 27 object on the scenary ###

        object_27_x = [13, 16, 16, 15, 15, 13, 13]
        object_27_y = [10, 10, 13, 13, 11, 11, 10]

        ### 28 object on the scenary ###

        object_28_x = [16, 17, 17, 19, 19, 17, 17, 16, 16]
        object_28_y = [6, 6, 7, 7, 8, 8, 7, 7, 6]

        ### 29 object on the scenary ###

        object_29_x = [19, 20, 20, 19, 19]
        object_29_y = [4, 4, 6, 6, 4]

        ### 30 object on the scenary ###

        object_30_x = [14, 15, 15, 14, 14]
        object_30_y = [15, 15, 17, 17, 15]

        ### 31 object on the scenary ###

        object_31_x = [16, 18, 18, 17, 17, 16, 16]
        object_31_y = [15, 15, 18, 18, 16, 16, 15]

        ### 32 object on the scenary ###

        object_32_x = [17, 18, 18, 17, 17]
        object_32_y = [19, 19, 20, 20, 19]

        ### 33 object on the scenary ###

        object_33_x = [19, 20, 20, 19, 19]
        object_33_y = [19, 19, 20, 20, 19]

        ### 34 object on the scenary ###

        object_34_x = [18, 19, 19, 20, 20, 19, 19, 18, 18]
        object_34_y = [11, 11, 12, 12, 14, 14, 13, 13, 11]

        ### Right Wall ###

        rigth_object_x = [20, 20.5, 20.5, 20, 20]
        rigth_object_y = [0, 0, 20, 20, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 20.5, 20.5, -0.5, -0.5]
        up_object_y = [20, 20, 20.5, 20.5, 20]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 20, 20, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 20.5, 20.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y),
                          (object_8_x, object_8_y), (object_9_x, object_9_y), (object_10_x, object_10_y), (object_11_x, object_11_y),
                          (object_12_x, object_12_y), (object_13_x, object_13_y), (object_14_x, object_14_y),
                          (object_15_x, object_15_y), (object_16_x, object_16_y), (object_17_x, object_17_y), (object_18_x, object_18_y),
                          (object_19_x, object_19_y), (object_20_x, object_20_y), (object_21_x, object_21_y), (object_22_x, object_22_y),
                          (object_23_x, object_23_y), (object_24_x, object_24_y),
                          (object_25_x, object_25_y), (object_26_x, object_26_y), (object_27_x, object_27_y),
                          (object_28_x, object_28_y),
                          (object_29_x, object_29_y), (object_30_x, object_30_y), (object_31_x, object_31_y),
                          (object_32_x, object_32_y),(object_33_x, object_33_y),
                          (object_34_x, object_34_y),
                          ]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y,  color='red')
            ax.plot(up_object_x, up_object_y,  color='red')
            ax.plot(left_object_x, left_object_y,  color='red')
            ax.plot(down_object_x, down_object_y,  color='red')
            ax.plot(object_1_x, object_1_y,  color='blue')
            ax.plot(object_2_x, object_2_y,  color='blue')
            ax.plot(object_3_x, object_3_y,  color='blue')
            ax.plot(object_4_x, object_4_y,  color='blue')
            ax.plot(object_5_x, object_5_y,  color='blue')
            ax.plot(object_6_x, object_6_y,  color='blue')
            ax.plot(object_7_x, object_7_y,  color='blue')
            ax.plot(object_8_x, object_8_y,  color='blue')
            ax.plot(object_9_x, object_9_y,  color='blue')
            ax.plot(object_10_x, object_10_y,  color='blue')
            ax.plot(object_11_x, object_11_y,  color='blue')
            ax.plot(object_12_x, object_12_y,  color='blue')
            ax.plot(object_13_x, object_13_y,  color='blue')
            ax.plot(object_14_x, object_14_y,  color='blue')
            ax.plot(object_15_x, object_15_y,  color='blue')
            ax.plot(object_16_x, object_16_y,  color='blue')
            ax.plot(object_17_x, object_17_y,  color='blue')
            ax.plot(object_18_x, object_18_y,  color='blue')
            ax.plot(object_19_x, object_19_y,  color='blue')
            ax.plot(object_20_x, object_20_y,  color='blue')
            ax.plot(object_21_x, object_21_y,  color='blue')
            ax.plot(object_22_x, object_22_y,  color='blue')
            ax.plot(object_23_x, object_23_y,  color='blue')
            ax.plot(object_24_x, object_24_y,  color='blue')
            ax.plot(object_25_x, object_25_y,  color='blue')
            ax.plot(object_26_x, object_26_y,  color='blue')
            ax.plot(object_27_x, object_27_y,  color='blue')
            ax.plot(object_28_x, object_28_y,  color='blue')
            ax.plot(object_29_x, object_29_y,  color='blue')
            ax.plot(object_30_x, object_30_y,  color='blue')
            ax.plot(object_31_x, object_31_y,  color='blue')
            ax.plot(object_32_x, object_32_y,  color='blue')
            ax.plot(object_33_x, object_33_y,  color='blue')
            ax.plot(object_34_x, object_34_y,  color='blue')

            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)

            if only_plot == 0:
                ax.plot(best_neighbor[0][0], best_neighbor[1][0], label=bio_inspired_algorithm_path_planning, color='green')
                if len(best_neighbor[0]) > 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label='MFO', color='magenta')
                    ax.plot(best_neighbor[0][2], best_neighbor[1][2], label='GOAT', color='red')
                    ax.plot(best_neighbor[0][3], best_neighbor[1][3], label='CPO', color='blue')
                elif len(best_neighbor[0]) > 1 and len(best_neighbor[0]) <= 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label=f'{bio_inspired_algorithm_path_planning_implementation}_VSSS', color='red')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
                plt.legend(fontsize=16)

            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0


    def scenario_compared_8(self, bio_inspired_algorithm_path_planning = None, bio_inspired_algorithm_path_planning_implementation = None, plot_scenario = 0, best_neighbor = [], Historic_particles_x = [[]], Historic_particles_y = [[]], active_animation = 0,  x_bioinspired =0, y_bioinspired=0):

        """"
        Scene comapared 8 simulation experiment 5 paper "Modified adaptive ant colony optimization algorithm and its application for solving path planning of mobile robot"

        Arguments:

            plot_scenario       (Integer)       = active the plot
            best_neighbor       (Float List)    = Best path find for the leader robot
            Historic_particles_x(Float Matriz)  = Matriz with all position of the robots in the X axis 
            Historic_particles_y(Float Matriz)  = Matriz with all position of the robots in the Y axis
            active_animation    (Integer)       = Active the animation
            x_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the x axis
            y_bioinspired       (Float List)    = List wwith the path find by the bioinspired algorithm in the y axis

        Return:

            square_value_x (Float Matriz) = Objects present on the scenary (X axis)
            square_value_y (Float Matriz) = Objects present on the scenary (Y axis)

        """""

        only_plot = 0

        ### 1 object on the scenary ###

        object_1_x = [2, 3, 3, 4, 4, 3, 3, 2, 2]
        object_1_y = [4, 4, 5, 5, 6, 6, 7, 7, 4]

        ### 2 object on the scenary ###

        object_2_x = [1, 3, 3, 1, 1,]
        object_2_y = [11, 11, 13, 13, 11]

        ### 3 object on the scenary ###

        object_3_x = [5, 11, 11, 5, 5]
        object_3_y = [1, 1, 2, 2, 1]

        ### 4 object on the scenary ###

        object_4_x = [5, 8, 8, 5, 5]
        object_4_y = [4, 4, 5, 5, 4]

        ### 5 object on the scenary ###

        object_5_x = [5, 6, 6, 5, 5]
        object_5_y = [7, 7, 10, 10, 7]

        ### 6 object on the scenary ###

        object_6_x = [6, 9, 9, 6, 6]
        object_6_y = [12, 12, 13, 13, 12]

        ### 7 object on the scenary ###

        object_7_x = [9, 10, 10, 9, 9]
        object_7_y = [6, 6, 11, 11, 6]

        ### 8 object on the scenary ###

        object_8_x = [14, 15, 15, 14, 14]
        object_8_y = [3, 3, 9, 9, 3]

        ### 9 object on the scenary ###

        object_9_x = [17, 18, 18, 17, 17]
        object_9_y = [2, 2, 4, 4, 2]

        ### 10 object on the scenary ###

        object_10_x = [16, 18, 18, 16, 16]
        object_10_y = [17, 17, 18, 18, 17]

        ### 11 object on the scenary ###

        object_11_x = [12, 17, 17, 16, 16, 15, 15, 12, 12]
        object_11_y = [11, 11, 15, 15, 14, 14, 12, 12, 11]

        ### 12 object on the scenary ###

        object_12_x = [11, 12, 12, 13, 13, 14, 14, 15, 15, 11, 11]
        object_12_y = [15, 15, 14, 14, 15, 15, 16, 16, 17, 17, 15]

        ### Right Wall ###

        rigth_object_x = [20, 20.5, 20.5, 20, 20]
        rigth_object_y = [0, 0, 20, 20, 0]

        ### Top Wall ###

        up_object_x = [-0.5, 20.5, 20.5, -0.5, -0.5]
        up_object_y = [20, 20, 20.5, 20.5, 20]

        ### Left Wall ###

        left_object_x = [-0.5, 0, 0, -0.5, -0.5]
        left_object_y = [0, 0, 20, 20, 0]

        ### Bottom Wall ###

        down_object_x = [-0.5, 20.5, 20.5, -0.5, -0.5]
        down_object_y = [0, 0, -0.5, -0.5, 0]

        ### Create a matriz with all the objects present on the scenary ###

        square_value_x = [(rigth_object_x, rigth_object_y), (up_object_x, up_object_y), (left_object_x, left_object_y),
                          (down_object_x, down_object_y), (object_1_x, object_1_y), (object_2_x, object_2_y), (object_3_x, object_3_y),
                          (object_4_x, object_4_y), (object_5_x, object_5_y), (object_6_x, object_6_y), (object_7_x, object_7_y),
                          (object_8_x, object_8_y), (object_9_x, object_9_y), (object_10_x, object_10_y), (object_11_x, object_11_y),
                          (object_12_x, object_12_y)]

        ### If the plot_scenario is active ###

        if plot_scenario == 1:

            ### create the figure and the robots (circles) ###

            fig, ax = plt.subplots()

            ### Plot the walls and object on the scenario ###

            ax.plot(rigth_object_x, rigth_object_y,  color='red')
            ax.plot(up_object_x, up_object_y,  color='red')
            ax.plot(left_object_x, left_object_y,  color='red')
            ax.plot(down_object_x, down_object_y,  color='red')
            ax.plot(object_1_x, object_1_y,  color='blue')
            ax.plot(object_2_x, object_2_y,  color='blue')
            ax.plot(object_3_x, object_3_y,  color='blue')
            ax.plot(object_4_x, object_4_y,  color='blue')
            ax.plot(object_5_x, object_5_y,  color='blue')
            ax.plot(object_6_x, object_6_y,  color='blue')
            ax.plot(object_7_x, object_7_y,  color='blue')
            ax.plot(object_8_x, object_8_y,  color='blue')
            ax.plot(object_9_x, object_9_y,  color='blue')
            ax.plot(object_10_x, object_10_y,  color='blue')
            ax.plot(object_11_x, object_11_y,  color='blue')
            ax.plot(object_12_x, object_12_y,  color='blue')

            plt.xlabel('X (m)', fontsize=16)
            plt.ylabel('Y (m)', fontsize=16)

            if only_plot == 0:
                ax.plot(best_neighbor[0][0], best_neighbor[1][0], label=bio_inspired_algorithm_path_planning, color='green')
                if len(best_neighbor[0]) > 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label='MFO', color='magenta')
                    ax.plot(best_neighbor[0][2], best_neighbor[1][2], label='GOAT', color='red')
                    ax.plot(best_neighbor[0][3], best_neighbor[1][3], label='CPO', color='blue')
                elif len(best_neighbor[0]) > 1 and len(best_neighbor[0]) <= 3:
                    ax.plot(best_neighbor[0][1], best_neighbor[1][1], label=f'{bio_inspired_algorithm_path_planning_implementation}_VSSS', color='red')
                ax.plot(x_bioinspired, y_bioinspired, color='black')
                plt.legend(fontsize=16)

            plt.grid(True)

            ### If the animation option is active ###

            if active_animation == 1:

                circles = []
                number_robots = len(Historic_particles_x)

                for robots_agents in range(len(Historic_particles_x)):

                    if robots_agents == number_robots -1:
                        circle = ax.plot([], [], 'bo', markersize=5)  # 'bo' para un círculo azul
                    else:
                        circle = ax.plot([], [], 'ro', markersize=5)  # 'bo' para un círculo rojo

                    circles.append(circle[0])
                ### function to init the robots ###

                def init():

                    for robots_agents in range(len(Historic_particles_x)):
                        circle_aux = circles[robots_agents]
                        circle_aux.set_data([], [])
                        circles[robots_agents] = circle_aux
                        return circles[robots_agents],

                ### function to update the robots positions ###

                def update(frame):

                    for Number_of_robots in range(len(Historic_particles_x)):

                        if frame >= len(Historic_particles_x[Number_of_robots]):

                            x_frame = Historic_particles_x[Number_of_robots][-1]
                            y_frame = Historic_particles_y[Number_of_robots][-1]

                        else:

                            x_frame = Historic_particles_x[Number_of_robots][frame]
                            y_frame = Historic_particles_y[Number_of_robots][frame]

                        circle_aux = circles[Number_of_robots]
                        circle_aux.set_data(x_frame, y_frame)
                        circles[Number_of_robots] = circle_aux

                    return tuple(circles)

                ani = animation.FuncAnimation(fig, update, frames=np.arange(0, 3600, 1), init_func=init, blit=True)

            else:

                pass

            ### Plot the figure ###

            plt.show()

        ### Return the variables ###

        return square_value_x, 0

    def generar_puntos(self, puntos_x, puntos_y, espacio):
        """"
        Function used to obtain more points between the lines

        Arguments:

            puntos_x    (Float List)= List with X points
            puntos_y    (Float List)= List with Y points
            espacio     (Float)     = space between the new artificials points

        Return:

            x_puntos_send (Float List) = New list with more points in X axis
            y_puntos_send (Float List) = New list with more points in Y axis

        """""

        x_puntos_send = []
        y_puntos_send = []

        ### Read the initial points in X and Y axis ###

        for j in range(len(puntos_x) - 1):

            x1 = puntos_x[j]
            x2 = puntos_x[j+1]
            y1 = puntos_y[j]
            y2 = puntos_y[j+1]

            ### Calculate the more artificial points ###

            distancia = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            num_puntos = int(distancia / espacio) + 1  # +1 para incluir el punto final

            ### Update the new list with the artificials points ###

            x_puntos = np.linspace(x1, x2, num_puntos)
            y_puntos = np.linspace(y1, y2, num_puntos)
            x_puntos_send.extend(x_puntos)
            y_puntos_send.extend(y_puntos)

        ### Send the new list with the artificials points ###

        return x_puntos_send, y_puntos_send

class select_scene_class:
    """"
    The select_scene_class class select the ends point to swarm robots and select the points to make the inspection machine.
    Finally this class present to function to plot and see the animation swarm.
    """""

    def select_ends_square(self, select_scene):

        """"
        Select the swarm ends points and find the obstacles in the scene, not use for add new agent

        Arguments:

            select_scene    (Integer) : Scene to implement

        Return:

            x_end           (Float list) = List with all ends swarm points in the x axis
            y_end           (Float list) = List with all ends swarm points in the y axis
            square_value_x  (Float Matriz) = Matriz with all obstacles in the x axis
            square_value_y  (Float Matriz) = Matriz with all obstacles in the y axis

        """""

        object_scenary = Scenary()

        if select_scene == "scenario_test_free":

            x_end = [[7]]  # End swarm X axis
            y_end = [[5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_free()

        elif select_scene == "scenario_test_factory_1":

            x_end = [[6], [9], [3], [1]]  # End swarm X axis
            y_end = [[4], [6], [7], [4]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_1()

        elif select_scene == "scenario_test_factory_2":

            x_end = [[8]]  # End swarm X axis
            y_end = [[8]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_2()

        elif select_scene == "scenario_test_factory_3":

            x_end = [[7], [8], [4], [1]]  # End swarm X axis
            y_end = [[8], [3], [8], [2]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_3()

        elif select_scene == "scenario_test_factory_4":

            x_end = [[6], [8.5], [3], [2]]  # End swarm X axis
            y_end = [[1.5], [7], [8], [3]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_4()

        elif select_scene == "scenario_test_factory_5":

            x_end = [[6], [6], [4], [4]]  # End swarm X axis
            y_end = [[8], [2], [8], [2]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_5()

        elif select_scene == "scenario_test_factory_6":

            x_end = [[8], [9], [4], [1]]  # End swarm X axis
            y_end = [[1.5], [8], [9], [4]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_6()

        elif select_scene == "scenario_test_factory_7":

            x_end = [[6], [3], [6], [3]]  # End swarm X axis
            y_end = [[6], [6], [2], [2]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_7()

        elif select_scene == "scenario_test_factory_8":

            x_end = [[2], [8], [5], [2]]  # End swarm X axis
            y_end = [[6], [4], [2], [3]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_8()

        elif select_scene == "scenario_test_factory_9":

            x_end = [[3], [6], [7], [8]]  # End swarm X axis
            y_end = [[6], [8], [4], [3]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_9()

        elif select_scene == "scenario_test_factory_add_agent":

            x_end = [[9.5]]  # End swarm X axis
            y_end = [[4]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_add_agent()

        elif select_scene == "scenario_test_factory_1":

            x_end = [[2], [4], [7], [8]]  # End swarm X axis
            y_end = [[6], [4], [6], [3]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_test_factory_10()

        elif select_scene == "scenario_compared_1":

            x_end = [[72]]  # End swarm X axis
            y_end = [[65]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_1()

        elif select_scene == "scenario_compared_2":

            x_end = [[9.5]]  # End swarm X axis
            y_end = [[0.5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_2()

        elif select_scene == "scenario_compared_3":

            x_end = [[9.5]]  # End swarm X axis
            y_end = [[0.5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_3()

        elif select_scene == "scenario_compared_4":

            x_end = [[9.5]]  # End swarm X axis
            y_end = [[0.5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_4()

        elif select_scene == "scenario_compared_5":

            x_end = [[19.5]]  # End swarm X axis
            y_end = [[0.5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_5()

        elif select_scene == "scenario_compared_6":

            x_end = [[29.5]]  # End swarm X axis
            y_end = [[0.5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_6()

        elif select_scene == "scenario_compared_7":

            x_end = [[19.5]]  # End swarm X axis
            y_end = [[0.5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_7()

        elif select_scene == "scenario_compared_8":

            x_end = [[19.5]]  # End swarm X axis
            y_end = [[0.5]]  # End swarm Y axis
            square_value_x, square_value_y = object_scenary.scenario_compared_8()

        return x_end, y_end, square_value_x, square_value_y
    
    def select_scene(self, select_scene, bio_inspired_algorithm_path_planning, bio_inspired_algorithm_path_planning_implementation, final_x_values, final_y_values):

        """"
        Plot the path planning of the swarm robots

        Arguments:

            select_scene    (Integer) : Scene to implement
            final_x_values  (Float list) : path of the swarm in the x axis 
            final_y_values  (float list) : path of the swarm in the y axis

        Return:

            square_value_x  (Float Matriz) = Matriz with all obstacles in the x axis
            square_value_y  (Float Matriz) = Matriz with all obstacles in the y axis

        """""

        sc_object = Scenary()

        if select_scene == "scenario_test_free":

            square_value_x, square_value_y = sc_object.scenario_test_free(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_1":

            square_value_x, square_value_y = sc_object.scenario_test_factory_1(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_2":

            square_value_x, square_value_y = sc_object.scenario_test_factory_2(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_3":

            square_value_x, square_value_y = sc_object.scenario_test_factory_3(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_4":

            square_value_x, square_value_y = sc_object.scenario_test_factory_4(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_5":

            square_value_x, square_value_y = sc_object.scenario_test_factory_5(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_6":

            square_value_x, square_value_y = sc_object.scenario_test_factory_6(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_7":

            square_value_x, square_value_y = sc_object.scenario_test_factory_7(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_8":

            square_value_x, square_value_y = sc_object.scenario_test_factory_8(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_9":

            square_value_x, square_value_y = sc_object.scenario_test_factory_9(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_test_factory_10":

            square_value_x, square_value_y = sc_object.scenario_test_factory_10(1, [final_x_values, final_y_values], active_animation=0)

        elif select_scene == "scenario_compared_1":

            square_value_x, square_value_y = sc_object.scenario_compared_1(bio_inspired_algorithm_path_planning, bio_inspired_algorithm_path_planning_implementation, 1, [final_x_values, final_y_values],
                                                                                active_animation=0)

        elif select_scene == "scenario_compared_2":

            square_value_x, square_value_y = sc_object.scenario_compared_2(1, [final_x_values, final_y_values],
                                                                                active_animation=0)

        elif select_scene == "scenario_compared_3":

            square_value_x, square_value_y = sc_object.scenario_compared_3(1, [final_x_values, final_y_values],
                                                                           active_animation=0)

        elif select_scene == "scenario_compared_4":

            square_value_x, square_value_y = sc_object.scenario_compared_4(1, [final_x_values, final_y_values],
                                                                           active_animation=0)

        elif select_scene == "scenario_compared_5":

            square_value_x, square_value_y = sc_object.scenario_compared_5(bio_inspired_algorithm_path_planning, bio_inspired_algorithm_path_planning_implementation, 1, [final_x_values, final_y_values],
                                                                           active_animation=0)

        elif select_scene == "scenario_compared_6":

            square_value_x, square_value_y = sc_object.scenario_compared_6(bio_inspired_algorithm_path_planning, bio_inspired_algorithm_path_planning_implementation, 1, [final_x_values, final_y_values],
                                                                           active_animation=0)
        elif select_scene == "scenario_compared_7":

            square_value_x, square_value_y = sc_object.scenario_compared_7(bio_inspired_algorithm_path_planning, bio_inspired_algorithm_path_planning_implementation, 1, [final_x_values, final_y_values],
                                                                           active_animation=0)

        elif select_scene == "scenario_compared_8":

            square_value_x, square_value_y = sc_object.scenario_compared_8(bio_inspired_algorithm_path_planning, bio_inspired_algorithm_path_planning_implementation,1, [final_x_values, final_y_values],
                                                                           active_animation=0)

        elif select_scene == "scenario_compared_8":

            square_value_x, square_value_y = sc_object.scenario_compared_8(1, [final_x_values, final_y_values],
                                                                           active_animation=0)

        return square_value_x, square_value_y
    def select_animation(self, select_scene, plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, point_color_hist):

        """"
        Animation the path planning of the swarm robots

        Arguments:

            select_scene            (Integer) : Scene to implement
            plot_scenario_send      (Integer) : select plot the scene
            best_neighbor_send      (Float list) : path of the leader from end point swarm to leader inspection machine 
            Historic_particles_x    (Float Matiz) : path of the followers from end point swarm to followers inspection machine in x axis
            Historic_particles_y    (Float Matiz) : path of the followers from end point swarm to followers inspection machine in y axis

        Return:

            square_value_x  (Float Matriz) = Matriz with all obstacles in the x axis
            square_value_y  (Float Matriz) = Matriz with all obstacles in the y axis

        """""

        sc_object = Scenary()

        if select_scene == "scenario_test_free":

            square_value_x, square_value_y = sc_object.scenario_test_free(plot_scenario_send, best_neighbor_send,
                                                                               Historic_particles_x, point_color_hist,
                                                                               Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_1":

            square_value_x, square_value_y = sc_object.scenario_test_factory_1(plot_scenario_send, best_neighbor_send,
                                                                               Historic_particles_x, point_color_hist,
                                                                               Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_3":

            square_value_x, square_value_y = sc_object.scenario_test_factory_3(plot_scenario_send, best_neighbor_send,
                                                                               Historic_particles_x,
                                                                               Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_4":

            square_value_x, square_value_y = sc_object.scenario_test_factory_4(plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_5":

            square_value_x, square_value_y = sc_object.scenario_test_factory_5(plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_6":

            square_value_x, square_value_y = sc_object.scenario_test_factory_6(plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_7":

            square_value_x, square_value_y = sc_object.scenario_test_factory_7(plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_8":

            square_value_x, square_value_y = sc_object.scenario_test_factory_8(plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_9":

            square_value_x, square_value_y = sc_object.scenario_test_factory_9(plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, active_animation=1)

        elif select_scene == "scenario_test_factory_10":

            square_value_x, square_value_y = sc_object.scenario_test_factory_10(plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, active_animation=1)

        return square_value_x, square_value_y
    def select_inspection_values(self, select_scene, count_inspection, x_init):

        """"
        Select the inspection machine ends points and find the obstacles in the scene

        Arguments:

            select_scene          (Integer) : Scene to implement
            count_inspection      (Integer) : section on the floor industry

        Return:

            x_end_inspection  (Float Matriz) = Matriz with all points inspection machine in the x axis
            y_end_inspection  (Float Matriz) = Matriz with all points inspection machine in the y axis

        """""
        if select_scene == "scenario_test_free":

            if count_inspection == 0:

                if len(x_init) == 5:

                    x_end_inspection = [[[9]], [[9]], [[9]], [[9]], [[9]]]
                    y_end_inspection = [[[8]], [[7]], [[5]], [[4]], [[6]]]

                elif len(x_init) == 4:

                    x_end_inspection = [[[9]], [[9]], [[9]], [[9]]]
                    y_end_inspection = [[[7]], [[5]], [[4]], [[6]]]

                elif len(x_init) == 6:

                    x_end_inspection = [[[9]], [[9]], [[9]], [[9]], [[9]], [[9]]]
                    y_end_inspection = [[[9]], [[8]], [[7]], [[5]], [[4]], [[6]]]

        elif select_scene == "scenario_test_factory_1":

            if count_inspection == 0:

                if len(x_init) == 5:

                    x_end_inspection = [[[5]], [[6]], [[7.2]], [[8.2]], [[9.2]]]
                    y_end_inspection = [[[4]], [[4]], [[3.5]], [[2]], [[3.5]]]

                elif len(x_init) == 3:

                    x_end_inspection = [[[7.2]], [[8.2]], [[9.2]]]
                    y_end_inspection = [[[3.5]], [[2]], [[3.5]]]

                elif len(x_init) == 2:

                    x_end_inspection = [[[8.2]], [[9.2]]]
                    y_end_inspection = [[[2]], [[3.5]]]


            elif count_inspection == 1:

                x_end_inspection = [[[7.2]], [[8.2]], [[9.2]]]
                y_end_inspection = [[[8.5]], [[8.5]], [[8.5]]]

            elif count_inspection == 2:

                x_end_inspection = [[[2]], [[0.7]], [[1.5]]]
                y_end_inspection = [[[8.5]], [[8.5]], [[7.5]]]

            elif count_inspection == 3:

                x_end_inspection = [[[1]], [[1.5]], [[2]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

        elif select_scene == "scenario_test_factory_3":

            if count_inspection == 0:

                x_end_inspection = [[[8]], [[9]], [[8.5]]]
                y_end_inspection = [[[9]], [[8.5]], [[8]]]

            elif count_inspection == 1:

                x_end_inspection = [[[7.5]], [[8]], [[9]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

            elif count_inspection == 2:

                x_end_inspection = [[[1.5]], [[1.5]], [[2]]]
                y_end_inspection = [[[8]], [[9]], [[8]]]

            elif count_inspection == 3:

                x_end_inspection = [[[1]], [[1.5]], [[2]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

        elif select_scene == "scenario_test_factory_4":

            if count_inspection == 0:

                x_end_inspection = [[[7]], [[8]], [[9]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

            elif count_inspection == 1:

                x_end_inspection = [[[9.5]], [[8.5]], [[8]]]
                y_end_inspection = [[[7]], [[8.5]], [[9]]]

            elif count_inspection == 2:

                x_end_inspection = [[[1.5]], [[1.5]], [[2]]]
                y_end_inspection = [[[8]], [[9]], [[8]]]

            elif count_inspection == 3:

                x_end_inspection = [[[1]], [[1.5]], [[2]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

        elif select_scene == "scenario_test_factory_5":

            if count_inspection == 0:

                x_end_inspection = [[[7]], [[8]], [[9]]]
                y_end_inspection = [[[9]], [[9]], [[9]]]

            elif count_inspection == 1:

                x_end_inspection = [[[7]], [[8]], [[9]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

            elif count_inspection == 2:

                x_end_inspection = [[[1]], [[2]], [[3]]]
                y_end_inspection = [[[9]], [[9]], [[9]]]

            elif count_inspection == 3:

                x_end_inspection = [[[1]], [[1.5]], [[2]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

        elif select_scene == "scenario_test_factory_6":

            if count_inspection == 0:

                x_end_inspection = [[[9]], [[9]], [[9]]]
                y_end_inspection = [[[1]], [[2]], [[3]]]

            elif count_inspection == 1:

                x_end_inspection = [[[7]], [[8]], [[9]]]
                y_end_inspection = [[[9]], [[9]], [[9]]]

            elif count_inspection == 2:

                x_end_inspection = [[[2]], [[1]], [[1.5]]]
                y_end_inspection = [[[8.5]], [[8.5]], [[7]]]

            elif count_inspection == 3:

                x_end_inspection = [[[1]], [[1.5]], [[2]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

        elif select_scene == "scenario_test_factory_7":

            if count_inspection == 0:

                x_end_inspection = [[[9]], [[9]], [[9]]]
                y_end_inspection = [[[7]], [[8]], [[9]]]

            elif count_inspection == 1:

                x_end_inspection = [[[1.5]], [[1.5]], [[2]]]
                y_end_inspection = [[[9]], [[7.5]], [[8.5]]]

            elif count_inspection == 2:

                x_end_inspection = [[[7.5]], [[8.5]], [[9.5]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

            elif count_inspection == 3:

                x_end_inspection = [[[1]], [[1.5]], [[2]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

        elif select_scene == "scenario_test_factory_8":

            if count_inspection == 0:

                x_end_inspection = [[[1.5]], [[1.5]], [[2]]]
                y_end_inspection = [[[8]], [[9]], [[8.5]]]

            elif count_inspection == 1:

                x_end_inspection = [[[7]], [[8]], [[9]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

            elif count_inspection == 2:

                x_end_inspection = [[[6]], [[5]], [[4]]]
                y_end_inspection = [[[3.5]], [[3.5]], [[3.5]]]

            elif count_inspection == 3:

                x_end_inspection = [[[2]], [[1.5]], [[1]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

        elif select_scene == "scenario_test_factory_9":

            if count_inspection == 0:

                x_end_inspection = [[[1.5]], [[1.5]], [[2]]]
                y_end_inspection = [[[7]], [[9]], [[8]]]

            elif count_inspection == 1:

                x_end_inspection = [[[9]], [[9]], [[9]]]
                y_end_inspection = [[[9]], [[8]], [[7]]]

            elif count_inspection == 2:

                x_end_inspection = [[[7.5]], [[8.5]], [[9.5]]]
                y_end_inspection = [[[1.5]], [[1.5]], [[1.5]]]

            elif count_inspection == 3:

                x_end_inspection = [[[9]], [[9]], [[9]]]
                y_end_inspection = [[[2.5]], [[3]], [[3.5]]]

        elif select_scene == "scenario_test_factory_10":

            if count_inspection == 0:

                x_end_inspection = [[[2]], [[3]]]
                y_end_inspection = [[[6.5]], [[6.5]]]

            elif count_inspection == 1:

                x_end_inspection = [[[5]], [[6]]]
                y_end_inspection = [[[4]], [[4]]]

            elif count_inspection == 2:

                x_end_inspection = [[[8]], [[9]]]
                y_end_inspection = [[[7]], [[7]]]

            elif count_inspection == 3:

                x_end_inspection = [[[8]], [[9]]]
                y_end_inspection = [[[1.5]], [[1.5]]]


        return x_end_inspection, y_end_inspection

if __name__ == "__main__":
    scene = Scenary()
    scene.scenario_compared_8(plot_scenario=1)
