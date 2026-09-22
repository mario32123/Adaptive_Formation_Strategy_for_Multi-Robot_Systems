""""
main_simulator.py

This code present main function to execute the swarm robots in simulation level (without kinematics)

Author:
    Mario Andres  Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FCTE)
Version:
    0.0.1 (beta)

Release Date:
    JUN 18, 2024

Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)
"""""

import Libraries.Bioinspired_Algorithm as PA
import Libraries.Swarm_Controller_main as SW
import Libraries.Scenery as sc
import Libraries.Histogram_Neighbor as hn
import time
import matplotlib.pyplot as plt
import numpy as np
import math


if __name__ == "__main__":

    """"
    The PSO_PP that obtain the best path planing for the EVA-MARIA robot

    Init Variables:

        ctf                     = Bioinspired object
        sc_object               = scene object
        sc_object_select_scene  = select scene object
        object_swarm_controller = swarm controller object
        object_hn               = Histogram object
        select_scene            = select the scene
        xMax_leader             = search space max for the find the path planning
        xMin_leader             = search space min for the find the path planning
        AU_PP                   = Algorith to find the path planning
        AU_swarm                = Algorith to controller the swarm positions
        select_function         = COMPARED or PP, COMPARED is used to comapared with others algorithms and PP is used
                                  in Swarm application
        x_init                  = swarm init position in x axis
        x_init_aux              = leader init position in x axis
        y_init                  = swarm init position in y axis
        y_init_aux              = leader init position in y axis
        inspection_activate     = on or off the inspection
        type_formation_base_data= possibles formations
        count_inspection        = selec the space on the scene
        plot_scenario_send      = plot the path planning followers
        robot                   = Robot to use
        signal_formation        = signal for improvement the x-, x+, y- and y+ formation

    """""

    ### Init all the variables and objects ###

    ctf = PA.PSO()
    sc_object = sc.Scenary()
    sc_object_select_scene = sc.select_scene_class()
    object_swarm_controller = SW.Swarm_Controller()
    object_hn = hn.Histograma_Neighbor()
    select_scene = "scenario_test_factory_1"  # scenarios to test 1, 6, 9 and 8
    # select_scene = "scenario_test_free"  # scenarios to test 1, 6, 9 and 8
    plot_pp_compared = 0
    xMax_leader = 0.4
    xMin_leader = -0.4
    AU_PP = 'PSO'
    AU_swarm = 'PSO'
    select_function = 'PP'
    x_init = [1, 1.5, 2.5]
    # x_init = [3, 3, 3, 1, 1.5, 2] # scenario free to add 3 new agents
    # x_init = [3, 3, 1, 1.5, 2]  # scenario free to add 2 new agents
    # x_init = [3, 1, 1.5, 2]  # scenario free to add 1 new agents
    x_init_aux = [x_init[-1]]
    y_init = [1.5, 1.5, 1.5]
    # y_init = [8, 7.5, 7, 5, 5, 5] # scenario free to add new 3 agents
    # y_init = [7.5, 7, 5, 5, 5] # scenario free to add new 2 agents
    # y_init = [7.5, 5, 5, 5]  # scenario free to add new 1 agents
    y_init_aux = [y_init[-1]]
    inspection_activate = 1
    # type_formation_base_data = ['Triangle', 'Line_x', 'Line_y', 'Line_x-', 'Line_y-']
    type_formation_base_data = ['n-gone', 'Line_x', 'Line_y']
    # type_formation_base_data = ['n-gone', 'n-gone', 'n-gone']
    count_inspection = 0
    plot_scenario_send = 1
    robot = 0
    position_robot_x_final = []
    position_robot_y_final = []
    signal_formation_aux = []
    signal_formation = 1

    ### Find the ends points for the swarm robots and the objects within the scene ###

    x_end, y_end, square_value_x, square_value_y = sc_object_select_scene.select_ends_square(select_scene)

    ### Loop to across all the machines ###

    for k in range(len(x_end)):

        final_x_values = []
        final_y_values = []

        ### Init to calculate the execution time ###

        inicio = time.time()

        ### Find the better path planning using the AU_PP algorithm for the leader ###

        x_best_neighbor, y_best_neighbor, x_bioinspired, y_bioinspired = object_hn.best_neighbor(x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k, AU_PP, xMax_leader, xMin_leader, select_function, select_scene)

        if plot_pp_compared == 1:

            min_object_1_x = 3
            max_object_1_x = 6
            min_object_1_y = 0.5
            max_object_1_y = 3

            object_x1 = [min_object_1_x, max_object_1_x, max_object_1_x, min_object_1_x, min_object_1_x]
            object_y1 = [min_object_1_y, min_object_1_y, max_object_1_y, max_object_1_y, min_object_1_y]

            figsi , ax = plt.subplots()

            ### Calculando las distancias de las trayectorias HM ###

            x_HM = np.array(x_best_neighbor)
            y_HM = np.array(y_best_neighbor)
            x_BIO = np.array(x_bioinspired)
            y_BIO = np.array(y_bioinspired)

            # Calcular las diferencias entre puntos consecutivos
            dx_HM = np.diff(x_HM)
            dy_HM = np.diff(y_HM)
            dx_BIO = np.diff(x_BIO)
            dy_BIO = np.diff(y_BIO)
            # Calcular la distancia euclidiana entre puntos consecutivos
            distances_HM = np.sqrt(dx_HM ** 2 + dy_HM ** 2)
            distances_BIO = np.sqrt(dx_BIO ** 2 + dy_BIO ** 2)

            # Sumar todas las distancias para obtener la longitud de la trayectoria
            longitud_trayectoria_HM = np.sum(distances_HM)
            longitud_trayectoria_BIO = np.sum(distances_BIO)

            print("La longitud de la trayectoria HM es:", longitud_trayectoria_HM)
            print("La longitud de la trayectoria BIO es:", longitud_trayectoria_BIO)

            ### Plot the walls and object on the scenario ###

            ax.plot(x_best_neighbor, y_best_neighbor, label='PP_HM', color='green')
            # ax.plot(x_bioinspired, y_bioinspired, label='PP_Bio', color='blue')
            ax.plot(object_x1, object_y1, color='red')
            plt.xlabel('X-axis (m)')
            plt.ylabel('Y-axis (m)')
            plt.grid(True)
            # plt.legend()
            plt.show()

        ### Final time ###

        fin = time.time()
        duracion = fin - inicio

        ### The time to find the path for the leader ###

        print("Tiempo de ejecución del lider:", duracion, "segundos")

        final_x_values = x_best_neighbor
        final_y_values = y_best_neighbor

        ### Plot the scene and the path planning for the swarm robots ###

        square_value_x, square_value_y = sc_object_select_scene.select_scene(select_scene, final_x_values, final_y_values)

        ### Create more points to see the animation ####

        path_leader = [final_x_values, final_y_values]
        path_leader_extended_x, path_leader_extended_y = sc_object.generar_puntos(final_x_values, final_y_values, espacio=0.03)
        path_leader_extended = [path_leader_extended_x, path_leader_extended_y]

        ### Find the followers position based on the formation used ###

        Historic_particles_x, Historic_particles_y, point_color_hist, error_x_swarm, error_y_swarm = object_swarm_controller.Swarm_positions(x_init, y_init, path_leader_extended, type_formation_base_data, AU_swarm, select_scene, signal_formation)

        for i in range(2):

            mse_x = np.mean(np.square(error_x_swarm[i]))
            mse_y = np.mean(np.square(error_y_swarm[i]))
            print(f"MSE de la lista {i + 1} en X: {mse_x}")
            print(f"MSE de la lista {i + 1} en Y: {mse_y}")

        ### Init the inspection stage ###

        if inspection_activate == 1:

            ### Find the points of the machine to make the inspection ###

            x_end_inspection, y_end_inspection = sc_object_select_scene.select_inspection_values(select_scene, count_inspection, x_init)

            ### Init time execution for calculate the path planning for the followers for each inspection machine ###

            inicio = time.time()

            ### Calculate the path planning for the followers for each inspection machine ###

            (Historic_particles_x, Historic_particles_y, path_leader_extended_x, path_leader_extended_y,
             x_init_aux, y_init_aux, x_init, y_init, simple_path_machine_x, simple_path_machine_y) = (
                object_hn.Path_followers(Historic_particles_x, Historic_particles_y, path_leader_extended_x,
                                         path_leader_extended_y,x_end_inspection, y_end_inspection, square_value_x,
                                         square_value_y, x_init_aux, y_init_aux, x_init, y_init, AU_PP, select_function, select_scene))

            ### Final time ###

            fin = time.time()
            duracion = fin - inicio

            if k + 1 < len(x_end):

                x_end_aux = x_end[k+1]
                y_end_aux = y_end[k+1]
                x_init_sub = x_init
                y_init_sub = y_init
                # Calcular distancias con índice
                distancias = []
                for i, (xi, yi) in enumerate(zip(x_init_sub, y_init_sub)):
                    distancia = math.sqrt((xi - x_end_aux[0]) ** 2 + (yi - y_end_aux[0]) ** 2)
                    distancias.append((distancia, i))

                # Ordenar por distancia ascendente
                distancias.sort()

                # Crear vector auxiliar con los puntos ordenados (el más cercano al final)
                x_init = [x_init_sub[i] for _, i in distancias[::-1]]
                y_init = [y_init_sub[i] for _, i in distancias[::-1]]

                if x_init[-1] != x_init_sub[-1]:

                    signal_formation = -1 * signal_formation
                else:
                    signal_formation = signal_formation

                x_init_aux = [x_init[-1]]
                y_init_aux = [y_init[-1]]
            else:
                pass

            ### The time to find the path planning for the followers ###

            print("Tiempo de ejecución de los seguidores:", duracion, "segundos")

            ### Change the area to make the inspection ###

            count_inspection = count_inspection + 1

            ### plot the animation swarm robots ###

            best_neighbor_send = [path_leader_extended_x, path_leader_extended_y]

            square_value_x, square_value_y = sc_object_select_scene.select_animation(select_scene, plot_scenario_send, best_neighbor_send, Historic_particles_x, Historic_particles_y, point_color_hist)


