""""
main_simulator.py

This code present main function to execute the swarm robots

Author:
    Mario Andres  Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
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
import ast
import Libraries.Scenery as sc
import numpy as np
import pandas as pd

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
        scenario                = scenario number 1, 5, 6, 7 or 8
        xMax_leader             = search space max for the find the path planning
        xMin_leader             = search space min for the find the path planning
        AU_PP                   = Algorith to find the path planning
        x_init                  = swarm init position in x axis
        x_init_aux              = leader init position in x axis
        y_init                  = swarm init position in y axis
        y_init_aux              = leader init position in y axis
        number_experiments      = Number of experiment to run the PP 
        select_function         = COMPARED or PP, COMPARED is used to comapared with others algorithms and PP is used
                                  in Swarm application
        PP                      = Used to calculate the STD

    """""

    ### Init all the variables and objects ###
    # scenario                                              ==> used for path_planning and for the VSSS robot following 
    # bio_inspired_algorithm_path_planning                  ==> bio-inspired algorithm used for path planning (PSO, MFO, CPO and MESSI)
    # bio_inspired_algorithm_path_planning_implementation   ==> used for the VSSS robot following (PSO, MFO, CPO and MESSI)
    # folder_path_planning                                  ==> folder where the path planning results are stored
    # folder_VSSS_robot_following                           ==> folder where the VSSS robot following results are stored
    
    scenario = 1
    select_scene  = f"scenario_compared_{scenario}"
    sc_object_select_scene = sc.select_scene_class()
    bio_inspired_algorithm_path_planning = "CPO"
    bio_inspired_algorithm_path_planning_implementation = "CPO"
    folder_path_planning = "results_bio_inspired_path_planning"
    folder_VSSS_robot_following = "results_bio_inspired_path_planning_VSSS_robot_following"
        
    df_real_robot = pd.read_csv(f'{folder_VSSS_robot_following}/Corobeu_experiment_{bio_inspired_algorithm_path_planning_implementation}_Scenario_{scenario}.csv')
    df_path_planning = pd.read_csv(f'{folder_path_planning}/Path_Planning_{bio_inspired_algorithm_path_planning}_scenario_compared_{scenario}.csv')

    best_row = df_path_planning.loc[df_path_planning[f'len_{bio_inspired_algorithm_path_planning}'].idxmin()]

    path_bio_inspired_x_sc_1 = ast.literal_eval(best_row[f'X_path{bio_inspired_algorithm_path_planning}'])
    path_bio_inspired_y_sc_1 = ast.literal_eval(best_row[f'Y_path{bio_inspired_algorithm_path_planning}'])

    path_planning_VSSS_x_sc_1 = df_real_robot["x_out"].tolist()
    path_planning_VSSS_y_sc_1 = df_real_robot["y_out"].tolist()

    # align lengths (truncate to shortest to avoid index errors)
    nx = min(len(path_bio_inspired_x_sc_1), len(path_planning_VSSS_x_sc_1))
    ny = min(len(path_bio_inspired_y_sc_1), len(path_planning_VSSS_y_sc_1))

    mse_x = np.mean((np.array(path_bio_inspired_x_sc_1[:nx]) - np.array(path_planning_VSSS_x_sc_1[:nx])) ** 2)
    mse_y = np.mean((np.array(path_bio_inspired_y_sc_1[:ny]) - np.array(path_planning_VSSS_y_sc_1[:ny])) ** 2)

    print(f"MSE_x ({bio_inspired_algorithm_path_planning} vs {bio_inspired_algorithm_path_planning_implementation}_VSSS):", float(mse_x))
    print(f"MSE_y ({bio_inspired_algorithm_path_planning} vs {bio_inspired_algorithm_path_planning_implementation}_VSSS):", float(mse_y))
    square_value_x, square_value_y = sc_object_select_scene.select_scene(select_scene, bio_inspired_algorithm_path_planning, bio_inspired_algorithm_path_planning_implementation, [path_bio_inspired_x_sc_1, path_planning_VSSS_x_sc_1], [path_bio_inspired_y_sc_1, path_planning_VSSS_y_sc_1])

