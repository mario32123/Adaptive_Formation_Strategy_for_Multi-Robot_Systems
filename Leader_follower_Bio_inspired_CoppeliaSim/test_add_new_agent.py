"""
@file test_add_new_agent.py
@brief Test runner for the "add new agent" variant (4 robots) in CoppeliaSim.

Same flow as main_coppeliasim.py but wired to the 4-robot controller:
    Libraries.Swarm_controller_coppeliasim_add_new_agent

Requirements:
    - CoppeliaSim running the scene scenerios/Scenario_Factory_add_new_aggent.ttt
      (objects EVA_0, EVA_0#0, EVA_0#1 and EVA_0#2), with the simulation PLAYING.

Note:
    The scene geometry matches "scenario_test_free" in Scenery.py, which is also
    the only scene name supported by Formation_controller in this variant.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import math
import time

import Libraries.Bioinspired_Algorithm as PA
import Libraries.Swarm_controller_coppeliasim_add_new_agent as SWP
import Libraries.Scenery as sc
import Libraries.Histogram_Neighbor as hn
import Libraries.sim as sim


### ------------------------------------------------------------------------ ###
###  This scene STOPS the simulation as soon as the last client disconnects,   ###
###  and connect_EVA() begins with simxFinish(-1). So every time the code      ###
###  reconnects, the simulation is found stopped and the robots do not move.   ###
###  For this test we wrap connect_EVA to press PLAY right after connecting.   ###
###  This is test scaffolding only: no library file is modified.               ###
### ------------------------------------------------------------------------ ###

_connect_original = SWP.Swarm_Controller.connect_EVA


def connect_and_play(self):
    handles = _connect_original(self)
    clientID = handles[0]
    rc, estado = sim.simxGetInMessageInfo(clientID, sim.simx_headeroffset_server_state)
    if rc == 0 and not (estado & 1):
        sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)
        time.sleep(1.0)
        print("   [test] simulacion arrancada tras conectar", flush=True)
    return handles


SWP.Swarm_Controller.connect_EVA = connect_and_play


if __name__ == "__main__":

    ### Init all the variables and objects ###

    sc_object_select_scene = sc.select_scene_class()
    object_swarm_controller = SWP.Swarm_Controller()
    object_hn = hn.Histograma_Neighbor()

    select_scene = "scenario_test_free"
    xMax_leader = 0.1
    xMin_leader = -0.1
    AU_path_planning = 'PSO'
    AU_swarm_selector_controller = 'PSO'
    AU_swarm_formation_controller = 'PSO'
    select_function = 'PP'

    ### 4 robots: the extra agent starts away from the swarm at (3, 7.5) ###

    x_init = [3, 1, 1.5, 2]
    y_init = [7.5, 5, 5, 5]
    x_init_aux = [x_init[-1]]
    y_init_aux = [y_init[-1]]

    inspection_activate = 1
    type_formation_base_data = ['n-gone', 'Line_x', 'Line_y']
    count_inspection = 0
    CoppeliaSim = 1
    signal_formation = 1

    ### Find the ends points for the swarm robots and the objects within the scene ###

    x_end, y_end, square_value_x, square_value_y = sc_object_select_scene.select_ends_square(select_scene)
    len_xend = len(x_end)

    print(f"Escena  : {select_scene}  ({len_xend} etapas, {len(square_value_x)} obstaculos)")
    print(f"Robots  : {SWP.NUM_ROBOTS}  |  x_init = {x_init}  y_init = {y_init}")
    print(f"Variante: Swarm_controller_coppeliasim_add_new_agent")
    print(f"fault_applied (interno del controlador) = {object_swarm_controller.fault_applied}")

    for k in range(len_xend):

        inicio = time.time()
        inicio_etapa = inicio

        print(f"\n{'=' * 78}\n"
              f"ETAPA {k + 1}/{len_xend}  |  meta del lider = "
              f"({x_end[k][0]:.2f}, {y_end[k][0]:.2f})  |  PP={AU_path_planning}\n"
              f"{'=' * 78}", flush=True)

        ### Leader path planning ###

        x_best_neighbor, y_best_neighbor, x_bio, y_bio = object_hn.best_neighbor(
            x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k,
            AU_path_planning, xMax_leader, xMin_leader, select_function, select_scene)

        print(f"Ruta del lider calculada en {time.time() - inicio:.3f} s "
              f"({len(x_best_neighbor)} puntos)", flush=True)

        final_x_values = x_best_neighbor
        final_y_values = y_best_neighbor
        path_leader = [final_x_values, final_y_values]

        ### Formation following (this is where the 4th agent joins the swarm) ###

        (Historic_particles_x, Historic_particles_y, point_color_hist,
         Historic_particles_x_real, Historic_particles_y_real) = object_swarm_controller.Swarm_positions(
            path_leader, type_formation_base_data, AU_swarm_selector_controller,
            AU_swarm_formation_controller, select_scene,
            final_x_values[-1], final_y_values[-1], signal_formation,
            etapa=k + 1, total_etapas=len_xend)

        print(f"\nRobots seguidos: {len(Historic_particles_x)}")
        for i in range(len(Historic_particles_x)):
            rol = 'LIDER    ' if i == len(Historic_particles_x) - 1 else f'seguidor{i + 1}'
            print(f"   {rol}: ideal fin=({Historic_particles_x[i][-1]:6.2f}, {Historic_particles_y[i][-1]:6.2f})"
                  f"   real fin=({Historic_particles_x_real[i][-1]:6.2f}, {Historic_particles_y_real[i][-1]:6.2f})")

        ### Inspection stage ###

        if inspection_activate == 1:

            x_end_inspection, y_end_inspection = sc_object_select_scene.select_inspection_values(
                select_scene, count_inspection, x_init)

            inicio = time.time()

            (Historic_particles_x, Historic_particles_y, final_x_values, final_y_values,
             x_init_aux, y_init_aux, x_init, y_init,
             simple_path_machine_x, simple_path_machine_y) = object_hn.Path_followers(
                Historic_particles_x, Historic_particles_y, final_x_values, final_y_values,
                x_end_inspection, y_end_inspection, square_value_x, square_value_y,
                x_init_aux, y_init_aux, x_init, y_init, AU_path_planning,
                select_function, select_scene, CoppeliaSim)

            print(f"\nRutas de inspeccion calculadas en {time.time() - inicio:.3f} s", flush=True)

            count_inspection = count_inspection + 1

            position_robot_x, position_robot_y = object_swarm_controller.Simulation_EVA(
                simple_path_machine_x, simple_path_machine_y,
                etapa=k + 1, total_etapas=len_xend)

        print(f"\nETAPA {k + 1}/{len_xend} completada en {time.time() - inicio_etapa:.1f} s", flush=True)

    print("\nFIN DE LA PRUEBA")
