"""
@file main_coppeliasim.py
@brief Main script to run swarm robots using the CoppeliaSim simulator.

This module loads the bioinspired path planning and swarm control libraries, selects
scene endpoints, computes leader and follower trajectories, and exports results to CSV.

Author:
    Mario Andres  Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
Version:
    0.0.1 (beta)

Release Date:
    MAR 19, 2026

Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)
"""

import os
import traceback

### Adaptability experiment of the article: a fourth robot joins the swarm in stage 1
### and the leader fails in stage 2 (scene Scenario_Factory_1_4robots.ttt). Set before
### the libraries are imported, because they read these values when they load.
### setdefault keeps any value given from the terminal, so the campaign scripts still
### work. With False the program runs exactly as in the closed campaigns.

EXPERIMENTO_ADAPTABILIDAD = False

if EXPERIMENTO_ADAPTABILIDAD:
    os.environ.setdefault("SWARM_ESCENA", "1")
    os.environ.setdefault("SWARM_ETAPAS", "2")
    os.environ.setdefault("SWARM_NUM_ROBOTS", "4")
    os.environ.setdefault("SWARM_ORDEN_ROBOTS", "EVA_0#2,EVA_0,EVA_0#0,EVA_0#1")
    os.environ.setdefault("SWARM_AGENTE_LIBRE", "EVA_0#2")
    os.environ.setdefault("SWARM_FALLO_LIDER_ETAPA", "2")

import Libraries.Bioinspired_Algorithm as PA
import Libraries.Swarm_controller_coppeliasim as SWP # for test the regular coppeliasim controller
# import Libraries.Swarm_controller_coppeliasim_add_new_agent as SWP # for test the add new agent
###
### HOW TO SWITCH TO THE "ADD NEW AGENT" VARIANT (4 robots instead of 3):
###   1) Comment the first import above and uncomment the second one.
###      Both modules expose the SAME method signatures, so nothing else in this
###      file needs to change to make the call work.
###   2) Load the scene scenerios/Scenario_Factory_add_new_aggent.ttt in CoppeliaSim
###      and press PLAY (it must contain EVA_0, EVA_0#0, EVA_0#1 and EVA_0#2).
###   3) Use 4 initial positions below, for example:
###         x_init = [3, 1, 1.5, 2]
###         y_init = [7.5, 5, 5, 5]
###   4) NOTE: the CSV export at the end of this file is still hard-coded for 3
###      robots, so the 4th agent is NOT saved. Set save_data = 0 with this
###      variant, or extend the export before enabling it.
###
import Libraries.Scenery as sc
import Libraries.Histogram_Neighbor as hn
import time
import numpy as np
import csv
import math
import Libraries.Registro_Corrida as Registro_Corrida
import Libraries.ruido_sensores as ruido_sensores


### Output folders anchored to this file, not to the working directory. With
### relative names a run launched from the repository root (the default of the
### IDE) wrote its results one folder up, away from every other run, and the
### campaign table ended up split in two.

CARPETA_SCRIPT = os.path.dirname(os.path.abspath(__file__))


def etiqueta_de_la_configuracion():

    """"
    Tag that names the controller configuration of a run.

    Encodes every switch that changes what is being measured, so successive
    variants of the ablation never share a metrics file or a group of rows in the
    campaign table. The caller adds the stage count and the repetition.

    Return:

        (String) = e.g. V2D-cg-col-obs-h3-sal-reag-ev-evf-anc-rum
    """""

    ### Short tokens. Long paths are disabled on this machine (LongPathsEnabled =
    ### 0), so no path may exceed 259 characters, and the tag appears in the
    ### longest ones: the files inside a run folder and the formation metrics file.
    ### With the long tokens (V-2D-cohglobal-repulsion-obstaculos-hist3-salida-
    ### reagrupa-evita-evitaform) a run with a two-digit repetition already reached
    ### 258 characters, and one more token would have made the run fail to save.
    ###
    ###   V0 / V2D  controller      cg / 1v  all neighbours / first only
    ###   col       agent constraint obs      infrared term     gir  turning cost
    ###   hN        hysteresis       sal      corridor exit rule
    ###   reag      regrouping       ev / evf avoidance / also in formation
    ###   anc       targets on the commanded step of the neighbours ahead
    ###   rum       wrapped heading error in the PID       sr   no swarm radius
    ###   sgn       formation mirrored per axis by the sense of the leader route

    if not SWP.CONTROL_2D:
        etiqueta = "V0"
    else:
        etiqueta = "V2D"
        etiqueta += "-cg" if SWP.COHESION_GLOBAL else "-1v"
        if SWP.PESO_COLISION > 0:
            etiqueta += "-col"
        if SWP.PESO_OBSTACULOS > 0:
            etiqueta += "-obs"
        if SWP.PESO_GIRO > 0:
            etiqueta += "-gir"

    if SWP.PASOS_CONFIRMACION_FORMACION > 1:
        etiqueta += f"-h{SWP.PASOS_CONFIRMACION_FORMACION}"

    ### Relaxing to n-gone only once the whole swarm has left the corridor is a
    ### different selector deployment from relaxing on the leader's point alone,
    ### so those runs must not share a file name with the earlier ones.

    if SWP.RELAJAR_CON_TODO_EL_ENJAMBRE:
        etiqueta += "-sal"

    if SWP.REAGRUPAR_ANTES_DE_FORMACION:
        etiqueta += "-reag"

    if SWP.EVITACION_REACTIVA:
        etiqueta += "-ev"

    if SWP.EVITACION_EN_FORMACION:
        etiqueta += "-evf"

    if SWP.OBJETIVOS_EN_PASO_ORDENADO:
        etiqueta += "-anc"

    if SWP.EVA_Class_bioinspired.ERROR_RUMBO_ENVUELTO:
        etiqueta += "-rum"

    if SWP.SIGNO_POR_SENTIDO:
        etiqueta += "-sgn"

    ### An unbounded swarm radius is a different controller, not a tuning of the
    ### same one: it removes the rule that declares a lagging robot independent.
    ### Tagging it keeps those runs out of the bounded-radius averages.

    if SWP.RADIO_ENJAMBRE_M >= 100.0:
        etiqueta += "-sr"

    ### Swarm size, when it is not the three robots of the closed campaigns ###

    if SWP.NUM_ROBOTS != 3:
        etiqueta += f"-n{SWP.NUM_ROBOTS}"

    if SWP.AGENTE_LIBRE:
        etiqueta += "-inc"

    if SWP.FALLO_LIDER_ETAPA:
        etiqueta += f"-fall{SWP.FALLO_LIDER_ETAPA}"

    ### Ablation of the selector: the formation held everywhere ###

    if SWP.FORMACION_FIJA:
        etiqueta += "-fija-" + SWP.FORMACION_FIJA.replace("-", "").replace("_", "").lower()

    ### Noise campaign: degraded sensing, localisation and actuation ###

    if ruido_sensores.ACTIVO:
        etiqueta += f"-ruido{ruido_sensores.SEMILLA}"

    return etiqueta


if __name__ == "__main__":

    """"
    The PSO_PP that obtain the best path planing for the EVA-MARIA robot

    Init Variables:

        ctf                     = Bioinspired object
        sc_object               = scene object
        sc_object_select_scene  = select scene object
        object_swarm_controller = swarm controller object
        object_hn               = Histogram object
        select_scene            = select the scene, "scenario_test_factory_1", scenarios to test 1, 6, 9 and 8
        xMax_leader             = search space max for the find the path planning
        xMin_leader             = search space min for the find the path planning
        AU_path_planning        = Algorithm to find the path planning
        AU_swarm_selector_controller = Algorithm to controller the swarm positions
        AU_swarm_formation_controller = Algorithm to controller the swarm formation
        select_function         = COMPARED or PP, COMPARED is used to comapared with others algorithms and PP is used
                                  in Swarm application
        x_init                  = swarm init position in x axis, [3, 1, 1.5, 2] scenario free to add 1 new agents, others scenarios [1, 1.5, 2]
        x_init_aux              = leader init position in x axis
        y_init                  = swarm init position in y axis, [7.5, 5, 5, 5] scenario free to add new 1 agents, others scenarios [1.5, 1, 1.5]
        y_init_aux              = leader init position in y axis
        inspection_activate     = on or off the inspection
        type_formation_base_data= possibles formations
        count_inspection        = selec the space on the scene
        plot_scenario_send      = plot the path planning followers
        robot                   = Robot to use
        fault_applied           = Fault applied 1, 0 not fault of the leader (kill leader scenario)
        save_data               = save the data in csv file when the value is 1

    """""

    ### Init all the variables and objects ###

    ctf = PA.PSO()
    sc_object = sc.Scenary()
    sc_object_select_scene = sc.select_scene_class()
    object_swarm_controller = SWP.Swarm_Controller()
    object_hn = hn.Histograma_Neighbor()
    scene = 6

    ### SWARM_ESCENA overrides the scene, so a campaign on another scene does not
    ### depend on editing this line, nor on remembering the start pose below.

    _escena_env = os.environ.get("SWARM_ESCENA", "").strip()

    if _escena_env:
        scene = int(_escena_env)

    select_scene = f"scenario_test_factory_{scene}"
    xMax_leader = 0.1  # al hacerlo muy grande el lider sale de la zona de enjambre por ejemplo 0,4
    xMin_leader = -0.1 # al hacerlo muy grande el lider sale de la zona de enjambre por ejemplo -0,4
    AU_path_planning = 'PSO'
    AU_swarm_selector_controller = 'PSO'
    AU_swarm_formation_controller = 'PSO'
    select_function = 'PP'
    ### Start pose of the swarm; it must match the pose saved in the .ttt scene ###

    ### Start pose of every robot by name. The lists follow the chain order of
    ### SWP.NOMBRES_ROBOTS, leader last. EVA_0#2 exists only in the four-robot copy
    ### of Scenario_Factory_1 used by the adaptability experiments, where it waits
    ### in the lower corridor, off every route and outside the swarm radius.

    POSES_INICIALES = {
        1: {"EVA_0": (0.3, 1.5), "EVA_0#0": (0.25, 2), "EVA_0#1": (0.6, 2), "EVA_0#2": (5.0, 1.0)},
        "otras": {"EVA_0": (1, 1.5), "EVA_0#0": (1.5, 1), "EVA_0#1": (2, 1.5)},  # Scenes 6, 8 y 9
    }

    poses_escena = POSES_INICIALES.get(scene, POSES_INICIALES["otras"])
    sin_pose = [nombre for nombre in SWP.NOMBRES_ROBOTS if nombre not in poses_escena]

    if sin_pose:
        raise SystemExit(f"No start pose for {', '.join(sin_pose)} in scene {scene}.")

    x_init = [poses_escena[nombre][0] for nombre in SWP.NOMBRES_ROBOTS]
    y_init = [poses_escena[nombre][1] for nombre in SWP.NOMBRES_ROBOTS]
    x_init_aux = [x_init[-1]]
    y_init_aux = [y_init[-1]]
    inspection_activate = 1
    type_formation_base_data = ['n-gone', 'Line_x', 'Line_y']
    count_inspection = 0
    plot_scenario_send = 1
    CoppeliaSim = 1
    robot = 2
    signal_formation = 1

    ### Ideal and measured history of every robot, one list per robot in chain order ###

    n_robots = SWP.NUM_ROBOTS
    hist_x_ideal = [[] for _ in range(n_robots)]
    hist_y_ideal = [[] for _ in range(n_robots)]
    hist_x_real = [[] for _ in range(n_robots)]
    hist_y_real = [[] for _ in range(n_robots)]
    archivos_robot = []
    fault_applied = 0     
    save_data = 1    

    ##### Create the files to save the data ###
    
    folder = os.path.join(CARPETA_SCRIPT, "results_bio_inspired_swarm_robots")
    os.makedirs(folder, exist_ok=True)

    csv_prefix = "results_swarm_robots_with_coppeliasim"

    ### Find the ends points for the swarm robots and the objects within the scene ###

    x_end, y_end, square_value_x, square_value_y = sc_object_select_scene.select_ends_square(select_scene)

    ### Loop to across all the machines ###
    ###
    ### etapas_a_ejecutar limits how many machines are visited in this run.
    ### A number shortens the run, which is handy while debugging; the statistical
    ### campaign uses the whole map, since two stages exercise only one recovery
    ### from the dispersion the inspection leaves behind.
    ###
    ### SWARM_ETAPAS overrides it, so the campaign does not depend on remembering
    ### to edit this line:  SWARM_ETAPAS=0 sweeps the whole scene.

    etapas_a_ejecutar = 4

    _etapas_env = os.environ.get("SWARM_ETAPAS", "").strip()

    if _etapas_env:
        try:
            _pedidas = int(_etapas_env)
            etapas_a_ejecutar = None if _pedidas <= 0 else _pedidas
        except ValueError:
            print(f"WARNING: SWARM_ETAPAS={_etapas_env!r} is not an integer; "
                  f"using {etapas_a_ejecutar}.")

    len_xend = len(x_end) if etapas_a_ejecutar is None else min(etapas_a_ejecutar, len(x_end))

    ### Everything this run produces goes to a folder of its own, written as it
    ### happens: log, configuration, trajectories of every phase, contacts, events
    ### and a summary row for the campaign table (see Libraries/Registro_Corrida.py).
    ### The repetition is read here so the folder and the metrics file carry the
    ### same tag.

    repeticion = os.environ.get("SWARM_REPETICION", "").strip()

    nombre_corrida = f"{etiqueta_de_la_configuracion()}-et{len_xend}"

    if repeticion:
        nombre_corrida += f"-rep{repeticion}"

    nombre_corrida += f"_scene_{scene}"

    carpeta_corrida = Registro_Corrida.iniciar(
        os.path.join(CARPETA_SCRIPT, "resultados_corridas"), nombre_corrida,
        object_swarm_controller.rectangulos_de_la_escena(select_scene),
        {
            "escena": select_scene,
            "algoritmos": {"path_planning": AU_path_planning,
                           "selector": AU_swarm_selector_controller,
                           "formation_controller": AU_swarm_formation_controller},
            "select_function": select_function,
            "x_init": x_init, "y_init": y_init,
            "x_end": x_end, "y_end": y_end,
            "etapas_a_ejecutar": len_xend,
            "paso_lider_m": xMax_leader,
            "signal_formation_inicial": signal_formation,
            "inspeccion_activa": inspection_activate,
            "ruido": {"activo": ruido_sensores.ACTIVO,
                      "semilla": ruido_sensores.SEMILLA,
                      "descripcion": ruido_sensores.descripcion()},
            "constantes": {
                "Swarm_controller_coppeliasim": Registro_Corrida.constantes_de(SWP),
                "EVA_Class_bioinspired": Registro_Corrida.constantes_de(SWP.EVA_Class_bioinspired),
                "Histogram_Neighbor": Registro_Corrida.constantes_de(hn),
                "Bioinspired_Algorithm": Registro_Corrida.constantes_de(PA),
                "ruido_sensores": Registro_Corrida.constantes_de(ruido_sensores),
            },
        },
        variante=etiqueta_de_la_configuracion(), escena=select_scene, repeticion=repeticion,
        radio_robot=SWP.EVA_Class_bioinspired.RADIO_ROBOT_EVA_M,
        nombres_robots=SWP.NOMBRES_ROBOTS)

    print(f"Run log in {carpeta_corrida}", flush=True)

    #### Create the files ###

    ### Stages completed without an exception. A run that dies in stage 4 still
    ### measured stages 1 to 3, and throwing those away was costing whole runs:
    ### one crash discarded 33 minutes of simulation and left no CSV at all.

    etapas_completadas = 0
    fallo_etapa = None

    ### A stage that raises must not take the whole run with it.
    ###
    ### The metrics are collected incrementally, so the stages that already
    ### finished are valid data; letting the exception escape discarded them
    ### along with the simulator time they cost. The failure is recorded and
    ### reported instead, which also turns 'the run did not finish' into a
    ### measurable outcome rather than a missing file.

    try:
        for k in range(len_xend):
        ###for k in range(1):

            if save_data == 1:

                archivos_robot = [os.path.join(folder, f"{csv_prefix}_path_planning_{AU_path_planning}_selector_controller_{AU_swarm_selector_controller}_formation_controller_{AU_swarm_formation_controller}_robot_{r + 1}_scene_{scene}.csv")
                                  for r in range(n_robots)]

            else:
                pass

            final_x_values = []
            final_y_values = []

            ### Init to calculate the execution time ###

            inicio = time.time()
            inicio_etapa = inicio

            print(f"\n{'=' * 78}\n"
                  f"STAGE {k + 1}/{len_xend}  |  scene {scene}  |  leader goal = "
                  f"({x_end[k][0]:.2f}, {y_end[k][0]:.2f})  |  PP={AU_path_planning}\n"
                  f"{'=' * 78}", flush=True)

            Registro_Corrida.etapa(k + 1, meta_lider=[x_end[k][0], y_end[k][0]],
                                   signal_formation=signal_formation)

            ### Find the better path planning using the AU_PP algorithm ###

            x_best_neighbor, y_best_neighbor, x_bioinspired, y_bioinspired = object_hn.best_neighbor(x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k, AU_path_planning, xMax_leader, xMin_leader, select_function, select_scene)

            ### Final time ###

            fin = time.time()
            duracion = fin - inicio

            ### The time to find the path for the leader ###

            print(f"Leader route computed in {duracion:.3f} s "
                  f"({len(x_best_neighbor)} points)", flush=True)

            final_x_values = x_best_neighbor
            final_y_values = y_best_neighbor

            ### Plot the scene and the path planning for the swarm robots ###

            # square_value_x, square_value_y = sc_object_select_scene.select_scene(select_scene, final_x_values, final_y_values)

            ### Create more points to see the animation ####

            path_leader = [final_x_values, final_y_values]

            ### Sense of the formation along each axis for this stage, from the leader
            ### route (see SIGNO_POR_SENTIDO in the controller). It is decided before the
            ### regrouping, whose slots use the same offsets as the formation phase.

            if SWP.SIGNO_POR_SENTIDO:

                signal_formation = SWP.signos_por_sentido(path_leader, signal_formation)

                print(f"Formation signs in stage {k + 1}: "
                      f"x {signal_formation[0]:+d}, y {signal_formation[1]:+d}", flush=True)

                Registro_Corrida.evento("signos_formacion", sx=signal_formation[0],
                                        sy=signal_formation[1])

            ### Regroup before the formation phase. After an inspection the followers
            ### are scattered over the machines, and the formation phase has no
            ### planner to bring them back (see REAGRUPAR_ANTES_DE_FORMACION).

            if k > 0 and SWP.REAGRUPAR_ANTES_DE_FORMACION:

                Registro_Corrida.fase("reagrupamiento")

                inicio_reagrupamiento = time.time()

                object_swarm_controller.Reagrupar_enjambre(
                    path_leader, type_formation_base_data, AU_swarm_selector_controller,
                    AU_path_planning, select_function, select_scene,
                    square_value_x, square_value_y, signal_formation,
                    etapa=k + 1, total_etapas=len_xend)

                print(f"Regrouping completed in {time.time() - inicio_reagrupamiento:.1f} s",
                      flush=True)

            ### Find the followers position based on the formation used ###

            Registro_Corrida.fase("formacion")

            ### Free agent of the incorporation experiment: its own route for this
            ### formation phase while it is still outside the swarm ###

            ruta_agente_libre = None

            if not object_swarm_controller.agente_libre_incorporado():
                ruta_agente_libre = object_swarm_controller.planificar_agente_libre(
                    path_leader, AU_path_planning, select_function, select_scene,
                    square_value_x, square_value_y)

            ### The leader can fail in the middle of the stage (see FALLO_LIDER_ETAPA).
            ### The swarm notices by itself, hands the lead to the member closest to the
            ### one that fell and comes back here: the new leader plans the rest of the
            ### stage from where it stands and the formation phase carries on behind it.
            ### Without a failure the loop runs once and this is the call of always.

            while True:

                Historic_particles_x, Historic_particles_y, point_color_hist, Historic_particles_x_real, Historic_particles_y_real = object_swarm_controller.Swarm_positions(path_leader, type_formation_base_data, AU_swarm_selector_controller,  AU_swarm_formation_controller, select_scene, final_x_values[-1], final_y_values[-1], signal_formation, etapa=k + 1, total_etapas=len_xend, ruta_agente_libre=ruta_agente_libre)

                for r in range(n_robots):
                    hist_x_ideal[r].extend(Historic_particles_x[r])
                    hist_y_ideal[r].extend(Historic_particles_y[r])
                    hist_x_real[r].extend(Historic_particles_x_real[r])
                    hist_y_real[r].extend(Historic_particles_y_real[r])

                if not object_swarm_controller.replanificar_lider:
                    break

                object_swarm_controller.replanificar_lider = False

                nuevo_lider = object_swarm_controller.miembros[-1]

                x_init_aux = [Historic_particles_x_real[nuevo_lider][-1]]
                y_init_aux = [Historic_particles_y_real[nuevo_lider][-1]]

                inicio = time.time()

                x_best_neighbor, y_best_neighbor, x_bioinspired, y_bioinspired = object_hn.best_neighbor(x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k, AU_path_planning, xMax_leader, xMin_leader, select_function, select_scene)

                final_x_values = x_best_neighbor
                final_y_values = y_best_neighbor
                path_leader = [final_x_values, final_y_values]

                print(f"New leader {SWP.NOMBRES_ROBOTS[nuevo_lider]}: route to the stage goal "
                      f"computed in {time.time() - inicio:.3f} s ({len(final_x_values)} points)",
                      flush=True)

                Registro_Corrida.evento(
                    "replanificacion_lider", robot=SWP.NOMBRES_ROBOTS[nuevo_lider],
                    desde=[round(x_init_aux[0], 3), round(y_init_aux[0], 3)],
                    puntos=len(final_x_values))

                ### The sense of the formation belongs to the route, which is new ###

                if SWP.SIGNO_POR_SENTIDO:
                    signal_formation = SWP.signos_por_sentido(path_leader, signal_formation)

                ### A free agent that has already joined does not drive its own route ###

                if object_swarm_controller.agente_libre_incorporado():
                    ruta_agente_libre = None


            ### Init the inspection stage ###

            if inspection_activate == 1:

                ### Find the points of the machine to make the inspection ###

                Registro_Corrida.fase("rutas_inspeccion")

                x_end_inspection, y_end_inspection = sc_object_select_scene.select_inspection_values(select_scene, count_inspection, x_init)

                ### Robots that inspect no machine in this room wait where the formation
                ### left them, beside the group: the fourth robot, for which the room has
                ### no machine, and any robot whose wheels are cut. A fixed waiting point
                ### has to be reachable from wherever the formation ends: the one chosen
                ### for stage 1 sat behind the robot parked at the machine (8.2, 2.0) and
                ### left the fourth robot 0.88 m short, closing 0.02 m per extra round.

                sin_maquina = []

                if len(SWP.NOMBRES_ROBOTS) > 3 and len(x_end_inspection) == len(SWP.NOMBRES_ROBOTS):
                    sin_maquina.append(0)

                ### A robot that failed never reaches the machine it was assigned. The
                ### machine goes to a robot that has none of its own and is still
                ### running, so the room is completed with one robot fewer; when there
                ### is nobody to take it over, that inspection is lost.

                for parado in object_swarm_controller.detenidos:

                    if parado in sin_maquina:
                        continue

                    reemplazo = next((r for r in sin_maquina
                                      if r not in object_swarm_controller.detenidos), None)

                    if reemplazo is None:

                        print(f"Inspection {count_inspection + 1}: the machine of "
                              f"{SWP.NOMBRES_ROBOTS[parado]} is not inspected", flush=True)

                        Registro_Corrida.evento("inspeccion_perdida",
                                                robot=SWP.NOMBRES_ROBOTS[parado],
                                                sala=count_inspection + 1)
                    else:

                        x_end_inspection[reemplazo] = x_end_inspection[parado]
                        y_end_inspection[reemplazo] = y_end_inspection[parado]

                        sin_maquina.remove(reemplazo)

                        print(f"Inspection {count_inspection + 1}: "
                              f"{SWP.NOMBRES_ROBOTS[reemplazo]} takes over the machine of "
                              f"{SWP.NOMBRES_ROBOTS[parado]}", flush=True)

                        Registro_Corrida.evento("inspeccion_reasignada",
                                                robot=SWP.NOMBRES_ROBOTS[reemplazo],
                                                de=SWP.NOMBRES_ROBOTS[parado],
                                                sala=count_inspection + 1)

                    sin_maquina.append(parado)

                for espera in sin_maquina:

                    x_end_inspection[espera] = [[Historic_particles_x[espera][-1]]]
                    y_end_inspection[espera] = [[Historic_particles_y[espera][-1]]]

                ### Init time execution for calculate the path planning for the followers for each inspection machine ###

                inicio = time.time()

                ### Calculate the path planning for the followers for each inspection machine ###

                Historic_particles_x, Historic_particles_y, final_x_values, final_y_values, x_init_aux, y_init_aux, x_init, y_init, simple_path_machine_x, simple_path_machine_y = object_hn.Path_followers(Historic_particles_x, Historic_particles_y, final_x_values, final_y_values,x_end_inspection, y_end_inspection, square_value_x, square_value_y, x_init_aux, y_init_aux, x_init, y_init, AU_path_planning, select_function, select_scene, CoppeliaSim)

                ### Final time ###

                fin = time.time()
                duracion = fin - inicio

                ### Change the leader ###

                ### The time to find the path planning for the followers ###

                print(f"Inspection routes computed in {duracion:.3f} s", flush=True)

                ### Change the area to make the inspection ###

                count_inspection = count_inspection + 1

                if k + 1 < len(x_end):

                    x_end_aux = x_end[k+1]
                    y_end_aux = y_end[k+1]
                    x_init_sub = x_init
                    y_init_sub = y_init
                    # Compute distances with index
                    distancias = []
                    for i, (xi, yi) in enumerate(zip(x_init_sub, y_init_sub)):
                        distancia = math.sqrt((xi - x_end_aux[0]) ** 2 + (yi - y_end_aux[0]) ** 2)
                        distancias.append((distancia, i))

                    # Sort by ascending distance
                    distancias.sort()

                    # Create temporary vector with ordered points (closest to target last)
                    x_init = [x_init_sub[i] for _, i in distancias[::-1]]
                    y_init = [y_init_sub[i] for _, i in distancias[::-1]]

                    if x_init[-1] != x_init_sub[-1]:

                        ### Reverting the order must revert BOTH axes.
                        ###
                        ### Restoring x_init while leaving y_init reordered pairs
                        ### each robot's x with another robot's y, so the swarm the
                        ### controller sees is not the swarm that exists, and the
                        ### leader of the next stage lands on a point where no robot
                        ### is. Measured effect: a follower driven north, against the
                        ### arena wall at y = 10.31, while the leader ran south to
                        ### y = 2.20, which is the degraded stage that appeared in
                        ### one run out of five.

                        ### With SIGNO_POR_SENTIDO the sign is decided from the next
                        ### route instead, so only the order is kept here.

                        if not SWP.SIGNO_POR_SENTIDO:
                            signal_formation = -1 * signal_formation

                        x_init = x_init_sub
                        y_init = y_init_sub

                        print(f"Leader change after stage {k + 1}: keeping "
                              f"the order" + ("" if SWP.SIGNO_POR_SENTIDO else
                                             f" and inverting signal_formation to {signal_formation}"),
                              flush=True)

                    else:
                        signal_formation = signal_formation

                    ### The next stage is led by the last member of the chain, which
                    ### is the last robot until one of them fails.

                    if object_swarm_controller.detenidos:
                        lider_actual = object_swarm_controller.miembros[-1]
                    else:
                        lider_actual = len(x_init) - 1

                    x_init_aux = [x_init[lider_actual]]
                    y_init_aux = [y_init[lider_actual]]
                else:
                    pass

                ### Send the path to coppeliaSim ###

                Registro_Corrida.fase("inspeccion")

                if fault_applied == 1:

                    simple_path_machine_x_new = simple_path_machine_x
                    simple_path_machine_x_new.pop(0)
                    simple_path_machine_x_new.append([3.9])
                    simple_path_machine_y_new = simple_path_machine_y
                    simple_path_machine_y_new.pop(0)
                    simple_path_machine_y_new.append([4.2])
                    position_robot_x, position_robot_y = object_swarm_controller.Simulation_EVA(simple_path_machine_x_new,
                                                                                                simple_path_machine_y_new,
                                                                                                etapa=k + 1,
                                                                                                total_etapas=len_xend,
                                                                                                Scene=select_scene)
                else:
                    position_robot_x, position_robot_y = object_swarm_controller.Simulation_EVA(simple_path_machine_x, simple_path_machine_y, etapa=k + 1, total_etapas=len_xend, Scene=select_scene)

                print(f"STAGE {k + 1}/{len_xend} completed in {time.time() - inicio_etapa:.1f} s", flush=True)

                Registro_Corrida.fin_etapa(k + 1)

            etapas_completadas = etapas_completadas + 1

    except Exception as excepcion:

        fallo_etapa = f"stage {etapas_completadas + 1}: "
        fallo_etapa += f"{type(excepcion).__name__}: {excepcion}"

        Registro_Corrida.evento("fallo", fallo_etapa)

        print("", flush=True)
        print("=" * 62, flush=True)
        print(f"RUN INTERRUPTED at {fallo_etapa}", flush=True)
        print(f"Stages completed: {etapas_completadas} of {len_xend}", flush=True)
        print("The metrics of the completed stages are saved.", flush=True)
        print("=" * 62, flush=True)

        traceback.print_exc()

    ### The per-robot CSVs are a convenience; the formation metrics below are
    ### the experiment. A failure writing the former must not prevent the
    ### latter, which is what the whole campaign is measuring.

    try:
        if save_data == 1:

            ### Save the robots positions ###

            # Open one file per robot in write mode ###
            for r, ruta in enumerate(archivos_robot):
                with open(ruta, mode='w', newline='') as archivo_csv_robot:
                    # Create the CSV object
                    escritor_csv_robot = csv.writer(archivo_csv_robot)

                    # Write the titles
                    escritor_csv_robot.writerow(
                        [f'swarm_robot_{r + 1}_x_ideal', f'swarm_robot_{r + 1}_x_real',
                         f'swarm_robot_{r + 1}_y_ideal', f'swarm_robot_{r + 1}_y_real'])

                    # Write the data
                    for a, b, c, d in zip(hist_x_ideal[r], hist_x_real[r], hist_y_ideal[r], hist_y_real[r]):
                        escritor_csv_robot.writerow([a, b, c, d])

            for ruta in archivos_robot:
                print(f'The data has been saved in {ruta}')

        else:
            print(f'Inspection finished without saving the data; set save_data to 1 to save it')

    except Exception as excepcion:

        print(f'WARNING: the per-robot CSV files could not be saved ({type(excepcion).__name__}: {excepcion}). '
              f'The formation metrics are saved anyway.', flush=True)

    ### Formation-quality metrics ###
    ###
    ### These are measured between robots, from real positions and using the
    ### formation active at each instant, so they are NOT capped by the optimizer
    ### step limit the way the ideal-vs-real columns above are.

    object_swarm_controller.registro_formacion.imprimir_resumen()

    ### The file name encodes the controller configuration, so successive
    ### variants of the ablation do not overwrite one another.

    etiqueta_variante = etiqueta_de_la_configuracion()

    ### Stage count, because a 2-stage and a 4-stage run are not the same
    ### experiment: most of the error lives in the recovery that follows each
    ### inspection, so averaging them together would be meaningless.
    ###
    ### A run that did not finish is tagged with what it DID complete, so it can
    ### never be averaged together with a full one by accident.

    if etapas_completadas < len_xend:
        etiqueta_variante += f"-et{len_xend}parcial{etapas_completadas}"
    else:
        etiqueta_variante += f"-et{len_xend}"

    ### Repetition tag.
    ###
    ### Two runs of the SAME configuration measured 0.3792 m and 0.5618 m of mean
    ### formation error, so a single run cannot tell two variants apart and the
    ### ablation has to be repeated. Without this tag every repetition would
    ### overwrite the previous one and the spread would stay invisible.

    repeticion = os.environ.get("SWARM_REPETICION", "").strip()

    if repeticion:
        etiqueta_variante += f"-rep{repeticion}"

    metricas_csv = os.path.join(
        folder,
        f"formation_metrics_{etiqueta_variante}_{AU_path_planning}_scene_{scene}.csv")

    print(f"Measured variant: {etiqueta_variante}")

    if fallo_etapa:
        print(f"PARTIAL RUN: {etapas_completadas}/{len_xend} stages. "
              f"Cause: {fallo_etapa}")

    ruta_guardada = object_swarm_controller.registro_formacion.exportar(metricas_csv)

    if ruta_guardada:
        print(f'Formation metrics saved in {ruta_guardada}')

    ### Close the run folder: summary, copies of the files above, and one row in
    ### resultados_corridas/resumen_campana.csv for the tables of the paper ###

    carpeta_corrida = Registro_Corrida.finalizar(
        etapas_pedidas=len_xend,
        etapas_completadas=etapas_completadas,
        fallo=fallo_etapa,
        resumen_formacion=object_swarm_controller.registro_formacion.resumen(),
        resumen_holgura=object_swarm_controller.registro_formacion.resumen_holgura(),
        archivos=[
            (ruta_guardada, "metricas_formacion.csv"),
            (os.path.splitext(ruta_guardada)[0] + "_holgura.csv" if ruta_guardada else None,
             "metricas_formacion_holgura.csv"),
        ] + [(ruta, f"formacion_robot_{r + 1}.csv") for r, ruta in enumerate(archivos_robot)])

    if carpeta_corrida:
        print(f"Complete run log in {carpeta_corrida}", flush=True)

