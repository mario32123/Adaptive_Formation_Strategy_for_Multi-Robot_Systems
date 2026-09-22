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
    Dear reader, for now the right way to run this code is known to Mario, to God, to the Virgin Mary and to the saints
    let us hope that Mario goes on knowing how to run it, and that more people join in so that
    the knowledge left here can grow in the best way.
    Let's go started =)
"""

import os
import traceback

### Adaptability experiment of the article: a fourth robot joins the swarm in stage 1
### and the leader fails in stage 2 (scene Scenario_Factory_1_4robots.ttt). Set before
### the libraries are imported, because they read these values when they load.
### setdefault keeps any value given from the terminal, so the campaign scripts still
### work. With False the program runs exactly as in the closed campaigns.

EXPERIMENT_ADAPTABILITY = False

if EXPERIMENT_ADAPTABILITY:
    os.environ.setdefault("SWARM_SCENE", "1")
    os.environ.setdefault("SWARM_STAGES", "2")
    os.environ.setdefault("SWARM_NUM_ROBOTS", "4")
    os.environ.setdefault("SWARM_ROBOT_ORDER", "EVA_0#2,EVA_0,EVA_0#0,EVA_0#1")
    os.environ.setdefault("SWARM_FREE_AGENT", "EVA_0#2")
    os.environ.setdefault("SWARM_LEADER_FAILURE_STAGE", "2")

import Libraries.Bioinspired_Algorithm as PA
import Libraries.Swarm_controller_coppeliasim as SWP # for test the regular coppeliasim controller
# import Libraries.Swarm_controller_coppeliasim_add_new_agent as SWP # for test the add new agent
###
### HOW TO SWITCH TO THE "ADD NEW AGENT" VARIANT (4 robots instead of 3):
###   1) Comment the first import above and uncomment the second one.
###      Both modules expose the SAME method signatures, so nothing else in this
###      file needs to change to make the call work.
###   2) Load the scene scenarios/Scenario_Factory_add_new_aggent.ttt in CoppeliaSim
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
import Libraries.Run_Record as Run_Record
import Libraries.sensor_noise as sensor_noise


### Output folders anchored to this file, not to the working directory. With
### relative names a run launched from the repository root (the default of the
### IDE) wrote its results one folder up, away from every other run, and the
### campaign table ended up split in two.

FOLDER_SCRIPT = os.path.dirname(os.path.abspath(__file__))


def label_of_the_config():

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
    ### With the long tokens (V-2D-cohglobal-repulsion-obstacles-hist3-output-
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
        label = "V0"
    else:
        label = "V2D"
        label += "-cg" if SWP.COHESION_GLOBAL else "-1v"
        if SWP.WEIGHT_COLLISION > 0:
            label += "-col"
        if SWP.WEIGHT_OBSTACLES > 0:
            label += "-obs"
        if SWP.WEIGHT_TURN > 0:
            label += "-gir"

    if SWP.STEPS_CONFIRMATION_FORMATION > 1:
        label += f"-h{SWP.STEPS_CONFIRMATION_FORMATION}"

    ### Relaxing to n-gone only once the whole swarm has left the corridor is a
    ### different selector deployment from relaxing on the leader's point alone,
    ### so those runs must not share a file name with the earlier ones.

    if SWP.RELAX_WITH_WHOLE_SWARM:
        label += "-sal"

    if SWP.REGROUP_BEFORE_FORMATION:
        label += "-reag"

    if SWP.AVOIDANCE_REACTIVE:
        label += "-ev"

    if SWP.AVOIDANCE_IN_FORMATION:
        label += "-evf"

    if SWP.TARGETS_IN_STEP_SORTED:
        label += "-anc"

    if SWP.EVA_Class_bioinspired.ERROR_HEADING_WRAPPED:
        label += "-rum"

    if SWP.SIGN_PER_DIRECTION:
        label += "-sgn"

    ### An unbounded swarm radius is a different controller, not a tuning of the
    ### same one: it removes the rule that declares a lagging robot independent.
    ### Tagging it keeps those runs out of the bounded-radius averages.

    if SWP.RADIUS_SWARM_M >= 100.0:
        label += "-sr"

    ### Swarm size, when it is not the three robots of the closed campaigns ###

    if SWP.NUM_ROBOTS != 3:
        label += f"-n{SWP.NUM_ROBOTS}"

    if SWP.AGENT_FREE:
        label += "-inc"

    if SWP.FAILURE_LEADER_STAGE:
        label += f"-fall{SWP.FAILURE_LEADER_STAGE}"

    ### Ablation of the selector: the formation held everywhere ###

    if SWP.FORMATION_FIXED:
        label += "-fija-" + SWP.FORMATION_FIXED.replace("-", "").replace("_", "").lower()

    ### Noise campaign: degraded sensing, localization and actuation ###

    if sensor_noise.ACTIVE:
        label += f"-ruido{sensor_noise.SEED}"

    return label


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
    sc_object = sc.Scenery()
    sc_object_select_scene = sc.select_scene_class()
    object_swarm_controller = SWP.Swarm_Controller()
    object_hn = hn.Histogram_Neighbor()
    scene = 6

    ### SWARM_SCENE overrides the scene, so a campaign on another scene does not
    ### depend on editing this line, nor on remembering the start pose below.

    _scene_env = os.environ.get("SWARM_SCENE", "").strip()

    if _scene_env:
        scene = int(_scene_env)

    select_scene = f"scenario_test_factory_{scene}"
    xMax_leader = 0.1  # too large and the leader leaves the swarm area, 0.4 for instance
    xMin_leader = -0.1 # too large and the leader leaves the swarm area, -0.4 for instance
    AU_path_planning = 'PSO'
    AU_swarm_selector_controller = 'PSO'
    AU_swarm_formation_controller = 'PSO'
    select_function = 'PP'
    ### Start pose of the swarm; it must match the pose saved in the .ttt scene ###

    ### Start pose of every robot by name. The lists follow the chain order of
    ### SWP.NOMBRES_ROBOTS, leader last. EVA_0#2 exists only in the four-robot copy
    ### of Scenario_Factory_1 used by the adaptability experiments, where it waits
    ### in the lower corridor, off every route and outside the swarm radius.

    POSES_INITIAL = {
        1: {"EVA_0": (0.3, 1.5), "EVA_0#0": (0.25, 2), "EVA_0#1": (0.6, 2), "EVA_0#2": (5.0, 1.0)},
        "otras": {"EVA_0": (1, 1.5), "EVA_0#0": (1.5, 1), "EVA_0#1": (2, 1.5)},  # Scenes 6, 8 y 9
    }

    poses_scene = POSES_INITIAL.get(scene, POSES_INITIAL["otras"])
    without_pose = [name for name in SWP.NAMES_ROBOTS if name not in poses_scene]

    if without_pose:
        raise SystemExit(f"No start pose for {', '.join(without_pose)} in scene {scene}.")

    x_init = [poses_scene[name][0] for name in SWP.NAMES_ROBOTS]
    y_init = [poses_scene[name][1] for name in SWP.NAMES_ROBOTS]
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
    files_robot = []
    fault_applied = 0     
    save_data = 1    

    ##### Create the files to save the data ###
    
    folder = os.path.join(FOLDER_SCRIPT, "results_bio_inspired_swarm_robots")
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
    ### SWARM_STAGES overrides it, so the campaign does not depend on remembering
    ### to edit this line:  SWARM_STAGES=0 sweeps the whole scene.

    stages_a_execute = 4

    _stages_env = os.environ.get("SWARM_STAGES", "").strip()

    if _stages_env:
        try:
            _requested = int(_stages_env)
            stages_a_execute = None if _requested <= 0 else _requested
        except ValueError:
            print(f"WARNING: SWARM_STAGES={_stages_env!r} is not an integer; "
                  f"using {stages_a_execute}.")

    len_xend = len(x_end) if stages_a_execute is None else min(stages_a_execute, len(x_end))

    ### Everything this run produces goes to a folder of its own, written as it
    ### happens: log, configuration, trajectories of every phase, contacts, events
    ### and a summary row for the campaign table (see Libraries/Run_Record.py).
    ### The repetition is read here so the folder and the metrics file carry the
    ### same tag.

    repetition = os.environ.get("SWARM_REPETITION", "").strip()

    name_run = f"{label_of_the_config()}-et{len_xend}"

    if repetition:
        name_run += f"-rep{repetition}"

    name_run += f"_scene_{scene}"

    folder_run = Run_Record.start(
        os.path.join(FOLDER_SCRIPT, "run_records"), name_run,
        object_swarm_controller.rectangles_of_the_scene(select_scene),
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
            "ruido": {"active": sensor_noise.ACTIVE,
                      "semilla": sensor_noise.SEED,
                      "description": sensor_noise.description()},
            "constantes": {
                "Swarm_controller_coppeliasim": Run_Record.constants_of(SWP),
                "EVA_Class_bioinspired": Run_Record.constants_of(SWP.EVA_Class_bioinspired),
                "Histogram_Neighbor": Run_Record.constants_of(hn),
                "Bioinspired_Algorithm": Run_Record.constants_of(PA),
                "sensor_noise": Run_Record.constants_of(sensor_noise),
            },
        },
        variant=label_of_the_config(), scene=select_scene, repetition=repetition,
        radius_robot=SWP.EVA_Class_bioinspired.RADIUS_ROBOT_EVA_M,
        names_robots=SWP.NAMES_ROBOTS)

    print(f"Run log in {folder_run}", flush=True)

    #### Create the files ###

    ### Stages completed without an exception. A run that dies in stage 4 still
    ### measured stages 1 to 3, and throwing those away was costing whole runs:
    ### one crash discarded 33 minutes of simulation and left no CSV at all.

    stages_completed = 0
    failure_stage = None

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

                files_robot = [os.path.join(folder, f"{csv_prefix}_path_planning_{AU_path_planning}_selector_controller_{AU_swarm_selector_controller}_formation_controller_{AU_swarm_formation_controller}_robot_{r + 1}_scene_{scene}.csv")
                                  for r in range(n_robots)]

            else:
                pass

            final_x_values = []
            final_y_values = []

            ### Init to calculate the execution time ###

            start = time.time()
            start_stage = start

            print(f"\n{'=' * 78}\n"
                  f"STAGE {k + 1}/{len_xend}  |  scene {scene}  |  leader goal = "
                  f"({x_end[k][0]:.2f}, {y_end[k][0]:.2f})  |  PP={AU_path_planning}\n"
                  f"{'=' * 78}", flush=True)

            Run_Record.stage(k + 1, goal_leader=[x_end[k][0], y_end[k][0]],
                                   signal_formation=signal_formation)

            ### Find the better path planning using the AU_PP algorithm ###

            x_best_neighbor, y_best_neighbor, x_bioinspired, y_bioinspired = object_hn.best_neighbor(x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k, AU_path_planning, xMax_leader, xMin_leader, select_function, select_scene)

            ### Final time ###

            end = time.time()
            duration = end - start

            ### The time to find the path for the leader ###

            print(f"Leader route computed in {duration:.3f} s "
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

            if SWP.SIGN_PER_DIRECTION:

                signal_formation = SWP.signs_per_direction(path_leader, signal_formation)

                print(f"Formation signs in stage {k + 1}: "
                      f"x {signal_formation[0]:+d}, y {signal_formation[1]:+d}", flush=True)

                Run_Record.event("signs_formation", sx=signal_formation[0],
                                        sy=signal_formation[1])

            ### Regroup before the formation phase. After an inspection the followers
            ### are scattered over the machines, and the formation phase has no
            ### planner to bring them back (see REGROUP_BEFORE_FORMATION).

            if k > 0 and SWP.REGROUP_BEFORE_FORMATION:

                Run_Record.phase("reagrupamiento")

                start_regrouping = time.time()

                object_swarm_controller.Regroup_swarm(
                    path_leader, type_formation_base_data, AU_swarm_selector_controller,
                    AU_path_planning, select_function, select_scene,
                    square_value_x, square_value_y, signal_formation,
                    stage=k + 1, total_stages=len_xend)

                print(f"Regrouping completed in {time.time() - start_regrouping:.1f} s",
                      flush=True)

            ### Find the followers position based on the formation used ###

            Run_Record.phase("formacion")

            ### Free agent of the incorporation experiment: its own route for this
            ### formation phase while it is still outside the swarm ###

            path_agent_free = None

            if not object_swarm_controller.agent_free_joined():
                path_agent_free = object_swarm_controller.plan_agent_free(
                    path_leader, AU_path_planning, select_function, select_scene,
                    square_value_x, square_value_y)

            ### The leader can fail in the middle of the stage (see FALLO_LIDER_ETAPA).
            ### The swarm notices by itself, hands the lead to the member closest to the
            ### one that fell and comes back here: the new leader plans the rest of the
            ### stage from where it stands and the formation phase carries on behind it.
            ### Without a failure the loop runs once and this is the call of always.

            while True:

                Historic_particles_x, Historic_particles_y, point_color_hist, Historic_particles_x_real, Historic_particles_y_real = object_swarm_controller.Swarm_positions(path_leader, type_formation_base_data, AU_swarm_selector_controller,  AU_swarm_formation_controller, select_scene, final_x_values[-1], final_y_values[-1], signal_formation, stage=k + 1, total_stages=len_xend, path_agent_free=path_agent_free)

                for r in range(n_robots):
                    hist_x_ideal[r].extend(Historic_particles_x[r])
                    hist_y_ideal[r].extend(Historic_particles_y[r])
                    hist_x_real[r].extend(Historic_particles_x_real[r])
                    hist_y_real[r].extend(Historic_particles_y_real[r])

                if not object_swarm_controller.replanificar_leader:
                    break

                object_swarm_controller.replanificar_leader = False

                new_leader = object_swarm_controller.members[-1]

                x_init_aux = [Historic_particles_x_real[new_leader][-1]]
                y_init_aux = [Historic_particles_y_real[new_leader][-1]]

                start = time.time()

                x_best_neighbor, y_best_neighbor, x_bioinspired, y_bioinspired = object_hn.best_neighbor(x_init_aux, y_init_aux, x_end, y_end, square_value_x, square_value_y, k, AU_path_planning, xMax_leader, xMin_leader, select_function, select_scene)

                final_x_values = x_best_neighbor
                final_y_values = y_best_neighbor
                path_leader = [final_x_values, final_y_values]

                print(f"New leader {SWP.NAMES_ROBOTS[new_leader]}: route to the stage goal "
                      f"computed in {time.time() - start:.3f} s ({len(final_x_values)} points)",
                      flush=True)

                Run_Record.event(
                    "replanificacion_lider", robot=SWP.NAMES_ROBOTS[new_leader],
                    since=[round(x_init_aux[0], 3), round(y_init_aux[0], 3)],
                    points=len(final_x_values))

                ### The sense of the formation belongs to the route, which is new ###

                if SWP.SIGN_PER_DIRECTION:
                    signal_formation = SWP.signs_per_direction(path_leader, signal_formation)

                ### A free agent that has already joined does not drive its own route ###

                if object_swarm_controller.agent_free_joined():
                    path_agent_free = None


            ### Init the inspection stage ###

            if inspection_activate == 1:

                ### Find the points of the machine to make the inspection ###

                Run_Record.phase("rutas_inspeccion")

                x_end_inspection, y_end_inspection = sc_object_select_scene.select_inspection_values(select_scene, count_inspection, x_init)

                ### Robots that inspect no machine in this room wait where the formation
                ### left them, beside the group: the fourth robot, for which the room has
                ### no machine, and any robot whose wheels are cut. A fixed waiting point
                ### has to be reachable from wherever the formation ends: the one chosen
                ### for stage 1 sat behind the robot parked at the machine (8.2, 2.0) and
                ### left the fourth robot 0.88 m short, closing 0.02 m per extra round.

                without_machine = []

                if len(SWP.NAMES_ROBOTS) > 3 and len(x_end_inspection) == len(SWP.NAMES_ROBOTS):
                    without_machine.append(0)

                ### A robot that failed never reaches the machine it was assigned. The
                ### machine goes to a robot that has none of its own and is still
                ### running, so the room is completed with one robot fewer; when there
                ### is nobody to take it over, that inspection is lost.

                for halted in object_swarm_controller.stopped:

                    if halted in without_machine:
                        continue

                    replacement = next((r for r in without_machine
                                      if r not in object_swarm_controller.stopped), None)

                    if replacement is None:

                        print(f"Inspection {count_inspection + 1}: the machine of "
                              f"{SWP.NAMES_ROBOTS[halted]} is not inspected", flush=True)

                        Run_Record.event("inspeccion_perdida",
                                                robot=SWP.NAMES_ROBOTS[halted],
                                                room=count_inspection + 1)
                    else:

                        x_end_inspection[replacement] = x_end_inspection[halted]
                        y_end_inspection[replacement] = y_end_inspection[halted]

                        without_machine.remove(replacement)

                        print(f"Inspection {count_inspection + 1}: "
                              f"{SWP.NAMES_ROBOTS[replacement]} takes over the machine of "
                              f"{SWP.NAMES_ROBOTS[halted]}", flush=True)

                        Run_Record.event("inspeccion_reasignada",
                                                robot=SWP.NAMES_ROBOTS[replacement],
                                                of=SWP.NAMES_ROBOTS[halted],
                                                room=count_inspection + 1)

                    without_machine.append(halted)

                for wait in without_machine:

                    x_end_inspection[wait] = [[Historic_particles_x[wait][-1]]]
                    y_end_inspection[wait] = [[Historic_particles_y[wait][-1]]]

                ### Init time execution for calculate the path planning for the followers for each inspection machine ###

                start = time.time()

                ### Calculate the path planning for the followers for each inspection machine ###

                Historic_particles_x, Historic_particles_y, final_x_values, final_y_values, x_init_aux, y_init_aux, x_init, y_init, simple_path_machine_x, simple_path_machine_y = object_hn.Path_followers(Historic_particles_x, Historic_particles_y, final_x_values, final_y_values,x_end_inspection, y_end_inspection, square_value_x, square_value_y, x_init_aux, y_init_aux, x_init, y_init, AU_path_planning, select_function, select_scene, CoppeliaSim)

                ### Final time ###

                end = time.time()
                duration = end - start

                ### Change the leader ###

                ### The time to find the path planning for the followers ###

                print(f"Inspection routes computed in {duration:.3f} s", flush=True)

                ### Change the area to make the inspection ###

                count_inspection = count_inspection + 1

                if k + 1 < len(x_end):

                    x_end_aux = x_end[k+1]
                    y_end_aux = y_end[k+1]
                    x_init_sub = x_init
                    y_init_sub = y_init
                    # Compute distances with index
                    distances = []
                    for i, (xi, yi) in enumerate(zip(x_init_sub, y_init_sub)):
                        distance = math.sqrt((xi - x_end_aux[0]) ** 2 + (yi - y_end_aux[0]) ** 2)
                        distances.append((distance, i))

                    # Sort by ascending distance
                    distances.sort()

                    # Create temporary vector with ordered points (closest to target last)
                    x_init = [x_init_sub[i] for _, i in distances[::-1]]
                    y_init = [y_init_sub[i] for _, i in distances[::-1]]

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

                        if not SWP.SIGN_PER_DIRECTION:
                            signal_formation = -1 * signal_formation

                        x_init = x_init_sub
                        y_init = y_init_sub

                        print(f"Leader change after stage {k + 1}: keeping "
                              f"the order" + ("" if SWP.SIGN_PER_DIRECTION else
                                             f" and inverting signal_formation to {signal_formation}"),
                              flush=True)

                    else:
                        signal_formation = signal_formation

                    ### The next stage is led by the last member of the chain, which
                    ### is the last robot until one of them fails.

                    if object_swarm_controller.stopped:
                        leader_current = object_swarm_controller.members[-1]
                    else:
                        leader_current = len(x_init) - 1

                    x_init_aux = [x_init[leader_current]]
                    y_init_aux = [y_init[leader_current]]
                else:
                    pass

                ### Send the path to coppeliaSim ###

                Run_Record.phase("inspection")

                if fault_applied == 1:

                    simple_path_machine_x_new = simple_path_machine_x
                    simple_path_machine_x_new.pop(0)
                    simple_path_machine_x_new.append([3.9])
                    simple_path_machine_y_new = simple_path_machine_y
                    simple_path_machine_y_new.pop(0)
                    simple_path_machine_y_new.append([4.2])
                    position_robot_x, position_robot_y = object_swarm_controller.Simulation_EVA(simple_path_machine_x_new,
                                                                                                simple_path_machine_y_new,
                                                                                                stage=k + 1,
                                                                                                total_stages=len_xend,
                                                                                                Scene=select_scene)
                else:
                    position_robot_x, position_robot_y = object_swarm_controller.Simulation_EVA(simple_path_machine_x, simple_path_machine_y, stage=k + 1, total_stages=len_xend, Scene=select_scene)

                print(f"STAGE {k + 1}/{len_xend} completed in {time.time() - start_stage:.1f} s", flush=True)

                Run_Record.end_stage(k + 1)

            stages_completed = stages_completed + 1

    except Exception as exception:

        failure_stage = f"stage {stages_completed + 1}: "
        failure_stage += f"{type(exception).__name__}: {exception}"

        Run_Record.event("failure", failure_stage)

        print("", flush=True)
        print("=" * 62, flush=True)
        print(f"RUN INTERRUPTED at {failure_stage}", flush=True)
        print(f"Stages completed: {stages_completed} of {len_xend}", flush=True)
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
            for r, path in enumerate(files_robot):
                with open(path, mode='w', newline='') as file_csv_robot:
                    # Create the CSV object
                    writer_csv_robot = csv.writer(file_csv_robot)

                    # Write the titles
                    writer_csv_robot.writerow(
                        [f'swarm_robot_{r + 1}_x_ideal', f'swarm_robot_{r + 1}_x_real',
                         f'swarm_robot_{r + 1}_y_ideal', f'swarm_robot_{r + 1}_y_real'])

                    # Write the data
                    for a, b, c, d in zip(hist_x_ideal[r], hist_x_real[r], hist_y_ideal[r], hist_y_real[r]):
                        writer_csv_robot.writerow([a, b, c, d])

            for path in files_robot:
                print(f'The data has been saved in {path}')

        else:
            print(f'Inspection finished without saving the data; set save_data to 1 to save it')

    except Exception as exception:

        print(f'WARNING: the per-robot CSV files could not be saved ({type(exception).__name__}: {exception}). '
              f'The formation metrics are saved anyway.', flush=True)

    ### Formation-quality metrics ###
    ###
    ### These are measured between robots, from real positions and using the
    ### formation active at each instant, so they are NOT capped by the optimizer
    ### step limit the way the ideal-vs-real columns above are.

    object_swarm_controller.record_formation.print_out_summary()

    ### The file name encodes the controller configuration, so successive
    ### variants of the ablation do not overwrite one another.

    label_variant = label_of_the_config()

    ### Stage count, because a 2-stage and a 4-stage run are not the same
    ### experiment: most of the error lives in the recovery that follows each
    ### inspection, so averaging them together would be meaningless.
    ###
    ### A run that did not finish is tagged with what it DID complete, so it can
    ### never be averaged together with a full one by accident.

    if stages_completed < len_xend:
        label_variant += f"-et{len_xend}parcial{stages_completed}"
    else:
        label_variant += f"-et{len_xend}"

    ### Repetition tag.
    ###
    ### Two runs of the SAME configuration measured 0.3792 m and 0.5618 m of mean
    ### formation error, so a single run cannot tell two variants apart and the
    ### ablation has to be repeated. Without this tag every repetition would
    ### overwrite the previous one and the spread would stay invisible.

    repetition = os.environ.get("SWARM_REPETITION", "").strip()

    if repetition:
        label_variant += f"-rep{repetition}"

    metrics_csv = os.path.join(
        folder,
        f"formation_metrics_{label_variant}_{AU_path_planning}_scene_{scene}.csv")

    print(f"Measured variant: {label_variant}")

    if failure_stage:
        print(f"PARTIAL RUN: {stages_completed}/{len_xend} stages. "
              f"Cause: {failure_stage}")

    path_saved = object_swarm_controller.record_formation.export(metrics_csv)

    if path_saved:
        print(f'Formation metrics saved in {path_saved}')

    ### Close the run folder: summary, copies of the files above, and one row in
    ### run_records/resumen_campana.csv for the tables of the paper ###

    folder_run = Run_Record.finish(
        stages_requested=len_xend,
        stages_completed=stages_completed,
        failure=failure_stage,
        summary_formation=object_swarm_controller.record_formation.summary(),
        summary_clearance=object_swarm_controller.record_formation.summary_clearance(),
        files=[
            (path_saved, "metricas_formacion.csv"),
            (os.path.splitext(path_saved)[0] + "_holgura.csv" if path_saved else None,
             "metricas_formacion_holgura.csv"),
        ] + [(path, f"formacion_robot_{r + 1}.csv") for r, path in enumerate(files_robot)])

    if folder_run:
        print(f"Complete run log in {folder_run}", flush=True)

