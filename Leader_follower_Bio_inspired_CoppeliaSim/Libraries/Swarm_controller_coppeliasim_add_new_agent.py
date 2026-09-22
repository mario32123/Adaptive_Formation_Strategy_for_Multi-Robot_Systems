""""
Swarm_controller.py

This code present four functions to swarm controller robot EVA/MARIA project, the first function called Swarm_Controller_Classic
showed a overview of clasic swarm controller see the Georgia Tech course; the second function called Swarm_Controller_PSO
present other way to controller swarm using the bio-inspired algorithm Particle Swarm Optimization (PSO); subsequently Swarm_positions function
is the upper controller to Swarm_Controller_PSO function and finally, Simulation_EVA function implement the controller offline on the EVA robot
within CoppeliaSim.

Author:
    Mario Andres  Pastrana Triana (mario.pastrana@ieee.org)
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

""""
math library is python property
EVA_Class_Lite is a library to execute the EVA robot within the CoppeliaSim
PSO_Algorithm is a library with the PSO algorithms to create the path and for each EVA robot
"""""

import math
import time
### NOTE: package renamed from "PSO_CoppeliaSim" to "Libraries".
import Libraries.EVA_Class_bioinspired_add_new_agent as EVA_Class_bioinspired
import Libraries.Bioinspired_Algorithm as Bioinspired_Algorithm
import Libraries.sim as sim
import numpy as np

### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

PORT_COPPELIASIM = 19999   # Port opened by the remote API script inside the scene

NUM_ROBOTS = 4               # This variant adds a 4th agent (EVA_0, EVA_0#0, EVA_0#1, EVA_0#2)

DISTANCE_FORMATION_M = 0.3  # Ideal spacing between neighbours in the formation (m)
RADIUS_SWARM_M = 2.0       # Above this neighbour distance the robot is NOT in the swarm (m)
DRIFT_ROBOT_FREE_M = -0.2  # Y step applied to a robot that does not belong to the swarm (m)

### PID gains of the orientation controller (see the VSSS pose control paper) ###
PID_KP = 0.8784
PID_KI = 0.0144
PID_KD = 0.0059
DELTA_T_S = 0.05             # Nominal PID sampling period (s)

DECIMALS_POSITION = 4       # Rounding applied to the follower target positions


def log_progress(stage, total_stages, step, total_steps, t_start, extra=""):
    """"
    Prints one progress line so a long run can be followed without guessing
    whether it is advancing or stuck.

    Arguments:

        etapa        (Integer) = Current stage (machine) being processed, 1-based
        total_stages (Integer) = Total number of stages
        paso         (Integer) = Current step inside the stage, 1-based
        total_steps  (Integer) = Total steps of the stage
        t_start     (Float)   = time.time() captured when the stage started
        extra        (String)  = Free text appended at the end of the line

    Return:

        none
    """""
    stage_txt = f"stage {stage}/{total_stages}" if stage is not None else "stage ?"
    print(f"[{stage_txt}] paso {step:3d}/{total_steps}  "
          f"t={time.time() - t_start:6.1f}s  {extra}", flush=True)


class Swarm_Controller:
    """""
    Swarm_controller class is the main class to controller the EVA positions robots.
        __init___ =                 function to inicializate the global variables
        Swarm_Controller_Classic =  showed a overview of classic swarm controller see the Georgia Tech course
        Swarm_Controller_PSO =      present other way to controller swarm using the bioisnpired algorithm Particle Swarm Optimization (PSO)
        Swarm_positions function =  is the upper controller to Swarm_Controller_PSO function
        Simulation_EVA =            implement the controller offline on the EVA robot within CoppeliaSim.
    """""

    def __init__(self):

        """"
            Initializations global variables
            self.C : constant C value used on the Swarm_controller_Classic more information see the Georgia tech course
            self.W : constant W value used on the Swarm_controller_Classic more information see the Georgia tech course
            self.fault_applied : 0 when test add new agent, 1 when test kill leader
        """""

        self.C = 0.004
        self.W = 0.06
        self.Tolerance = 0.3
        self.fault_applied = 1

    def connect_EVA(self):
        """""
        Function used to communicate with CoppeliaSim

            Arguments :

                EVA (Integer) = Name the robot to use

            Return : 

                clientID (Integer)   = ID of communication
                Motori   (Integer)   = Handle left motor
                Motord   (Integer)   = Handle right motor
                body   (Integer)   = Handle robot
        """""
        port = PORT_COPPELIASIM
        ### Select the EVA robot ###


        Left_Motor_EVA_1 = 'motori_EVA_0'
        Right_Motor_EVA_1 = 'motord_EVA_0'
        Chasis_EVA_1 = 'EVA_0'

        Left_Motor_EVA_2 = 'motori_EVA_0#0'
        Right_Motor_EVA_2 = 'motord_EVA_0#0'
        Chasis_EVA_2 = 'EVA_0#0'

        Left_Motor_EVA_3 = 'motori_EVA_0#1'
        Right_Motor_EVA_3 = 'motord_EVA_0#1'
        Chasis_EVA_3 = 'EVA_0#1'

        Left_Motor_EVA_4 = 'motori_EVA_0#2'
        Right_Motor_EVA_4 = 'motord_EVA_0#2'
        Chasis_EVA_4 = 'EVA_0#2'

        ### Make the conexion with the coppeliaSim simulator ###

        sim.simxFinish(-1)
        clientID = sim.simxStart('127.0.0.1', port, True, True, 2000, 5)

        ### Fail fast: without a connection every later read silently returns 0.0 ###

        if clientID == -1:
            raise ConnectionError(
                "No connection to CoppeliaSim on port " + str(port) + ". "
                "Open CoppeliaSim on the scene Scenario_Factory_add_new_aggent.ttt and press PLAY. "
                "The remote API server is started by a script of the scene and only listens "
                "while the simulation is RUNNING.")

        ### Get the EVA robot object and the motors (validating every handle) ###

        names_objects = [Left_Motor_EVA_1, Right_Motor_EVA_1, Chasis_EVA_1,
                           Left_Motor_EVA_2, Right_Motor_EVA_2, Chasis_EVA_2,
                           Left_Motor_EVA_3, Right_Motor_EVA_3, Chasis_EVA_3,
                           Left_Motor_EVA_4, Right_Motor_EVA_4, Chasis_EVA_4]

        handles = []
        objects_no_found = []

        for name in names_objects:

            returnCode, handle = sim.simxGetObjectHandle(clientID, name, sim.simx_opmode_blocking)

            ### A returnCode != 0 or a null handle means the object is not in the scene ###

            if returnCode != 0 or handle == 0:
                objects_no_found.append(name + " (rc=" + str(returnCode) + ")")

            handles.append(handle)

        if objects_no_found:
            raise ValueError(
                "The scene loaded in CoppeliaSim does not hold these objects, "
                + ", ".join(objects_no_found)
                + ". This variant needs " + str(NUM_ROBOTS) + " robots, "
                "load the scene Scenario_Factory_add_new_aggent.ttt.")

        ### Warn when the simulation is not running: handles exist but nothing will move ###

        returnCode, state_server = sim.simxGetInMessageInfo(clientID, sim.simx_headeroffset_server_state)

        if returnCode == 0 and not (state_server & 1):
            print("WARNING, the CoppeliaSim simulation is NOT running. Press PLAY. "
                  "The robots will not move and the positions read will not be valid.", flush=True)

        (Left_Motor_EVA_1_Object, Right_Motor_EVA_1_Object, Robot_EVA_1,
         Left_Motor_EVA_2_Object, Right_Motor_EVA_2_Object, Robot_EVA_2,
         Left_Motor_EVA_3_Object, Right_Motor_EVA_3_Object, Robot_EVA_3,
         Left_Motor_EVA_4_Object, Right_Motor_EVA_4_Object, Robot_EVA_4) = handles

        ### Send the handlers and the ID client ###

        return (clientID, Left_Motor_EVA_1_Object, Right_Motor_EVA_1_Object, Robot_EVA_1, Left_Motor_EVA_2_Object,
                Right_Motor_EVA_2_Object, Robot_EVA_2, Left_Motor_EVA_3_Object, Right_Motor_EVA_3_Object, Robot_EVA_3,
                Left_Motor_EVA_4_Object, Right_Motor_EVA_4_Object, Robot_EVA_4)

    def Swarm_Controller_Classic(self, x_position_robot, y_position_robot, k, type_formation):
        """""
        Swarm_Controller_Classic =  showed a overview of classic swarm controller see the Georgia Tech course, today
        this function only can execute two formation, Line and Rendezvouse.

        Arguments: 
            x_position_robot (List float)   = X axis position of the all robots
            y_position_robot (List float)   = Y axis position of the all robots
            k                (Integer)      = current robot
            type_formation   (string)       = type of the formation

        Init Varibles :

            sum_weights_x       = sum of the weigths this is, o W value multiplied by the distances [m] neighbor to robot [k]
                                and finally, multiplied by the error between axe X neighbor[m] to robot [k]
            sum_weights_y       = sum of the weigths this is, o W value multiplied by the distances [m] neighbor to robot [k]
                                and finally, multiplied by the error between axe Y neighbor[m] to robot [k]
            upper_limit         = max error acepted within the swarm formation
            lower_limit         = min error acepted within the swarm formation
            Limit_Swarm         = threshold to indicate if the robot belongs to the swarm 
            condition_neighbor  = selecto two differents behaviors for the swarm if 0 applied the formation
                                if 1 not applied formation
            neighbor            = determine all the neighbors in the swarm
            sum_neighbor        = Variable to read all the possibles neighbors

        Return :
            pix_new (Float) = New X position for the current robot
            piy_new (Float) = New Y position for the current robot

        """""

        sum_weights_x = 0
        sum_weights_y = 0
        upper_limit = 20
        lower_limit = 10
        Limit_Swarm = 50
        condition_neighbor = 0
        neighbor = 0
        sum_neighbor = 0

        ### Select the type formation in this case Rendezvouse ###

        if type_formation == 'Rendezvouse':

            ### All posibles neighbors are read in this for ###

            for m in range(len(x_position_robot)):

                ### Distance between the robot [k] and yours neighborn [m] ##

                distance_Ne = (math.sqrt((x_position_robot[m] - x_position_robot[k]) ** 2 + (
                            y_position_robot[m] - y_position_robot[k]) ** 2))

                ### Two different W, high while the robots are far apart and low once they are close ###
                ### the W value is lower ###

                if distance_Ne > upper_limit:
                    W = self.W
                elif distance_Ne <= lower_limit:
                    W = -0.6
                else:
                    W = 0

                ### When the robot belogn to swarm the robot color is blue ###

                point_color = 'B'

                ### implement the weight equation for x and y axis more information see the Georgia Tech course ###

                sum_weights_x = sum_weights_x + W * distance_Ne * (x_position_robot[m] - x_position_robot[k])
                sum_weights_y = sum_weights_y + W * distance_Ne * (y_position_robot[m] - y_position_robot[k])

                ### implement the movement equation for x and y axis more information see the Georgia Tech course ###

                complement_x = self.C * (sum_weights_x)
                complement_y = self.C * (sum_weights_y)

        ### Select the type formation in this case Line ###

        elif (type_formation == 'Line'):

            ### In this case we have a leader, the leader is indepent to swarm, for this reason K is not applied in the
            ## latest position value

            if k < len(x_position_robot) - 1:

                ### This while is applied only the followers robots ###

                while sum_neighbor <= len(x_position_robot) - 1:

                    ### Distance between the robot [k] and your neighborn [k + neighbor + 1] just one neighborn ###

                    distance_Ne = (math.sqrt((x_position_robot[k + neighbor + 1] - x_position_robot[k]) ** 2 + (
                            y_position_robot[k + neighbor + 1] - y_position_robot[k]) ** 2))

                    ### if the neigborn belong the swarm ###

                    if distance_Ne > Limit_Swarm:
                        condition_neighbor = 0
                    else:
                        condition_neighbor = 1
                        neighbor_final = neighbor
                        break

                    ### update neighborn ###

                    neighbor = neighbor + 1
                    sum_neighbor = k + neighbor + 1

                ### if the robot not belong the swarm is a independent robot and is the red color ###

                if condition_neighbor == 0:

                    complement_x = 0.4
                    complement_y = -0.3
                    point_color = 'R'

                ### if the robot belong the swarm ###

                else:

                    ### Distance between the robot [k] and your neighborn [k + neighbor + 1] just one neighborn ###

                    distance_Ne = (math.sqrt((x_position_robot[k + neighbor_final + 1] - x_position_robot[k]) ** 2 + (
                            y_position_robot[k + neighbor_final + 1] - y_position_robot[k]) ** 2))

                    ### Two different W, high while the robots are far apart and low once they are close ###
                    ### the W value is lower ###

                    if distance_Ne > upper_limit and distance_Ne <= Limit_Swarm:
                        W = self.W

                    elif distance_Ne <= lower_limit:
                        W = -4
                    else:
                        W = 0

                    ### implement the weight equation for x and y axis more information see the Georgia Tech course ###

                    sum_weights_x = sum_weights_x + W * distance_Ne * (
                                x_position_robot[k + neighbor_final + 1] - x_position_robot[k])
                    sum_weights_y = sum_weights_y + W * distance_Ne * (
                                y_position_robot[k + neighbor_final + 1] - y_position_robot[k])

                    ### implement the movement equation for x and y axis more information see the Georgia Tech course ###

                    complement_x = self.C * (sum_weights_x)
                    complement_y = self.C * (sum_weights_y)
                    point_color = 'B'

            ### For the leader ###

            else:

                sum_weights_x = 0
                sum_weights_y = 0
                complement_x = self.C * (sum_weights_x)
                complement_y = self.C * (sum_weights_y)
                point_color = 'B'

        ### update the x and y positions robots ###

        pix_new = x_position_robot[k] + complement_x
        piy_new = y_position_robot[k] + complement_y

        ### send the news x and y positions robots ###

        return pix_new, piy_new, point_color

    def Swarm_Controller_Bioinspired(self, x_position_robot, y_position_robot, k, type_formation, AU_swarm, signal_formation):

        """""
        Swarm_Controller_PSO =  present other way to controller swarm using the bioisnpired algorithm Particle Swarm Optimization (PSO), today
        this function only can execute three formation, Line, triangle and square.

        Arguments: 

            x_position_robot (List float)   = X axis position of the all robots
            y_position_robot (List float)   = Y axis position of the all robots
            k                (Integer)      = current robot
            type_formation   (string)       = type of the formation

        Init Varibles :

            object_PSO_Controller   = PSO object with the bioinspired optimization functions
            value_x_line            = ideal X distance to neighbor 
            value_y_line            = ideal Y distance to neighbor 
            optimum_x_aux           = all the ideal distance values of the neighbors in the X axis
            optimum_y_aux           = all the ideal distance values of the neighbors in the X axis
            Limit_Swarm         = threshold to indicate if the robot belongs to the swarm 
            sum_neighbor            = variable to read all the followers robot
            neighbor                = determine all the neighbors in the swarm
            sum_neighbor            = Variable to read all the possibles neighbors

        Return :

            pix_new (Float) = New X position for the current robot
            piy_new (Float)= New Y position for the current robot
            point_color (Char) = robot colot 
        """""

        object_PSO_Controller = Bioinspired_Algorithm.PSO()
        object_MFO_Controller = Bioinspired_Algorithm.MFO()
        value_x_line = DISTANCE_FORMATION_M
        value_y_line = DISTANCE_FORMATION_M
        invert = 1
        optimum_x_aux = []
        optimum_y_aux = []
        Limit_Swarm = RADIUS_SWARM_M
        sum_neighbor = 0
        error_swarm_x = 0
        error_swarm_y = 0
        neighbor = 0
        condition_neighbor = 0

        ### This code is execute just the followers robots ###

        if k < len(x_position_robot) - 1:

            ### Read all the neighbors robots ###

            while sum_neighbor <= len(x_position_robot) - 1:

                ### Distance between the robot [k] and your neighborn [k + neighbor + 1] just one neighborn ###

                distance_Ne = (math.sqrt((x_position_robot[k + neighbor + 1] - x_position_robot[k]) ** 2 + (
                        y_position_robot[k + neighbor + 1] - y_position_robot[k]) ** 2))

                ### if the neigborn belong the swarm ###

                if distance_Ne > Limit_Swarm:
                    condition_neighbor = 0
                else:
                    condition_neighbor = 1
                    neighbor_final = neighbor
                    break

                ### update neighborn ###

                neighbor = neighbor + 1
                sum_neighbor = k + neighbor + 1

        ### if the robot not belong the swarm is a independent robot and is the red color ###

        if condition_neighbor == 0:
            complement_x = 0
            complement_y = DRIFT_ROBOT_FREE_M
            point_color = 'g'

        ### if the robot belong the swarm ###

        else:

            ### Select type formation in this case square ###

            if type_formation == "n-gone":

                n = len(x_position_robot)

                if n == 3:

                    for j in range(len(x_position_robot) - 1):
                        if invert == 1:
                            optimum_x_aux.append(value_x_line * signal_formation)
                            optimum_y_aux.append(-value_y_line * signal_formation)
                        elif invert == -1:
                            optimum_x_aux.append(value_x_line * signal_formation)
                            optimum_y_aux.append(value_y_line * signal_formation)
                        invert = invert * (-1)

                    optimum_y_aux.append(0)
                    optimum_x_aux.append(0)
                    optimum_x = optimum_x_aux[k]
                    optimum_y = optimum_y_aux[k]

                else:

                    # Evenly spaced angles
                    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)

                    # (x, y) of every vertex
                    x = -value_x_line * np.cos(angles) * signal_formation
                    y = -value_x_line * np.sin(angles) * signal_formation

                    optimum_x_aux = x.tolist()
                    optimum_y_aux = y.tolist()

                    optimum_y_aux.append(0)
                    optimum_x_aux.append(0)
                    optimum_x = optimum_x_aux[k]
                    optimum_y = optimum_y_aux[k]

            ### Select type formation in this case Line ###

            elif type_formation == "Line_x":

                for j in range(len(x_position_robot) - 1):
                    optimum_x_aux.append(value_x_line * signal_formation)

                    optimum_y_aux.append(0)

                optimum_y_aux.append(0)

                optimum_x_aux.append(0)

                optimum_x = optimum_x_aux[k]

                optimum_y = optimum_y_aux[k]


            elif type_formation == "Line_y":

                for j in range(len(x_position_robot) - 1):
                    optimum_x_aux.append(0)

                    optimum_y_aux.append(value_y_line * signal_formation)

                optimum_y_aux.append(0)

                optimum_x_aux.append(0)

                optimum_x = optimum_x_aux[k]

                optimum_y = optimum_y_aux[k]

            ### Find the best movement to x and y axis using the differents bioinspired algorithms ###

            if AU_swarm == 'PSO':

                complement_x, error_swarm_x = object_PSO_Controller.PSO_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_PSO_Controller.PSO_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'MFO':

                complement_x, error_swarm_x = object_MFO_Controller.MFO_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_MFO_Controller.MFO_Controller(y_position_robot, optimum_y, k, neighbor_final)

            point_color = 'B'

        ### update the x and y positions robots ###

        pix_new = x_position_robot[k] + complement_x
        piy_new = y_position_robot[k] + complement_y

        ### send the news x and y positions robots ###

        return pix_new, piy_new, point_color

    def Swarm_positions(self, path_leader, type_formation_base_data, AU_swarm, AU_swarm_formation_controller,
                        select_scene, Position_x, Position_y, signal_formation,
                        stage=None, total_stages=None):
        """""
        Swarm_positions =  is the upper controller to Swarm_Controller_PSO function.

        Arguments: 

            x_position_robot (List float)           = X axis position of the all robots
            y_position_robot (List float)           = Y axis position of the all robots
            path_leader      (List float)           = Path used in the leader robot
            type_formation_base_data   (string)     = type of the formation

        Init variables:

            EVA                     = EVA robot to use
            Historic_particles_x    = List with all robot position on the X axis
            Historic_particles_y    = List with all robot position on the Y axis
            point_color_hist        = List with all robot color blue belong the swarm, red not belong swarm
            stop                    = Iteration to wait the swarm formation
            Point_numbers           = number of iteration used on the simulation
            state                   = 0 for swarm and 1 for path planning

        return:

            Historic_particles_x (Float list)   = Positions in X axis for all robots
            Historic_particles_y (Float list)   = Positions in Y axis for all robots
            point_color_hist     (Float chart)  = Color positions for all robots

        """""
        EVA_Object = EVA_Class_bioinspired.EVA_robot()
        Position_End = [Position_x, Position_y]
        Historic_particles_x = []
        Historic_particles_real_x = []
        Historic_particles_y = []
        Historic_particles_real_y = []
        point_color_hist = []
        phid_ant = []
        phi_robot_ant = []
        iteration = 0
        Point_numbers = len(path_leader[0])
        Number_input = 0
        # x = [0.3278, 0.0774, 0.0002]
        PID_Controller = [PID_KP, PID_KI, PID_KD]
        deltaT = DELTA_T_S
        state = 1
        t_start_stage = time.time()

        print(f"--- Seguimiento en formacion: {Point_numbers} puntos de la ruta del lider ---", flush=True)

        (clientID, Motori_EVA_0, Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1, body_EVA_1,
         Motori_EVA_2, Motord_EVA_2, body_EVA_2, Motori_EVA_3, Motord_EVA_3, body_EVA_3) = self.connect_EVA()

        ### Get the position robots ###

        x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, Motori_EVA_0, Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1, body_EVA_1, Motori_EVA_2, Motord_EVA_2, body_EVA_2, Motori_EVA_3, Motord_EVA_3, body_EVA_3)

        x_position_robot_ideal = x_position_robot
        y_position_robot_ideal = y_position_robot

        ### Creat a matrix using all the robots ###

        for k in range(len(x_position_robot)):
            Historic_particles_x.append([])
            Historic_particles_y.append([])
            point_color_hist.append([])
            Historic_particles_real_x.append([])
            Historic_particles_real_y.append([])

        type_formation = type_formation_base_data[0]

        ### For that use all the point numbers plus stop ###

        for k in range(Point_numbers):

            ### The leader only begin to move after k >= stop ###

            x_position_robot_ideal[-1] = path_leader[0][k] # Put -1 when work with the normal code
            y_position_robot_ideal[-1] = path_leader[1][k] # Put -1 when work with the normal code

            ### Read all the robots ###

            Position = []

            for m in range(3, -1, -1):


                x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, Motori_EVA_0, Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1, body_EVA_1, Motori_EVA_2, Motord_EVA_2, body_EVA_2, Motori_EVA_3, Motord_EVA_3, body_EVA_3,)

                ### based on the current position (x,y) get the news position in x, y axis

                if m < len(x_position_robot) - 1: # Descomentar para usar normalmente
                # if m == 0:

                    x_new, y_new, point_color = self.Swarm_Controller_Bioinspired(x_position_robot, y_position_robot, m, type_formation, AU_swarm_formation_controller, signal_formation)

                    ### Values of area xmax and ymax ###
                    ## if controller_topology == 'PSO':
                        # Weights = [-0.03894, 0.4160, -0.4229, 0.1839, -0.6014, -0.3062, 0.9134, -0.2792]
                        # Weights = [-0.00473, 0.3253, -0.3781, 0.0619, -0.8506,  0.2229, 0.2892,  0.3829] #Curva de convergence 3 PSO

                    ## elif controller_topology == 'MFO':
                        # Weights = [-7.4205, 15, 7.3856, 6.5875, -15, -15, 15, 3.1248]  # Curva de convergence 3 MFO

                    # if m == 1: # descomentar para usar normalmente

                    ### Values of area xmax and ymax ###
                    if AU_swarm == 'PSO':
                        # Weights = [-0.03894, 0.4160, -0.4229, 0.1839, -0.6014, -0.3062, 0.9134, -0.2792]
                        Weights = [-0.2333, -9.6979, 13.3069, -33.0435, -12.6840, 13.3316, 23.6659, 37.9702, 36.0798,
                                 -19.8683, -4.6860, 25.2537, 6.2009, -3.9437, -10.4310, 12.9277,
                                 18.0982]  # Curva de convergence 3 PSO

                    elif AU_swarm == 'MFO':
                        Weights = [-10.5019, 15.0042, 21.7354, -32.6804, -8.2202, 37.3939, -6.4299, 40.0, 24.0436,
                                 -40.0, 40.0, 40.0, -40.0, 5.7467, 14.29711, -39.7589, 40.0]  # Curva de convergence 3 MFO

                    elif AU_swarm == 'MESSI':
                        Weights = [-10.6833, 12.7932, 18.9261, 25.4896, 13.0091, 7.4920, -19.0836, 0.7319, -6.7585,
                                 -12.5710, 8.6049, 12.3535, 2.0185, -8.2206, 13.3766, 16.0522, 6.9435]

                    elif AU_swarm == 'CPO':
                        Weights = [0.4196, -2.6616, 0.3425, -2.0730, -0.9000, 40.0, -0.0781, -1.3872, -0.4704, 40.0,
                                 -1.1827, 40.0, -4.0871, -1.3323, 40.0, 34.5661, 10.9082]

                    if select_scene == "scenario_test_factory_1":

                        if (x_new > 0.2 and x_new <= 3) and (y_new > 0.2 and y_new <= 5):
                            Number_input = 0

                        elif (x_new > 3 and x_new <= 6) and (y_new > 0.2 and y_new <= 5):
                            Number_input = 1

                        elif (x_new > 6 and x_new <= 10) and (y_new > 0.2 and y_new <= 5):
                            Number_input = 3

                        elif (x_new > 6 and x_new <= 10) and (y_new > 5 and y_new <= 6):
                            Number_input = 2

                        elif (x_new > 6 and x_new <= 10) and (y_new > 6 and y_new <= 10):
                            Number_input = 3

                        elif (x_new > 3 and x_new <= 6) and (y_new > 6 and y_new <= 10):
                            Number_input = 1

                        elif (x_new > 0.2 and x_new <= 3) and (y_new > 6 and y_new <= 10):
                            Number_input = 0

                        elif (x_new > 0.2 and x_new <= 2) and (y_new > 5 and y_new <= 6):
                            Number_input = 2

                    elif select_scene == "scenario_test_factory_3":

                        if (x_new > 0.2 and x_new <= 6) and (y_new > 0.2 and y_new <= 2):
                            Number_input = 0

                        elif (x_new > 4 and x_new <= 5.5) and (y_new > 2 and y_new <= 6.5):
                            Number_input = 1

                        elif (x_new > 5.5 and x_new <= 7) and (y_new > 3.5 and y_new <= 5):
                            Number_input = 2

                        elif (x_new > 7 and x_new <= 10) and (y_new > 1.5 and y_new <= 8):
                            Number_input = 3

                        elif (x_new > 2.5 and x_new <= 4) and (y_new > 3.5 and y_new <= 5):
                            Number_input = 2

                        elif (x_new > 0.2 and x_new <= 2) and (y_new > 2 and y_new <= 7):
                            Number_input = 3

                        elif (x_new > 3 and x_new <= 7) and (y_new > 7 and y_new <= 10):
                            Number_input = 0

                    elif select_scene == "scenario_test_factory_4":

                        if (x_new > 0.2 and x_new <= 3) and (y_new > 0.2 and y_new <= 3):
                            Number_input = 0

                        elif (x_new > 3 and x_new <= 7) and (y_new > 0.2 and y_new <= 3):
                            Number_input = 1

                        elif (x_new > 7 and x_new <= 10) and (y_new > 0.2 and y_new <= 3):
                            Number_input = 0

                        elif (x_new > 6 and x_new <= 10) and (y_new > 3 and y_new <= 7):
                            Number_input = 2

                        elif (x_new > 6 and x_new <= 10) and (y_new > 7 and y_new <= 10):
                            Number_input = 0

                        elif (x_new > 3 and x_new <= 7) and (y_new > 7 and y_new <= 10):
                            Number_input = 1

                        elif (x_new > 0.2 and x_new <= 3) and (y_new > 7 and y_new <= 10):
                            Number_input = 0

                        elif (x_new > 0.2 and x_new <= 3) and (y_new > 3 and y_new <= 7):
                            Number_input = 2

                    elif select_scene == "scenario_test_factory_5":

                        if (x_new > 0.2 and x_new <= 3.5) and (y_new > 0.2 and y_new <= 3):
                            Number_input = 0

                        elif (x_new > 3.5 and x_new <= 6.5) and (y_new > 3 and y_new <= 7.5):
                            Number_input = 1

                        else:
                            Number_input = 0

                    elif select_scene == "scenario_test_factory_6":

                        if (x_new > 0.2 and x_new <= 4) and (y_new > 0.2 and y_new <= 4):
                            Number_input = 0

                        elif (x_new > 4 and x_new <= 6) and (y_new > 0.2 and y_new <= 2):
                            Number_input = 1

                        elif (x_new > 6 and x_new <= 10) and (y_new > 0.2 and y_new <= 4):
                            Number_input = 0

                        elif (x_new > 8 and x_new <= 10) and (y_new > 4 and y_new <= 6):
                            Number_input = 1

                        elif (x_new > 6 and x_new <= 10) and (y_new > 6 and y_new <= 10):
                            Number_input = 0

                        elif (x_new > 4 and x_new <= 6) and (y_new > 8 and y_new <= 10):
                            Number_input = 1

                        elif (x_new > 0.2 and x_new <= 4) and (y_new > 6 and y_new <= 10):
                            Number_input = 0

                        elif (x_new > 0.2 and x_new <= 2) and (y_new > 4 and y_new <= 6):
                            Number_input = 1

                        else:
                            Number_input = 0

                    elif select_scene == "scenario_test_factory_7":

                        if (x_new > 0.2 and x_new <= 3) and (y_new > 0.2 and y_new <= 2.5):
                            Number_input = 0

                        elif (x_new > 3 and x_new <= 7) and (y_new > 0.2 and y_new <= 7):
                            Number_input = 2

                        elif (x_new > 7 and x_new <= 10) and (y_new > 0.2 and y_new <= 2.5):
                            Number_input = 0

                        elif (x_new > 0.2 and x_new <= 3) and (y_new > 5.5 and y_new <= 10):
                            Number_input = 1

                        elif (x_new > 7 and x_new <= 10) and (y_new > 5.5 and y_new <= 10):
                            Number_input = 1

                        else:
                            Number_input = 0

                    elif select_scene == "scenario_test_factory_8":

                        Number_input = 0

                    elif select_scene == "scenario_test_factory_9":

                        if (x_new > 0.2 and x_new <= 4) and (y_new > 0.2 and y_new <= 4.5):
                            Number_input = 0

                        elif (x_new > 2 and x_new <= 4) and (y_new > 4.5 and y_new <= 5):
                            Number_input = 1

                        elif (x_new > 0.2 and x_new <= 4) and (y_new > 5 and y_new <= 10):
                            Number_input = 2

                        elif (x_new > 4 and x_new <= 6) and (y_new > 7 and y_new <= 10):
                            Number_input = 3

                        elif (x_new > 6 and x_new <= 10) and (y_new > 5 and y_new <= 10):
                            Number_input = 2

                        elif (x_new > 6 and x_new <= 8) and (y_new > 4.5 and y_new <= 5):
                            Number_input = 1

                        else:
                            Number_input = 0

                    elif select_scene == "scenario_test_factory_10":

                        Number_input = 0

                    formation = self.Formation_controller(Weights, Scene=select_scene, number_inputs=Number_input)

                    ### Change the formation for all scenes ###

                    if formation == 0:
                        type_formation = type_formation_base_data[0]
                    elif formation == 1 or formation == 3:
                        type_formation = type_formation_base_data[1]
                    elif formation == 2:
                        type_formation = type_formation_base_data[2]
                    elif formation == 4:
                        type_formation = type_formation_base_data[4]

                    ### save the follower robots values x and y ###

                    x_position_robot_ideal[m] = round(x_new, DECIMALS_POSITION)
                    y_position_robot_ideal[m] = round(y_new, DECIMALS_POSITION)
                    Historic_particles_x[m].append(x_position_robot_ideal[m])
                    Historic_particles_y[m].append(y_position_robot_ideal[m])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])
                    point_color_hist[m].append(point_color)

                ### save the leader robot values x and y ###

                elif m == len(x_position_robot) - 1:
                    Historic_particles_x[m].append(x_position_robot_ideal[-1])
                    Historic_particles_y[m].append(y_position_robot_ideal[-1])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])

                Position.insert(0, [x_position_robot_ideal[m], y_position_robot_ideal[m]])
                # EVA = m

            # ctf.EVA(x, deltaT, End_position)
            # _, _ = EVA_Object.EVA(Position, Position_End, EVA, 0, 0)
            # print(Position)
            # Position = [[1.3994, 1.1326], [1.6994, 1.2208], [2, 1.5]]
            if self.fault_applied == 1:
                if k > 10:
                    new_position = Position
                    new_position.pop(0)
                    new_position.append([3.9, 4.2])
                else:
                    new_position = Position

                ### Progress trace: stage, step, elapsed time, formation and leader target ###

                log_progress(stage, total_stages, k + 1, Point_numbers, t_start_stage,
                             extra=f"formacion={type_formation:<7} fallo_lider=ON  "
                                   f"lider=({new_position[-1][0]:6.2f}, {new_position[-1][1]:6.2f})")

                phid_ant, phi_robot_ant = EVA_Object.EVA(PID_Controller, deltaT, new_position, clientID, Motori_EVA_0,
                                                         Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1,
                                                         body_EVA_1, Motori_EVA_2, Motord_EVA_2, body_EVA_2,
                                                         Motori_EVA_3, Motord_EVA_3, body_EVA_3, state, iteration,
                                                         phid_ant, phi_robot_ant)
                iteration = iteration + 1
            else:
                ### Progress trace: stage, step, elapsed time, formation and leader target ###

                log_progress(stage, total_stages, k + 1, Point_numbers, t_start_stage,
                             extra=f"formacion={type_formation:<7} "
                                   f"lider=({Position[-1][0]:6.2f}, {Position[-1][1]:6.2f})")

                phid_ant, phi_robot_ant = EVA_Object.EVA(PID_Controller, deltaT, Position, clientID, Motori_EVA_0, Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1, body_EVA_1, Motori_EVA_2, Motord_EVA_2, body_EVA_2,  Motori_EVA_3, Motord_EVA_3, body_EVA_3, state, iteration, phid_ant, phi_robot_ant)
                iteration = iteration + 1

        ### Returns all the positions for each robot on the x and y axis ###

        return Historic_particles_x, Historic_particles_y, point_color_hist, Historic_particles_real_x, Historic_particles_real_y

    def Simulation_EVA(self, simple_path_machine_x, simple_path_machine_y,
                       stage=None, total_stages=None):

        """""
        Simulation_EVA = Implement the controller offline on the EVA robot within CoppeliaSim. 

        Arguments : 

            Position_x (Float List)  = Matriz with all robots positions in the X axis
            Position_y (Float List)  = Matriz with all robots positions in the Y axis
            EVA        (Integer)     = EVA robot

        Return:

            none

        """""
        x = [PID_KP, PID_KI, PID_KD]
        deltaT = DELTA_T_S
        t_start_stage = time.time()

        (clientID, Motori_EVA_0, Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1, body_EVA_1,
         Motori_EVA_2, Motord_EVA_2, body_EVA_2, Motori_EVA_3, Motord_EVA_3, body_EVA_3) = self.connect_EVA()

        EVA_Object = EVA_Class_bioinspired.EVA_robot()
        position_x_final = []
        position_y_final = []
        sel_robot = 0
        state = 1
        phid_ant = []
        phi_robot_ant = []
        iteration = 0
        step_init_r1 = 0
        step_init_r2 = 0
        step_init_r3 = 0

        max_length = max(len(robot) for robot in simple_path_machine_x)
        length_path_1_init = abs(len(simple_path_machine_x[0]) - max_length)
        length_path_2_init = abs(len(simple_path_machine_x[1]) - max_length)
        length_path_3_init = abs(len(simple_path_machine_x[2]) - max_length)
        length_path_4_init = abs(len(simple_path_machine_x[3]) - max_length)

        print(f"--- Inspeccion: {max_length} puntos hacia los puntos de la maquina ---", flush=True)


        for i in range(max_length):

            # Step 3, print the matching value, or the last one once the length is passed
            if i < length_path_1_init:
                path_robot_0_x = simple_path_machine_x[0][0]
                path_robot_0_y = simple_path_machine_y[0][0]
            else:
                path_robot_0_x = simple_path_machine_x[0][i - length_path_1_init]
                path_robot_0_y = simple_path_machine_y[0][i - length_path_1_init]


            # Step 3, print the matching value, or the last one once the length is passed
            if i < length_path_2_init:
                path_robot_1_x = simple_path_machine_x[1][0]
                path_robot_1_y = simple_path_machine_y[1][0]
            else:
                path_robot_1_x = simple_path_machine_x[1][i - length_path_2_init]
                path_robot_1_y = simple_path_machine_y[1][i - length_path_2_init]


            # Step 3, print the matching value, or the last one once the length is passed
            if i < length_path_3_init:

                path_robot_2_x = simple_path_machine_x[2][0]
                path_robot_2_y = simple_path_machine_y[2][0]
            else:
                path_robot_2_x = simple_path_machine_x[2][i - length_path_3_init]
                path_robot_2_y = simple_path_machine_y[2][i - length_path_3_init]

            if i < length_path_4_init:

                path_robot_3_x = simple_path_machine_x[3][0]
                path_robot_3_y = simple_path_machine_y[3][0]
            else:
                path_robot_3_x = simple_path_machine_x[3][i - length_path_3_init]
                path_robot_3_y = simple_path_machine_y[3][i - length_path_3_init]

            End_position = [[path_robot_0_x, path_robot_0_y], [path_robot_1_x, path_robot_1_y], [path_robot_2_x, path_robot_2_y],  [path_robot_3_x, path_robot_3_y]]
            ### Progress trace: this stage used to run for minutes without printing anything ###

            log_progress(stage, total_stages, i + 1, max_length, t_start_stage,
                         extra="inspection  goals=" +
                               " ".join(f"({pt[0]:5.2f},{pt[1]:5.2f})" for pt in End_position))

            phid_ant, phi_robot_ant = EVA_Object.EVA(x, deltaT, End_position, clientID, Motori_EVA_0, Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1, body_EVA_1, Motori_EVA_2, Motord_EVA_2, body_EVA_2, Motori_EVA_3, Motord_EVA_3, body_EVA_3, state, iteration, phid_ant, phi_robot_ant)
            x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, Motori_EVA_0, Motord_EVA_0, body_EVA_0, Motori_EVA_1, Motord_EVA_1, body_EVA_1, Motori_EVA_2, Motord_EVA_2, body_EVA_2, Motori_EVA_3, Motord_EVA_3, body_EVA_3)
            iteration = iteration + 1

            if sel_robot == 1:
                position_x_final.extend(x_position_robot)
                position_y_final.extend(y_position_robot)
            else:
                position_x_final.append(x_position_robot)
                position_y_final.append(y_position_robot)

        return position_x_final, position_y_final

    def Formation_controller(self, Particles, Scene, number_inputs):

        """"
        select to topology for the swarm controller

        Arguments:

            Particles_PSO   (Integer) : PSO particles
            Scene           (Float list) : scene to test
            number_inputs   (Integer) : Current area

        Return:

            output_NN  (Integer) = select formation

        """""

        if Scene == "scenario_test_factory_1":

            area_inputs = [15, 6, 2, 20]
            x_max_input = [3, 3, 2, 4]
            y_max_input = [5, 2, 1, 5]

        elif Scene == "scenario_test_free":

            area_inputs = [100]
            x_max_input = [10]
            y_max_input = [10]

        elif Scene == "scenario_test_factory_3":

            area_inputs = [12, 6.75, 2.25, 15]
            x_max_input = [6, 1.5, 1.5, 3]
            y_max_input = [2, 4.5, 1.5, 5]

        elif Scene == "scenario_test_factory_4":

            area_inputs = [9, 12, 12]
            x_max_input = [3, 4, 3]
            y_max_input = [3, 3, 4]

        elif Scene == "scenario_test_factory_5":
            area_inputs = [8.75, 30]
            x_max_input = [3.5, 3]
            y_max_input = [2.5, 10]

        elif Scene == "scenario_test_factory_6":
            area_inputs = [16, 4]
            x_max_input = [4, 2]
            y_max_input = [4, 2]

        elif Scene == "scenario_test_factory_7":
            area_inputs = [7.5, 13.5, 28]
            x_max_input = [3, 3, 4]
            y_max_input = [2.5, 4.5, 7]

        elif Scene == "scenario_test_factory_8":
            area_inputs = [100]
            x_max_input = [10]
            y_max_input = [10]

        elif Scene == "scenario_test_factory_9":
            area_inputs = [16, 1, 20, 6]
            x_max_input = [4, 2, 4, 2]
            y_max_input = [4, 0.5, 5, 3]

        elif Scene == "scenario_test_factory_10":
            area_inputs = [100]
            x_max_input = [10]
            y_max_input = [10]

        Inputs = [area_inputs, x_max_input, y_max_input]

        area = Inputs[0]
        x_max = Inputs[1]
        y_max = Inputs[2]

        ### Calculate the output neural network ###

        # === Capa hidden (2 neuronas) ===
        H1 = self.Sigmoid(
            Particles[0] * area[number_inputs] + Particles[1] * x_max[number_inputs] + Particles[2] * y_max[
                number_inputs] + Particles[3])
        H2 = self.Sigmoid(
            Particles[4] * area[number_inputs] + Particles[5] * x_max[number_inputs] + Particles[6] * y_max[
                number_inputs] + Particles[7])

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

        return round(output_NN)

    def Sigmoid(self, s):
        """"
        Sigmoid function

        Arguments:

            s   (float) : input function

        Return:

            return  (float) = output function

        """""
        if s >= 10:
            s = 10
        elif s <=-10:
            s=-10

        return 1 / (1 + math.exp(-s))



