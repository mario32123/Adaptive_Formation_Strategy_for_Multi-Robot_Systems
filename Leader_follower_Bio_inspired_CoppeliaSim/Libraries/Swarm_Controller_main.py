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
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)
"""""

""""
math library is python property
EVA_Class_Lite is a library to execute the EVA robot within the CoppeliaSim
PSO_Algorithm is a library with the PSO algorithms to create the path and for each EVA robot
"""""

import math
### NOTE: the package was renamed from "PSO_CoppeliaSim" to "Libraries"; the old
### prefix made this module (and main_simulator.py) fail with ModuleNotFoundError.
import Libraries.EVA_Class_Lite as EVA_Class_Lite
import Libraries.Bioinspired_Algorithm as Bioinspired_Algorithm
import numpy as np


class Swarm_Controller:

    """""
    Swarm_controller class is the principal class to controller the EVA positions robots.
        __init___ =                 function to inicializate the global variables
        Swarm_Controller_Classic =  showed a overview of classic swarm controller see the Georgia Tech course
        Swarm_Controller_PSO =      present other way to controller swarm using the bioisnpired algorithm Particle Swarm Optimization (PSO)
        Swarm_positions function =  is the upper controller to Swarm_Controller_PSO function
        Simulation_EVA =            implement the controller offline on the EVA robot within CoppeliaSim.
    """""

    def __init__(self):

        """"
            Initializations global variables
            self.C = constant C value used on the Swarm_controller_Classic more information see the Georgia tech course
            self.W = constant W value used on the Swarm_controller_Classic more information see the Georgia tech course
        """""

        self.C = 0.004
        self.W = 0.06
        self.Tolerance = 0.3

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
        
            sum_weigths_x       = sum of the weigths this is, o W value multiplied by the distances [m] neighbor to robot [k]
                                and finally, multiplied by the error between axe X neighbor[m] to robot [k]
            sum_weigths_y       = sum of the weigths this is, o W value multiplied by the distances [m] neighbor to robot [k]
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

        sum_weigths_x = 0
        sum_weigths_y = 0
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

                distance_Ne = (math.sqrt((x_position_robot[m] - x_position_robot[k]) ** 2 + (y_position_robot[m] - y_position_robot[k]) ** 2))

                ### Selecto two differents W, when the robots are far the W is highs, when the robots are very near ###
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

                sum_weigths_x = sum_weigths_x + W * distance_Ne * (x_position_robot[m] - x_position_robot[k])
                sum_weigths_y = sum_weigths_y + W * distance_Ne * (y_position_robot[m] - y_position_robot[k])

                ### implement the movement equation for x and y axis more information see the Georgia Tech course ###

                complement_x = self.C * (sum_weigths_x)
                complement_y = self.C * (sum_weigths_y)

        ### Select the type formation in this case Line ###

        elif (type_formation == 'Line'):

            ### In this case we have a leader, the leader is indepent to swarm, for this reason K is not applied in the
            ## latest position value

            if k < len(x_position_robot)-1:

                ### This while is applied only the followers robots ###

                while sum_neighbor <= len(x_position_robot)-1:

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

                    ### Selecto two differents W, when the robots are far the W is highs, when the robots are very near ###
                    ### the W value is lower ###

                    if distance_Ne > upper_limit and distance_Ne <= Limit_Swarm:
                        W = self.W

                    elif distance_Ne <= lower_limit:
                        W = -4
                    else:
                        W = 0

                    ### implement the weight equation for x and y axis more information see the Georgia Tech course ###

                    sum_weigths_x = sum_weigths_x + W * distance_Ne * (x_position_robot[k + neighbor_final + 1] - x_position_robot[k])
                    sum_weigths_y = sum_weigths_y + W * distance_Ne * (y_position_robot[k + neighbor_final + 1] - y_position_robot[k])

                    ### implement the movement equation for x and y axis more information see the Georgia Tech course ###

                    complement_x = self.C * (sum_weigths_x)
                    complement_y = self.C * (sum_weigths_y)
                    point_color = 'B'

            ### For the leader ###

            else:

                sum_weigths_x = 0
                sum_weigths_y = 0
                complement_x = self.C * (sum_weigths_x)
                complement_y = self.C * (sum_weigths_y)
                point_color = 'B'

        ### update the x and y positions robots ###

        pix_new = x_position_robot[k] + complement_x
        piy_new = y_position_robot[k] + complement_y

        ### send the news x and y positions robots ###

        return pix_new, piy_new, point_color

    def Swarm_Controller_Bioinspired(self, x_position_robot, y_position_robot, k, type_formation, AU_swarm, signal_formation):

        """""
        Swarm_Controller_PSO =  present other way to controller swarm using the bio-inspired algorithm Particle Swarm Optimization (PSO), today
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
            Limit_Swarm             = threshold to indicate if the robot belongs to the swarm 
            sum_neighbor            = variable to read all the followers robot
            neighbor                = determine all the neighbors in the swarm
            sum_neighbor            = Variable to read all the possibles neighbors
            
        Return :
        
            pix_new (Float) = New X position for the current robot
            piy_new (Float)= New Y position for the current robot
            point_color (Char) = robot colot 
        """""
        # print(f'signal_formation == {signal_formation}')
        object_PSO_Controller = Bioinspired_Algorithm.PSO()
        object_MFO_Controller = Bioinspired_Algorithm.MFO()
        object_MESSI_Controller = Bioinspired_Algorithm.MESSI()
        object_CPO_Controller = Bioinspired_Algorithm.CPO()
        value_x_line = 0.3
        value_y_line = 0.3
        invert = 1
        optimum_x_aux = []
        optimum_y_aux = []
        Limit_Swarm = 2
        sum_neighbor = 0
        neighbor = 0
        error_swarm_x = 0
        error_swarm_y = 0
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
            complement_y = -0.02
            point_color = 'g'

        ### if the robot belong the swarm ###

        else:

            ### Select type formation in this case square ###
            # print(f'type_formation = {type_formation}')

            ### Select type formation in this case triangle ###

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
                        invert = invert*(-1)

                    optimum_y_aux.append(0)
                    optimum_x_aux.append(0)
                    optimum_x = optimum_x_aux[k]
                    optimum_y = optimum_y_aux[k]

                else:

                    # Ángulos uniformemente espaciados
                    angulos = np.linspace(0, 2 * np.pi, n, endpoint=False)

                    # Coordenadas (x, y) de cada vértice
                    x = -value_x_line * np.cos(angulos) * signal_formation
                    y = -value_x_line * np.sin(angulos) * signal_formation

                    optimum_x_aux = x.tolist()
                    optimum_y_aux = y.tolist()

                    optimum_y_aux.append(0)
                    optimum_x_aux.append(0)
                    optimum_x = optimum_x_aux[k]
                    optimum_y = optimum_y_aux[k]


            ### Select type formation in this case Line ###

            elif type_formation == "Line_x":

                for j in range(len(x_position_robot)- 1):
                    optimum_x_aux.append(value_x_line * signal_formation)
                    optimum_y_aux.append(0)
                optimum_y_aux.append(0)
                optimum_x_aux.append(0)
                optimum_x = optimum_x_aux[k]
                optimum_y = optimum_y_aux[k]

            elif type_formation == "Line_y":

                for j in range(len(x_position_robot)- 1):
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

                complement_x = object_MFO_Controller.MFO_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y = object_MFO_Controller.MFO_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'MESSI':

                complement_x, error_swarm_x = object_MESSI_Controller.GOAT_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_MESSI_Controller.GOAT_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'CPO':

                complement_x, error_swarm_x = object_CPO_Controller.CPO_optimize_controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_CPO_Controller.CPO_optimize_controller(y_position_robot, optimum_y, k, neighbor_final)

            point_color = 'r'

        ### update the x and y positions robots ###

        pix_new = x_position_robot[k] + complement_x
        piy_new = y_position_robot[k] + complement_y
        ### send the news x and y positions robots ###

        return pix_new, piy_new, point_color, error_swarm_x, error_swarm_y

    def Swarm_positions(self, x_position_robot, y_position_robot, path_leader, type_formation_base_data, AU_swarm, select_scene, signal_formation):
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
            
        return:
        
            Historic_particles_x (Float list)   = Positions in X axis for all robots
            Historic_particles_y (Float list)   = Positions in Y axis for all robots
            point_color_hist     (Float chart)  = Color positions for all robots
            
        """""

        Historic_particles_x = []
        Historic_particles_y = []
        Error_formation_x = []
        Error_formation_y = []
        point_color_hist = []
        stop = 20
        Point_numbers = len(path_leader[0])
        Number_input = 0

        type_formation = type_formation_base_data[0]

        ### Creat a matrix using all the robots ###

        for k in range(len(x_position_robot)):

            Historic_particles_x.append([])
            Historic_particles_y.append([])
            point_color_hist.append([])
            Error_formation_x.append([])
            Error_formation_y.append([])



        ### For that use all the point numbers plus stop ###

        for k in range(Point_numbers + stop):

            ### The leader only begin to move after k >= stop ###
            # print(k)
            if k >= stop:
                x_position_robot[-1] = path_leader[0][k-stop]
                y_position_robot[-1] = path_leader[1][k-stop]

            ### Read all the robots ###

            for m in range(len(x_position_robot)):

                ### based on the current position (x,y) get the news position in x, y axis

                x_new, y_new, point_color, error_x_swarm, error_y_swarm = self.Swarm_Controller_Bioinspired(x_position_robot, y_position_robot, m, type_formation, AU_swarm, signal_formation)


                if m == 0:

                    ### Values of area xmax and ymax ###
                    if AU_swarm == 'PSO':
                        # Pesos = [-0.03894, 0.4160, -0.4229, 0.1839, -0.6014, -0.3062, 0.9134, -0.2792]
                        Pesos = [-0.2333, -9.6979, 13.3069, -33.0435, -12.6840, 13.3316, 23.6659, 37.9702, 36.0798,
                                 -19.8683, -4.6860, 25.2537, 6.2009, -3.9437, -10.4310, 12.9277, 18.0982] #Curva de convergencia 3 PSO

                    elif AU_swarm == 'MFO':
                        Pesos = [-10.5019, 15.0042, 21.7354, -32.6804, -8.2202, 37.3939, -6.4299, 40.0, 24.0436, -40.0,
                                 40.0, 40.0, -40.0, 5.7467, 14.29711, -39.7589, 40.0]  # Curva de convergencia 3 MFO

                    elif AU_swarm == 'MESSI':
                        Pesos = [-10.6833, 12.7932, 18.9261, 25.4896, 13.0091, 7.4920, -19.0836, 0.7319, -6.7585,
                                            -12.5710, 8.6049, 12.3535, 2.0185, -8.2206, 13.3766, 16.0522, 6.9435]

                    elif AU_swarm == 'CPO':
                        Pesos = [0.4196, -2.6616, 0.3425, -2.0730, -0.9000, 40.0, -0.0781, -1.3872, -0.4704, 40.0, -1.1827,
                                 40.0, -4.0871,	-1.3323, 40.0, 34.5661, 10.9082]

                    if select_scene == "scenario_test_factory_1":

                        if (x_new > 0.2 and x_new <= 3) and (y_new >0.2 and y_new <= 5):
                            Number_input = 0

                        elif (x_new > 3 and x_new <= 6) and (y_new >0.2 and y_new <= 5):
                            Number_input = 1

                        elif (x_new > 6 and x_new <= 10)and (y_new >0.2 and y_new <= 5):
                            Number_input = 3

                        elif (x_new > 6 and x_new <= 10)and (y_new >5 and y_new <= 6):
                            Number_input = 2

                        elif (x_new > 6 and x_new <= 10)and (y_new >6 and y_new <= 10):
                            Number_input = 3

                        elif (x_new > 3 and x_new <= 6) and (y_new >6 and y_new <= 10):
                            Number_input = 1

                        elif (x_new > 0.2 and x_new <= 3) and (y_new >6 and y_new <= 10):
                            Number_input = 0

                        elif (x_new > 0.2 and x_new <= 2) and (y_new >5 and y_new <= 6):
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

                    formacion = self.Formation_controller(Pesos, Scene=select_scene, number_inputs=Number_input)

                    ### Change the formation for all scenes ###

                    if formacion == 0:
                        type_formation = type_formation_base_data[0]
                    elif formacion == 1 or formacion == 3:
                        type_formation = type_formation_base_data[1]
                    elif formacion == 2:
                        type_formation = type_formation_base_data[2]
                    elif formacion == 4:
                        type_formation = type_formation_base_data[4]

                ### save the follower robots values x and y ###

                if m < len(x_position_robot) - 1:
                    x_position_robot[m] = round(x_new, 4)
                    y_position_robot[m] = round(y_new, 4)
                    Historic_particles_x[m].append(x_position_robot[m])
                    Historic_particles_y[m].append(y_position_robot[m])
                    point_color_hist[m].append(point_color)
                    Error_formation_x[m].append(error_x_swarm)
                    Error_formation_y[m].append(error_y_swarm)

                ### save the leader robot values x and y ###

                elif m == len(x_position_robot) - 1:
                    Historic_particles_x[m].append(x_position_robot[-1])
                    Historic_particles_y[m].append(y_position_robot[-1])

        ### Returns all the positions for each robot on the x and y axis ###

        return Historic_particles_x, Historic_particles_y, point_color_hist, Error_formation_x, Error_formation_y

    def Simulation_EVA(self, Position_x, Position_y, EVA):

        """""
        Simulation_EVA = Implement the controller offline on the EVA robot within CoppeliaSim. 
        
        Arguments : 
        
            Position_x (Float List)  = Matriz with all robots positions in the X axis
            Position_y (Float List)  = Matriz with all robots positions in the Y axis
            EVA        (Integer)     = EVA robot
            
        Return:
            
            none
        
        """""

        EVA_Object = EVA_Class_Lite.EVA_robot()
        position_x_final = []
        position_y_final = []
        for i in range(len(Position_x)):
            Position = [Position_x[i], Position_y[i]]
            Position_End = [Position_x[-1], Position_y[-1]]
            print(f'relative posrition {Position}')
            print(f'finale posrition {Position_End}')
            position_x, position_y = EVA_Object.EVA(Position, Position_End, EVA)
            position_x_final.extend(position_x)
            position_y_final.extend(position_y)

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

        # === Capa oculta (2 neuronas) ===
        H1 = self.Sigmoid(Particles[0] * area[number_inputs] + Particles[1] * x_max[number_inputs] + Particles[2] * y_max[number_inputs] + Particles[3])
        H2 = self.Sigmoid(Particles[4] * area[number_inputs] + Particles[5] * x_max[number_inputs] + Particles[6] * y_max[number_inputs] + Particles[7])

        # === Capa de salida (3 neuronas) ===
        NN_1 = self.Sigmoid(Particles[8] * H1 + Particles[9] * H2 + Particles[10])  # clase 0
        NN_2 = self.Sigmoid(Particles[11] * H1 + Particles[12] * H2 + Particles[13])  # clase 1
        NN_3 = self.Sigmoid(Particles[14] * H1 + Particles[15] * H2 + Particles[16])  # clase 2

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
        if s >= 100:
            s = 100
        elif s<= -100:
            s = -100
        else:
            s = s
        return 1 / (1 + math.exp(-s))



