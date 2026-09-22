""""
follow_ball.py

This class present the PID controller implementation on the mobile robot follower ball, this class present five functions
the first function called init, make the initialization of the variables, the connect_CRB present the connection with
the coppeliaSim, Speed_CRB calculated the wheels speeds based on the robot topology (in this case is a differential robot),
PID_Controller_phi implement the PID based on the phi error (see video of the georgia tech course in this link:
https://www.youtube.com/watch?v=Lgy92yXiyqQ&list=PLp8ijpvp8iCvFDYdcXqqYU5Ibl_aOqwjr&index=14) finally, Robot_CRB is the 
principal function in this class.


Author:

    Mario Andres  Pastrana Triana (mario.pastrana@ieee.org)
    Matheus de Sousa Luiz (luiz.matheus@aluno.unb.br)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
    

Release Date:
    JUN 19, 2024

Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)
"""""


import ast
import math
import os
import Libraries.sim as sim
import numpy as np
import math as mat
import time
import csv
import pandas as pd
import socket
import time

class Corobeu():
    """"
    Corobeu class is the principal class to controller the EVA positions robots.
        __init___               = Function to inicializate the global variables
        connect_CRB             = Present the connection with the coppeliaSim
        Speed_CRB               = Calculated the wheels speeds based on the robot topology (in this case is a differential robot)
        PID_Controller_phi      = Implement the PID based on the phi error
        Robot_CRB               = The principal function in this class.
    """""

    def __init__(self):

        """"
            Initializations global variables
            self.y_out    (float list) = Out position robot in the y axis
            self.x_out    (Float list) = Out position robot in the x axis
            self.phi      (Float)   = phi robot value
            self.v_max    (Integer) = max speed for the robot
            self.v_min    (Integer) = min speed for the robot
            self.posError (Float list) = phi error
            self.sel_position (Integer) = 0 goleiro, 1 atacante
        """""

        self.y_out = []
        self.x_out = []
        self.phi = 0
        self.v_max = 15
        self.v_min = -15
        self.v_linear = 5
        self.posError = []
        self.ideal_goleiro_x = -0.6
        self.sel_position = 1

    def connect_CRB(self, port):
        """""
        Function used to communicate with CoppeliaSim
            argument :
                Port (Integer) = used to CoppeliaSim (same CoppeliaSim)
                
            outputs : 
                clientID (Integer)  = Client number
                robot    (Integer)  = objecto robot
                MotorE   (Integer)  = Object motor left
                MotorD   (Integer)  = Object motor right
                ball     (Integer)  = Object ball on the scene
        """""

        ### Connect to coppeliaSim ###

        sim.simxFinish(-1)
        clientID = sim.simxStart('127.0.0.1', port, True, True, 2000, 5)
        if clientID == 0:
            print("Connect to", port)
        else:
            print("Can not connect to", port)

        ### Return the objects ###

        returnCode, robot = sim.simxGetObjectHandle(clientID, 'robot01', 
                                                    sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx" de v - rep(Robot Movil)
        returnCode, MotorE = sim.simxGetObjectHandle(clientID, 'motorL01',
                                                     sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_leftmotor" de v-rep (motor izquierdo)
        returnCode, MotorD = sim.simxGetObjectHandle(clientID, 'motorR01',
                                                     sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_rightMotor" de v - rep(motor derecho)
               
        return clientID, robot, MotorE, MotorD
    
    def Speed_CRB(self, U, omega, lock_stop_simulation, error_phi):

        """""
        Function used to calculate the speed for each wheel based on the topology robot
            argument :
                U              (Integer) = Max linear speed
                omega          (Float)   = Angular speed
                error_distance (Float)   = Error between the robot and the final point

            outputs : 
                vl (Float)   = Left speed
                vd (Float)   = right speed
                a  (Integer) = condition to simulate
        """""

        ### Calculate the speed based on the topology robot ###

        L = 6.5  # Distance between the wheels
        R = 1.6  # Wheel radio

        ### Calculate the speed based on the topology robot ###

        vd = ((2 * (U) + omega * L) / (2 * R))
        vl = ((2 * (U) - omega * L) / (2 * R))
        a = 1
        # print(f'vl === {vl} vd == {vd}')
        # print(f' omega == {omega}')
        ### the first time #####

        Max_Speed = self.v_max
        Min_Speed = self.v_min

        # Max_Speed = self.v_max
        # Min_Speed = self.v_min

        ### Saturation speed upper ###

        if vd >= Max_Speed:
            vd = Max_Speed
        if vd <= Min_Speed:
            vd = Min_Speed

        ### Saturation speed Lower ###

        if vl >= Max_Speed:
            vl = Max_Speed
        if vl <= Min_Speed:
            vl = Min_Speed

        ### When arrive to the goal ###

        if lock_stop_simulation == 1 and error_phi <= 0.08:
            a = 0
            vl = 0
            vd = 0

        ### Return values ###

        return vl, vd, a

    def bio_inspired_path_planning_function(self, bio_inspired_algorithm_path_planning, scenario, folder):
        """""
        Function used to calculate the omega value (output PID) used on the speed function
            argument :
                bio_inspired_algorithm_path_planning    (Float) = Bioinspired algorithm used to calculate the path planning (PSO, MFO, MESSI, CPO)
                scenario                                (Float) = scenario implemented in the path planning (1, 5, 6, 7, 8)
             outputs : 
               bio_inspired_path_planning               (Float array) = Optimal path planning calculated by the bioinspired algorithm
        """

        df_path_planning = pd.read_csv(f'{folder}/Path_Planning_{bio_inspired_algorithm_path_planning}_scenario_compared_{scenario}.csv')
        best_row = df_path_planning.loc[df_path_planning[f'len_{bio_inspired_algorithm_path_planning}'].idxmin()]
        path_bio_inspired_x_sc_1 = ast.literal_eval(best_row[f'X_path{bio_inspired_algorithm_path_planning}'])
        path_bio_inspired_y_sc_1 = ast.literal_eval(best_row[f'Y_path{bio_inspired_algorithm_path_planning}'])


        bio_inspired_path_planning = [path_bio_inspired_x_sc_1, path_bio_inspired_y_sc_1]

        return bio_inspired_path_planning
    
    def PID_Controller_phi(self, kp, ki, kd, deltaT, error, interror, fant, Integral_part):

        """""
        Function used to calculate the omega value (output PID) used on the speed function
            argument :
                kp              (Float) = Proportional constant used on the PID controller
                ki              (Float) = Integral constant used on the PID controller
                kd              (Float) = Derivative constant used on the PID controller
                deltaT          (Float) = Sample time
                error           (Float) = Phi error between the robot and the goal point
                interror        (Float) = Error Integral
                fant            (Float  = Used on the derivative part
                Integral_part   (Float) = Integral part

            outputs : 
               PID              (Float) = Omega value used on the speed function
               f                (Float) = f value use on the derivative part
               interror         (Float) = Error Integral
               Integral_part    (Float) = Integral part
        """""

        ### Max value of saturation in the integral part ###

        Integral_saturation = 10

        ### Find the filter e ####

        raizes = np.roots([kd, kp, ki])
        absoluto = abs(raizes)
        mayor = max(absoluto)
        # print(f'mayor == {mayor}')
        Filter_e = 1 / (mayor * 10)

        ### Calculate the derivative part ###

        unomenosalfaana = mat.exp(-(deltaT / Filter_e))
        alfaana = 1 - unomenosalfaana
        interror = interror + error
        f = unomenosalfaana * fant + alfaana * error
        if fant == 0:
            deerror = (f/deltaT)
        else:
            deerror = (float((f - fant) / (deltaT)))

        ### Calculate the integral part ###

        if Integral_part > Integral_saturation:
            Integral_part = Integral_saturation
        elif Integral_part < -Integral_saturation:
            Integral_part = -Integral_saturation
        else:
            Integral_part = ki * interror * deltaT

        ### Calculate the omega value (PID output) ###

        PID = kp * error + Integral_part + deerror * kd

        ### Return the principal values ###
        # print(f'Integral_part == {Integral_part}')
        return PID, f, interror, Integral_part

    def Robot_CRB(self, x, deltaT, filename, bioinspired_algorithm, scenario, folder):

        """""
        Principal function to simulate the follower ball robot
            argument :
                kpi                   (Float) = Proportional constant used on the PID controller
                kii                   (Float) = Integral constant used on the PID controller
                kdi                   (Float) = Derivative constant used on the PID controller
                deltaT                (Float) = Sample time

            outputs : 
               none
        """""
        kpi = x[0]
        kii = x[1]
        kdi = x[2]
        ### Get the objects within coppeliaSim using the connect_CRB function ###

        (clientID, robot, motorE, motorD) = self.connect_CRB(19999)

        ### Criterio to simulation ###
        # Constantes del PID
        raizes = np.roots([kdi, kpi, kii])
        acumulate_error = 0
        absoluto = abs(raizes)
        mayor = max(absoluto)
        Filter_e = 1 / (mayor * 10)
        unomenosalfaana = mat.exp(-(deltaT / Filter_e))
        alfaana = 1 - unomenosalfaana
        omega_ant = 0
        a = 1
        angulo_anterior_phid = 0
        angulo_anterior_phi_robot = 0

        ### Init the principal values ###

        Number_Iterations = 0
        Time_Sample = []
        interror_phi = 0
        fant_phi = 0
        Integral_part_phi = 0
        path_iteration = 0

        ### Make the communication with coppeliaSim ###

        if (sim.simxGetConnectionId(clientID) != -1):

            ### Criterio to simulation ###

            while (a == 1):

                ### important to get valid values and init the phi value ###

                if Number_Iterations <= 1:

                    s, positiona = sim.simxGetObjectPosition(clientID, robot, -1, sim.simx_opmode_streaming)
                    position_path = self.bio_inspired_path_planning_function(bioinspired_algorithm, scenario, folder)
                    ballPos = [position_path[0][path_iteration], position_path[1][path_iteration]]
                    path_iteration = path_iteration + 1
                    s, angle_robot = sim.simxGetObjectOrientation(clientID, robot, -1, sim.simx_opmode_blocking)
                    # self.phi = angle_robot[2] - 1.47
                    self.phi = 0
                    self.y_out.append(positiona[1])
                    self.x_out.append(positiona[0])
                    sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
                    sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)
                else:

                    s, positiona = sim.simxGetObjectPosition(clientID, robot, -1, sim.simx_opmode_streaming)
                    returnCode, orientation = sim.simxGetObjectOrientation(clientID, robot, -1,
                                                                           sim.simx_opmode_blocking)

                    phi_robot = orientation[2]
                    self.phi = phi_robot

                    error_distance = math.sqrt((position_path[1][-1] - positiona[1]) ** 2 + (position_path[0][-1] - positiona[0]) ** 2)

                    if error_distance >= 0.1:

                        ### Calculate the phid (see georgia tech course) ###
                        error_distance_local = math.sqrt((ballPos[1] - positiona[1]) ** 2 + (ballPos[0] - positiona[0]) ** 2)

                        if error_distance_local <= 0.1:

                            ballPos = [position_path[0][path_iteration], position_path[1][path_iteration]]
                            print(f'ball postion x ==> {ballPos[0]} ball position y ==> {ballPos[1]}')
                            path_iteration = path_iteration + 1
                            self.y_out.append(positiona[1])
                            self.x_out.append(positiona[0])

                        phid = math.atan2(ballPos[1] - positiona[1], ballPos[0] - positiona[0])
                        # controller_Linear = self.v_linear * error_distance
                        controller_Linear = self.v_linear
                        lock_stop_simulation = 0

                    else:
                        # phid = 1.570   ## 180
                        phid = 0  ## 90
                        controller_Linear = 0
                        lock_stop_simulation = 1
                    ### Phi error to send the PID controller
                    phid = phid + 1.5708  # sum 90

                    # Calcula la diferencia entre el ángulo actual y el anterior
                    diferencia_phid = phid - angulo_anterior_phid
                    diferencia_phi = self.phi - angulo_anterior_phi_robot
                    # Si la diferencia es mayor que π, ajusta restando 2π
                    if diferencia_phid > math.pi:
                        phid -= 2 * math.pi
                    # Si la diferencia es menor que -π, ajusta sumando 2π
                    elif diferencia_phid < -math.pi:
                        phid += 2 * math.pi

                    # Si la diferencia es mayor que π, ajusta restando 2π
                    if diferencia_phi > math.pi:
                        self.phi -= 2 * math.pi
                    # Si la diferencia es menor que -π, ajusta sumando 2π
                    elif diferencia_phi < -math.pi:
                        self.phi += 2 * math.pi

                    # Actualiza el ángulo anterior
                    angulo_anterior_phid = phid
                    angulo_anterior_phi_robot = self.phi

                    # print(f'phid == > {phid}, self.phi ==> {self.phi}, error ==> {phid - self.phi}')
                    error_phi = phid-self.phi
                    acumulate_error = acumulate_error + abs(phid - self.phi)
                    omega, fant_phi, interror_phi, Integral_part_phi = self.PID_Controller_phi(kpi, kii, kdi, deltaT,
                                                                                               error_phi, interror_phi,
                                                                                               fant_phi,
                                                                                               Integral_part_phi)

                    ### Calculate the distance error, the robot stop when arrive the ball ###

                    if omega >= 100 or omega <= -100:
                        omega = omega_ant
                    else:
                        omega_ant = omega

                    ### Acumulative distance error ###

                    self.posError.append(error_distance)

                    ### Implement the PID controller ###

                    ### Update the phi robot value ###

                    # self.phi = self.phi + omega * deltaT

                    ### Calculate the speed right and left based on the topology robot ###

                    #### Proportional controller of liner velocity ####

                    # controller_Linear = 1 / (self.v_linear * error_distance) ## for VSSS more speed in the end

                    vl, vd, a = self.Speed_CRB(controller_Linear, omega, lock_stop_simulation, abs(phid - self.phi))

                    ### Send the speed values to coppeliasim simulato ###

                    sim.simxSetJointTargetVelocity(clientID, motorE, vl, sim.simx_opmode_blocking)
                    sim.simxSetJointTargetVelocity(clientID, motorD, vd, sim.simx_opmode_blocking)

                    ### update the time simulation and the simulation iteration

                Number_Iterations = Number_Iterations + 1
                Time_Sample.append(Number_Iterations * deltaT)
                if Number_Iterations >= 60:
                    a == 0
                # time.sleep(0.5)
                ### Save the robot position ###ç
                # Detener la simulación


            if len(self.y_out) != len(self.x_out):
                raise ValueError("self.y_out and self.x_out must be of the same length")

                # Open the CSV file for writing

            folder = "results_bio_inspired_path_planning_VSSS_robot_following"
            os.makedirs(folder, exist_ok=True)
            csv_name = os.path.join(folder, filename)
            
            with open(csv_name, mode='w', newline='') as file:
                writer = csv.writer(file)

                # Write the header
                writer.writerow(['x_out', 'y_out'])

                # Write the data rows
                for x, y in zip(self.x_out, self.y_out):
                    if x == 0 and y == 0:
                        continue  # Skip writing this row
                    else:
                        writer.writerow([x, y])

            print(f"Data saved to {csv_name}")

class pioneer():

    def __init__(self):

        """"
            Initializations global variables
            self.y_out    (float list) = Out position robot in the y axis
            self.x_out    (Float list) = Out position robot in the x axis
            self.phi      (Float)   = phi robot value
            self.v_max    (Integer) = max speed for the robot
            self.v_min    (Integer) = min speed for the robot
            self.posError (Float list) = phi error
            self.sel_position (Integer) = 0 goleiro, 1 atacante
        """""

        self.y_out = []
        self.x_out = []
        self.phi = 0
        self.v_max = 15
        self.v_min = -15
        self.v_linear = 5
        self.posError = []
        self.ideal_goleiro_x = -0.6
        self.sel_position = 1

    def bio_inspired_path_planning_function(self, bio_inspired_algorithm_path_planning, scenario, folder):
        """""
        Function used to calculate the omega value (output PID) used on the speed function
            argument :
                bio_inspired_algorithm_path_planning    (Float) = Bioinspired algorithm used to calculate the path planning (PSO, MFO, MESSI, CPO)
                scenario                                (Float) = scenario implemented in the path planning (1, 5, 6, 7, 8)
             outputs : 
               bio_inspired_path_planning               (Float array) = Optimal path planning calculated by the bioinspired algorithm
        """

        df_path_planning = pd.read_csv(f'{folder}/Path_Planning_{bio_inspired_algorithm_path_planning}_scenario_compared_{scenario}.csv')
        best_row = df_path_planning.loc[df_path_planning[f'len_{bio_inspired_algorithm_path_planning}'].idxmin()]
        path_bio_inspired_x_sc_1 = ast.literal_eval(best_row[f'X_path{bio_inspired_algorithm_path_planning}'])
        path_bio_inspired_y_sc_1 = ast.literal_eval(best_row[f'Y_path{bio_inspired_algorithm_path_planning}'])


        bio_inspired_path_planning = [path_bio_inspired_x_sc_1, path_bio_inspired_y_sc_1]

        return bio_inspired_path_planning
    
    def send_path_planning_pioneer(self, bioinspired_algorithm, scenario, folder):
        """""
        Function used to send the path planning calculated by the bioinspired algorithm to the pioneer robot, just for testing the path planning, not for control the robot and using in WSL systems
            argument :
                bio_inspired_algorithm_path_planning    (Float) = Bioinspired algorithm used to calculate the path planning (PSO, MFO, MESSI, CPO)
                scenario                                (Float) = scenario implemented in the path planning (1, 5, 6, 7, 8)
                folder                                 (String) = folder where the csv with the path planning is located
             outputs : 
        """
        HOST = "127.0.0.1"
        PORT = 5001
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect((HOST, PORT))
        position_path = self.bio_inspired_path_planning_function(bioinspired_algorithm, scenario, folder)
        list_x = position_path[0] # O position_path.x
        list_y = position_path[1] # O position_path.y

        # 2. Convertimos al formato de goals [(x1, y1), (x2, y2), ...]
        new_goals = [(int(x * 1000), int(y * 1000)) for x, y in zip(list_x, list_y)]

        # goals = [
        #     (1000, 0),
        #     (3000, 0),
        #     (3000, -1000),
        #     (4000, -1000),
        #     (5000, -1000)
        # ]

        for g in new_goals:
            msg = f"{g[0]} {g[1]}\n"
            s.sendall(msg.encode())

            print(f"Enviado: {g}")
            time.sleep(5)

        s.close()

if __name__ == "__main__":

    crb01 = Corobeu()
    pioneer01 = pioneer()
    bioinspired_algorithm = "PSO"
    scenario = 5
    folder = "results_bio_inspired_path_planning"
    filename = f"Corobeu_experiment_{bioinspired_algorithm}_Scenario_{scenario}.csv"
    ### PID tuning usingDE  Experiment best 0 0.4172###
    kpi_DE = [0.3629, 0.3609, 0.8000, 0.3746, 0.3432]
    kii_DE = [0.1891, 0.3841, 0.0479, 0.0001, 0.0001]
    kdi_DE = [0.0001, 0.0039, 0.0001, 0.0001, 0.0001]
    ### PID tuning using MFO  Experiment best 3 0.3736###
    kpi_MFO = [0.3902, 0.3504, 0.3201, 0.3278, 0.3413]
    kii_MFO = [0.3468, 0.2910, 0.0001, 0.0774, 0.1230]
    kdi_MFO = [0.0001, 0.0050, 0.0001, 0.0002, 0.0049]
    x = [kpi_MFO[4], kii_MFO[4], kdi_MFO[4]]
    deltaT = 0.05
    # crb01.Robot_CRB(x, deltaT, filename, bioinspired_algorithm, scenario, folder)
    pioneer01.send_path_planning_pioneer(bioinspired_algorithm, scenario, folder)