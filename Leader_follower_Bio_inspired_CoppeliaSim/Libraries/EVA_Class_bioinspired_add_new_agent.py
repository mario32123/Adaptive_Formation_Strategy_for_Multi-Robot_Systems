""""
EVA_Class_Lite.py

This code present the conexion between the python program and the EVA robot used within CoppeliaSim software. This code
have a class called EVA_Robot, and within class have five functions. the first function connect_EVA make the conexion
with the EVA robot within the coppeliasim simultor; the second function called PID_Controller_phi is the PID controller
used in the objective go to goal controller; the third function called Speed_EVA calculate the right speed wheel and 
the left speed wheel based on the cinematic cofiguration EVA robot; Finally the EVA function is the principal EVA 
controller that receives the position data and send the speed data for the simulator.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)

Release Date:
    MAY 20, 2024

Finally comment:
    Querido lector por ahora, la correcta implementación de este código lo sabe Mario, Dios, la Virgen Maria y los santos
    esperemos que futuramente Mario continue sabiendo como ejecutar el código o inclusive que más personas se unan para
    que el conocimiento aqui depositado se pueda expandir de la mejor manera.
    Let's go started =)

"""""

import math
import time
### NOTE: package renamed from "PSO_CoppeliaSim" to "Libraries".
import Libraries.Bioinspired_Algorithm as PSO_Algorithm
import Libraries.sim as sim
import numpy as np
import math as mat

### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

PUERTO_COPPELIASIM = 19999    # Port opened by the remote API script inside the scene

NUM_ROBOTS = 4                # This variant drives a 4th agent added to the swarm

RADIO_LLEGADA_M = 0.15        # A robot is considered to have reached its waypoint below this distance (m)

### Differential drive geometry (empirical values of the EVA robot) ###
DISTANCIA_ENTRE_RUEDAS = 12.0 # L, distance between the wheels
RADIO_RUEDA = 2.2             # R, wheel radius

VELOCIDAD_MAX = 25            # Upper wheel speed saturation
VELOCIDAD_MIN = -25           # Lower wheel speed saturation
VELOCIDAD_LINEAL_BASE = 5     # Nominal forward speed
VELOCIDAD_LLEGADA = 0.1       # Residual speed kept when the goal is reached and state == 1

OMEGA_MAX = 100               # Above this the PID output is rejected and the previous one is kept
SATURACION_INTEGRAL = 10      # Anti-windup limit of the integral term

### Safety limit: without it a robot blocked by an obstacle hangs the run forever ###
### At 20 Hz (see LIMITAR_FRECUENCIA_LAZO) 300 iterations are 15 s per waypoint.
### The old value of 2000 was sized for the ~1 Hz loop, where it meant 33 minutes.
MAX_ITER_WAYPOINT = 300       # Maximum control iterations spent on a single waypoint

### ------------------------------------------------------------------------ ###
###  Fixed control horizon per waypoint (removes the stop-and-go)             ###
###                                                                           ###
###  0  = original behaviour: EVA() does not return until EVERY robot is      ###
###       inside RADIO_LLEGADA_M, so each robot brakes on arrival and waits    ###
###       for the others. Measured: the robots only cover ~35% of each leg     ###
###       before stopping, which is what makes the motion look jerky.          ###
###                                                                           ###
###  >0 = the control loop runs this many iterations and returns, whether the  ###
###       waypoint was reached or not. The caller then supplies the next       ###
###       target, so the robots chase a moving goal and never reach the        ###
###       braking condition.                                                   ###
### ------------------------------------------------------------------------ ###

ITERACIONES_POR_WAYPOINT = 0

### ------------------------------------------------------------------------ ###
###  Control loop rate                                                        ###
###                                                                           ###
###  With blocking calls the loop ran at ~1 Hz (a single iteration cost about  ###
###  1 s: 87 ms per quaternion read plus 83 ms per velocity command, times     ###
###  four robots). Once those calls are buffered/one-shot the loop would spin  ###
###  at ~1600 Hz and burn through MAX_ITER_WAYPOINT before the robots have     ###
###  physically moved, so it is paced here instead.                            ###
###                                                                           ###
###  Pacing it at DELTA_T_S also makes the PID sampling period real: the       ###
###  controller is discretised with deltaT = 0.05 s, which only holds if the   ###
###  loop actually runs every 0.05 s.                                          ###
### ------------------------------------------------------------------------ ###

LIMITAR_FRECUENCIA_LAZO = True

### ------------------------------------------------------------------------ ###
###  Proportional velocity control                                            ###
###                                                                           ###
###  The linear speed is made proportional to the distance still to cover, so  ###
###  a robot accelerates when it is far from its formation slot and eases off  ###
###  as it converges, instead of running at a fixed speed and braking hard on  ###
###  arrival. This is what the swarm controller already expresses: the         ###
###  bio-inspired step is itself proportional to the formation error.          ###
###                                                                           ###
###  The original code did attempt this, but the branch                        ###
###      if v_linear * error >= v_linear   (i.e. error >= 1 m)                 ###
###  only scaled the speed ABOVE one metre of error, and kept it CONSTANT      ###
###  below it - which is precisely the range the formation works in.           ###
###                                                                           ###
###  Set CONTROL_VELOCIDAD_PROPORCIONAL = False to restore that behaviour.     ###
### ------------------------------------------------------------------------ ###

CONTROL_VELOCIDAD_PROPORCIONAL = True
GANANCIA_VELOCIDAD = 10.0      # linear speed commanded per metre of distance error
VELOCIDAD_CRUCERO_MAX = 10.0   # upper saturation of the proportional command
VELOCIDAD_CRUCERO_MIN = 1.0    # lower bound: keeps the robot creeping instead of stalling


class EVA_robot():
    """"
    This code have a class called EVA_Robot, and within class have five functions. the first function connect_EVA make 
    the conexion with the EVA robot within the coppeliasim simultor; the second function called PID_Controller_phi is 
    the PID controller used in the objective go to goal controller; the third function called Speed_EVA calculate the 
    right speed wheel and the left speed wheel based on the cinematic cofiguration EVA robot; Finally the EVA function
     is the principal EVA controller that receives the position data and send the speed data for the simulator.
    """""

    def __init__(self):

        """
            Initializations global variables
            self.phi        = Global phi angle
            self.v          = Linear speed 
        """""

        self.phi_1 = 0
        self.phi_2 = 0
        self.phi_3 = 0
        self.v_max = VELOCIDAD_MAX
        self.v_min = VELOCIDAD_MIN
        self.v_linear = VELOCIDAD_LINEAL_BASE
        self.posError_1 = []
        self.posError_2 = []
        self.posError_3 = []
        self.posError_4 = []

        ### Last valid quaternion per robot, used while the stream buffer warms up ###

        self.ultimo_quaternion = [[0.0, 0.0, 0.0, 1.0] for _ in range(NUM_ROBOTS)]

    def connect_EVA(self):
        """""
        Function used to communicate with CoppeliaSim

            Arguments :

                EVA (Integer) = Name the robot to use

            Return : 

                clientID (Integer)   = ID of communication
                Motori   (Integer)   = Handle left motor
                Motord   (Integer)   = Handle right motor
                cuerpo   (Integer)   = Handle robot
        """""
        port = PUERTO_COPPELIASIM
        ### Select the EVA robot ###


        Left_Motor_EVA_1 = 'motori_EVA_0'
        Rigth_Motor_EVA_1 = 'motord_EVA_0'
        Chasis_EVA_1 = 'EVA_0'

        Left_Motor_EVA_2 = 'motori_EVA_0#0'
        Rigth_Motor_EVA_2 = 'motord_EVA_0#0'
        Chasis_EVA_2 = 'EVA_0#0'

        Left_Motor_EVA_3 = 'motori_EVA_0#1'
        Rigth_Motor_EVA_3 = 'motord_EVA_0#1'
        Chasis_EVA_3 = 'EVA_0#1'

        Left_Motor_EVA_4 = 'motori_EVA_0#2'
        Rigth_Motor_EVA_4 = 'motord_EVA_0#2'
        Chasis_EVA_4 = 'EVA_0#2'

        ### Make the conexion with the coppeliaSim simulator ###

        sim.simxFinish(-1)
        clientID = sim.simxStart('127.0.0.1', port, True, True, 2000, 5)

        ### Fail fast: without a connection every later read silently returns 0.0 ###

        if clientID == -1:
            raise ConnectionError(
                "No hay conexion con CoppeliaSim en el puerto " + str(port) + ". "
                "Abre CoppeliaSim con la escena Scenario_Factory_add_new_aggent.ttt y pulsa PLAY: "
                "el servidor de la API remota lo arranca un script de la escena y solo escucha "
                "mientras la simulacion esta CORRIENDO.")

        ### Get the EVA robot object and the motors ###

        returnCode, Left_Motor_EVA_1_Object = sim.simxGetObjectHandle(clientID, Left_Motor_EVA_1,
                                                     sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_leftmotor" de v-rep (motor izquierdo)
        returnCode, Rigth_Motor_EVA_1_Object = sim.simxGetObjectHandle(clientID, Rigth_Motor_EVA_1,
                                                     sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_rightMotor" de v - rep(motor derecho)
        returnCode, Robot_EVA_1 = sim.simxGetObjectHandle(clientID, Chasis_EVA_1,
                                                     sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx" de v - rep(Robot Movil)

        returnCode, Left_Motor_EVA_2_Object = sim.simxGetObjectHandle(clientID, Left_Motor_EVA_2,
                                                                      sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_leftmotor" de v-rep (motor izquierdo)
        returnCode, Rigth_Motor_EVA_2_Object = sim.simxGetObjectHandle(clientID, Rigth_Motor_EVA_2,
                                                                       sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_rightMotor" de v - rep(motor derecho)
        returnCode, Robot_EVA_2 = sim.simxGetObjectHandle(clientID, Chasis_EVA_2,
                                                          sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx" de v - rep(Robot Movil)

        returnCode, Left_Motor_EVA_3_Object = sim.simxGetObjectHandle(clientID, Left_Motor_EVA_3,
                                                                      sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_leftmotor" de v-rep (motor izquierdo)
        returnCode, Rigth_Motor_EVA_3_Object = sim.simxGetObjectHandle(clientID, Rigth_Motor_EVA_3,
                                                                       sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_rightMotor" de v - rep(motor derecho)
        returnCode, Robot_EVA_3 = sim.simxGetObjectHandle(clientID, Chasis_EVA_3,
                                                          sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx" de v - rep(Robot Movil)

        returnCode, Left_Motor_EVA_4_Object = sim.simxGetObjectHandle(clientID, Left_Motor_EVA_4,
                                                                      sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_leftmotor" de v-rep (motor izquierdo)
        returnCode, Rigth_Motor_EVA_4_Object = sim.simxGetObjectHandle(clientID, Rigth_Motor_EVA_4,
                                                                       sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx_rightMotor" de v - rep(motor derecho)
        returnCode, Robot_EVA_4 = sim.simxGetObjectHandle(clientID, Chasis_EVA_4,
                                                          sim.simx_opmode_blocking)  # Obteniendo el objeto "Pioneer_p3dx" de v - rep(Robot Movil)

        ### Send the handlers and the ID client ###

        return (clientID, Left_Motor_EVA_1_Object, Rigth_Motor_EVA_1_Object, Robot_EVA_1, Left_Motor_EVA_2_Object,
                Rigth_Motor_EVA_2_Object, Robot_EVA_2, Left_Motor_EVA_3_Object, Rigth_Motor_EVA_3_Object, Robot_EVA_3,
                Left_Motor_EVA_4_Object, Rigth_Motor_EVA_4_Object, Robot_EVA_4)

    def quaternion_to_euler(self, q):
        # Extraer los componentes del cuaternión
        x, y, z, w = q

        # Convertir a ángulos de Euler (en radianes)
        # Roll (X), Pitch (Y), Yaw (Z)
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = math.atan2(t0, t1)

        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = math.asin(t2)

        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = math.atan2(t3, t4)

        return [roll_x, pitch_y, yaw_z]  # Devolver en radianes

    def Position_Robots(self, clientID, Motori_EVA_0, Motord_EVA_0, cuerpo_EVA_0, Motori_EVA_1, Motord_EVA_1, cuerpo_EVA_1, Motori_EVA_2, Motord_EVA_2, cuerpo_EVA_2, Motori_EVA_3, Motord_EVA_3, cuerpo_EVA_3, sel_robot=0, robot=0,):

        x_position_robot = []
        y_position_robot = []

        #(clientID, Motori_EVA_0, Motord_EVA_0, cuerpo_EVA_0, Motori_EVA_1, Motord_EVA_1, cuerpo_EVA_1,
        #Motori_EVA_2, Motord_EVA_2, cuerpo_EVA_2) = self.connect_EVA()

        for i, (robot, motorE, motorD) in enumerate(
                zip([cuerpo_EVA_0, cuerpo_EVA_3, cuerpo_EVA_1, cuerpo_EVA_2], [Motori_EVA_0, Motori_EVA_3, Motori_EVA_1, Motori_EVA_2],
                    [Motord_EVA_0, Motord_EVA_3, Motord_EVA_1, Motord_EVA_2])):
            s, positiona = sim.simxGetObjectPosition(clientID, robot, -1, sim.simx_opmode_streaming)
            sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)
            sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
            s, positiona = sim.simxGetObjectPosition(clientID, robot, -1, sim.simx_opmode_streaming)
            x_position_robot.append(round(positiona[0], 4))
            y_position_robot.append(round(positiona[1], 4))

        if sel_robot == 1:
            x_position_robot_send = x_position_robot[robot]
            y_position_robot_send = y_position_robot[robot]
        else:
            x_position_robot_send = x_position_robot
            y_position_robot_send = y_position_robot

        return x_position_robot_send, y_position_robot_send


    def PID_Controller_orientation(self,kp, ki, kd, deltaT, error, interror, fant, Integral_part):
        """""
        PID_Controller_phi fucntion is the PID controller used in the objective angle controller

            Arguments :

                error           (Float) = Error of orientation
                interror        (Float) = Integral error
                fant            (Float) = value F previous used in the PID
                Integral_part   (Float) = Integral part

            Return : 

                PID             (Float) = PID value
                f               (Float) = current f value
                interror        (Float) = Integral error
                Integral_part   (Float) = Integral part
        """""

        ### Init PID constants ###

        Integral_saturation = SATURACION_INTEGRAL

        ### Get the filter PID value used on the derivative part ###

        raizes = np.roots([kd, kp, ki])
        absoluto = abs(raizes)
        mayor = max(absoluto)
        Filter_e = 1 / (mayor * 10)
        unomenosalfaana = mat.exp(-(deltaT / Filter_e))
        alfaana = 1 - unomenosalfaana
        interror = interror + error
        f = unomenosalfaana * fant + alfaana * error

        ### Calculate the derivative error ###

        if fant == 0:
            deerror = (f / deltaT)
        else:
            deerror = (float((f - fant) / (deltaT)))

        ### Calculate the integral part ###

        if Integral_part > Integral_saturation:
            Integral_part = Integral_saturation
        elif Integral_part < -Integral_saturation:
            Integral_part = -Integral_saturation
        else:
            Integral_part = ki * interror * deltaT

        ### PID equation ###

        PID = kp * error + Integral_part + deerror * kd

        ### Send the PID values ###

        return PID, f, interror, Integral_part


    def Speed_EVA_gol_to_goal(self, U, omega, lock_stop_simulation, state):
        """""
        PID_Controller_phi fucntion is the PID controller used in the objective go to goal controller

            Arguments :

                U                       (Float) = Linear speed
                omega                   (Float) = Angular speed
                error_distance_relative (Float) = Distance error between the robot and the next point
                error_distance_global   (Float) = Distance error between the robot and the end point
                state                           = 0 for swarm 1 for path planning

            Return : 

                vl  = Left Value
                vd  = Rigth Value
                a   = value to end simulation with coppeliaSim
        """""

        ### Calculate the right and left speed ###

        # based on the GT course#
        L = DISTANCIA_ENTRE_RUEDAS  # Distance between the wheels
        R = RADIO_RUEDA  # Wheel radio

        vd = ((2 * U + omega * L) / (2 * R))
        vl = ((2 * U - omega * L) / (2 * R))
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

        if lock_stop_simulation == 1: # and error_phi <= 0.2:
            a = 0
            if state == 1:
                vl = VELOCIDAD_LLEGADA
                vd = VELOCIDAD_LLEGADA
            else:
                pass

        ### Return values ###

        return vl, vd, a

    def EVA(self, x, deltaT, End_position, clientID, Motori_EVA_0, Motord_EVA_0, cuerpo_EVA_0, Motori_EVA_1, Motord_EVA_1, cuerpo_EVA_1, Motori_EVA_2, Motord_EVA_2, cuerpo_EVA_2, Motori_EVA_3, Motord_EVA_3, cuerpo_EVA_3, state, iteration, past_angles_phid, past_angles_phi):
        """""
        PID_Controller_phi fucntion is the PID controller used in the objective go to goal controller

            Arguments :

                x               (Float) = The next point (X and Y axis)
                End_position    (Float) = The end point (X and Y axis)
                EVA_Number      (Float) = Number of the EVA robot

            Return : 

                none
        """""
        kpi, kii, kdi = x[0], x[1], x[2]
        phid = [1, 1, 1, 1]
        ### Get the handler and the EVA ID ###

        ### Init configurations variables ###

        condition_go_to_goal = 1
        condition_phi = 1
        if iteration > 0:
            angulo_anterior_phid = past_angles_phid
            angulo_anterior_phi = past_angles_phi
        else:
            angulo_anterior_phid = [0, 0, 0, 0]
            angulo_anterior_phi = [0, 0, 0, 0]

        ### Init the principal values ###

        Number_Iterations = 0
        Time_Sample = []
        interror_phi = [0, 0, 0, 0]
        Integral_part_phi = [0, 0, 0, 0]
        fant_phi = [0, 0, 0, 0]
        error_distance = [0, 0, 0, 0]
        omega_ant = [0, 0, 0, 0]
        lock_stop_simulation = [0, 0, 0, 0]
        controller_Linear = [0, 0, 0, 0]
        vl, vd, a_flag = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]

        ### Begin the communication with coppeliaSim simulator ###

        if (sim.simxGetConnectionId(clientID) != -1):

            ### While condition of simulation is active ###

            while (condition_go_to_goal == 1):

                t_inicio_iteracion = time.time()

                #### Get the position robot ####
                if Number_Iterations <= 1:
                    for i, (robot, motorE, motorD) in enumerate(
                            zip([cuerpo_EVA_0, cuerpo_EVA_3, cuerpo_EVA_1, cuerpo_EVA_2], [Motori_EVA_0,Motori_EVA_3, Motori_EVA_1, Motori_EVA_2],
                                [Motord_EVA_0, Motord_EVA_3, Motord_EVA_1, Motord_EVA_2])):
                        ### Warm-up of BOTH streams. Reading the quaternion in blocking
                        ### mode costs ~87 ms per robot and per iteration; buffered
                        ### streaming costs ~0 ms once it has been primed here.

                        s, _ = sim.simxGetObjectPosition(clientID, robot, -1, sim.simx_opmode_streaming)
                        s, _ = sim.simxGetObjectQuaternion(clientID, robot, -1, sim.simx_opmode_streaming)
                        sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_oneshot)
                        sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_oneshot)

                else:
                    for i, (robot, motorE, motorD) in enumerate(
                            zip([cuerpo_EVA_0, cuerpo_EVA_3, cuerpo_EVA_1, cuerpo_EVA_2],
                                [Motori_EVA_0, Motori_EVA_3, Motori_EVA_1, Motori_EVA_2],
                                [Motord_EVA_0, Motord_EVA_3, Motord_EVA_1, Motord_EVA_2])):
                        s, positiona = sim.simxGetObjectPosition(clientID, robot, -1, sim.simx_opmode_streaming)
                        ### Buffered read (~0 ms) instead of blocking (~87 ms). While the
                        ### buffer is not ready yet the last valid orientation is reused.

                        ret, quaternion = sim.simxGetObjectQuaternion(clientID, robot, -1, sim.simx_opmode_buffer)

                        if ret == 0:
                            self.ultimo_quaternion[i] = quaternion
                        else:
                            quaternion = self.ultimo_quaternion[i]

                        orientation = self.quaternion_to_euler(quaternion)

                        phi_robot = orientation[2]
                        setattr(self, f'phi_{i + 1}', phi_robot + math.pi)

                        error_distance[i] = math.sqrt((End_position[i][1] - positiona[1]) ** 2 + (End_position[i][0] - positiona[0]) ** 2)

                        if error_distance[i] >= RADIO_LLEGADA_M:
                            phid[i] = math.atan2(End_position[i][1] - positiona[1], End_position[i][0] - positiona[0])
                            if CONTROL_VELOCIDAD_PROPORCIONAL:

                                ### Speed proportional to the remaining distance,
                                ### saturated so it neither runs away nor stalls.

                                velocidad = GANANCIA_VELOCIDAD * error_distance[i]
                                velocidad = min(velocidad, VELOCIDAD_CRUCERO_MAX)
                                velocidad = max(velocidad, VELOCIDAD_CRUCERO_MIN)
                                controller_Linear[i] = velocidad

                            elif i < 2:
                                if self.v_linear * error_distance[i] >= self.v_linear:
                                    controller_Linear[i] = self.v_linear * error_distance[i]
                                else:
                                    controller_Linear[i] = self.v_linear
                            else:
                                controller_Linear[i] = self.v_linear
                            lock_stop_simulation[i] = 0
                        else:
                            # condition_go_to_goal = 0
                            # phid[i] = 0
                            # controller_Linear[i] = 0
                            lock_stop_simulation[i] = 1

                        diferencia_phid = phid[i] - angulo_anterior_phid[i]
                        diferencia_phi = getattr(self, f'phi_{i + 1}') - angulo_anterior_phi[i]

                        if diferencia_phid >= math.pi:
                            phid[i] -= 2 * math.pi
                        elif diferencia_phid < -math.pi:
                            phid[i] += 2 * math.pi

                        if diferencia_phi >= math.pi:
                            setattr(self, f'phi_{i + 1}', getattr(self, f'phi_{i + 1}') - 2 * math.pi)
                        elif diferencia_phi < -math.pi:
                            setattr(self, f'phi_{i + 1}', getattr(self, f'phi_{i + 1}') + 2 * math.pi)

                        angulo_anterior_phid[i] = phid[i]
                        angulo_anterior_phi[i] = getattr(self, f'phi_{i + 1}')

                        # print(self.phi_1)
                        # print(phid[0] - self.phi_1)
                        # print(phi_robot)
                        omega, fant_phi[i], interror_phi[i], Integral_part_phi[i] = self.PID_Controller_orientation(kpi, kii, kdi, deltaT, (phid[i] - getattr(self, f'phi_{i + 1}')), interror_phi[i], fant_phi[i], Integral_part_phi[i])

                        if omega >= OMEGA_MAX or omega <= -OMEGA_MAX:
                            omega = omega_ant[i]
                        else:
                            omega_ant[i] = omega

                        getattr(self, f'posError_{i + 1}').append(error_distance[i])

                        vl[i], vd[i], a_flag[i] = self.Speed_EVA_gol_to_goal(controller_Linear[i], omega, lock_stop_simulation[i], state)

                        ### One-shot (~0 ms) instead of blocking (~83 ms per call). The
                        ### command still reaches the simulator, it is simply not
                        ### acknowledged, which is the usual mode for actuators.

                        sim.simxSetJointTargetVelocity(clientID, motorE, vl[i], sim.simx_opmode_oneshot)
                        sim.simxSetJointTargetVelocity(clientID, motorD, vd[i], sim.simx_opmode_oneshot)

                    if all(flag == 0 for flag in a_flag):
                        condition_go_to_goal = 0

                ### Pace the loop so one iteration lasts deltaT seconds ###

                if LIMITAR_FRECUENCIA_LAZO:
                    transcurrido = time.time() - t_inicio_iteracion
                    if transcurrido < deltaT:
                        time.sleep(deltaT - transcurrido)

                Number_Iterations = Number_Iterations + 1
                Time_Sample.append(Number_Iterations * deltaT)
                # print(Number_Iterations)

                ### Safety limit: a robot blocked by an obstacle never reaches its goal   ###
                ### and would keep this loop (and the whole run) spinning forever.        ###

                ### Fixed control horizon: return without braking so the caller can
                ### hand over the next waypoint while the robots are still rolling.

                if ITERACIONES_POR_WAYPOINT > 0 and Number_Iterations >= ITERACIONES_POR_WAYPOINT:
                    break

                if Number_Iterations > MAX_ITER_WAYPOINT:
                    distancias = ", ".join(f"robot {j + 1}: {e:.3f} m" for j, e in enumerate(error_distance))
                    print(f"AVISO: waypoint no alcanzado tras {MAX_ITER_WAYPOINT} iteraciones de control. "
                          f"Se continua con el siguiente punto. "
                          f"Distancia restante -> {distancias} "
                          f"(umbral de llegada = {RADIO_LLEGADA_M} m)", flush=True)

                    ### Stop the wheels before leaving, otherwise the robots keep moving ###

                    for motorE, motorD in zip([Motori_EVA_0, Motori_EVA_1, Motori_EVA_2, Motori_EVA_3],
                                              [Motord_EVA_0, Motord_EVA_1, Motord_EVA_2, Motord_EVA_3]):
                        sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
                        sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)

                    break

            # print('final')
        return angulo_anterior_phid, angulo_anterior_phi


if __name__ == "__main__":

    ctf = EVA_robot()
    ideal_phi = 0
    deltaT = 0.05
    (clientID, Motori_EVA_0, Motord_EVA_0, cuerpo_EVA_0, Motori_EVA_1, Motord_EVA_1, cuerpo_EVA_1,
     Motori_EVA_2, Motord_EVA_2, cuerpo_EVA_2, Motori_EVA_3, Motord_EVA_3, cuerpo_EVA_3) = ctf.connect_EVA()
    """""
    for Number_delta in range(3):

        xideal, yideal = ctf.Plot_plath_planing(x_init, y_init, x_end, y_end)

        for path in range(len(xideal)):
            x = [xideal[path], yideal[path]]
            End_position = [xideal[-1], yideal[-1]]
            ctf.EVA(x, End_position, EVA)
    """""
    kp = 0.8784
    ki = 0.0144
    kd = 0.0059
    x = [kp, ki, kd]
    x_ideal = [[0.5, 1.5, 2.5], [0, 1, 2], [-0.5, 0.5, 1.5], [-1, 0, 1], [-1.5, -0.5, 0.5]]
    y_ideal = [[1, 1, 1], [1.2, 1.2, 1.2], [0.8, 0.8, 0.8], [1.2, 1.2, 1.2], [0.8, 0.8, 0.8]]
    phid_ant = []
    phi_ant = []
    iteration = 0

    for pos in range(len(x_ideal)):
        End_position = [[x_ideal[pos][0], y_ideal[pos][0]], [x_ideal[pos][1], y_ideal[pos][1]], [x_ideal[pos][2], y_ideal[pos][2]]]
        phid_ant, phi_ant = ctf.EVA(x, deltaT, End_position, clientID, Motori_EVA_0, Motord_EVA_0, cuerpo_EVA_0, Motori_EVA_1, Motord_EVA_1, cuerpo_EVA_1, Motori_EVA_2, Motord_EVA_2, cuerpo_EVA_2, Motori_EVA_3, Motord_EVA_3, cuerpo_EVA_3, 1, iteration, phid_ant, phi_ant)
        iteration = iteration + 1

