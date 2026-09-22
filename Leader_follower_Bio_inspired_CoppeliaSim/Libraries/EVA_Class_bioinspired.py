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
import os
import time
import Libraries.Bioinspired_Algorithm as PSO_Algorithm
import Libraries.sim as sim
import Libraries.Registro_Corrida as Registro_Corrida
import Libraries.ruido_sensores as ruido_sensores
import numpy as np
import math as mat

### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

PUERTO_COPPELIASIM = 19999    # Port opened by the remote API script inside the scene

NUM_ROBOTS = int(os.environ.get("SWARM_NUM_ROBOTS", "3"))  # Robots driven by this controller

RADIO_LLEGADA_M = 0.15        # A robot is considered to have reached its waypoint below this distance (m)

### Differential drive geometry (empirical values of the EVA robot) ###
DISTANCIA_ENTRE_RUEDAS = 12.0 # L, distance between the wheels
RADIO_RUEDA = 2.2             # R, wheel radius

VELOCIDAD_MAX = 25            # Upper wheel speed saturation
VELOCIDAD_MIN = -25           # Lower wheel speed saturation
VELOCIDAD_LINEAL_BASE = 5     # Nominal forward speed
VELOCIDAD_LLEGADA = 0.1       # Residual speed kept when the goal is reached and state == 1

OMEGA_MAX = 100               # Symmetric clamp of the PID output (the wheel saturation binds first)
SATURACION_INTEGRAL = 10      # Anti-windup limit of the integral term

### Heading error fed to the PID, wrapped to (-pi, pi] at every iteration.
###
### The desired heading (atan2, in (-pi, pi]) and the measured one (chassis yaw +
### pi, in (0, 2pi]) used to be unwrapped separately, each with a single 2 pi
### correction against its own previous value, and those previous values were
### carried from one call to the next for the whole run. Once a robot had turned
### more than once in the same sense, the correction landed on the wrong branch
### and their difference jumped by 2 pi while the robot was already on course:
### the PID answered with omega = -5.5 and wheel speeds of +17 and -13, a spin in
### place (pruebas_offline/probar_error_rumbo.py reproduces it). The output
### saturation was not what stopped it: OMEGA_MAX is never reached with these
### gains, and holding the previous output above it only prolonged a spin.
###
### False restores the previous unwrapping, only to reproduce runs measured
### before the fix.

ERROR_RUMBO_ENVUELTO = True

### Safety limit: without it a robot blocked by an obstacle hangs the run forever.
### At 20 Hz (see LIMITAR_FRECUENCIA_LAZO) 300 iterations are 15 s per waypoint;
### the old value of 2000 was sized for the ~1 Hz loop, where it meant 33 minutes.
MAX_ITER_WAYPOINT = 300       # Maximum control iterations spent on a single waypoint

### ------------------------------------------------------------------------ ###
###  Control loop rate                                                        ###
###                                                                           ###
###  Measured: a blocking quaternion read costs ~87 ms and a blocking velocity ###
###  command ~83 ms, so with three robots one iteration took about a second.   ###
###  Reading buffered and commanding one-shot drops that to ~0 ms, and the     ###
###  loop is then paced here so that deltaT = 0.05 s is physically real.       ###
### ------------------------------------------------------------------------ ###

LIMITAR_FRECUENCIA_LAZO = True

### ------------------------------------------------------------------------ ###
###  Reactive avoidance while driving to a point                              ###
###                                                                           ###
###  Routes are planned against the map, and every robot used to drive       ###
###  straight at its next point whatever stood in between: at the start of   ###
###  stage 3 of factory_1 a follower going to its n-gon slot ran into the     ###
###  leader. When EVA receives the obstacles of the scene, the heading toward ###
###  the point is bent around anything that comes within INFLUENCIA_EVASION_M ###
###  of the robot body, the other robots at their measured positions         ###
###  included, and the robot slows down while it goes around.                ###
###                                                                           ###
###  Tuned offline on nine cases of factory_1: the follower that hit the      ###
###  leader in stage 3, a robot standing on the straight line, a machine      ###
###  between a robot and its goal, parking 0.30 m from a neighbour, two and   ###
###  three robots crossing while all of them move, and the inspection of      ###
###  stage 1. Driving straight, six of the first seven ended in contact, with ###
###  up to 0.22 m of overlap. With these values all nine arrive and no robot  ###
###  comes closer than 0.099 m to an obstacle or to another robot.            ###
### ------------------------------------------------------------------------ ###

RADIO_ROBOT_EVA_M = 0.11             # Disc circumscribing the 0.081 x 0.204 m platform
INFLUENCIA_EVASION_M = 0.30          # Clearance below which an obstacle bends the heading
GANANCIA_EVASION = 3.0               # Weight of the detour at zero clearance, relative to the goal
PESO_REPULSION_EVASION = 0.5         # Share of the detour pointing straight away; the rest goes around
FACTOR_VELOCIDAD_MIN_EVASION = 0.30  # Fraction of the speed kept when touching an obstacle

### Inside this clearance the part of the motion that points into an obstacle is
### removed outright. The weighted push alone let a robot squeezed between a
### neighbour and a machine be pushed into the machine.

MARGEN_DURO_EVASION_M = 0.10

### Teammates during the formation phase.
###
### With the targets anchored on the commanded step of the neighbours ahead
### (Swarm_controller_coppeliasim.OBJETIVOS_EN_PASO_ORDENADO) neighbours travel
### 0.30 m apart, which leaves 0.08 m between two EVA bodies: inside both the
### influence distance and the hard margin above. Replayed offline
### (pruebas_offline/probar_cadena_con_evasion.py), a follower could not even end
### a step 0.30 m behind a neighbour that had already stopped, since the hard
### margin keeps it 0.32 m away, and 39 of 40 steps ran out of iterations.
###
### In the formation phase a teammate therefore counts with a narrower influence
### and hard margin, still clear of contact (0.219 m). The regrouping and the
### inspection keep the values above, which the nine tuned cases were checked with
### (pruebas_offline/verificar_evasion_libreria.py gives the same result as before).
###
### Replayed offline over 40 steps, formation error / iterations per step / steps
### out of iterations / closest approach with the leader stuck for 10 steps:
###   previous distances   Line_x 0.018 m / 280 / 36 / 0.291 m
###   0.15 m and 0.05 m    Line_x 0.002 m /  96 /  0 / 0.260 m, n-gon 0.002 m
### Crossing at right angles the two robots now pass 0.272 m apart, centre to
### centre, instead of 0.331 m.
###
### A further rule, for a teammate driving away in the same sense towards a set
### point it has not reached, cut the steps to 85 iterations but raised the n-gon
### error to 0.015 m and lowered the closest approach with a stuck leader to
### 0.248 m. It is kept switched off.

INFLUENCIA_COMPANERO_FORMACION_M = 0.15
MARGEN_DURO_COMPANERO_FORMACION_M = 0.05

EVITAR_COMPANERO_EN_MARCHA_SOLO_AL_CONTACTO = False
COS_MISMO_SENTIDO = 0.7                  # directions within about 45 degrees
INFLUENCIA_COMPANERO_EN_MARCHA_M = 0.10
MARGEN_DURO_COMPANERO_EN_MARCHA_M = 0.03


### Scene names of the robots in chain order, leader last. The closed campaigns ###
### use three robots in their natural order. SWARM_ORDEN_ROBOTS reorders them,  ###
### which the adaptability experiments need: the fourth robot, EVA_0#2, joins   ###
### as the tail of the chain and must not take the leader's place by its name. ###


def nombres_de_robots(n=None):
    """"
    Names of the robots in chain order, leader last.

    Arguments:

        n (Integer) = number of robots, NUM_ROBOTS by default

    Return:

        (List String) = scene name of every robot body
    """""
    n = NUM_ROBOTS if n is None else n
    orden = os.environ.get("SWARM_ORDEN_ROBOTS", "").strip()

    if orden:
        nombres = [v.strip() for v in orden.split(",") if v.strip()]
        if len(nombres) != n:
            raise ValueError("SWARM_ORDEN_ROBOTS lists %d robots but there are %d"
                             % (len(nombres), n))
        return nombres

    return ["EVA_0"] + ["EVA_0#%d" % i for i in range(n - 1)]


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

        self.v_max = VELOCIDAD_MAX
        self.v_min = VELOCIDAD_MIN
        self.v_linear = VELOCIDAD_LINEAL_BASE

        ### Last valid quaternion per robot. The orientation is read buffered, and
        ### a buffered read can legitimately return "no value yet" on the first
        ### calls; reusing the last good reading avoids feeding garbage to the PID.

        self.ultimo_quaternion = [[0.0, 0.0, 0.0, 1.0] for _ in range(NUM_ROBOTS)]

        ### Side each robot is going around each obstacle on, kept while the
        ### obstacle stays close. Choosing it again every iteration lets a robot
        ### facing an obstacle head-on flip between the two sides and stall.

        self.lado_evasion = [{} for _ in range(NUM_ROBOTS)]

        ### Heading (phi_1 .. phi_N) and distance history of every robot ###

        self.asegurar_robots(NUM_ROBOTS)

    def asegurar_robots(self, n):
        """"
        Per-robot state for n robots. Entries that already exist are kept, so a
        call with the same n changes nothing.

        Arguments:

            n (Integer) = number of robots driven

        Return:

            none
        """""
        for i in range(1, n + 1):
            if not hasattr(self, "phi_%d" % i):
                setattr(self, "phi_%d" % i, 0)
            if not hasattr(self, "posError_%d" % i):
                setattr(self, "posError_%d" % i, [])

        while len(self.ultimo_quaternion) < n:
            self.ultimo_quaternion.append([0.0, 0.0, 0.0, 1.0])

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


        nombres = nombres_de_robots()

        ### Make the conexion with the coppeliaSim simulator ###

        sim.simxFinish(-1)
        clientID = sim.simxStart('127.0.0.1', port, True, True, 2000, 5)

        ### Fail fast: without a connection every later read silently returns 0.0 ###

        if clientID == -1:
            raise ConnectionError(
                f"No connection with CoppeliaSim on port {port}.\n"
                f"  - Open CoppeliaSim with the corresponding scene.\n"
                f"  - Press PLAY: the remote API server is started by a script\n"
                f"    of the scene and only listens while the simulation is RUNNING.\n"
                f"  - Check that port {port} is not taken by another process.")

        ### Get the EVA robot object and the motors (validating every handle) ###

        ### Left motor, right motor and body of every robot, in chain order ###

        nombres_objetos = [objeto for nombre in nombres
                           for objeto in ("motori_" + nombre, "motord_" + nombre, nombre)]

        handles = []
        objetos_no_encontrados = []

        for nombre in nombres_objetos:

            returnCode, handle = sim.simxGetObjectHandle(clientID, nombre, sim.simx_opmode_blocking)

            ### A returnCode != 0 or a null handle means the object is not in the scene ###

            if returnCode != 0 or handle == 0:
                objetos_no_encontrados.append(f"{nombre} (rc={returnCode}, handle={handle})")

            handles.append(handle)

        if objetos_no_encontrados:
            raise ValueError(
                "The scene loaded in CoppeliaSim does not contain these objects:\n  - "
                + "\n  - ".join(objetos_no_encontrados)
                + "\nCheck that the loaded scene is the right one and that the names match.")

        ### One (left motor, right motor, body) handle triple per robot ###

        robots = [tuple(handles[3 * i:3 * i + 3]) for i in range(len(nombres))]

        ### Send the handlers and the ID client ###

        return clientID, robots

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

    def Position_Robots(self, clientID, robots, sel_robot=0, robot=0,):

        x_position_robot = []
        y_position_robot = []

        ### True poses, kept aside for the metrics. What this method returns is
        ### what the system believes it measured, which under SWARM_RUIDO is not
        ### the same thing (see Libraries/ruido_sensores.py).

        x_reales = []
        y_reales = []

        for i, (motorE, motorD, cuerpo) in enumerate(robots):

            s, positiona = sim.simxGetObjectPosition(clientID, cuerpo, -1, sim.simx_opmode_streaming)
            sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)
            sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
            s, positiona = sim.simxGetObjectPosition(clientID, cuerpo, -1, sim.simx_opmode_streaming)

            x_real = round(positiona[0], 4)
            y_real = round(positiona[1], 4)

            x_reales.append(x_real)
            y_reales.append(y_real)

            x_medida, y_medida = ruido_sensores.posicion(x_real, y_real)

            x_position_robot.append(round(x_medida, 4))
            y_position_robot.append(round(y_medida, 4))

        self.ultimas_posiciones_reales = (x_reales, y_reales)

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
        ###
        ### Clamped on the value just computed. The check used to look at the
        ### previous value, so a saturated term was recomputed unclamped on the
        ### next iteration and the accumulated error kept growing underneath.

        if ERROR_RUMBO_ENVUELTO:

            Integral_part = ki * interror * deltaT

            if abs(Integral_part) > Integral_saturation:
                Integral_part = math.copysign(Integral_saturation, Integral_part)
                interror = interror - error

        elif Integral_part > Integral_saturation:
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

    def meta_fuera_de_obstaculos(self, gx, gy, rectangulos):
        """""
        Goal moved out of the hard margin of every scene object it falls within.

        It is pushed along the outward normal of the nearest point of the object,
        or out through the nearest face when it lies inside, to a distance of
        RADIO_ROBOT_EVA_M + MARGEN_DURO_EVASION_M. Robots are not considered: a
        slot next to a neighbour is meant to be close.

            Arguments :

                gx, gy      (Float)      = goal
                rectangulos (List Tuple) = obstacles as (x0, x1, y0, y1)

            Return :

                (Float, Float) = the goal, moved where needed
        """""

        necesaria = RADIO_ROBOT_EVA_M + MARGEN_DURO_EVASION_M + 0.01

        for x0, x1, y0, y1 in rectangulos:

            qx, qy = min(max(gx, x0), x1), min(max(gy, y0), y1)
            d = math.hypot(gx - qx, gy - qy)

            if d >= necesaria:
                continue

            if d > 1e-9:
                gx = qx + (gx - qx) / d * necesaria
                gy = qy + (gy - qy) / d * necesaria
            else:
                salidas = [(gx - x0, (x0 - necesaria, gy)), (x1 - gx, (x1 + necesaria, gy)),
                           (gy - y0, (gx, y0 - necesaria)), (y1 - gy, (gx, y1 + necesaria))]
                gx, gy = min(salidas)[1]

        return gx, gy

    def lado_mas_corto(self, rect, px, py, qx, qy, rx, ry, gx, gy, ux, uy):
        """""
        Side to go around a scene object on: toward the end of the face that leads
        to the goal by the shorter way.

        Choosing the side already pointing toward the goal fails when the goal lies
        behind the object: both sides are then almost equally 'toward', and the one
        picked can run the whole length of the face. In rep100 EVA_0#0 slid 0.5 m
        down the left face of the block, away from the corner 0.18 m above it that
        led to its goal. Along a face the two ends are compared by the length of
        robot -> end -> goal. Off a corner either way round is short, and the side
        toward the goal is kept.

            Arguments :

                rect           (Tuple) = the object, (x0, x1, y0, y1)
                px, py         (Float) = robot
                qx, qy         (Float) = nearest point of the object to the robot
                rx, ry         (Float) = unit vector from that point to the robot
                gx, gy         (Float) = goal
                ux, uy         (Float) = unit vector from the robot to the goal

            Return :

                (Float) = +1 or -1, the sign applied to the tangent (-ry, rx)
        """""

        x0, x1, y0, y1 = rect
        eps = 1e-9

        if (abs(qx - x0) < eps or abs(qx - x1) < eps) and y0 + eps < qy < y1 - eps:
            extremos = [(qx, y0), (qx, y1)]
        elif (abs(qy - y0) < eps or abs(qy - y1) < eps) and x0 + eps < qx < x1 - eps:
            extremos = [(x0, qy), (x1, qy)]
        else:
            return 1.0 if (-ry * ux + rx * uy) >= 0.0 else -1.0

        mejor = min(extremos, key=lambda e: math.hypot(e[0] - px, e[1] - py) + math.hypot(gx - e[0], gy - e[1]))

        return 1.0 if (-ry) * (mejor[0] - qx) + rx * (mejor[1] - qy) >= 0.0 else -1.0

    def rumbo_con_evasion(self, i, posiciones, objetivo, rectangulos, rumbo_actual=None, metas_robots=None,
                          en_formacion=False, detenidos=None):
        """""
        Heading toward a point, bent around the obstacles that stand in the way.

        Every obstacle closer to the robot body than INFLUENCIA_EVASION_M adds a
        push with two parts: one straight away from it, and one along it. The
        push grows with the square of how far inside that distance the robot is,
        so at the edge it barely matters and at contact it dominates: facing an
        obstacle head-on, the goal direction and the push away cancel and what is
        left goes around.

        The side it goes around on is chosen once and kept while the obstacle
        stays close; choosing it again every iteration lets a robot facing an
        obstacle head-on flip between the two sides and stall. Around a scene
        object it is the side already pointing toward the goal. Around another
        robot it is always the same rotational sense: when two moving robots each
        chose from their own goal they could pick opposite sides and keep stepping
        into each other, which offline left two robots crossing at an angle
        overlapping by 0.08 m and three crossing robots by 0.20 m.

        Inside MARGEN_DURO_EVASION_M the part of the motion pointing into an
        obstacle is removed outright. The speed drops only for obstacles ahead,
        within 60 degrees of the goal direction, and near one of those it is also
        scaled by the cosine of the heading error, so a robot that has not yet
        turned onto the avoidance heading does not keep driving into what it is
        avoiding.

        Obstacles are the other robots, at their measured positions, and the
        nearest point of every rectangle of the scene. For the push two kinds are
        ignored: those behind the robot, and those farther away than the goal, so
        that a robot can still park at a slot next to a neighbour or a machine.

            Arguments :

                i            (Integer)    = robot being driven
                posiciones   (List)       = measured [x, y, ...] of every robot
                objetivo     (List Float) = point the robot is driving to
                rectangulos  (List Tuple) = obstacles as (x0, x1, y0, y1)
                rumbo_actual (Float)      = heading the robot has now, in radians;
                                            None skips the cosine scaling
                metas_robots (List)       = set point of every robot in this call;
                                            None treats every teammate as a still
                                            obstacle (see COS_MISMO_SENTIDO)
                en_formacion (Bool)       = teammates with the formation-phase
                                            distances (INFLUENCIA_COMPANERO_FORMACION_M)
                detenidos    (List Integer) = robots that are not being driven. They
                                            hold no slot and do not move out of the
                                            way, so they are avoided with the
                                            distances of a scene object.

            Return :

                phid   (Float) = heading to follow, in radians
                factor (Float) = fraction of the linear speed to keep
        """""

        px, py = posiciones[i][0], posiciones[i][1]

        ### A goal on or next to a scene object cannot be reached with the hard
        ### margin in place, and heading for it only pins the robot to the face.
        ### The formation controller does produce such goals: in rep100 it sent
        ### EVA_0#0 to (1.01, 4.07), inside the block. The goal is first moved out
        ### to the edge of the margin.

        gx, gy = self.meta_fuera_de_obstaculos(objetivo[0], objetivo[1], rectangulos)

        distancia_objetivo = math.hypot(gx - px, gy - py)

        if distancia_objetivo < 1e-6:
            return (rumbo_actual if rumbo_actual is not None else 0.0), 0.0

        ux = (gx - px) / distancia_objetivo
        uy = (gy - py) / distancia_objetivo

        obstaculos = []

        parados = set(detenidos or ())

        for j, q in enumerate(posiciones):

            if j == i:
                continue

            if j in parados:
                influencia, margen = INFLUENCIA_EVASION_M, MARGEN_DURO_EVASION_M
            elif en_formacion:
                influencia, margen = INFLUENCIA_COMPANERO_FORMACION_M, MARGEN_DURO_COMPANERO_FORMACION_M
            else:
                influencia, margen = INFLUENCIA_EVASION_M, MARGEN_DURO_EVASION_M

            if (en_formacion and EVITAR_COMPANERO_EN_MARCHA_SOLO_AL_CONTACTO
                    and metas_robots is not None and j < len(metas_robots)):

                mx = metas_robots[j][0] - q[0]
                my = metas_robots[j][1] - q[1]
                dm = math.hypot(mx, my)

                if dm > RADIO_LLEGADA_M and (mx * ux + my * uy) / dm > COS_MISMO_SENTIDO:
                    influencia = INFLUENCIA_COMPANERO_EN_MARCHA_M
                    margen = MARGEN_DURO_COMPANERO_EN_MARCHA_M

            obstaculos.append((("robot", j), q[0], q[1], 2.0 * RADIO_ROBOT_EVA_M, None, influencia, margen))

        for k, rect in enumerate(rectangulos):
            x0, x1, y0, y1 = rect
            obstaculos.append((("objeto", k), min(max(px, x0), x1), min(max(py, y0), y1),
                               RADIO_ROBOT_EVA_M, rect, INFLUENCIA_EVASION_M, MARGEN_DURO_EVASION_M))

        vx, vy = ux, uy

        ### Smallest clearance ahead, as a fraction of the influence distance of the
        ### obstacle it belongs to, which differs for a teammate on the move ###

        proporcion_minima = 1.0
        demasiado_cerca = []

        for clave, qx, qy, contacto, rect, influencia, margen in obstaculos:

            d = math.hypot(px - qx, py - qy)
            holgura = d - contacto

            if d > 1e-9 and holgura < margen:
                demasiado_cerca.append(((px - qx) / d, (py - qy) / d))

            if holgura >= influencia or d < 1e-9 or d > distancia_objetivo:
                self.lado_evasion[i].pop(clave, None)
                continue

            ### Unit vector from the obstacle to the robot ###

            rx, ry = (px - qx) / d, (py - qy) / d

            ### Behind the robot: it is already moving away from it ###

            if rx * ux + ry * uy > 0.3:
                self.lado_evasion[i].pop(clave, None)
                continue

            lado = self.lado_evasion[i].get(clave)

            if lado is None:
                if clave[0] == "robot":
                    lado = 1.0
                else:
                    lado = self.lado_mas_corto(rect, px, py, qx, qy, rx, ry, gx, gy, ux, uy)
                self.lado_evasion[i][clave] = lado

            peso = GANANCIA_EVASION * min(1.5, (influencia - holgura) / influencia) ** 2

            vx += peso * (PESO_REPULSION_EVASION * rx - lado * ry)
            vy += peso * (PESO_REPULSION_EVASION * ry + lado * rx)

            ### Only what lies ahead, within 60 degrees of the goal direction,
            ### slows the robot down: a wall running alongside is no reason to
            ### crawl. In the inspection of stage 4 of rep98, with the goals 0.20 m
            ### below the block, the robots advanced about 0.13 m per round while
            ### the face of the block beside them counted.

            if -(rx * ux + ry * uy) >= 0.5:
                proporcion_minima = min(proporcion_minima, max(holgura, 0.0) / influencia)

        ### No motion into an obstacle that is already this close ###

        for rx, ry in demasiado_cerca:
            hacia = -(vx * rx + vy * ry)
            if hacia > 0.0:
                vx += hacia * rx
                vy += hacia * ry

        if math.hypot(vx, vy) < 1e-9:
            vx, vy = -uy, ux

        phid = math.atan2(vy, vx)

        factor = max(FACTOR_VELOCIDAD_MIN_EVASION, proporcion_minima)

        if rumbo_actual is not None and proporcion_minima < 1.0:
            factor = factor * max(0.0, math.cos(phid - rumbo_actual))

        return phid, factor

    def EVA(self, x, deltaT, End_position, clientID, robots, state, iteration, past_angles_phid, past_angles_phi, rectangulos=None, robots_evasion=None, en_formacion=False, ignorar_llegada=None, detenidos=None):
        """""
        PID_Controller_phi fucntion is the PID controller used in the objective go to goal controller

            Arguments :

                x               (Float) = The next point (X and Y axis)
                End_position    (Float) = The end point (X and Y axis)
                EVA_Number      (Float) = Number of the EVA robot
                detenidos       (List Integer) = robots that are not driven at all and
                                  whose wheels are held at zero, such as a leader that
                                  failed. They stay where they are, and the others read
                                  them and avoid them with the distances of a scene object.
                ignorar_llegada (List Integer) = robots whose arrival does not hold the
                                  step. A free agent driving its own route is not part
                                  of the swarm, and waiting for it left every step of
                                  its approach running out of control iterations.

            Return : 

                none
        """""
        kpi, kii, kdi = x[0], x[1], x[2]

        n = len(robots)
        self.asegurar_robots(n)

        ### Every call drives to a new set of points, so the sides chosen to go
        ### around obstacles are decided again. Kept across calls, the side picked
        ### for one goal was still being followed when the next goal lay the other
        ### way round the same obstacle.

        self.lado_evasion = [{} for _ in range(n)]
        phid = [1] * n
        ### Get the handler and the EVA ID ###

        ### Init configurations variables ###

        condition_go_to_goal = 1
        condition_phi = 1
        if iteration > 0:
            angulo_anterior_phid = past_angles_phid
            angulo_anterior_phi = past_angles_phi
        else:
            angulo_anterior_phid = [0] * n
            angulo_anterior_phi = [0] * n

        ### Init the principal values ###

        Number_Iterations = 0
        Time_Sample = []
        interror_phi = [0] * n
        Integral_part_phi = [0] * n
        fant_phi = [0] * n
        error_distance = [0] * n
        omega_ant = [0] * n
        lock_stop_simulation = [0] * n
        controller_Linear = [0] * n
        vl, vd, a_flag = [0] * n, [0] * n, [0] * n

        ### Begin the communication with coppeliaSim simulator ###

        if (sim.simxGetConnectionId(clientID) != -1):

            ### While condition of simulation is active ###

            while (condition_go_to_goal == 1):

                t_inicio_iteracion = time.time()

                #### Get the position robot ####
                if Number_Iterations <= 1:
                    for i, (motorE, motorD, robot) in enumerate(robots):
                        ### Warm-up of BOTH streams: a blocking quaternion read costs
                        ### ~87 ms per robot and per iteration, buffered costs ~0 ms.

                        s, _ = sim.simxGetObjectPosition(clientID, robot, -1, sim.simx_opmode_streaming)
                        s, _ = sim.simxGetObjectQuaternion(clientID, robot, -1, sim.simx_opmode_streaming)
                        sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
                        sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)

                else:

                    ### Every position first: the avoidance of each robot needs
                    ### where the others are in this same iteration ###

                    posiciones_reales = [sim.simxGetObjectPosition(clientID, cuerpo, -1, sim.simx_opmode_streaming)[1]
                                         for (_, _, cuerpo) in robots]

                    ### Contacts and trajectory of the run, from the TRUE poses. The
                    ### metrics must never see the noise of ruido_sensores, or they
                    ### would measure it instead of the degradation of the control.

                    Registro_Corrida.muestra(posiciones_reales, End_position)

                    ### What each robot believes it measured, which is what drives it ###

                    if ruido_sensores.ACTIVO:
                        posiciones = []
                        for p in posiciones_reales:
                            x_m, y_m = ruido_sensores.posicion(p[0], p[1])
                            posiciones.append([x_m, y_m] + list(p[2:]))
                    else:
                        posiciones = posiciones_reales

                    parados = set(detenidos or ())

                    for i, (motorE, motorD, robot) in enumerate(robots):

                        ### Wheels cut: the robot is left where it stands, and it does
                        ### not hold the waypoint either (a_flag keeps its value from
                        ### one iteration to the next, so it is cleared here).

                        if i in parados:
                            sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_oneshot)
                            sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_oneshot)
                            a_flag[i] = 0
                            continue

                        positiona = posiciones[i]
                        ### Buffered read (~0 ms) instead of blocking (~87 ms) ###

                        ret, quaternion = sim.simxGetObjectQuaternion(clientID, robot, -1, sim.simx_opmode_buffer)

                        if ret == 0:
                            self.ultimo_quaternion[i] = quaternion
                        else:
                            quaternion = self.ultimo_quaternion[i]

                        orientation = self.quaternion_to_euler(quaternion)

                        phi_robot = ruido_sensores.rumbo(orientation[2])
                        setattr(self, f'phi_{i + 1}', phi_robot + math.pi)

                        error_distance[i] = math.sqrt((End_position[i][1] - positiona[1]) ** 2 + (End_position[i][0] - positiona[0]) ** 2)

                        if error_distance[i] >= RADIO_LLEGADA_M:
                            phid[i] = math.atan2(End_position[i][1] - positiona[1], End_position[i][0] - positiona[0])
                            if i < n - 1:
                                if self.v_linear * error_distance[i] >= self.v_linear:
                                    controller_Linear[i] = self.v_linear * error_distance[i]
                                else:
                                    controller_Linear[i] = self.v_linear
                            else:
                                controller_Linear[i] = self.v_linear

                            ### Bend the heading around whatever stands in the way ###

                            if rectangulos is not None and (robots_evasion is None or i in robots_evasion):
                                phid[i], factor_velocidad = self.rumbo_con_evasion(
                                    i, posiciones, End_position[i], rectangulos,
                                    getattr(self, f'phi_{i + 1}'), metas_robots=End_position,
                                    en_formacion=en_formacion, detenidos=detenidos)
                                controller_Linear[i] = controller_Linear[i] * factor_velocidad

                            lock_stop_simulation[i] = 0
                        else:
                            # condition_go_to_goal = 0
                            # phid[i] = 0
                            # controller_Linear[i] = 0
                            lock_stop_simulation[i] = 1

                        if ERROR_RUMBO_ENVUELTO:

                            ### Shortest signed turn from the measured heading to the
                            ### desired one, whatever branch either angle is on ###

                            diferencia = phid[i] - getattr(self, f'phi_{i + 1}')
                            error_rumbo = math.atan2(math.sin(diferencia), math.cos(diferencia))

                        else:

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

                            error_rumbo = phid[i] - getattr(self, f'phi_{i + 1}')

                        angulo_anterior_phid[i] = phid[i]
                        angulo_anterior_phi[i] = getattr(self, f'phi_{i + 1}')

                        omega, fant_phi[i], interror_phi[i], Integral_part_phi[i] = self.PID_Controller_orientation(kpi, kii, kdi, deltaT, error_rumbo, interror_phi[i], fant_phi[i], Integral_part_phi[i])

                        if ERROR_RUMBO_ENVUELTO:
                            omega = max(-OMEGA_MAX, min(OMEGA_MAX, omega))
                        elif omega >= OMEGA_MAX or omega <= -OMEGA_MAX:
                            omega = omega_ant[i]
                        else:
                            omega_ant[i] = omega

                        getattr(self, f'posError_{i + 1}').append(error_distance[i])

                        vl[i], vd[i], a_flag[i] = self.Speed_EVA_gol_to_goal(controller_Linear[i], omega, lock_stop_simulation[i], state)

                        ### One-shot (~0 ms) instead of blocking (~83 ms per call).
                        ### Under SWARM_RUIDO the wheels receive a speed that differs
                        ### from the commanded one, as a real drive would.

                        sim.simxSetJointTargetVelocity(clientID, motorE, ruido_sensores.rueda(vl[i]), sim.simx_opmode_oneshot)
                        sim.simxSetJointTargetVelocity(clientID, motorD, ruido_sensores.rueda(vd[i]), sim.simx_opmode_oneshot)

                    ignorados = set(ignorar_llegada or ())

                    if all(flag == 0 for j, flag in enumerate(a_flag) if j not in ignorados):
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

                if Number_Iterations > MAX_ITER_WAYPOINT:
                    distancias = ", ".join(f"robot {j + 1}: {e:.3f} m" for j, e in enumerate(error_distance))
                    print(f"WARNING: waypoint not reached after {MAX_ITER_WAYPOINT} control iterations. "
                          f"Moving on to the next point. "
                          f"Remaining distance -> {distancias} "
                          f"(arrival threshold = {RADIO_LLEGADA_M} m)", flush=True)

                    Registro_Corrida.evento("waypoint_no_alcanzado",
                                            distancias_m=[round(d, 3) for d in error_distance])

                    ### Stop the wheels before leaving, otherwise the robots keep moving ###

                    for motorE, motorD, _ in robots:
                        sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
                        sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)

                    break

            # print('final')
        return angulo_anterior_phid, angulo_anterior_phi


if __name__ == "__main__":

    ctf = EVA_robot()
    ideal_phi = 0
    deltaT = 0.05
    clientID, robots = ctf.connect_EVA()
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
        phid_ant, phi_ant = ctf.EVA(x, deltaT, End_position, clientID, robots, 1, iteration, phid_ant, phi_ant)
        iteration = iteration + 1

