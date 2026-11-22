""""
EVA_Class_Lite.py

This code present the conexion between the python program and the EVA robot used within CoppeliaSim software. This code
have a class called EVA_Robot, and within class have five functions. the first function connect_EVA make the conexion
with the EVA robot within the coppeliasim simultor; the second function called PID_Controller_phi is the PID controller
used in the objective go to goal controller; the third function called Speed_EVA calculate the right speed wheel and 
the left speed wheel based on the cinematic cofiguration EVA robot; Finally the EVA function is the main EVA 
controller that receives the position data and send the speed data for the simulator.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)

Release Date:
    MAY 20, 2024

Finally comment:
    Dear reader, for now the right way to run this code is known to Mario, to God, to the Virgin Mary and to the saints
    let us hope that Mario goes on knowing how to run it, and that more people join in so that
    the knowledge left here can grow in the best way.
    Let's go started =)

"""""

import math
import os
import Libraries.Obstacle_Field as Obstacle_Field
import time
import Libraries.Bioinspired_Algorithm as PSO_Algorithm
import Libraries.sim as sim
import Libraries.Run_Record as Run_Record
import Libraries.sensor_noise as sensor_noise
import numpy as np
import math as mat

### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

PORT_COPPELIASIM = 19999    # Port opened by the remote API script inside the scene

NUM_ROBOTS = int(os.environ.get("SWARM_NUM_ROBOTS", "3"))  # Robots driven by this controller

RADIUS_ARRIVAL_M = 0.15        # A robot is considered to have reached its waypoint below this distance (m)

### Differential drive geometry (empirical values of the EVA robot) ###
DISTANCE_BETWEEN_WHEELS = 12.0 # L, distance between the wheels
RADIUS_WHEEL = 2.2             # R, wheel radius

SPEED_MAX = 25            # Upper wheel speed saturation
SPEED_MIN = -25           # Lower wheel speed saturation
SPEED_LINEAL_BASE = 5     # Nominal forward speed
SPEED_ARRIVAL = 0.1       # Residual speed kept when the goal is reached and state == 1

OMEGA_MAX = 100               # Symmetric clamp of the PID output (the wheel saturation binds first)
SATURATION_INTEGRAL = 10      # Anti-windup limit of the integral term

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

ERROR_HEADING_WRAPPED = True

### Safety limit: without it a robot blocked by an obstacle hangs the run forever.
### At 20 Hz (see LIMIT_FREQUENCY_LOOP) 300 iterations are 15 s per waypoint;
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

LIMIT_FREQUENCY_LOOP = True

### ------------------------------------------------------------------------ ###
###  Reactive avoidance while driving to a point                              ###
###                                                                           ###
###  Routes are planned against the map, and every robot used to drive       ###
###  straight at its next point whatever stood in between: at the start of   ###
###  stage 3 of factory_1 a follower going to its n-gon slot ran into the     ###
###  leader. When EVA receives the obstacles of the scene, the heading toward ###
###  the point is bent around anything that comes within INFLUENCE_AVOIDANCE_M ###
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

RADIUS_ROBOT_EVA_M = 0.11             # Disc circumscribing the 0.081 x 0.204 m platform
INFLUENCE_AVOIDANCE_M = 0.30          # Clearance below which an obstacle bends the heading
GAIN_AVOIDANCE = 3.0               # Weight of the detour at zero clearance, relative to the goal
WEIGHT_REPULSION_AVOIDANCE = 0.5         # Share of the detour pointing straight away; the rest goes around
FACTOR_SPEED_MIN_AVOIDANCE = 0.30  # Fraction of the speed kept when touching an obstacle

### Inside this clearance the part of the motion that points into an obstacle is
### removed outright. The weighted push alone let a robot squeezed between a
### neighbour and a machine be pushed into the machine.

MARGIN_HARD_AVOIDANCE_M = 0.10

### Teammates during the formation phase.
###
### With the targets anchored on the commanded step of the neighbours ahead
### (Swarm_controller_coppeliasim.TARGETS_IN_STEP_SORTED) neighbours travel
### 0.30 m apart, which leaves 0.08 m between two EVA bodies: inside both the
### influence distance and the hard margin above. Replayed offline
### (offline tests of the working copy), a follower could not even end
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

INFLUENCE_TEAMMATE_FORMATION_M = 0.15
MARGIN_HARD_TEAMMATE_FORMATION_M = 0.05

AVOID_TEAMMATE_WHILE_RUNNING_ONLY_ON_CONTACT = False
COS_SAME_DIRECTION = 0.7                  # directions within about 45 degrees
INFLUENCE_TEAMMATE_WHILE_RUNNING_M = 0.10
MARGIN_HARD_TEAMMATE_WHILE_RUNNING_M = 0.03


### Scene names of the robots in chain order, leader last. The closed campaigns ###
### use three robots in their natural order. SWARM_ROBOT_ORDER reorders them,  ###
### which the adaptability experiments need: the fourth robot, EVA_0#2, joins   ###
### as the tail of the chain and must not take the leader's place by its name. ###


def names_of_robots(n=None):
    """"
    Names of the robots in chain order, leader last.

    Arguments:

        n (Integer) = number of robots, NUM_ROBOTS by default

    Return:

        (List String) = scene name of every robot body
    """""
    n = NUM_ROBOTS if n is None else n
    order = os.environ.get("SWARM_ROBOT_ORDER", "").strip()

    if order:
        names = [v.strip() for v in order.split(",") if v.strip()]
        if len(names) != n:
            raise ValueError("SWARM_ROBOT_ORDER lists %d robots but there are %d"
                             % (len(names), n))
        return names

    return ["EVA_0"] + ["EVA_0#%d" % i for i in range(n - 1)]


### Occupancy grid the avoidance is read from, the same map the descriptors
### and the controller geometry use. None keeps the analytic rectangles of
### Scenery.py, which is what the simulated campaigns run on.

MAP_OCCUPANCY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
    "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml")

_grid_occupancy = None


def _grid_of_the_map():
    """
    The occupancy grid, read once and kept.

    Return:

        (OccupancyGrid or None) = None when no map is configured
    """
    global _grid_occupancy

    if MAP_OCCUPANCY is None:
        return None

    if _grid_occupancy is None:
        import Libraries.Occupancy_Grid as OG
        _grid_occupancy = OG.OccupancyGrid(MAP_OCCUPANCY, margin=0.0)

    return _grid_occupancy


### ------------------------------------------------------------------------ ###
###  Which robot the distances are sized for                                  ###
###                                                                           ###
###  Every number above was measured on the EVA, a disc of 0.11 m. A Pioneer  ###
###  3-AT is 0.280 m, 2.55 times larger, and the building of the pilot is     ###
###  tight for it: a reaction distance of 0.76 m, which is what scaling by    ###
###  the radius gives, leaves the law inside its reaction distance over 84 %  ###
###  of the space a Pioneer can reach, and makes the two sides of a 0.80 m    ###
###  doorway fight each other, 17 reversals of the turn in 1.9 m. Left at the ###
###  EVA's 0.30 m instead, a Pioneer starts reacting when the wall is 2 cm    ###
###  from its body.                                                           ###
###                                                                           ###
###  0.40 m was chosen from two directions that agree: the body radius plus   ###
###  one control step plus the stopping distance, and a sweep of the law over ###
###  the real map, where 0.35 to 0.40 is the band that keeps the corridor     ###
###  cancelling exactly while still leaving 7 cm of margin in the doorway.    ###
###  check_avoidance_on_map.py reproduces that sweep.                         ###
###                                                                           ###
###  The teammate distances are scaled by the same ratio. They stay silent    ###
###  while the formation holds, because 1.162 m of spacing less two radii is  ###
###  0.60 m of clearance, well outside the 0.38 m they react at, and wake up  ###
###  during the transitions, which is where the pair actually gets close.     ###
### ------------------------------------------------------------------------ ###

ROBOT_PROFILE = os.environ.get("SWARM_ROBOT",
                               "pioneer" if MAP_OCCUPANCY else "eva")

if ROBOT_PROFILE == "pioneer":

    ### The name is historical. It is the radius of whichever robot is driven.
    RADIUS_ROBOT_EVA_M = 0.280

    INFLUENCE_AVOIDANCE_M = 0.40
    MARGIN_HARD_AVOIDANCE_M = 0.15

    INFLUENCE_TEAMMATE_FORMATION_M = 0.38
    INFLUENCE_TEAMMATE_WHILE_RUNNING_M = 0.26
    MARGIN_HARD_TEAMMATE_FORMATION_M = 0.13
    MARGIN_HARD_TEAMMATE_WHILE_RUNNING_M = 0.08


class EVA_robot():
    """"
    This code have a class called EVA_Robot, and within class have five functions. the first function connect_EVA make 
    the conexion with the EVA robot within the coppeliasim simultor; the second function called PID_Controller_phi is 
    the PID controller used in the objective go to goal controller; the third function called Speed_EVA calculate the 
    right speed wheel and the left speed wheel based on the cinematic cofiguration EVA robot; Finally the EVA function
     is the main EVA controller that receives the position data and send the speed data for the simulator.
    """""

    def __init__(self):

        """
            Initializations global variables
            self.phi        = Global phi angle
            self.v          = Linear speed 
        """""

        self.v_max = SPEED_MAX
        self.v_min = SPEED_MIN
        self.v_linear = SPEED_LINEAL_BASE

        ### Last valid quaternion per robot. The orientation is read buffered, and
        ### a buffered read can legitimately return "no value yet" on the first
        ### calls; reusing the last good reading avoids feeding garbage to the PID.

        self.last_quaternion = [[0.0, 0.0, 0.0, 1.0] for _ in range(NUM_ROBOTS)]

        ### Side each robot is going around each obstacle on, kept while the
        ### obstacle stays close. Choosing it again every iteration lets a robot
        ### facing an obstacle head-on flip between the two sides and stall.

        self.side_avoidance = [{} for _ in range(NUM_ROBOTS)]

        ### Heading (phi_1 .. phi_N) and distance history of every robot ###

        self.ensure_robots(NUM_ROBOTS)

    def ensure_robots(self, n):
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

        while len(self.last_quaternion) < n:
            self.last_quaternion.append([0.0, 0.0, 0.0, 1.0])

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


        names = names_of_robots()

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

        names_objects = [object for name in names
                           for object in ("motori_" + name, "motord_" + name, name)]

        handles = []
        objects_no_found = []

        for name in names_objects:

            returnCode, handle = sim.simxGetObjectHandle(clientID, name, sim.simx_opmode_blocking)

            ### A returnCode != 0 or a null handle means the object is not in the scene ###

            if returnCode != 0 or handle == 0:
                objects_no_found.append(f"{name} (rc={returnCode}, handle={handle})")

            handles.append(handle)

        if objects_no_found:
            raise ValueError(
                "The scene loaded in CoppeliaSim does not contain these objects:\n  - "
                + "\n  - ".join(objects_no_found)
                + "\nCheck that the loaded scene is the right one and that the names match.")

        ### One (left motor, right motor, body) handle triple per robot ###

        robots = [tuple(handles[3 * i:3 * i + 3]) for i in range(len(names))]

        ### Send the handlers and the ID client ###

        return clientID, robots

    def quaternion_to_euler(self, q):
        # Take the components of the quaternion
        x, y, z, w = q

        # Convert to Euler angles, in radians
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
        ### what the system believes it measured, which under SWARM_NOISE is not
        ### the same thing (see Libraries/sensor_noise.py).

        x_real_values = []
        y_real_values = []

        for i, (motorE, motorD, body) in enumerate(robots):

            s, positiona = sim.simxGetObjectPosition(clientID, body, -1, sim.simx_opmode_streaming)
            sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)
            sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
            s, positiona = sim.simxGetObjectPosition(clientID, body, -1, sim.simx_opmode_streaming)

            x_real = round(positiona[0], 4)
            y_real = round(positiona[1], 4)

            x_real_values.append(x_real)
            y_real_values.append(y_real)

            x_measure, y_measure = sensor_noise.position(x_real, y_real)

            x_position_robot.append(round(x_measure, 4))
            y_position_robot.append(round(y_measure, 4))

        self.last_positions_real = (x_real_values, y_real_values)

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

        Integral_saturation = SATURATION_INTEGRAL

        ### Get the filter PID value used on the derivative part ###

        roots = np.roots([kd, kp, ki])
        absolute = abs(roots)
        larger = max(absolute)
        Filter_e = 1 / (larger * 10)
        one_minus_filter_alpha = mat.exp(-(deltaT / Filter_e))
        filter_alpha = 1 - one_minus_filter_alpha
        interror = interror + error
        f = one_minus_filter_alpha * fant + filter_alpha * error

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

        if ERROR_HEADING_WRAPPED:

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
        L = DISTANCE_BETWEEN_WHEELS  # Distance between the wheels
        R = RADIUS_WHEEL  # Wheel radius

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
                vl = SPEED_ARRIVAL
                vd = SPEED_ARRIVAL
            else:
                pass

        ### Return values ###

        return vl, vd, a

    def goal_outside_of_obstacles(self, gx, gy, rectangles):
        """""
        Goal moved out of the hard margin of every scene object it falls within.

        It is pushed along the outward normal of the nearest point of the object,
        or out through the nearest face when it lies inside, to a distance of
        RADIUS_ROBOT_EVA_M + MARGIN_HARD_AVOIDANCE_M. Robots are not considered: a
        slot next to a neighbour is meant to be close.

            Arguments :

                gx, gy      (Float)      = goal
                rectangles (List Tuple) = obstacles as (x0, x1, y0, y1)

            Return :

                (Float, Float) = the goal, moved where needed
        """""

        needed = RADIUS_ROBOT_EVA_M + MARGIN_HARD_AVOIDANCE_M + 0.01

        ### On a real map there are no faces to push out through, and a goal
        ### deep inside a wall has no outward normal worth computing. The
        ### nearest point that keeps the clearance is what the caller wants in
        ### either case, and the grid can answer it directly.

        grid = _grid_of_the_map()

        if grid is not None:
            moved = grid.nearest_clear(gx, gy, needed)
            return moved if moved is not None else (gx, gy)

        for x0, x1, y0, y1 in rectangles:

            qx, qy = min(max(gx, x0), x1), min(max(gy, y0), y1)
            d = math.hypot(gx - qx, gy - qy)

            if d >= needed:
                continue

            if d > 1e-9:
                gx = qx + (gx - qx) / d * needed
                gy = qy + (gy - qy) / d * needed
            else:
                outputs = [(gx - x0, (x0 - needed, gy)), (x1 - gx, (x1 + needed, gy)),
                           (gy - y0, (gx, y0 - needed)), (y1 - gy, (gx, y1 + needed))]
                gx, gy = min(outputs)[1]

        return gx, gy

    def side_most_short(self, rect, px, py, qx, qy, rx, ry, gx, gy, ux, uy):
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
            extremes = [(qx, y0), (qx, y1)]
        elif (abs(qy - y0) < eps or abs(qy - y1) < eps) and x0 + eps < qx < x1 - eps:
            extremes = [(x0, qy), (x1, qy)]
        else:
            return 1.0 if (-ry * ux + rx * uy) >= 0.0 else -1.0

        best = min(extremes, key=lambda e: math.hypot(e[0] - px, e[1] - py) + math.hypot(gx - e[0], gy - e[1]))

        return 1.0 if (-ry) * (best[0] - qx) + rx * (best[1] - qy) >= 0.0 else -1.0

    def heading_with_avoidance(self, i, positions, target, rectangles, heading_current=None, goals_robots=None,
                          in_formation=False, stopped=None):
        """""
        Heading toward a point, bent around the obstacles that stand in the way.

        Every obstacle closer to the robot body than INFLUENCE_AVOIDANCE_M adds a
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

        Inside MARGIN_HARD_AVOIDANCE_M the part of the motion pointing into an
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
                positions   (List)       = measured [x, y, ...] of every robot
                target     (List Float) = point the robot is driving to
                rectangles  (List Tuple) = obstacles as (x0, x1, y0, y1)
                heading_current (Float)      = heading the robot has now, in radians;
                                            None skips the cosine scaling
                goals_robots (List)       = set point of every robot in this call;
                                            None treats every teammate as a still
                                            obstacle (see COS_SAME_DIRECTION)
                in_formation (Bool)       = teammates with the formation-phase
                                            distances (INFLUENCE_TEAMMATE_FORMATION_M)
                stopped    (List Integer) = robots that are not being driven. They
                                            hold no slot and do not move out of the
                                            way, so they are avoided with the
                                            distances of a scene object.

            Return :

                phid   (Float) = heading to follow, in radians
                factor (Float) = fraction of the linear speed to keep
        """""

        px, py = positions[i][0], positions[i][1]

        ### A goal on or next to a scene object cannot be reached with the hard
        ### margin in place, and heading for it only pins the robot to the face.
        ### The formation controller does produce such goals: in rep100 it sent
        ### EVA_0#0 to (1.01, 4.07), inside the block. The goal is first moved out
        ### to the edge of the margin.

        gx, gy = self.goal_outside_of_obstacles(target[0], target[1], rectangles)

        distance_target = math.hypot(gx - px, gy - py)

        if distance_target < 1e-6:
            return (heading_current if heading_current is not None else 0.0), 0.0

        ux = (gx - px) / distance_target
        uy = (gy - py) / distance_target

        obstacles = []

        halted = set(stopped or ())

        for j, q in enumerate(positions):

            if j == i:
                continue

            if j in halted:
                influence, margin = INFLUENCE_AVOIDANCE_M, MARGIN_HARD_AVOIDANCE_M
            elif in_formation:
                influence, margin = INFLUENCE_TEAMMATE_FORMATION_M, MARGIN_HARD_TEAMMATE_FORMATION_M
            else:
                influence, margin = INFLUENCE_AVOIDANCE_M, MARGIN_HARD_AVOIDANCE_M

            if (in_formation and AVOID_TEAMMATE_WHILE_RUNNING_ONLY_ON_CONTACT
                    and goals_robots is not None and j < len(goals_robots)):

                mx = goals_robots[j][0] - q[0]
                my = goals_robots[j][1] - q[1]
                dm = math.hypot(mx, my)

                if dm > RADIUS_ARRIVAL_M and (mx * ux + my * uy) / dm > COS_SAME_DIRECTION:
                    influence = INFLUENCE_TEAMMATE_WHILE_RUNNING_M
                    margin = MARGIN_HARD_TEAMMATE_WHILE_RUNNING_M

            obstacles.append((("robot", j), q[0], q[1], 2.0 * RADIUS_ROBOT_EVA_M, None, influence, margin))

        grid = _grid_of_the_map()

        if grid is not None:

            ### A real building has no rectangles to enumerate: 98.5 % of the
            ### occupied cells of the pilot's map belong to one connected
            ### region, so there is no object to index and no face to read. The
            ### obstacles are groups of laser returns instead, and the nearest
            ### point of each group is the same q_o the rectangle branch
            ### computes. Teammates are cut out of the scan and added above with
            ### their own distances, or they would be avoided as walls.

            facing = heading_current if heading_current is not None else math.atan2(uy, ux)
            others = [(positions[j][0], positions[j][1])
                      for j in range(len(positions)) if j != i]

            for key, qx, qy, _ in Obstacle_Field.obstacles_around(
                    grid, px, py, facing, others):

                obstacles.append((key, qx, qy, RADIUS_ROBOT_EVA_M, None,
                                   INFLUENCE_AVOIDANCE_M, MARGIN_HARD_AVOIDANCE_M))

        else:

            for k, rect in enumerate(rectangles):
                x0, x1, y0, y1 = rect
                obstacles.append((("object", k), min(max(px, x0), x1), min(max(py, y0), y1),
                                   RADIUS_ROBOT_EVA_M, rect, INFLUENCE_AVOIDANCE_M, MARGIN_HARD_AVOIDANCE_M))

        vx, vy = ux, uy

        ### Smallest clearance ahead, as a fraction of the influence distance of the
        ### obstacle it belongs to, which differs for a teammate on the move ###

        share_minimum = 1.0
        too_near = []

        for key, qx, qy, contact, rect, influence, margin in obstacles:

            d = math.hypot(px - qx, py - qy)
            clearance = d - contact

            if d > 1e-9 and clearance < margin:
                too_near.append(((px - qx) / d, (py - qy) / d))

            if clearance >= influence or d < 1e-9 or d > distance_target:
                self.side_avoidance[i].pop(key, None)
                continue

            ### Unit vector from the obstacle to the robot ###

            rx, ry = (px - qx) / d, (py - qy) / d

            ### Behind the robot: it is already moving away from it ###

            if rx * ux + ry * uy > 0.3:
                self.side_avoidance[i].pop(key, None)
                continue

            side = self.side_avoidance[i].get(key)

            if side is None:
                if key[0] == "robot":
                    side = 1.0
                elif rect is None:
                    ### A group of returns has no ends to compare, so the side is
                    ### the one whose tangent already leads toward the goal.
                    ### Simulated over the real map this cancels exactly between
                    ### the two walls of a symmetric corridor, which is the case
                    ### an inconsistent choice turns into a constant rotation.
                    side = Obstacle_Field.side_toward_goal(qx, qy, px, py, ux, uy)
                else:
                    side = self.side_most_short(rect, px, py, qx, qy, rx, ry, gx, gy, ux, uy)
                self.side_avoidance[i][key] = side

            weight = GAIN_AVOIDANCE * min(1.5, (influence - clearance) / influence) ** 2

            vx += weight * (WEIGHT_REPULSION_AVOIDANCE * rx - side * ry)
            vy += weight * (WEIGHT_REPULSION_AVOIDANCE * ry + side * rx)

            ### Only what lies ahead, within 60 degrees of the goal direction,
            ### slows the robot down: a wall running alongside is no reason to
            ### crawl. In the inspection of stage 4 of rep98, with the goals 0.20 m
            ### below the block, the robots advanced about 0.13 m per round while
            ### the face of the block beside them counted.

            if -(rx * ux + ry * uy) >= 0.5:
                share_minimum = min(share_minimum, max(clearance, 0.0) / influence)

        ### No motion into an obstacle that is already this close ###

        for rx, ry in too_near:
            toward = -(vx * rx + vy * ry)
            if toward > 0.0:
                vx += toward * rx
                vy += toward * ry

        if math.hypot(vx, vy) < 1e-9:
            vx, vy = -uy, ux

        phid = math.atan2(vy, vx)

        factor = max(FACTOR_SPEED_MIN_AVOIDANCE, share_minimum)

        if heading_current is not None and share_minimum < 1.0:
            factor = factor * max(0.0, math.cos(phid - heading_current))

        return phid, factor

    def EVA(self, x, deltaT, End_position, clientID, robots, state, iteration, past_angles_phid, past_angles_phi, rectangles=None, robots_avoidance=None, in_formation=False, ignore_arrival=None, stopped=None):
        """""
        PID_Controller_phi fucntion is the PID controller used in the objective go to goal controller

            Arguments :

                x               (Float) = The next point (X and Y axis)
                End_position    (Float) = The end point (X and Y axis)
                EVA_Number      (Float) = Number of the EVA robot
                stopped       (List Integer) = robots that are not driven at all and
                                  whose wheels are held at zero, such as a leader that
                                  failed. They stay where they are, and the others read
                                  them and avoid them with the distances of a scene object.
                ignore_arrival (List Integer) = robots whose arrival does not hold the
                                  step. A free agent driving its own route is not part
                                  of the swarm, and waiting for it left every step of
                                  its approach running out of control iterations.

            Return : 

                none
        """""
        kpi, kii, kdi = x[0], x[1], x[2]

        n = len(robots)
        self.ensure_robots(n)

        ### Every call drives to a new set of points, so the sides chosen to go
        ### around obstacles are decided again. Kept across calls, the side picked
        ### for one goal was still being followed when the next goal lay the other
        ### way round the same obstacle.

        self.side_avoidance = [{} for _ in range(n)]
        phid = [1] * n
        ### Get the handler and the EVA ID ###

        ### Init configurations variables ###

        condition_go_to_goal = 1
        condition_phi = 1
        if iteration > 0:
            angle_previous_phid = past_angles_phid
            angle_previous_phi = past_angles_phi
        else:
            angle_previous_phid = [0] * n
            angle_previous_phi = [0] * n

        ### Init the main values ###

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

                t_start_iteration = time.time()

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

                    positions_real = [sim.simxGetObjectPosition(clientID, body, -1, sim.simx_opmode_streaming)[1]
                                         for (_, _, body) in robots]

                    ### Contacts and trajectory of the run, from the TRUE poses. The
                    ### metrics must never see the noise of sensor_noise, or they
                    ### would measure it instead of the degradation of the control.

                    Run_Record.sample(positions_real, End_position)

                    ### What each robot believes it measured, which is what drives it ###

                    if sensor_noise.ACTIVE:
                        positions = []
                        for p in positions_real:
                            x_m, y_m = sensor_noise.position(p[0], p[1])
                            positions.append([x_m, y_m] + list(p[2:]))
                    else:
                        positions = positions_real

                    halted = set(stopped or ())

                    for i, (motorE, motorD, robot) in enumerate(robots):

                        ### Wheels cut: the robot is left where it stands, and it does
                        ### not hold the waypoint either (a_flag keeps its value from
                        ### one iteration to the next, so it is cleared here).

                        if i in halted:
                            sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_oneshot)
                            sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_oneshot)
                            a_flag[i] = 0
                            continue

                        positiona = positions[i]
                        ### Buffered read (~0 ms) instead of blocking (~87 ms) ###

                        ret, quaternion = sim.simxGetObjectQuaternion(clientID, robot, -1, sim.simx_opmode_buffer)

                        if ret == 0:
                            self.last_quaternion[i] = quaternion
                        else:
                            quaternion = self.last_quaternion[i]

                        orientation = self.quaternion_to_euler(quaternion)

                        phi_robot = sensor_noise.heading(orientation[2])
                        setattr(self, f'phi_{i + 1}', phi_robot + math.pi)

                        error_distance[i] = math.sqrt((End_position[i][1] - positiona[1]) ** 2 + (End_position[i][0] - positiona[0]) ** 2)

                        if error_distance[i] >= RADIUS_ARRIVAL_M:
                            phid[i] = math.atan2(End_position[i][1] - positiona[1], End_position[i][0] - positiona[0])
                            if i < n - 1:
                                if self.v_linear * error_distance[i] >= self.v_linear:
                                    controller_Linear[i] = self.v_linear * error_distance[i]
                                else:
                                    controller_Linear[i] = self.v_linear
                            else:
                                controller_Linear[i] = self.v_linear

                            ### Bend the heading around whatever stands in the way ###

                            if rectangles is not None and (robots_avoidance is None or i in robots_avoidance):
                                phid[i], factor_speed = self.heading_with_avoidance(
                                    i, positions, End_position[i], rectangles,
                                    getattr(self, f'phi_{i + 1}'), goals_robots=End_position,
                                    in_formation=in_formation, stopped=stopped)
                                controller_Linear[i] = controller_Linear[i] * factor_speed

                            lock_stop_simulation[i] = 0
                        else:
                            # condition_go_to_goal = 0
                            # phid[i] = 0
                            # controller_Linear[i] = 0
                            lock_stop_simulation[i] = 1

                        if ERROR_HEADING_WRAPPED:

                            ### Shortest signed turn from the measured heading to the
                            ### desired one, whatever branch either angle is on ###

                            difference = phid[i] - getattr(self, f'phi_{i + 1}')
                            error_heading = math.atan2(math.sin(difference), math.cos(difference))

                        else:

                            difference_phid = phid[i] - angle_previous_phid[i]
                            difference_phi = getattr(self, f'phi_{i + 1}') - angle_previous_phi[i]

                            if difference_phid >= math.pi:
                                phid[i] -= 2 * math.pi
                            elif difference_phid < -math.pi:
                                phid[i] += 2 * math.pi

                            if difference_phi >= math.pi:
                                setattr(self, f'phi_{i + 1}', getattr(self, f'phi_{i + 1}') - 2 * math.pi)
                            elif difference_phi < -math.pi:
                                setattr(self, f'phi_{i + 1}', getattr(self, f'phi_{i + 1}') + 2 * math.pi)

                            error_heading = phid[i] - getattr(self, f'phi_{i + 1}')

                        angle_previous_phid[i] = phid[i]
                        angle_previous_phi[i] = getattr(self, f'phi_{i + 1}')

                        omega, fant_phi[i], interror_phi[i], Integral_part_phi[i] = self.PID_Controller_orientation(kpi, kii, kdi, deltaT, error_heading, interror_phi[i], fant_phi[i], Integral_part_phi[i])

                        if ERROR_HEADING_WRAPPED:
                            omega = max(-OMEGA_MAX, min(OMEGA_MAX, omega))
                        elif omega >= OMEGA_MAX or omega <= -OMEGA_MAX:
                            omega = omega_ant[i]
                        else:
                            omega_ant[i] = omega

                        getattr(self, f'posError_{i + 1}').append(error_distance[i])

                        vl[i], vd[i], a_flag[i] = self.Speed_EVA_gol_to_goal(controller_Linear[i], omega, lock_stop_simulation[i], state)

                        ### One-shot (~0 ms) instead of blocking (~83 ms per call).
                        ### Under SWARM_NOISE the wheels receive a speed that differs
                        ### from the commanded one, as a real drive would.

                        sim.simxSetJointTargetVelocity(clientID, motorE, sensor_noise.wheel(vl[i]), sim.simx_opmode_oneshot)
                        sim.simxSetJointTargetVelocity(clientID, motorD, sensor_noise.wheel(vd[i]), sim.simx_opmode_oneshot)

                    ignored = set(ignore_arrival or ())

                    if all(flag == 0 for j, flag in enumerate(a_flag) if j not in ignored):
                        condition_go_to_goal = 0

                ### Pace the loop so one iteration lasts deltaT seconds ###

                if LIMIT_FREQUENCY_LOOP:
                    elapsed = time.time() - t_start_iteration
                    if elapsed < deltaT:
                        time.sleep(deltaT - elapsed)

                Number_Iterations = Number_Iterations + 1
                Time_Sample.append(Number_Iterations * deltaT)
                # print(Number_Iterations)

                ### Safety limit: a robot blocked by an obstacle never reaches its goal   ###
                ### and would keep this loop (and the whole run) spinning forever.        ###

                if Number_Iterations > MAX_ITER_WAYPOINT:
                    distances = ", ".join(f"robot {j + 1}: {e:.3f} m" for j, e in enumerate(error_distance))
                    print(f"WARNING: waypoint not reached after {MAX_ITER_WAYPOINT} control iterations. "
                          f"Moving on to the next point. "
                          f"Remaining distance -> {distances} "
                          f"(arrival threshold = {RADIUS_ARRIVAL_M} m)", flush=True)

                    Run_Record.event("waypoint_no_alcanzado",
                                            distances_m=[round(d, 3) for d in error_distance])

                    ### Stop the wheels before leaving, otherwise the robots keep moving ###

                    for motorE, motorD, _ in robots:
                        sim.simxSetJointTargetVelocity(clientID, motorE, 0, sim.simx_opmode_blocking)
                        sim.simxSetJointTargetVelocity(clientID, motorD, 0, sim.simx_opmode_blocking)

                    break

            # print('final')
        return angle_previous_phid, angle_previous_phi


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

