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
import os
import time
import Libraries.EVA_Class_bioinspired as EVA_Class_bioinspired
import Libraries.Bioinspired_Algorithm as Bioinspired_Algorithm
import Libraries.sim as sim
import Libraries.Formation_Metrics as MetricsFormation
import ast
import csv
import numpy as np
import Libraries.Free_Space as Free_Space
import Libraries.Histogram_Neighbor as Histogram_Neighbor
import Libraries.sensor_noise as sensor_noise
import Libraries.Run_Record as Run_Record

### Where the trained Formation Selector lives. The weights are read from the
### campaign that produced them rather than copied into this file, so the vector
### in use can always be traced to a run, and retraining does not mean editing
### the controller.

### Anchored to this file, not to the working directory. A path starting with
### ".." resolves against wherever the script happens to be launched from: run
### from Leader_follower_Bio_inspired_CoppeliaSim it found the CSV, run from the
### repository root it looked one folder too high and reported that no weights
### had been trained. This module lives in Leader_follower.../Libraries, so the
### repository root is two levels up.

FOLDER_WEIGHTS_SELECTOR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..",
    "Selector_Controller_Bio-inspired",
    "results_bio_inspired_selector_controller")

_WEIGHTS_IN_CACHE = {}


def weights_of_selector(algorithm="PSO"):

    """
    Best weight vector of one training campaign.

    Best means the run with the lowest final loss, which is the rule
    evaluate_selector.py reports on. Cached: the control loop asks every step and
    parsing the CSV each time would cost more than the whole selector.

    Arguments:

        algorithm (String) : PSO, MFO, CPO or MESSI

    Return:

        (List Float) = the 17 weights and biases
    """

    if algorithm in _WEIGHTS_IN_CACHE:
        return _WEIGHTS_IN_CACHE[algorithm]

    path = os.path.join(FOLDER_WEIGHTS_SELECTOR,
                        "Formation_Selector_%s.csv" % algorithm)

    if not os.path.isfile(path):
        raise SystemExit(
            "No trained weights for %s in %s.\n"
            "Train them first, from Selector_Controller_Bio-inspired:\n"
            "    python train_selector.py --algorithm %s --runs 32"
            % (algorithm, path, algorithm))

    best_loss = None
    best = None

    with open(path, newline='') as fh:

        for row in csv.DictReader(fh):

            loss = float(row["Min_value_exp_%s" % algorithm])

            if best_loss is None or loss < best_loss:
                best_loss = loss
                best = ast.literal_eval(
                    row["Weights_and_biases_%s" % algorithm])

    _WEIGHTS_IN_CACHE[algorithm] = [float(v) for v in best]

    print("Formation Selector: %s weights, best run, loss %.3e"
          % (algorithm, best_loss))

    return _WEIGHTS_IN_CACHE[algorithm]


### ------------------------------------------------------------------ ###
###  Named constants (previously magic numbers scattered in the code)   ###
### ------------------------------------------------------------------ ###

PORT_COPPELIASIM = 19999   # Port opened by the remote API script inside the scene

NUM_ROBOTS = EVA_Class_bioinspired.NUM_ROBOTS  # Robots in the scene: SWARM_NUM_ROBOTS, three by default

DISTANCE_FORMATION_M = 0.3  # Ideal spacing between neighbours in the formation (m)
### Neighbour distance above which a robot no longer belongs to the swarm.
###
### This is not a free parameter: a robot that falls outside it is declared
### independent, is given DRIFT_ROBOT_FREE_M as its whole command, and can never
### rejoin, because that drift does not move it toward anyone. So the radius has to
### cover the dispersion the mission itself imposes.
###
### The inspection stage is what imposes it. Sending each robot to its own machine
### point leaves the most isolated one 1.81 m from its nearest neighbour, only
### 0.19 m short of the old 2.0 m radius, so any lag during the next stage orphaned
### the tail robot: measured over 384 samples, 4.9 % of them sat above 2.0 m, and
### V0 crossed it in 8 % of samples, V3 in 17 %. The orphaned robot then stalled
### the path planner, which was asked to route it across a wall it had no reason
### to be behind.
###
### 3.5 m covers every dispersion actually observed, with margin: no sample of the
### 384 reached it. And it changes nothing in normal operation, where neighbours
### sit 0.3-1.5 m apart and were already inside the old radius.
###
### The add-new-agent variant keeps its own 2.0 m on purpose: there the radius is
### the joining criterion for a robot that starts outside the swarm, which is a
### different question from how much lag the swarm tolerates in its own members.

RADIUS_SWARM_M = 3.5
DRIFT_ROBOT_FREE_M = -0.02 # Y step applied to a robot that does not belong to the swarm (m)

### PID gains of the orientation controller (see the VSSS pose control paper) ###
PID_KP = 0.8784
PID_KI = 0.0144
PID_KD = 0.0059
DELTA_T_S = 0.05             # Nominal PID sampling period (s)

DECIMALS_POSITION = 4       # Rounding applied to the follower target positions

### ------------------------------------------------------------------------ ###
###  Formation Selector: decoding of the neural network output                ###
###                                                                           ###
###  True  = the scheme the network was actually TRAINED with, and the one    ###
###          described in the paper: inputs normalized by NORMALIZACION_      ###
###          ENTRADAS, softmax over the three logits and argmax as decision.  ###
###          argmax indexes type_formation_base_data directly, so the output  ###
###          is always a valid formation.                                     ###
###                                                                           ###
###  False = the previous deployment scheme: raw inputs, an independent       ###
###          sigmoid per output neuron, round() to three bits and a lookup    ###
###          table. That table has gaps -- (0,1,1) is missing -- and can      ###
###          return code 4, which indexes past the end of a 3-item list.      ###
###          Kept only to reproduce results measured before this change.      ###
###                                                                           ###
###  The two schemes DO NOT agree: with the same PSO weights they select a    ###
###  different formation in all four zones of scenario 9.                     ###
### ------------------------------------------------------------------------ ###

SELECTOR_SOFTMAX = True
### Divisors applied to the three inputs before the network sees them. They are
### the arena dimensions, 100 m2 of floor and 10 m of span, and they must match
### AREA_MAX_M2 and OPENING_MAX_M in Selector_Data.py: the network was trained on
### inputs scaled that way, and a different divisor here would feed it numbers it
### has never seen. The previous value, 20 for the area, belonged to the old
### hand-written tables.

### Updated for the real building mapped with SLAM, 23.65 by 26.45 m. The
### simulated floor was [100.0, 10.0, 10.0]; put those back together with
### AREA_MAX_M2 and OPENING_MAX_M of Selector_Data.py to rerun the simulated
### campaigns. The two files must always be changed together.

NORMALIZATION_ENTRIES = [625.5, 26.45, 26.45]

### Bounds of the arena, used when searching for a usable slot. The simulated
### floor was the square (0, 10) on both axes, which is written here instead of
### being buried in the search: the real map starts at negative coordinates, so
### a hard-coded 0 silently rejected most of it.

LIMITS_ARENA = (-5.49, 18.16, -15.40, 11.05)

### Occupancy grid the descriptors are read from. When this is None the spans
### come from the analytic rectangles of Scenery.py, which is what the simulated
### campaigns use. Set it to a map yaml to run on a real building: the selector
### then sees the same descriptors build_selector_dataset_pioneer.py labelled.

MAP_OCCUPANCY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
    "pioneer_aria_slam", "maps", "mapa_pioneer_2026_10_04_edit.yaml")

_grid_occupancy = None


def grid_of_the_map():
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


def descriptors_at(x, y, rectangles):
    """
    The three selector inputs at a point, from the map when one is configured and
    from the scene rectangles otherwise.

    Argument order matches Free_Space.descriptors, which returns area first.

    Arguments:

        x, y       (Float)      = point in the map frame
        rectangles (List Tuple) = fallback obstacles, for the simulated scenes

    Return:

        (Float, Float, Float) = area, span along x, span along y
    """
    grid = grid_of_the_map()

    if grid is None:
        return Free_Space.descriptors(x, y, rectangles)

    span_x, span_y, area = grid.descriptors(x, y)

    return area, span_x, span_y

### Start the simulation automatically after connecting. The scenes stop the  ###
### simulation when the last client disconnects, which would otherwise leave  ###
### every run reading positions from a stopped scene.                         ###
STARTUP_SIMULATION = True

### ------------------------------------------------------------------------ ###
###  Formation switching hysteresis                                           ###
###                                                                           ###
###  The zone a robot belongs to is decided by hard thresholds, so a robot     ###
###  sitting on a boundary crosses it back and forth and the selector answers  ###
###  a different formation on every step. Measured on scenario 1: the swarm    ###
###  alternated Line_y / n-gone on consecutive steps, so the target geometry   ###
###  never stayed still long enough for the robots to converge to it.          ###
###                                                                           ###
###  A new formation is now adopted only after the selector has proposed it    ###
###  STEPS_CONFIRMATION_FORMATION times in a row. 1 disables the hysteresis    ###
###  and restores the previous behavior.                                      ###
### ------------------------------------------------------------------------ ###

STEPS_CONFIRMATION_FORMATION = 3

### Waypoints of the leader's route the selector looks ahead. Tied to the
### hysteresis on purpose: a switch is adopted STEPS_CONFIRMATION_FORMATION
### waypoints after it is first proposed, so asking about the space that far
### ahead makes the new formation take effect as the leader enters it. On the
### logged route of scenario_test_factory_1, 3 put the switch exactly where the
### corridor begins; 4 put it one waypoint early.

LOOKAHEAD_SELECTOR_POINTS = STEPS_CONFIRMATION_FORMATION

### ------------------------------------------------------------------------ ###
###  Leaving a corridor: relax only once the whole swarm is out               ###
###                                                                           ###
###  The anticipated point is right for entering a narrow space: the swarm    ###
###  has to be in line before it gets there. It is wrong for leaving one. As  ###
###  soon as that point clears the corridor the selector proposes n-gone      ###
###  while the robots behind the leader are still inside, and the n-gone      ###
###  slots put them against the walls or on the far side of an obstacle.      ###
###  Measured on the manual run of scenario_test_factory_1 on 2026-09-13:     ###
###  EVA_0#0 scraped the block leaving the horizontal corridor, and at the    ###
###  exit of the vertical aisle EVA_0 was left under the central bar, with    ###
###  its slot on the other side, and never reached its inspection point.      ###
###                                                                           ###
###  Watching only the last robot is not enough. At that exit the last robot  ###
###  had already left the aisle below and the anticipated point had left it   ###
###  above, while the leader and the middle robot were still inside: the      ###
###  aisle is 1 m long, about the length of the swarm in Line_y.              ###
###                                                                           ###
###  A switch that tightens the formation (n-gone to a line, or one line to   ###
###  the other at a corner) is still decided at the anticipated point. A      ###
###  switch to n-gone is adopted only when the selector also answers n-gone   ###
###  at the measured position of every robot and at every waypoint of the    ###
###  leader's route from the last robot up to the anticipated point, so a     ###
###  short narrowing between two robots is not missed either.                 ###
### ------------------------------------------------------------------------ ###

RELAX_WITH_WHOLE_SWARM = True

### A robot stuck inside would otherwise hold the swarm in line indefinitely.
### Past this many waypoints of waiting the switch is adopted anyway, and the
### log says so. It has to sit well above a normal exit: replayed on the manual
### run of factory_1, the last robot needed exactly 10 waypoints to leave the
### horizontal corridor after n-gone was first confirmed, because it trails the
### leader by up to 1.3 m. A limit of 10 would have fired on a slightly slower
### run with that robot still inside.

WAIT_MAXIMUM_RELAX_POINTS = 20

### How far back along the leader's route a robot is looked for. Waypoints of
### scenario_test_factory_1 are about 0.2 m apart and the last robot was measured
### up to 1.3 m behind the leader, so 15 waypoints (about 3 m) leave margin
### without matching an earlier pass through the same place.

WINDOW_QUEUE_POINTS = 15

### Order of the robots in every position list, leader last ###

NAMES_ROBOTS = EVA_Class_bioinspired.names_of_robots(NUM_ROBOTS)

### ------------------------------------------------------------------------ ###
###  Formation Controller: cost function used to place the followers          ###
###                                                                           ###
###  V0 (CONTROL_2D = False) reproduces the original controller: one PSO call  ###
###     per axis, each minimising the distance to the FIRST neighbour only.    ###
###     That problem is |A - (B + step)|, convex and with a closed-form        ###
###     solution, so the optimizer has nothing to search for.                  ###
###                                                                           ###
###  V1..V4 (CONTROL_2D = True) optimise (dx, dy) together against EVERY       ###
###     neighbour inside the swarm radius, optionally penalising agents that   ###
###     come closer than DISTANCE_SAFETY_M. The repulsion term removes     ###
###     convexity, which is what justifies a population-based optimizer.       ###
###                                                                           ###
###  Ablation used in the paper:                                              ###
###     V1 : COHESION_GLOBAL = True , WEIGHT_COLLISION = 0                       ###
###     V2 : COHESION_GLOBAL = True , WEIGHT_COLLISION > 0                       ###
### ------------------------------------------------------------------------ ###

### Infrared ring: four proximity sensors per robot, mounted in a frontal fan.
### The mounting angles were measured from the scene; SIGN_ANGLE_IR flips the
### sign convention in one place if the validation run shows it is inverted.

NAMES_SENSORS_IR = [["sensor%d_%s" % (s, name) for s in range(1, 5)] for name in NAMES_ROBOTS]

ANGLES_IR_DEG = [55.0, 20.0, -15.0, -42.0]
SIGN_ANGLE_IR = 1.0
### The threshold has to cover a whole step plus the safety margin
### (STEP_MAX_FOLLOWER_M 0.40 + SAFE_DISTANCE_OBSTACLE_M 0.08), otherwise
### an obstacle sitting just outside it is invisible and a single full step
### lands inside it: at 0.30 m an obstacle 0.30 m away was not charged at all
### and the optimizer chose a 0.40 m step straight through it.
THRESHOLD_IR_M = 0.50            # obstacles closer than this are charged

### Calibrated on the case that actually breaks a run: a robot facing a wall
### head-on, with all four sensors detecting. An earlier calibration used only the
### two middle sensors, understated the cost by about half, and let a follower get
### pinned against a wall while the swarm left.
###
### Safety no longer depends on this weight, which is now only about how smoothly
### the robot slows down; a step that would break the safety distance is rejected
### by the constraint inside cost_obstacles_ir whatever the weight is.
###
### Measured head-on, step toward the leader (a clear path gives 0.40):
###   0.2 -> 0.45 m 0.380 | 0.35 m 0.276 | brakes too late, cuts the margin fine
###   0.5 -> 0.45 m 0.307 | 0.35 m 0.184 | 0.25 m 0.072 | 0.15 m 0.000
###   1.0 -> 0.45 m 0.126 | 0.35 m 0.014 | stalls while the obstacle is still far
###
### At 0.5 a robot recovering from a large lag and one already in formation brake
### almost identically, so the term does not single out the recovery phase, which
### is where the previous formulation cost the most.
WEIGHT_OBSTACLES = 0.5         # > 0 activates the infrared obstacle term (w3)
WEIGHT_TURN = 0.0               # > 0 activates the turning cost (w4)

CONTROL_2D = True             # switch to True to use the 2D controller
COHESION_GLOBAL = True        # False = only the first neighbour, as in V0
WEIGHT_COHESION = 1.0
### Inter-agent separation, enforced as a hard constraint when WEIGHT_COLLISION > 0.
###
### The value is not a tuning knob: read from the scene, the EVA platform measures
### 0.081 m by 0.204 m, so it circumscribes a disc of 0.219 m and two robots closer
### than that can overlap depending on their relative orientation. Rounding up
### gives 0.22 m, which still leaves margin against the 0.30 m the linear
### formations command and the 0.42 m of the n-gon.
###
### The constraint was verified to bind exactly and to leave a swarm already in
### formation undisturbed: with cohesion pointing straight through a neighbour, the
### worst of nine optimizer runs stopped at 0.2200 m, and in formation the largest
### deviation from the unconstrained step was 0.019 m.
###
### Measured over the 2788 samples of the completed campaign, neighbours sat a
### median 0.64 m apart and only 1.1 % of samples fell below this distance, with a
### minimum of 0.136 m: those were genuine overlaps that the constraint prevents.

WEIGHT_COLLISION = 1.0           # > 0 activates the inter-agent constraint
DISTANCE_SAFETY_M = 0.22  # minimum centre-to-centre separation (m)


### ------------------------------------------------------------------------- ###
### Ablation overrides                                                          ###
### ------------------------------------------------------------------------- ###
###
### The four knobs above define the ablation variants, and editing the file by
### hand between runs is how a variant silently gets mislabelled. They can be set
### from the environment instead, so a batch of runs is reproducible from a script
### and the file always keeps the defaults the paper reports:
###
###     SWARM_CONTROL_2D=0 python main_coppeliasim.py          -> V0 baseline
###     SWARM_WEIGHT_OBSTACLES=0 python main_coppeliasim.py     -> V1, no obstacles
###
### Anything unset keeps the value written above.


def _read_bool(name, per_default):
    """Reads a boolean override, accepting 0/1, true/false, yes/no."""

    raw = os.environ.get(name)

    if raw is None:
        return per_default

    return raw.strip().lower() in ("1", "true", "yes", "si", "on")


def _read_float(name, per_default):
    """Reads a float override, ignoring anything that does not parse."""

    raw = os.environ.get(name)

    if raw is None:
        return per_default

    try:
        return float(raw)
    except ValueError:
        print(f"WARNING: {name}={raw!r} is not a number; using {per_default}.",
              flush=True)
        return per_default


### Clearance is logged even when the obstacle term is off. Without this the
### variants that do not use the infrared ring produce no safety column, and the
### trade the obstacle term is supposed to make cannot be checked against anything.

MEASURE_CLEARANCE = _read_bool("SWARM_MEASURE_CLEARANCE", True)

CONTROL_2D = _read_bool("SWARM_CONTROL_2D", CONTROL_2D)
COHESION_GLOBAL = _read_bool("SWARM_GLOBAL_COHESION", COHESION_GLOBAL)
WEIGHT_OBSTACLES = _read_float("SWARM_WEIGHT_OBSTACLES", WEIGHT_OBSTACLES)
WEIGHT_TURN = _read_float("SWARM_WEIGHT_TURN", WEIGHT_TURN)
WEIGHT_COLLISION = _read_float("SWARM_WEIGHT_COLLISION", WEIGHT_COLLISION)

### A very large radius disables the abandonment rule entirely, which is
### what a swarm of permanent members wants: the "independent robot" state
### belongs to the add-new-agent variant, which keeps its own constant.

RADIUS_SWARM_M = _read_float("SWARM_RADIUS", RADIUS_SWARM_M)

### SWARM_RELAX_ALL=0 restores relaxing on the leader's anticipated point alone ###

RELAX_WITH_WHOLE_SWARM = _read_bool("SWARM_RELAX_ALL", RELAX_WITH_WHOLE_SWARM)

### Robot that starts outside the swarm in the incorporation experiment. It drives
### along its own route and joins the chain, as the tail, once a member is within
### RADIUS_SWARM_M, the radius that already decides membership in the formation
### controller. Empty: every robot is a member from the start, as in the campaigns.

AGENT_FREE = os.environ.get("SWARM_FREE_AGENT", "").strip()

if AGENT_FREE and AGENT_FREE not in NAMES_ROBOTS[:-1]:
    raise ValueError("SWARM_FREE_AGENT=%r must be a follower of %s" % (AGENT_FREE, NAMES_ROBOTS))

### How far along its own route the free agent is sent at every step: one follower
### step. Moving from route point to route point it advanced about 0.15 m per step,
### less than the 0.2 m of the leader, and could not catch up with the swarm.

LOOKAHEAD_AGENT_FREE_M = Bioinspired_Algorithm.STEP_MAX_FOLLOWER_M

### Clearance kept from the scene objects by the route of the free agent: the reach
### of the reactive avoidance. Set points 0.20-0.25 m from the block were pushed off
### by the avoidance and left 0.16-0.17 m short, just outside the arrival radius, so
### every step of the lower corridor ran out of control iterations.

CLEARANCE_PATH_AGENT_FREE_M = EVA_Class_bioinspired.INFLUENCE_AVOIDANCE_M

### Distance to its slot beyond which the incorporated agent drives straight to the
### slot, as a follower close to its slot does in the regrouping. With bounded
### formation steps and the 0.15 m arrival radius it gained about 0.05 m per step
### on its slot and ended the stage 0.78 m behind it.

DISTANCE_APPROXIMATION_M = 2 * DISTANCE_FORMATION_M

### Leader failure experiment. In the stage given by SWARM_LEADER_FAILURE_STAGE (0: no
### failure) the leader stops at SWARM_LEADER_FAILURE_FRACTION of its route: its wheels
### are cut and it is left where it stands, as one more obstacle. Nothing is told to
### the swarm; it notices because the leader stops advancing along its route.

### The fraction is measured along the route of that stage. In stage 2 of factory_1
### half the route falls inside the 0.90 m corridor between the central block and the
### wall: a robot left standing there leaves gaps of 0.31 m and 0.37 m, and a robot is
### 0.22 m wide, so the swarm can only pass it with clearances of 0.04 to 0.07 m, below
### the hard margin of the avoidance. At 0.7 the leader stops where the corridor opens
### into the room, with 1.14 m of free width, and the takeover is what the run measures.

FAILURE_LEADER_STAGE = int(_read_float("SWARM_LEADER_FAILURE_STAGE", 0))
FAILURE_LEADER_FRACTION = _read_float("SWARM_LEADER_FAILURE_FRACTION", 0.7)

### Ablation of the Formation Selector. With SWARM_FIXED_FORMATION set to one of the
### formations the selector is bypassed and the swarm holds that formation everywhere,
### the regrouping slots included, so the benefit of choosing the formation can be
### measured against not choosing it. Empty (the default): the selector decides.

INDEX_FORMATION = {"n-gone": 0, "Line_x": 1, "Line_y": 2}

FORMATION_FIXED = os.environ.get("SWARM_FIXED_FORMATION", "").strip()

if FORMATION_FIXED and FORMATION_FIXED not in INDEX_FORMATION:
    raise ValueError("SWARM_FIXED_FORMATION=%r must be one of %s"
                     % (FORMATION_FIXED, list(INDEX_FORMATION)))

### Waypoints in a row without progress before the leader counts as failed, and the
### displacement below which it is not advancing. Waypoints of the leader route are
### 0.2 m apart, so a leader that is moving covers more than this on every one.

STEPS_DETECTION_FAILURE = 2
ADVANCE_MINIMUM_LEADER_M = 0.05

### ------------------------------------------------------------------------ ###
###  Targets anchored on the step the neighbours ahead are commanded to take  ###
###                                                                           ###
###  In the five runs of scenario 1 neighbours settled 0.64 m apart where the ###
###  linear formations ask for 0.30 m, and the set points the PSO issued were ###
###  already that far apart. The targets were built from where each neighbour###
###  stood before moving, while all robots move at once: a follower chased    ###
###  the leader's previous waypoint (0.20 m of lag) and the position that     ###
###  neighbour stopped at, 0.147 m short of its own set point, so the steady  ###
###  spacing was d + 0.20 + 0.147 = 0.647 m.                                  ###
###                                                                           ###
###  Each neighbour ahead now counts at its measured position plus the step   ###
###  it is commanded to take in this same step, bounded like a follower step. ###
###  The inter-agent constraint is checked there too, since that is where the ###
###  teammate will be when both steps end. A neighbour that did not reach its ###
###  previous set point may be stuck, so it counts where it stands.           ###
###                                                                           ###
###  Replayed offline with the real PSO and the real reactive avoidance       ###
###  (offline tests of the working copy): formation error 0.340 -> ###
###  0.002 m in Line_x, 0.328 -> 0.001 m in Line_y and 0.268 -> 0.002 m in    ###
###  n-gon. It needs the formation-phase teammate distances of               ###
###  EVA_Class_bioinspired (INFLUENCE_TEAMMATE_FORMATION_M): with the       ###
###  distances used for obstacles the followers are held back at 0.32 m and   ###
###  36 of 40 steps run out of iterations.                                    ###
### ------------------------------------------------------------------------ ###

TARGETS_IN_STEP_SORTED = _read_bool("SWARM_ORDERED_ANCHOR", True)
MARGIN_ARRIVAL_ANCHOR_M = 0.02

### Sense of the formation along each axis.
###
### The offsets are fixed to the world axes, so whether the followers trail the
### leader depends on the sense in which it moves. signal_formation used to be a
### single sign for both axes, inverted in main_coppeliasim.py only when a follower
### ended an inspection closer to the next goal than the leader. That rule never
### looked at the motion: it matched the reversal in scenario_test_factory_1 by
### coincidence, and in scenario_test_factory_6 it never fired, so in stages 3 and 4
### every formation target fell ahead of the leader (13 contacts and 37 missed
### waypoints in stage 3 of one run). Each axis is now mirrored by the sense in which
### the leader route advances along it over the stage; a displacement smaller than
### UMBRAL_SENTIDO_M keeps the previous sign, since along that axis the route does
### not advance and the sign of a few centimetres would be noise. In
### scenario_test_factory_1 this gives the same signs as the old rule in all four
### stages, checked on the logged runs.

SIGN_PER_DIRECTION = _read_bool("SWARM_SIGN_DIRECTION", True)
THRESHOLD_DIRECTION_M = 0.5


def signs_per_direction(path_leader, signal_formation_previous=1, threshold=THRESHOLD_DIRECTION_M):
    """"
    Sign of the X and Y formation offsets for a stage, from the leader route.

    Arguments:

        path_leader            (List)             = [x list, y list] of the route
        signal_formation_previo (Integer or Tuple) = signs of the previous stage
        threshold                 (Float)            = net displacement below which an
                                                    axis keeps its previous sign (m)

    Return:

        (Tuple Integer) = (sx, sy)
    """""
    sign_x, sign_y = MetricsFormation.signs_formation(signal_formation_previous)

    dx = path_leader[0][-1] - path_leader[0][0]
    dy = path_leader[1][-1] - path_leader[1][0]

    if dx > threshold:
        sign_x = 1
    elif dx < -threshold:
        sign_x = -1

    if dy > threshold:
        sign_y = 1
    elif dy < -threshold:
        sign_y = -1

    return (sign_x, sign_y)

### ------------------------------------------------------------------------ ###
###  Regrouping before the formation phase                                    ###
###                                                                           ###
###  Every stage after the first starts with the swarm scattered over the     ###
###  machines it has just inspected, and the formation phase has no planner   ###
###  for the followers: each one heads in a straight line for its slot, and a ###
###  machine in between can leave it where it is. On the run of 2026-09-13    ###
###  EVA_0#0 started stage 2 between two machines, stopped following the      ###
###  leader around the fourth waypoint, fell more than RADIUS_SWARM_M behind ###
###  and was declared independent, so stages 3 and 4 would have started with  ###
###  the swarm split.                                                         ###
###                                                                           ###
###  Before the formation phase of every stage after the first, each follower ###
###  is now driven by the path planner to its slot around the leader's first  ###
###  waypoint, in the formation the selector gives for the start of the       ###
###  stage, while the leader holds its position.                              ###
### ------------------------------------------------------------------------ ###

REGROUP_BEFORE_FORMATION = _read_bool("SWARM_REGROUP", True)

### Clearance a regroup slot keeps from every obstacle: above the planner's own
### margin (MARGIN_OBSTACLE_M, 0.2 m), inside which its cost has no gradient.

CLEARANCE_REGROUPING_M = 0.25

### A route that starts inside that band cannot climb out of it, so a robot
### closer than this to an obstacle is routed from the nearest point that is
### not, and drives there first.

CLEARANCE_STARTUP_PP_M = 0.22

### A follower already this close to its slot is sent straight to it ###

DISTANCE_WITHOUT_PLAN_M = 0.4

### Half the robot body, for checking that a straight segment is drivable ###

RADIUS_ROBOT_M = 0.11

### Distance a regroup route keeps from the robots holding still while it runs.
### Bodies touch at 0.22 m; the robots follow the segments between waypoints
### only approximately, hence the margin.
###
### The other robots are not handed to the planner as obstacles. Tried first: its
### search is greedy, and at the start of stage 3 of factory_1 the slot of EVA_0
### lies in a pocket between the arena wall, the leader and the slot of EVA_0#0,
### so the route ran into the box of the leader and the planner spent its 50000
### steps there for minutes. Routes are planned against the scenario alone and
### the segments that pass too close to a robot are then bent around it.

DISTANCE_STEP_ROBOTS_M = 0.35

### ------------------------------------------------------------------------ ###
###  Which robot the distances are sized for                                  ###
###                                                                           ###
###  Every distance above was measured on the EVA, a disc of 0.11 m. A        ###
###  Pioneer 3-AT is 0.280 m. Running the EVA numbers on a Pioneer puts the   ###
###  swarm 0.30 m apart when the calibration campaign was built around        ###
###  1.162 m, and lets two bodies 0.56 m wide close to a 0.22 m safety        ###
###  distance, which is inside each other.                                    ###
###                                                                           ###
###  The spacing is the one the whole pilot is built on. The safety distance  ###
###  is two body radii, which is contact. THRESHOLD_IR_M is tied to the       ###
###  reactive layer rather than scaled blindly: an obstacle at 0.68 m from    ###
###  the centre has 0.40 m of clearance, which is exactly where               ###
###  INFLUENCE_AVOIDANCE_M starts to push, so the optimizer charges for what  ###
###  the reactive layer is already reacting to and not for more.              ###
###                                                                           ###
###  SWARM_ROBOT=eva restores every value for the simulated campaigns.        ###
### ------------------------------------------------------------------------ ###

ROBOT_PROFILE = os.environ.get("SWARM_ROBOT",
                               "pioneer" if MAP_OCCUPANCY else "eva")

if ROBOT_PROFILE == "pioneer":

    DISTANCE_FORMATION_M = 1.162
    DISTANCE_SAFETY_M = 0.56
    THRESHOLD_IR_M = 0.68

    RADIUS_ROBOT_M = 0.280
    CLEARANCE_STARTUP_PP_M = 0.40
    DISTANCE_STEP_ROBOTS_M = 0.90

    ### Derived from DISTANCE_FORMATION_M further up, so it has to be computed
    ### again here or it keeps the EVA spacing while everything else moves.

    DISTANCE_APPROXIMATION_M = 2 * DISTANCE_FORMATION_M

    ### Membership in the swarm is a distance, and a distance means nothing
    ### without the spacing it is measured in. 3.5 m is 11.7 spacings for the
    ### EVA and only 3.0 for a Pioneer, so a follower that falls 3.6 m behind
    ### stops being a follower and drifts away as a free agent. On the second
    ### pilot run the follower was deliberately left 8 m behind and regrouped;
    ### under the unscaled value it would not have. The ratio is kept instead
    ### of the metres, and the environment can still override it.

    RADIUS_SWARM_M = _read_float("SWARM_RADIUS",
                                 3.5 * DISTANCE_FORMATION_M / 0.3)


### Extra rounds of MAX_ITER_WAYPOINT iterations granted at the last point of a
### route. Routes of 3 to 5 waypoints have segments of 2 m, longer than a robot
### covers in one round (about 1 m): in stage 1 of that same run EVA_0#0 was
### left 0.53 m short of its inspection point when its route ran out.

ROUNDS_EXTRA_ARRIVAL_MAX = 5

### Reactive avoidance in the phases that drive robots to points, regroup and
### inspection (see INFLUENCE_AVOIDANCE_M in EVA_Class_bioinspired).
### SWARM_AVOIDANCE=0 turns it off.

AVOIDANCE_REACTIVE = _read_bool("SWARM_AVOIDANCE", True)

### The same avoidance while the followers keep formation. The PSO still chooses
### where each follower goes, with the same cost and constraints; this only bends
### the way there. Those constraints check the point a step ends at against where
### the other robots are, never the straight line to it, so a follower heading for
### a safe point could still brush the leader or a machine on the way: all three
### contacts of rep98 happened in this phase. The leader is left out, since it
### follows the planned route the formation is built on.
### SWARM_AVOIDANCE_IN_FORMATION=0 turns it off.

AVOIDANCE_IN_FORMATION = _read_bool("SWARM_AVOIDANCE_IN_FORMATION", True)


def simulation_running(clientID):
    """
    Whether the scene is actually simulating.

    The obvious check is wrong in a way that fails silently. simxGetInMessageInfo
    reports on the LAST MESSAGE RECEIVED, so on a fresh connection there is nothing
    to report and it answers -1 with a zeroed state; after a real exchange it
    answers 1, not the 0 that every other call in this API uses for success. Gating
    on "returnCode == 0" therefore reads a running simulation as stopped, which is
    why the automatic start never fired and runs began against a frozen scene.

    So the state word is only consulted after forcing an exchange, and its return
    code is deliberately ignored: the bit is the answer.

    Arguments:

        clientID (Integer) = remote API client

    Return:

        (Boolean) = True when the simulation is running
    """
    ### Forces a round trip, so the state word below refers to this instant ###

    sim.simxGetPingTime(clientID)

    _, state_server = sim.simxGetInMessageInfo(
        clientID, sim.simx_headeroffset_server_state)

    return bool(state_server & 1)


def handles_of_swarm(clientID, names_bodies):
    """
    Every scene handle that belongs to one of the swarm robots.

    Why this is needed
    ------------------
    The infrared ring cannot tell a wall from a teammate, and the formation asks
    the robots to stand DISTANCE_FORMATION_M apart, which is inside THRESHOLD_IR_M.
    Left unfiltered, the obstacle term therefore charges a robot for being exactly
    where the formation wants it, and the swarm settles further apart than asked.

    Filtering by name does not work: a neighbour's ring sees shapes called 'Shape',
    'Cylinderi' or 'Spheret', none of which carry the robot name. So membership is
    resolved structurally, by walking each object up to its root.

    Arguments:

        clientID        (Integer)     = remote API client
        nombres_cuerpos (List String) = body name of each robot in the swarm

    Return:

        (Set Integer) = handles to ignore when reading the infrared ring
    """
    roots = set()

    for name in names_bodies:
        returnCode, handle = sim.simxGetObjectHandle(
            clientID, name, sim.simx_opmode_blocking)
        if returnCode == 0:
            roots.add(handle)

    if not roots:
        return set()

    returnCode, handles, _, _, _ = sim.simxGetObjectGroupData(
        clientID, sim.sim_appobj_object_type, 0, sim.simx_opmode_blocking)

    if returnCode != 0:
        return roots

    ### One parent lookup per object, done once per run. The alternative,
    ### asking again on every detection, would pay it inside the control loop.

    parent = {}

    for handle in handles:
        code, reference = sim.simxGetObjectParent(
            clientID, handle, sim.simx_opmode_blocking)
        parent[handle] = reference if code == 0 else -1

    of_swarm = set()

    for handle in handles:

        current = handle
        visited = set()

        while current not in (-1, None) and current not in visited:
            if current in roots:
                of_swarm.add(handle)
                break
            visited.add(current)
            current = parent.get(current, -1)

    return of_swarm | roots


def read_infrared(clientID, handles_robot, threshold, handles_ignore=None):
    """
    Free distance reported by one robot's infrared ring.

    Arguments:

        clientID      (Integer)      = remote API client
        handles_robot (List Integer) = the four sensor handles of this robot
        threshold        (Float)        = readings at or beyond this count as clear
        handles_ignorar (Set Integer) = objects that are not obstacles, typically
                                        the other robots of the swarm

    Return:

        (List Float) = distance per sensor, or None where nothing is in range
    """
    readings = []
    ignore = handles_ignore or set()

    for handle in handles_robot:

        if handle is None:
            readings.append(None)
            continue

        returnCode, detects, point, object, normal = sim.simxReadProximitySensor(
            clientID, handle, sim.simx_opmode_buffer)

        if returnCode != 0 or not detects:
            readings.append(None)
            continue

        ### A teammate standing at its formation slot is not an obstacle ###

        if object in ignore:
            readings.append(None)
            continue

        distance = math.sqrt(point[0] ** 2 + point[1] ** 2 + point[2] ** 2)
        readings.append(distance if distance < threshold else None)

    return readings


def targets_of_formation(x_position_robot, y_position_robot, k,
                           optimum_x_aux, optimum_y_aux, radius=RADIUS_SWARM_M,
                           only_first_neighbor=False):
    """"
    Where robot k should be, according to each neighbour that constrains it.

    The formation offsets are defined as a chain (each robot relative to the one
    ahead of it), so the position of robot k relative to the leader is obtained by
    accumulating the offsets backwards:

        rel[n-1] = (0, 0)                        the leader
        rel[i]   = rel[i+1] - optimum[i]

    With those relative positions, the target that neighbour j imposes on robot k is

        target = pos[j] + (rel[k] - rel[j])

    which for j = k+1 collapses to the original pos[k+1] - optimum[k].

    Arguments:

        x_position_robot, y_position_robot (List Float) = measured positions
        k                     (Integer)    = robot being controlled
        optimum_x_aux, optimum_y_aux (List Float) = per-robot formation offsets
        radius                 (Float)      = only neighbours closer than this count
        only_first_neighbor    (Bool)       = True reproduces the V0 behavior

    Return:

        (List Tuple) = one (x, y) target per constraining neighbour
    """""
    n = len(x_position_robot)

    ### Position of every robot relative to the leader ###

    rel_x = [0.0] * n
    rel_y = [0.0] * n

    for i in range(n - 2, -1, -1):
        rel_x[i] = rel_x[i + 1] - optimum_x_aux[i]
        rel_y[i] = rel_y[i + 1] - optimum_y_aux[i]

    targets = []

    for j in range(n):

        if j == k:
            continue

        ### Only neighbours ahead of k constrain it, as in the original chain ###

        if j < k:
            continue

        distance = math.sqrt((x_position_robot[j] - x_position_robot[k]) ** 2 +
                              (y_position_robot[j] - y_position_robot[k]) ** 2)

        if distance > radius:
            continue

        targets.append((x_position_robot[j] + (rel_x[k] - rel_x[j]),
                          y_position_robot[j] + (rel_y[k] - rel_y[j])))

        if only_first_neighbor:
            break

    return targets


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
    print(f"[{stage_txt}] step {step:3d}/{total_steps}  "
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
            self.C = constant C value used on the Swarm_controller_Classic more information see the Georgia tech course
            self.W = constant W value used on the Swarm_controller_Classic more information see the Georgia tech course
        """""

        self.C = 0.004
        self.W = 0.06
        self.Tolerance = 0.3

        ### Formation-quality log, filled during Swarm_positions and exported by
        ### the caller. Measured from real positions, so it has no artificial cap.

        self.record_formation = MetricsFormation.RecordFormation(NUM_ROBOTS)

        ### Filled by connect_EVA ###

        self.handles_ir = []
        self.handles_swarm = set()
        self.handles_chasis = []

        ### Members of the swarm as physical indices in chain order, leader last.
        ### None until the first formation phase builds it (see AGENTE_LIBRE).

        self.members = None
        self.t_joining = None
        self.joining_in_tolerance = False

        ### Robots whose wheels are cut, and the flag that asks main_coppeliasim.py
        ### for a new leader route once the leadership has been reassigned.

        self.stopped = []
        self.replanificar_leader = False
        self.t_failure = None
        self.t_detection = None

    def agent_free_joined(self):
        """True when there is no free agent or it has already joined the swarm."""

        if not AGENT_FREE:
            return True

        return self.members is not None and NAMES_ROBOTS.index(AGENT_FREE) in self.members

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


        names = NAMES_ROBOTS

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

        ### Warn when the simulation is not running: handles exist but nothing will move ###

        if not simulation_running(clientID):

            if STARTUP_SIMULATION:

                ### The scenes stop the simulation when the last client disconnects,
                ### so every reconnection finds it stopped. Start it here instead of
                ### requiring a manual PLAY between runs.

                sim.simxStartSimulation(clientID, sim.simx_opmode_blocking)
                time.sleep(1.5)

                if simulation_running(clientID):
                    print("Simulation started automatically.", flush=True)
                else:
                    print("WARNING: the simulation could not be started. Press PLAY in CoppeliaSim.", flush=True)
            else:
                print("WARNING: the CoppeliaSim simulation is NOT running (press PLAY). "
                      "The robots will not move and the positions read will not be valid.", flush=True)

        ### One (left motor, right motor, body) handle triple per robot ###

        robots = [tuple(handles[3 * i:3 * i + 3]) for i in range(len(names))]

        ### Infrared handles are kept on the instance instead of widening the
        ### return tuple, so no caller has to change. Streaming is primed here so
        ### that later reads are buffered and cost ~0 ms.

        self.handles_ir = []
        self.handles_chasis = [body for (_, _, body) in robots]

        for names_robot in NAMES_SENSORS_IR:

            handles_robot = []

            for name in names_robot:
                returnCode, handle = sim.simxGetObjectHandle(clientID, name, sim.simx_opmode_blocking)
                handles_robot.append(handle if returnCode == 0 else None)
                if returnCode == 0:
                    sim.simxReadProximitySensor(clientID, handle, sim.simx_opmode_streaming)

            self.handles_ir.append(handles_robot)

        for handle in self.handles_chasis:
            sim.simxGetObjectOrientation(clientID, handle, -1, sim.simx_opmode_streaming)

        if any(h is None for row in self.handles_ir for h in row):
            print("WARNING: infrared sensors are missing from the scene; the obstacle "
                  "term will stay inactive.", flush=True)

        ### Resolved once per run: without it the obstacle term charges a robot
        ### for the neighbour it is trying to keep formation with, because
        ### DISTANCE_FORMATION_M (0.30 m) sits inside THRESHOLD_IR_M (0.35 m).

        if WEIGHT_OBSTACLES > 0.0 or MEASURE_CLEARANCE:
            self.handles_swarm = handles_of_swarm(clientID, list(names))
            print(f"Teammate filter: {len(self.handles_swarm)} swarm "
                  f"handles excluded from the obstacle term.", flush=True)
        else:
            self.handles_swarm = set()

        ### Send the handlers and the ID client ###

        return clientID, robots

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

    def Swarm_Controller_Bioinspired(self, x_position_robot, y_position_robot, k, type_formation, AU_swarm, signal_formation,
                                     phi_robot=0.0, readings_ir=None):

        """""
        Swarm_Controller_Bioinspired =  present other way to controller swarm using the bioisnpired algorithm PSO, MFO, CPO and MESSI, today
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
        object_MESSI_Controller = Bioinspired_Algorithm.MESSI()
        object_CPO_Controller = Bioinspired_Algorithm.CPO()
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

            sign_x, sign_y = MetricsFormation.signs_formation(signal_formation)

            if type_formation == "n-gone":

                n = len(x_position_robot)

                ### Alternating zigzag for every swarm size. With three robots it is the
                ### isosceles triangle of the paper, 0.60 m wide and 0.30 m deep; with more
                ### robots the depth stays at 0.30 m and only the extent along the route
                ### grows, so the selector trained for three robots remains valid: in
                ### scenario_test_factory_1 every formation it chooses fits four robots
                ### (204 of 204 samples). The regular polygon used before for n != 3 placed
                ### absolute vertices as chain offsets and did not form a polygon.

                for j in range(n - 1):
                    if invert == 1:
                        optimum_x_aux.append(value_x_line * sign_x)
                        optimum_y_aux.append(-value_y_line * sign_y)
                    elif invert == -1:
                        optimum_x_aux.append(value_x_line * sign_x)
                        optimum_y_aux.append(value_y_line * sign_y)
                    invert = invert * (-1)

                optimum_y_aux.append(0)
                optimum_x_aux.append(0)
                optimum_x = optimum_x_aux[k]
                optimum_y = optimum_y_aux[k]

            ### Select type formation in this case Line ###

            elif type_formation == "Line_x":

                for j in range(len(x_position_robot) - 1):
                    optimum_x_aux.append(value_x_line * sign_x)

                    optimum_y_aux.append(0)

                optimum_y_aux.append(0)

                optimum_x_aux.append(0)

                optimum_x = optimum_x_aux[k]

                optimum_y = optimum_y_aux[k]


            elif type_formation == "Line_y":

                for j in range(len(x_position_robot) - 1):
                    optimum_x_aux.append(0)

                    optimum_y_aux.append(value_y_line * sign_y)

                optimum_y_aux.append(0)

                optimum_x_aux.append(0)

                optimum_x = optimum_x_aux[k]

                optimum_y = optimum_y_aux[k]

            ### Find the best movement to x and y axis using the differents bioinspired algorithms ###

            if CONTROL_2D:

                ### Both axes optimised together against every constraining
                ### neighbour, optionally repelling agents that come too close.
                ### See the CONTROL_2D block for the ablation variants.

                targets = targets_of_formation(
                    x_position_robot, y_position_robot, k,
                    optimum_x_aux, optimum_y_aux,
                    radius=Limit_Swarm,
                    only_first_neighbor=not COHESION_GLOBAL)

                complement_x, complement_y, error_swarm_x = object_PSO_Controller.PSO_Controller_2D(
                    x_position_robot, y_position_robot, k, targets,
                    weight_cohesion=WEIGHT_COHESION,
                    weight_collision=WEIGHT_COLLISION,
                    distance_safety=DISTANCE_SAFETY_M,
                    weight_obstacles=WEIGHT_OBSTACLES,
                    weight_turn=WEIGHT_TURN,
                    phi_robot=phi_robot,
                    readings_ir=readings_ir,
                    angles_ir=[math.radians(a) for a in ANGLES_IR_DEG],
                    threshold_ir=THRESHOLD_IR_M,
                    sign_angle_ir=SIGN_ANGLE_IR)

                error_swarm_y = error_swarm_x

            elif AU_swarm == 'PSO':

                complement_x, error_swarm_x = object_PSO_Controller.PSO_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_PSO_Controller.PSO_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'MFO':

                complement_x, error_swarm_x = object_MFO_Controller.MFO_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_MFO_Controller.MFO_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'MESSI':

                complement_x, error_swarm_x = object_MESSI_Controller.GOAT_Controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_MESSI_Controller.GOAT_Controller(y_position_robot, optimum_y, k, neighbor_final)

            elif AU_swarm == 'CPO':

                complement_x, error_swarm_x = object_CPO_Controller.CPO_controller(x_position_robot, optimum_x, k, neighbor_final)
                complement_y, error_swarm_y = object_CPO_Controller.CPO_controller(y_position_robot, optimum_y, k, neighbor_final)

            point_color = 'B'

        ### update the x and y positions robots ###

        pix_new = x_position_robot[k] + complement_x
        piy_new = y_position_robot[k] + complement_y

        ### send the news x and y positions robots ###

        return pix_new, piy_new, point_color

    def Swarm_positions(self, path_leader, type_formation_base_data, AU_swarm, AU_swarm_formation_controller,
                        select_scene, Position_x, Position_y, signal_formation,
                        stage=None, total_stages=None, path_agent_free=None):
        """""
        Swarm_positions =  is the upper controller to Swarm_Controller_PSO function.

        Arguments:

            x_position_robot (List float)           = X axis position of the all robots
            y_position_robot (List float)           = Y axis position of the all robots
            path_leader      (List float)           = Path used in the leader robot
            type_formation_base_data   (string)     = type of the formation
            etapa            (Integer, optional)    = Current stage, only used for the progress log
            total_stages     (Integer, optional)    = Total stages, only used for the progress log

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
        # x = [0.3278, 0.0774, 0.0002]
        PID_Controller = [PID_KP, PID_KI, PID_KD]
        deltaT = DELTA_T_S
        state = 1
        t_start_stage = time.time()

        print(f"--- Formation tracking: {Point_numbers} points of the leader route ---", flush=True)

        clientID, robots = self.connect_EVA()

        ### Get the position robots ###

        x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)

        x_position_robot_ideal = x_position_robot
        y_position_robot_ideal = y_position_robot

        ### Creat a matrix using all the robots ###

        for k in range(len(x_position_robot)):
            Historic_particles_x.append([])
            Historic_particles_y.append([])
            point_color_hist.append([])
            Historic_particles_real_x.append([])
            Historic_particles_real_y.append([])

        ### Members of the swarm (see AGENTE_LIBRE). Without a free agent every robot
        ### is a member, the member lists below are the full lists, and the formation
        ### is computed exactly as before. The free agent follows ruta_agente_libre
        ### until a member is within RADIUS_SWARM_M, and then joins as the tail.

        if self.members is None:
            self.members = [i for i in range(len(robots)) if NAMES_ROBOTS[i] != AGENT_FREE]

        free = None

        if AGENT_FREE and NAMES_ROBOTS.index(AGENT_FREE) not in self.members:
            free = NAMES_ROBOTS.index(AGENT_FREE)

        point_free = 0

        ### Leader failure: where the leader stood at the end of the previous step,
        ### and how many steps in a row it has not advanced along its route.

        leader_previous = None
        steps_without_advance = 0

        ### Formation the swarm starts in. It used to be n-gone wherever the swarm
        ### was: in scenario_test_factory_1 it starts inside a 1.00 m aisle where the
        ### n-gon does not fit, and the switch to Line_y the selector then asked for
        ### made the robots rearrange inside the aisle, with the formation error
        ### jumping to 0.72 m on the third waypoint. The selector is asked at the
        ### start instead, at the same anticipated point the loop uses.

        index_start = min(LOOKAHEAD_SELECTOR_POINTS, Point_numbers - 1)

        formation_initial = self.Formation_controller(
            weights_of_selector(AU_swarm), select_scene,
            path_leader[0][index_start], path_leader[1][index_start])

        ### The exit rule applies at the start too: a swarm that starts inside a
        ### corridor, with the anticipated point already out of it, is not put in
        ### n-gone. It starts in the formation the selector gives at the first
        ### place, from the last robot forward, where n-gone does not fit.

        if SELECTOR_SOFTMAX and RELAX_WITH_WHOLE_SWARM and formation_initial == 0:

            block = self.block_for__relax(
                weights_of_selector(AU_swarm), select_scene, path_leader, 0,
                index_start, [x_position_robot[i] for i in self.members],
                [y_position_robot[i] for i in self.members],
                names=[NAMES_ROBOTS[i] for i in self.members])

            if block is not None:

                formation_initial = block[3]

                print(f"[formation] starting in {type_formation_base_data[formation_initial]}: "
                      f"n-gone does not fit at {block[0]} ({block[1]:.2f}, {block[2]:.2f})",
                      flush=True)

                Run_Record.event("arranque_retenido", place=block[0],
                                        x=round(block[1], 3), y=round(block[2], 3),
                                        formation=type_formation_base_data[formation_initial])

        if SELECTOR_SOFTMAX:
            type_formation = type_formation_base_data[formation_initial]
        else:
            type_formation = type_formation_base_data[0]

        Run_Record.event("formacion_inicial", formation=type_formation,
                                points_path_leader=Point_numbers)

        ### Hysteresis state for the formation switching (see the constant) ###

        last_proposal = type_formation
        steps_same_proposal = 0
        changes_formation = 0

        ### Waypoints a confirmed switch to n-gone has been held back because part
        ### of the swarm is still in a narrow space (see RELAX_WITH_WHOLE_SWARM)

        points_held = 0

        ### Set points of the previous step, to tell whether each robot followed its own ###

        setpoints_previous = [None] * len(x_position_robot)

        ### For that use all the point numbers plus stop ###

        for k in range(Point_numbers):

            ### The leader only begin to move after k >= stop ###

            ### The leader is the last member of the chain, which is the last robot
            ### until one of them fails and the leadership is reassigned.

            leader = self.members[-1]

            x_position_robot_ideal[leader] = path_leader[0][k]
            y_position_robot_ideal[leader] = path_leader[1][k]

            ### Failure injected at a fraction of the route. The swarm is not told:
            ### from here on the wheels of this robot are simply held at zero.

            if (FAILURE_LEADER_STAGE and stage == FAILURE_LEADER_STAGE and not self.stopped
                    and k >= int(FAILURE_LEADER_FRACTION * Point_numbers)):

                self.stopped = [leader]
                self.t_failure = time.time()

                print(f"[leader failure] step {k + 1}: the wheels of {NAMES_ROBOTS[leader]} are "
                      f"cut at ({x_position_robot[leader]:.2f}, {y_position_robot[leader]:.2f})",
                      flush=True)

                Run_Record.event(
                    "fallo_lider", robot=NAMES_ROBOTS[leader], step=k + 1,
                    position=[round(x_position_robot[leader], 3),
                              round(y_position_robot[leader], 3)])

            ### Formation for this waypoint, decided once, from where the LEADER is
            ### about to be, and before either follower computes its target.
            ###
            ### It used to be decided inside the follower loop, at the position of
            ### the central robot, and that closed a loop in narrow corridors. In
            ### Line_y the central robot sits 0.30 m behind the leader. When the
            ### leader turned from the vertical aisle into the horizontal corridor
            ### of scenario_test_factory_1, that slot fell inside the block under
            ### the corridor, the point read as occupied, the selector reused the
            ### last valid descriptors, those of the vertical aisle, and kept
            ### proposing Line_y, which kept the slot inside the block. The swarm
            ### held the wrong formation for seven waypoints with both followers
            ### driven into the obstacle. The leader follows the planned path and
            ### does not depend on the formation, so its position cannot feed back.
            ###
            ### The hysteresis also used to count twice per waypoint, once per
            ### follower, and a switch could land between the two followers so that
            ### each drove to a different formation in the same step.
            ###
            ### Replayed on the route logged in that run, together with the initial
            ### formation set below the loop header: waypoints with a follower sent
            ### into an obstacle went from 9 to 0, and the switch to Line_x moved
            ### from waypoint 22 to waypoint 14, where the corridor begins.

            Run_Record.step(k + 1)

            index_decision = min(k + LOOKAHEAD_SELECTOR_POINTS, Point_numbers - 1)

            Weights = weights_of_selector(AU_swarm)

            formation = self.Formation_controller(
                Weights, select_scene,
                path_leader[0][index_decision], path_leader[1][index_decision])

            if SELECTOR_SOFTMAX:

                ### argmax indexes type_formation_base_data: 0 = n-gon,
                ### 1 = Line_x, 2 = Line_y.

                formation_proposal = type_formation_base_data[formation]

                ### Hysteresis: adopt the proposal only once it has been
                ### repeated STEPS_CONFIRMATION_FORMATION waypoints in a row.

                if formation_proposal == type_formation:
                    steps_same_proposal = 0
                    points_held = 0
                elif formation_proposal == last_proposal:
                    steps_same_proposal = steps_same_proposal + 1
                else:
                    steps_same_proposal = 1
                    points_held = 0

                last_proposal = formation_proposal

                if steps_same_proposal >= STEPS_CONFIRMATION_FORMATION:

                    adopt = True

                    ### Leaving a corridor: n-gone waits until no robot, and no
                    ### stretch of route between them, is still in a narrow space.
                    ### The confirmation is kept while it waits, so the switch
                    ### lands on the first waypoint the swarm is out instead of
                    ### starting the count again.

                    if (RELAX_WITH_WHOLE_SWARM
                            and formation_proposal == type_formation_base_data[0]
                            and type_formation != type_formation_base_data[0]):

                        x_measured, y_measured = EVA_Object.Position_Robots(clientID, robots)

                        block = self.block_for__relax(
                            Weights, select_scene, path_leader, k, index_decision,
                            [x_measured[i] for i in self.members],
                            [y_measured[i] for i in self.members],
                            names=[NAMES_ROBOTS[i] for i in self.members])

                        if block is not None and points_held < WAIT_MAXIMUM_RELAX_POINTS:

                            adopt = False

                            if points_held == 0:
                                print(f"[formation] step {k + 1}: n-gone held back, "
                                      f"{block[0]} ({block[1]:.2f}, {block[2]:.2f}) "
                                      f"still in {type_formation_base_data[block[3]]}",
                                      flush=True)

                                Run_Record.event(
                                    "retencion_n_gone", place=block[0],
                                    x=round(block[1], 3), y=round(block[2], 3),
                                    formation=type_formation_base_data[block[3]])

                            points_held = points_held + 1

                        elif block is not None:

                            print(f"[formation] step {k + 1}: n-gone adopted at the wait limit, "
                                  f"{points_held} waiting points with {block[0]} "
                                  f"still in {type_formation_base_data[block[3]]}",
                                  flush=True)

                            Run_Record.event("relajacion_por_tope",
                                                    points_wait=points_held,
                                                    place=block[0])

                        elif points_held > 0:

                            print(f"[formation] step {k + 1}: swarm clear, n-gone "
                                  f"adopted after {points_held} waiting points",
                                  flush=True)

                            Run_Record.event("relajacion_tras_espera",
                                                    points_wait=points_held)

                    if adopt:

                        Run_Record.event(
                            "cambio_formacion", of=type_formation, a=formation_proposal,
                            leader=[round(path_leader[0][k], 3), round(path_leader[1][k], 3)])

                        type_formation = formation_proposal
                        steps_same_proposal = 0
                        points_held = 0
                        changes_formation = changes_formation + 1

            elif formation == 0:
                type_formation = type_formation_base_data[0]
            elif formation == 1 or formation == 3:
                type_formation = type_formation_base_data[1]
            elif formation == 2:
                type_formation = type_formation_base_data[2]
            elif formation == 4:
                type_formation = type_formation_base_data[4]

            ### Read all the robots ###

            Position = []

            ### Every robot, from the leader backwards: with three robots this is 2, 1, 0 ###

            for m in range(len(robots) - 1, -1, -1):


                x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)
                
                ### based on the current position (x,y) get the news position in x, y axis

                if m == free:

                    ### Free agent: joins as the tail as soon as a member is within the
                    ### swarm radius; until then it drives along its own route.

                    ### A member is detected when it is within the swarm radius AND the
                    ### agent could drive to it in a straight line. With the radius alone,
                    ### in scenario_test_factory_1 the agent joined from the lower corridor
                    ### with the block between it and the swarm, and the formation, which
                    ### has no planner, held it under the block for the rest of the stage.

                    rectangles_scene = self.rectangles_of_the_scene(select_scene)

                    detected = []

                    for i in self.members:

                        distance = math.hypot(x_position_robot[i] - x_position_robot[m],
                                               y_position_robot[i] - y_position_robot[m])

                        if distance <= RADIUS_SWARM_M and self.segment_free(
                                rectangles_scene, x_position_robot[m], y_position_robot[m],
                                x_position_robot[i], y_position_robot[i], RADIUS_ROBOT_M):
                            detected.append(distance)

                    distance_member = min(detected) if detected else None

                    if distance_member is not None:

                        self.members = sorted(self.members + [m])
                        free = None
                        self.t_joining = time.time()

                        print(f"[incorporation] step {k + 1}: {NAMES_ROBOTS[m]} joins the swarm "
                              f"as the tail, {distance_member:.2f} m from the nearest member in sight",
                              flush=True)

                        Run_Record.event(
                            "incorporacion", robot=NAMES_ROBOTS[m], step=k + 1,
                            distance_m=round(distance_member, 3),
                            position=[round(x_position_robot[m], 3), round(y_position_robot[m], 3)])

                    elif path_agent_free is not None:

                        while (point_free < len(path_agent_free[0]) - 1 and
                               math.hypot(x_position_robot[m] - path_agent_free[0][point_free],
                                          y_position_robot[m] - path_agent_free[1][point_free])
                               <= LOOKAHEAD_AGENT_FREE_M):
                            point_free = point_free + 1

                    if path_agent_free is not None:
                        x_position_robot_ideal[m] = path_agent_free[0][point_free]
                        y_position_robot_ideal[m] = path_agent_free[1][point_free]
                    else:
                        x_position_robot_ideal[m] = x_position_robot[m]
                        y_position_robot_ideal[m] = y_position_robot[m]

                    Historic_particles_x[m].append(x_position_robot_ideal[m])
                    Historic_particles_y[m].append(y_position_robot_ideal[m])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])
                    point_color_hist[m].append('g')

                elif m in self.stopped:

                    ### Wheels cut: the robot holds its own position as its set point,
                    ### so the others plan around it, and EVA does not drive it.

                    x_position_robot_ideal[m] = round(x_position_robot[m], DECIMALS_POSITION)
                    y_position_robot_ideal[m] = round(y_position_robot[m], DECIMALS_POSITION)

                    Historic_particles_x[m].append(x_position_robot_ideal[m])
                    Historic_particles_y[m].append(y_position_robot_ideal[m])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])
                    point_color_hist[m].append('k')

                elif m != leader and m in self.members:

                    ### Perception of robot m: heading and infrared ring. The ring
                    ### is read whenever clearance is being logged; the heading only
                    ### when a cost term actually needs it.

                    phi_robot_m = 0.0
                    readings_ir_m = None
                    clearance_m = None

                    ### Clearance is measured for every variant, so V0 and V1
                    ### have a safety column too; only the cost terms below decide
                    ### whether the readings also reach the optimizer.

                    if MEASURE_CLEARANCE and m < len(self.handles_ir):

                        clearance_m = read_infrared(
                            clientID, self.handles_ir[m], THRESHOLD_IR_M,
                            self.handles_swarm)

                        self.record_formation.record_clearance(
                            stage if stage is not None else 0, k + 1,
                            m, clearance_m)

                    if CONTROL_2D and (WEIGHT_OBSTACLES > 0.0 or WEIGHT_TURN > 0.0):

                        if m < len(self.handles_chasis):
                            returnCode, orientation = sim.simxGetObjectOrientation(
                                clientID, self.handles_chasis[m], -1, sim.simx_opmode_buffer)

                            ### EVA() adds pi to the chassis yaw to obtain the
                            ### direction of travel; the same correction applies here.

                            if returnCode == 0:
                                phi_robot_m = orientation[2] + math.pi

                        if WEIGHT_OBSTACLES > 0.0 and m < len(self.handles_ir):

                            ### Reuse the reading taken just above when there is
                            ### one; asking the ring twice per step would double
                            ### the transport cost of the control loop.

                            if MEASURE_CLEARANCE:
                                readings_ir_m = clearance_m
                            else:
                                readings_ir_m = read_infrared(
                                    clientID, self.handles_ir[m], THRESHOLD_IR_M,
                                    self.handles_swarm)

                            ### The optimizer works on what the ring reports, which
                            ### under SWARM_NOISE is not the true clearance. The
                            ### clearance registered above stays clean, since it is
                            ### a metric of the run and not a perception of it.

                            readings_ir_m = sensor_noise.distances(readings_ir_m)

                    ### Where the neighbours ahead will stand when this step ends
                    ### (see TARGETS_IN_STEP_SORTED). The leader's set point was
                    ### written at the top of the step, and those of the followers
                    ### ahead of m earlier in this loop, which runs from the front.
                    ### Robot m itself and the robots behind it keep their measured
                    ### positions.

                    x_plan = list(x_position_robot)
                    y_plan = list(y_position_robot)

                    if TARGETS_IN_STEP_SORTED:

                        limit = Bioinspired_Algorithm.STEP_MAX_FOLLOWER_M

                        for j in range(m + 1, len(x_position_robot)):

                            if setpoints_previous[j] is None:
                                continue

                            if math.hypot(x_position_robot[j] - setpoints_previous[j][0],
                                          y_position_robot[j] - setpoints_previous[j][1]) > (
                                    EVA_Class_bioinspired.RADIUS_ARRIVAL_M + MARGIN_ARRIVAL_ANCHOR_M):
                                continue

                            x_plan[j] = x_position_robot[j] + max(-limit, min(limit, x_position_robot_ideal[j] - x_position_robot[j]))
                            y_plan[j] = y_position_robot[j] + max(-limit, min(limit, y_position_robot_ideal[j] - y_position_robot[j]))

                    ### Solved over the members only: the offsets, the neighbours and the
                    ### agent constraint belong to the chain the robot is part of ###

                    gap = self.gap_of_approximation(m, x_plan, y_plan, type_formation, signal_formation)

                    if gap is not None:
                        x_new, y_new, point_color = gap[0], gap[1], 'B'
                    else:
                        x_new, y_new, point_color = self.Swarm_Controller_Bioinspired(
                            [x_plan[i] for i in self.members], [y_plan[i] for i in self.members],
                            self.members.index(m), type_formation, AU_swarm_formation_controller,
                            signal_formation, phi_robot=phi_robot_m, readings_ir=readings_ir_m)

                    ### Values of area xmax and ymax ###
                    ## if controller_topology == 'PSO':
                        # Weights = [-0.03894, 0.4160, -0.4229, 0.1839, -0.6014, -0.3062, 0.9134, -0.2792]
                        # Weights = [-0.00473, 0.3253, -0.3781, 0.0619, -0.8506,  0.2229, 0.2892,  0.3829] #Curva de convergence 3 PSO

                    ## elif controller_topology == 'MFO':
                        # Weights = [-7.4205, 15, 7.3856, 6.5875, -15, -15, 15, 3.1248]  # Curva de convergence 3 MFO

                    ### The formation is decided once per waypoint, at the top of
                    ### the loop over k, from the leader's anticipated position.

                    ### save the follower robots values x and y ###

                    x_position_robot_ideal[m] = round(x_new, DECIMALS_POSITION)
                    y_position_robot_ideal[m] = round(y_new, DECIMALS_POSITION)
                    Historic_particles_x[m].append(x_position_robot_ideal[m])
                    Historic_particles_y[m].append(y_position_robot_ideal[m])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])
                    point_color_hist[m].append(point_color)

                ### save the leader robot values x and y ###

                elif m == leader:
                    Historic_particles_x[m].append(x_position_robot_ideal[leader])
                    Historic_particles_y[m].append(y_position_robot_ideal[leader])
                    Historic_particles_real_x[m].append(x_position_robot[m])
                    Historic_particles_real_y[m].append(y_position_robot[m])

                Position.insert(0, [x_position_robot_ideal[m], y_position_robot_ideal[m]])
                # EVA = m

            # ctf.EVA(x, deltaT, End_position)
            # _, _ = EVA_Object.EVA(Position, Position_End, EVA, 0, 0)
            # print(Position)
            # Position = [[1.3994, 1.1326], [1.6994, 1.2208], [2, 1.5]]

            ### Formation-quality sample, taken from the MEASURED positions and the
            ### formation active at this instant. Unlike the ideal-vs-real difference
            ### stored in the CSVs, this has no ceiling at the optimizer step limit.

            ### True poses, so that the sample measures the formation and not the
            ### perception noise of SWARM_NOISE. Without noise these are the same
            ### numbers the controller used.

            x_metric, y_metric = getattr(EVA_Object, "last_positions_real",
                                           (x_position_robot, y_position_robot))

            self.record_formation.record(
                stage if stage is not None else 0, k + 1,
                [x_metric[i] for i in self.members],
                [y_metric[i] for i in self.members],
                type_formation, signal_formation, phase="formacion",
                names=[NAMES_ROBOTS[i] for i in self.members] if AGENT_FREE else None)

            ### First step at which the link of the incorporated tail is within tolerance ###

            if self.t_joining is not None and not self.joining_in_tolerance:

                link_queue = self.record_formation.samples[-(len(self.members) - 1)]

                if link_queue["en_tolerancia"]:

                    self.joining_in_tolerance = True
                    seconds = time.time() - self.t_joining

                    print(f"[incorporation] step {k + 1}: {AGENT_FREE} holds its slot, "
                          f"{seconds:.1f} s after joining", flush=True)

                    Run_Record.event("incorporacion_en_formacion", robot=AGENT_FREE,
                                            step=k + 1, seconds=round(seconds, 1),
                                            error_m=link_queue["error"])

            ### Progress trace: stage, step, elapsed time, formation and leader target ###

            summary_links = self.record_formation.samples[-(len(self.members) - 1):]
            error_current = max(m["error"] for m in summary_links) if summary_links else 0.0

            log_progress(stage, total_stages, k + 1, Point_numbers, t_start_stage,
                         extra=f"formation={type_formation:<7} "
                               f"leader=({Position[-1][0]:6.2f}, {Position[-1][1]:6.2f})  "
                               f"e_form={error_current:5.3f}m")

            ### The followers bend their way around obstacles and each other on the
            ### way to the points the PSO chose (see EVITACION_EN_FORMACION) ###

            phid_ant, phi_robot_ant = EVA_Object.EVA(PID_Controller, deltaT, Position, clientID, robots, state, iteration, phid_ant, phi_robot_ant,
                                                     rectangles=self.rectangles_of_the_scene(select_scene) if AVOIDANCE_IN_FORMATION else None,
                                                     robots_avoidance=range(len(Position) - 1),
                                                     in_formation=True,
                                                     ignore_arrival=([free] if free is not None else []) + self.stopped,
                                                     stopped=self.stopped)
            setpoints_previous = [list(p) for p in Position]
            iteration = iteration + 1

            ### Did the leader advance? Measured from its own position, so the swarm
            ### notices the failure by itself instead of being told about it.

            if FAILURE_LEADER_STAGE and leader in self.members:

                x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)

                advance = (math.hypot(x_position_robot[leader] - leader_previous[0],
                                     y_position_robot[leader] - leader_previous[1])
                          if leader_previous is not None else None)

                leader_previous = (x_position_robot[leader], y_position_robot[leader])

                if advance is not None and advance < ADVANCE_MINIMUM_LEADER_M:
                    steps_without_advance = steps_without_advance + 1
                else:
                    steps_without_advance = 0

                if steps_without_advance >= STEPS_DETECTION_FAILURE and len(self.members) > 2:

                    ### The lead goes to the member closest to the one that fell, which
                    ### is the one that can carry on soonest; the rest keep their order.

                    fallen = leader
                    candidates = [i for i in self.members if i != fallen]

                    new = min(candidates,
                                key=lambda i: math.hypot(x_position_robot[i] - x_position_robot[fallen],
                                                         y_position_robot[i] - y_position_robot[fallen]))

                    self.members = [i for i in candidates if i != new] + [new]
                    self.t_detection = time.time()

                    delay = self.t_detection - self.t_failure if self.t_failure else 0.0

                    print(f"[leader failure] step {k + 1}: {NAMES_ROBOTS[fallen]} has not advanced "
                          f"for {steps_without_advance} waypoints; {NAMES_ROBOTS[new]} takes the lead "
                          f"({delay:.1f} s after the failure)", flush=True)

                    Run_Record.event(
                        "fallo_lider_detectado", robot=NAMES_ROBOTS[fallen],
                        new_leader=NAMES_ROBOTS[new], step=k + 1,
                        seconds=round(delay, 1), steps=steps_without_advance)

                    ### The rest of the stage is planned from where the new leader is ###

                    self.replanificar_leader = True

                    break

        ### A free agent still outside the swarm when the formation phase ends is
        ### gathered by the inspection and the regrouping that follow, so from the
        ### next stage on it is a member. Logged, because it did not join in motion.

        if free is not None:

            print(f"[incorporation] {NAMES_ROBOTS[free]} did not come within "
                  f"{RADIUS_SWARM_M} m of the swarm in this formation phase", flush=True)

            Run_Record.event("incorporacion_no_lograda", robot=NAMES_ROBOTS[free])

            self.members = sorted(self.members + [free])

        ### Returns all the positions for each robot on the x and y axis ###

        return Historic_particles_x, Historic_particles_y, point_color_hist, Historic_particles_real_x, Historic_particles_real_y

    def Simulation_EVA(self, simple_path_machine_x, simple_path_machine_y,
                       stage=None, total_stages=None, label="inspection", Scene=None):

        """""
        Simulation_EVA = Implement the controller offline on the EVA robot within CoppeliaSim.

        Arguments :

            Position_x (Float List)  = Matriz with all robots positions in the X axis
            Position_y (Float List)  = Matriz with all robots positions in the Y axis
            EVA        (Integer)     = EVA robot
            etapa        (Integer, optional) = Current stage, only used for the progress log
            total_stages (Integer, optional) = Total stages, only used for the progress log
            label     (String, optional)  = 'inspection' or 'reagrupamiento', for the log
            Scene        (String, optional)  = scenario key of Scenery.py; with it the
                                               robots go around obstacles and each other

        Return:

            none

        """""
        x = [PID_KP, PID_KI, PID_KD]
        deltaT = DELTA_T_S
        t_start_stage = time.time()

        ### Obstacles for the reactive avoidance, None leaves it off ###

        rectangles = (self.rectangles_of_the_scene(Scene)
                       if AVOIDANCE_REACTIVE and Scene is not None else None)

        clientID, robots = self.connect_EVA()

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

        destination = "the machine points" if label == "inspection" else "the formation slots"

        ### Displayed name of the phase; label itself stays the internal identifier ###

        label_txt = {"inspection": "inspection", "reagrupamiento": "regrouping"}.get(label, label)

        print(f"--- {label_txt.capitalize()}: {max_length} points towards {destination} ---", flush=True)

        ### The routes of the robots are planned one by one, each ignoring
        ### the others, and they rarely have the same length. They used to be
        ### aligned at the END: a shorter route was padded at the start with its
        ### first point, so that robot stood still while the others set off and
        ### all of them arrived at the machine together.
        ###
        ### In open floor that only wastes a few steps. In a single-file corridor
        ### it makes robots collide: the robot with the longest route leaves first
        ### and its path runs straight through the spot where a robot with a
        ### shorter route is still waiting. Replaying the waypoints logged in
        ### scenario_test_factory_1 gave 6 steps in which one robot had to reach or
        ### cross the position of another inside the corridor with the old
        ### alignment, and 2 with this one, both on the first step when the two
        ### robots start moving at the same time.
        ###
        ### Routes are now aligned at the START: every robot sets off on the same
        ### step, and the ones whose route is shorter wait at their own final
        ### point. The price is that they no longer reach the machine at the same
        ### moment.

        for i in range(max_length):

            Run_Record.step(i + 1)

            ### Point of every route at this step; a route that already ended keeps its last point ###

            End_position = []

            for r in range(len(simple_path_machine_x)):
                index = min(i, len(simple_path_machine_x[r]) - 1)
                End_position.append([simple_path_machine_x[r][index], simple_path_machine_y[r][index]])

            ### Progress trace: this stage used to run for minutes without printing anything ###

            log_progress(stage, total_stages, i + 1, max_length, t_start_stage,
                         extra=f"{label}  metas=" +
                               " ".join(f"({p[0]:5.2f},{p[1]:5.2f})" for p in End_position))

            phid_ant, phi_robot_ant = EVA_Object.EVA(x, deltaT, End_position, clientID, robots, state, iteration, phid_ant, phi_robot_ant, rectangles=rectangles, stopped=self.stopped)
            x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)
            iteration = iteration + 1

            if sel_robot == 1:
                position_x_final.extend(x_position_robot)
                position_y_final.extend(y_position_robot)
            else:
                position_x_final.append(x_position_robot)
                position_y_final.append(y_position_robot)

        ### Wait at the last point of every route until the robots are there.
        ###
        ### Each waypoint gets at most MAX_ITER_WAYPOINT control iterations, and the
        ### loop above ends when the longest route runs out, whether or not the
        ### robots have arrived. A long last segment then leaves a robot short of
        ### its goal: in stage 1 of scenario_test_factory_1, EVA_0#0 stopped 0.53 m
        ### before its inspection point, on a route of 3 waypoints whose middle
        ### segment was 2.1 m long.

        finals = [[simple_path_machine_x[r][-1], simple_path_machine_y[r][-1]]
                   for r in range(len(simple_path_machine_x))]

        for round_of in range(ROUNDS_EXTRA_ARRIVAL_MAX + 1):

            x_position_robot, y_position_robot = EVA_Object.Position_Robots(clientID, robots)

            remaining = [math.hypot(x_position_robot[r] - finals[r][0],
                                    y_position_robot[r] - finals[r][1])
                         for r in range(len(finals))]

            if max(remaining) < EVA_Class_bioinspired.RADIUS_ARRIVAL_M:
                break

            summary = ", ".join(f"{NAMES_ROBOTS[r]} at {d:.2f} m" for r, d in enumerate(remaining))

            if round_of == ROUNDS_EXTRA_ARRIVAL_MAX:
                print(f"[{label_txt}] after {ROUNDS_EXTRA_ARRIVAL_MAX} extra rounds not all robots "
                      f"arrived: {summary}", flush=True)

                Run_Record.event("llegada_incompleta",
                                        distances_m=[round(d, 3) for d in remaining])
                break

            print(f"[{label_txt}] waiting at the final point, round {round_of + 1}/"
                  f"{ROUNDS_EXTRA_ARRIVAL_MAX}: {summary}", flush=True)

            Run_Record.event("espera_punto_final", round_of=round_of + 1,
                                    distances_m=[round(d, 3) for d in remaining])

            phid_ant, phi_robot_ant = EVA_Object.EVA(x, deltaT, finals, clientID, robots, state, iteration, phid_ant, phi_robot_ant, rectangles=rectangles, stopped=self.stopped)
            iteration = iteration + 1

        ### Where every robot ended, against the point it was sent to ###

        Run_Record.arrivals(finals, remaining, round_of,
                                  EVA_Class_bioinspired.RADIUS_ARRIVAL_M)

        return position_x_final, position_y_final

    def clearance_a_obstacles(self, rectangles, x, y):

        """"
        Distance from a point to the nearest obstacle, zero inside one.

        Read from the occupancy grid when a map is configured, and from the
        analytic rectangles otherwise, the same way descriptors_at chooses.

        This is the only place the geometry of the scenery is consulted:
        segment_free, slot_free, leg_surrounding and surround_robots all reach
        the obstacles through here, so configuring MAP_OCCUPANCY moves every one
        of them onto the real building at once. Until this was done the selector
        read the real map while the avoidance read a simulated one, and a
        mission in that state dodged obstacles that were not there while
        ignoring the ones that were.

        Arguments:

            rectangles (List Tuple) : obstacles as (x0, x1, y0, y1), used only
                                      when no map is configured
            x, y        (Float)      : point, in metres

        Return:

            (Float) = clearance in metres

        """""

        grid = grid_of_the_map()

        if grid is not None:
            return grid.clearance(x, y)

        return min(math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))
                   for x0, x1, y0, y1 in rectangles)

    def segment_free(self, rectangles, xa, ya, xb, yb, clearance, step=0.05):

        """"
        Whether a disc of radius 'clearance' slides from a to b without touching an obstacle.

        Return:

            (Bool) = True when every sample along the segment keeps that clearance

        """""

        samples = max(1, int(math.hypot(xb - xa, yb - ya) / step))

        return all(self.clearance_a_obstacles(rectangles, xa + (xb - xa) * i / samples,
                                             ya + (yb - ya) * i / samples) >= clearance
                   for i in range(samples + 1))

    def slot_free(self, rectangles, x_nominal, y_nominal, x_anchor, y_anchor,
                     occupied_items, clearance, clearance_segment=RADIUS_ROBOT_M):

        """"
        A usable position close to a nominal one, searched in square rings of 5 cm.

        Usable means clear of every obstacle by 'clearance', at least a formation
        spacing away from the positions already taken, and joined to the anchor by
        a straight segment the robot body fits along, so that a slot on the far
        side of a machine is not accepted just because it is free.

        Arguments:

            rectangles          (List Tuple) : obstacles as (x0, x1, y0, y1)
            x_nominal, y_nominal (Float)      : position wanted
            x_ancla, y_ancla     (Float)      : point it must be reachable from
            occupied_items             (List Tuple) : positions already assigned
            clearance              (Float)      : clearance the position keeps, m
            holgura_segmento     (Float)      : clearance along the segment, m

        Return:

            (Float, Float) = the position, or None when nothing within 2 m works

        """""

        step = 0.05

        for ring in range(0, 41):

            candidates = [(x_nominal + i * step, y_nominal + j * step)
                          for i in range(-ring, ring + 1)
                          for j in range(-ring, ring + 1)
                          if max(abs(i), abs(j)) == ring]

            candidates.sort(key=lambda c: math.hypot(c[0] - x_nominal, c[1] - y_nominal))

            for px, py in candidates:

                if not (LIMITS_ARENA[0] < px < LIMITS_ARENA[1]
                        and LIMITS_ARENA[2] < py < LIMITS_ARENA[3]):
                    continue

                if self.clearance_a_obstacles(rectangles, px, py) < clearance:
                    continue

                if any(math.hypot(px - ox, py - oy) < DISTANCE_FORMATION_M - 1e-6
                       for ox, oy in occupied_items):
                    continue

                if not self.segment_free(rectangles, x_anchor, y_anchor, px, py, clearance_segment):
                    continue

                return round(px, 3), round(py, 3)

        return None

    def surround_robots(self, rectangles, path_x, path_y, robots):

        """"
        Bends a route around the robots that hold still while it runs.

        Every segment that comes closer to a robot than DISTANCE_STEP_ROBOTS_M,
        and closer than its own two ends already are, is split at a point pushed
        out from that robot to that distance, provided the point and the two new
        segments are clear of the scenario. Both halves are checked again, a few
        levels deep. The ends are left alone: a slot one formation spacing from a
        neighbour is meant to be that close.

        Arguments:

            rectangles    (List Tuple) : obstacles as (x0, x1, y0, y1)
            ruta_x, ruta_y (Float list) : route, starting where the robot is
            robots         (List Tuple) : positions of the robots holding still

        Return:

            (List, List) = the route with its detour points

        """""

        points = list(zip(path_x, path_y))
        result = [points[0]]

        for a, b in zip(points, points[1:]):
            result.extend(self.leg_surrounding(rectangles, a, b, robots, 4)[1:])

        return [p[0] for p in result], [p[1] for p in result]

    def leg_surrounding(self, rectangles, a, b, robots, depth):

        """"
        One segment of rodear_robots, returned as the list of points from a to b.
        """""

        (ax, ay), (bx, by) = a, b

        worst = None

        for rx, ry in robots:

            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 == 0.0 else max(0.0, min(1.0, ((rx - ax) * dx + (ry - ay) * dy) / length2))
            cx, cy = ax + t * dx, ay + t * dy
            d = math.hypot(rx - cx, ry - cy)

            threshold = min(DISTANCE_STEP_ROBOTS_M, math.hypot(rx - ax, ry - ay),
                         math.hypot(rx - bx, ry - by)) - 0.01

            if d < threshold and (worst is None or d < worst[0]):
                worst = (d, rx, ry, cx, cy)

        if worst is None or depth == 0:
            return [a, b]

        d, rx, ry, cx, cy = worst

        if d > 1e-6:
            directions = [((cx - rx) / d, (cy - ry) / d)]
        else:
            length = math.hypot(bx - ax, by - ay)
            directions = [(-(by - ay) / length, (bx - ax) / length)]

        ### The side the segment already passes on first, then the other one ###

        directions.append((-directions[0][0], -directions[0][1]))

        clearance_segment = min(RADIUS_ROBOT_M,
                               0.9 * self.clearance_a_obstacles(rectangles, ax, ay),
                               0.9 * self.clearance_a_obstacles(rectangles, bx, by))

        for ux, uy in directions:

            px = rx + ux * DISTANCE_STEP_ROBOTS_M * 1.05
            py = ry + uy * DISTANCE_STEP_ROBOTS_M * 1.05

            if self.clearance_a_obstacles(rectangles, px, py) < CLEARANCE_STARTUP_PP_M:
                continue

            if any(math.hypot(px - ox, py - oy) < DISTANCE_STEP_ROBOTS_M for ox, oy in robots):
                continue

            if not (self.segment_free(rectangles, ax, ay, px, py, clearance_segment)
                    and self.segment_free(rectangles, px, py, bx, by, clearance_segment)):
                continue

            p = (round(px, 3), round(py, 3))

            first = self.leg_surrounding(rectangles, a, p, robots, depth - 1)
            second = self.leg_surrounding(rectangles, p, b, robots, depth - 1)

            return first + second[1:]

        return [a, b]

    def plan_regrouping(self, path_leader, x_measured, y_measured, type_formation_base_data,
                                  AU_swarm, AU_path_planning, select_function, select_scene,
                                  square_value_x, square_value_y, signal_formation):

        """"
        Routes that bring every follower to its slot around the leader's first waypoint.

        Kept apart from the execution so it can be checked without the simulator.

        The formation is the one the selector gives at the anticipated point of the
        new route, the point the formation phase starts from. Each slot is that
        formation's offset from the leader's first waypoint, moved to a usable
        position when it falls on or near an obstacle or cannot be reached from the
        leader in a straight line.

        Arguments:

            path_leader              (List)       : [x list, y list] of the leader's new route
            x_medido, y_medido       (Float list) : measured positions, leader last
            type_formation_base_data (List)       : formation names by selector index
            AU_swarm                 (String)     : algorithm of the trained selector
            AU_path_planning         (String)     : algorithm of the path planner
            select_function          (String)     : fitness function of the planner
            select_scene             (String)     : scenario key of Scenery.py
            square_value_x, square_value_y (List) : objects of the scenario
            signal_formation         (Integer)    : +1 / -1

        Return:

            (List, String) = the moves, one per follower in the order they run, each
                             a (routes x, routes y) pair for Simulation_EVA with
                             the other robots holding at a single point; and the
                             formation the slots belong to

        """""

        rectangles = self.rectangles_of_the_scene(select_scene)

        ### Only the members take a slot in the formation. A robot outside the swarm,
        ### such as a leader that failed, stays where it is and is avoided like any
        ### other obstacle. Without a free agent and without a failure every robot is
        ### a member, and the slots are the ones the closed campaigns used.

        total = len(x_measured)
        members = self.members if self.members is not None else list(range(total))
        n = len(members)

        x_leader = path_leader[0][0]
        y_leader = path_leader[1][0]

        index = min(LOOKAHEAD_SELECTOR_POINTS, len(path_leader[0]) - 1)

        formation = self.formation_in_point(weights_of_selector(AU_swarm), select_scene,
                                            path_leader[0][index], path_leader[1][index])

        name_formation = type_formation_base_data[formation if formation is not None else 0]

        ### Position of every robot relative to the leader, accumulated along the
        ### chain of offsets exactly as targets_of_formation does ###

        offsets_x, offsets_y = MetricsFormation.offsets_formation(name_formation, n, signal_formation)

        rel_x = [0.0] * n
        rel_y = [0.0] * n

        for i in range(n - 2, -1, -1):
            rel_x[i] = rel_x[i + 1] - offsets_x[i]
            rel_y[i] = rel_y[i + 1] - offsets_y[i]

        print(f"--- Regrouping: {name_formation} around ({x_leader:.2f}, {y_leader:.2f}) ---",
              flush=True)

        ### Slots first, from the follower next to the leader outwards, so the
        ### nearer slot is settled first and the other keeps its spacing from it ###

        slots = [None] * n
        slots[-1] = (x_leader, y_leader)
        occupied_items = [(x_leader, y_leader)]

        for i in range(n - 2, -1, -1):

            slot = self.slot_free(rectangles, x_leader + rel_x[i], y_leader + rel_y[i],
                                       x_leader, y_leader, occupied_items, CLEARANCE_REGROUPING_M)

            if slot is None:

                print(f"WARNING: no free slot for {NAMES_ROBOTS[members[i]]} near "
                      f"({x_leader + rel_x[i]:.2f}, {y_leader + rel_y[i]:.2f}); it stays where it is",
                      flush=True)

                Run_Record.event("reagrupamiento_sin_puesto", robot=NAMES_ROBOTS[members[i]],
                                        slot_nominal=[round(x_leader + rel_x[i], 3),
                                                        round(y_leader + rel_y[i], 3)])

                slot = (x_measured[members[i]], y_measured[members[i]])

            slots[i] = slot
            occupied_items.append(slot)

        ### Then one follower at a time, in the same order, the rest holding still.
        ### The planner only knows the scenario, and a route to a slot on the far
        ### side of the leader runs straight through it: checked at the start of
        ### stage 3 of factory_1, both routes crossed the leader's position. Each
        ### route is therefore bent around the robots standing still during its
        ### move (see DISTANCE_STEP_ROBOTS_M): the leader and the followers
        ### already regrouped at their slots, the rest where they are now.

        planner = Histogram_Neighbor.Histogram_Neighbor()
        step_pp = Histogram_Neighbor.STEP_MAX_PP_FOLLOWER_M

        current = [(x_measured[members[r]], y_measured[members[r]]) for r in range(n)]
        current[-1] = (x_leader, y_leader)

        ### Robots outside the swarm hold their position and are avoided like the rest ###

        outside = [(x_measured[j], y_measured[j]) for j in range(total) if j not in members]

        motions = []

        for i in range(n - 2, -1, -1):

            other = [current[r] for r in range(n) if r != i] + outside

            slot = slots[i]

            distance = math.hypot(current[i][0] - slot[0], current[i][1] - slot[1])

            if distance <= DISTANCE_WITHOUT_PLAN_M:

                path_x = [slot[0]]
                path_y = [slot[1]]

            else:

                x_output, y_output = current[i]

                clearance_current = self.clearance_a_obstacles(rectangles, x_output, y_output)

                if clearance_current < CLEARANCE_STARTUP_PP_M:

                    output = self.slot_free(
                        rectangles, x_output, y_output, x_output, y_output, [],
                        CLEARANCE_STARTUP_PP_M,
                        clearance_segment=0.9 * min(RADIUS_ROBOT_M, clearance_current))

                    if output is not None:
                        x_output, y_output = output

                path_x, path_y, _x_bio, _y_bio = planner.best_neighbor(
                    [x_output], [y_output], [[slot[0]]], [[slot[1]]],
                    square_value_x, square_value_y, 0, AU_path_planning,
                    step_pp, -step_pp, select_function, select_scene, max_window=24)

                path_x = list(path_x)
                path_y = list(path_y)

                missing = math.hypot(path_x[-1] - slot[0], path_y[-1] - slot[1])

                if missing > EVA_Class_bioinspired.RADIUS_ARRIVAL_M:
                    print(f"WARNING: the regrouping route of {NAMES_ROBOTS[members[i]]} ends "
                          f"{missing:.2f} m from its slot", flush=True)

                    Run_Record.event("reagrupamiento_ruta_incompleta",
                                            robot=NAMES_ROBOTS[members[i]], missing_m=round(missing, 3))

            ### From where the robot is, so the first leg is checked too ###

            points_planned = len(path_x) + 1

            path_x, path_y = self.surround_robots(rectangles, [current[i][0]] + path_x,
                                                [current[i][1]] + path_y, other)

            ### Everyone else holds where they stand during this move ###

            paths_x = [[x_measured[j]] for j in range(total)]
            paths_y = [[y_measured[j]] for j in range(total)]

            for r in range(n):
                paths_x[members[r]] = [current[r][0]]
                paths_y[members[r]] = [current[r][1]]

            paths_x[members[i]] = path_x
            paths_y[members[i]] = path_y

            motions.append((paths_x, paths_y))

            print(f"   {NAMES_ROBOTS[members[i]]}: from ({current[i][0]:.2f}, {current[i][1]:.2f}) to "
                  f"({slot[0]:.2f}, {slot[1]:.2f}), {distance:.2f} m, "
                  f"route of {len(path_x)} points ({len(path_x) - points_planned} of detour "
                  f"around other robots)", flush=True)

            Run_Record.event(
                "reagrupamiento_movimiento", robot=NAMES_ROBOTS[members[i]], formation=name_formation,
                since=[round(current[i][0], 3), round(current[i][1], 3)],
                until=[round(slot[0], 3), round(slot[1], 3)],
                distance_m=round(distance, 3), points_path=len(path_x),
                points_deviation=len(path_x) - points_planned)

            current[i] = slot

        return motions, name_formation

    def path_with_clearance(self, rectangles, path_x, path_y, clearance):

        """"
        Route points moved clear of the scene objects by 'clearance' where possible.

        A point already clear is kept. Otherwise the nearest usable position is
        searched with puesto_libre, reachable in a straight line from the previous
        point of the new route; a point with no such position within 2 m is kept.

        Arguments:

            rectangles    (List Tuple) : obstacles as (x0, x1, y0, y1)
            ruta_x, ruta_y (Float list) : route as planned
            clearance        (Float)      : clearance wanted, m

        Return:

            (Float list, Float list) = the route with its points moved
        """""

        new_x = []
        new_y = []

        for x, y in zip(path_x, path_y):

            if self.clearance_a_obstacles(rectangles, x, y) >= clearance:
                point = (x, y)
            else:
                anchor = (new_x[-1], new_y[-1]) if new_x else (x, y)
                point = self.slot_free(rectangles, x, y, anchor[0], anchor[1], [], clearance)
                if point is None:
                    point = (x, y)

            new_x.append(point[0])
            new_y.append(point[1])

        return new_x, new_y

    def gap_of_approximation(self, m, x_plan, y_plan, type_formation, signal_formation):

        """"
        Slot the incorporated agent drives straight to while it is still far from it.

        The slot is the mean of the targets its neighbours ahead impose, with the
        same offsets as the formation controller. Beyond DISTANCIA_APROXIMACION_M the
        agent is sent to it directly; closer, the formation controller takes over.

        Arguments:

            m                (Integer)    : physical index of the robot
            x_plan, y_plan   (Float list) : positions used for the formation step
            type_formation   (String)     : active formation
            signal_formation (Tuple)      : formation signs

        Return:

            (Float, Float) = the slot, or None when the formation controller decides
        """""

        if (not AGENT_FREE or NAMES_ROBOTS[m] != AGENT_FREE
                or self.t_joining is None or self.joining_in_tolerance):
            return None

        offsets_x, offsets_y = MetricsFormation.offsets_formation(
            type_formation, len(self.members), signal_formation)

        gaps = targets_of_formation(
            [x_plan[i] for i in self.members], [y_plan[i] for i in self.members],
            self.members.index(m), offsets_x, offsets_y, radius=RADIUS_SWARM_M)

        if not gaps:
            return None

        x_gap = sum(h[0] for h in gaps) / len(gaps)
        y_gap = sum(h[1] for h in gaps) / len(gaps)

        if math.hypot(x_gap - x_plan[m], y_gap - y_plan[m]) <= DISTANCE_APPROXIMATION_M:
            return None

        return x_gap, y_gap

    def plan_agent_free(self, path_leader, AU_path_planning, select_function, select_scene,
                                square_value_x, square_value_y):

        """"
        Route of the free agent along the trail of the swarm.

        A leg planned to the first waypoint of the leader route, where the swarm
        starts the stage, followed by the leader route itself, so the agent comes up
        behind the tail and keeps following it. It joins as soon as a member is
        within the swarm radius, normally during the first leg. The leg ends at the
        start of the route and not further along it because the planner is local:
        from the lower corridor of scenario_test_factory_1, a goal one third along
        the route left the leg 3.09 m short, stuck against the block above it.
        Planned with the same planner and settings as the regrouping routes.

        Arguments:

            path_leader              (List)   : [x list, y list] of the leader route
            AU_path_planning         (String) : algorithm of the path planner
            select_function          (String) : fitness function of the planner
            select_scene             (String) : scenario key of Scenery.py
            square_value_x, square_value_y (List) : objects of the scenario

        Return:

            (List) = [x list, y list] of the route
        """""

        index = NAMES_ROBOTS.index(AGENT_FREE)
        rectangles = self.rectangles_of_the_scene(select_scene)

        clientID, robots = self.connect_EVA()
        x_measured, y_measured = EVA_Class_bioinspired.EVA_robot().Position_Robots(clientID, robots)

        x_output, y_output = x_measured[index], y_measured[index]
        clearance_current = self.clearance_a_obstacles(rectangles, x_output, y_output)

        if clearance_current < CLEARANCE_STARTUP_PP_M:

            output = self.slot_free(
                rectangles, x_output, y_output, x_output, y_output, [],
                CLEARANCE_STARTUP_PP_M, clearance_segment=0.9 * min(RADIUS_ROBOT_M, clearance_current))

            if output is not None:
                x_output, y_output = output

        goal = (path_leader[0][0], path_leader[1][0])

        step_pp = Histogram_Neighbor.STEP_MAX_PP_FOLLOWER_M

        path_x, path_y, _x_bio, _y_bio = Histogram_Neighbor.Histogram_Neighbor().best_neighbor(
            [x_output], [y_output], [[goal[0]]], [[goal[1]]],
            square_value_x, square_value_y, 0, AU_path_planning,
            step_pp, -step_pp, select_function, select_scene, max_window=24)

        missing = math.hypot(path_x[-1] - goal[0], path_y[-1] - goal[1])

        if missing > EVA_Class_bioinspired.RADIUS_ARRIVAL_M:

            print(f"WARNING: the route of the free agent {AGENT_FREE} ends {missing:.2f} m "
                  f"from the start of the leader route", flush=True)

            Run_Record.event("agente_libre_ruta_incompleta", robot=AGENT_FREE,
                                    missing_m=round(missing, 3))

        ### Then the trail of the swarm: the leader route from its second waypoint on ###

        path = [list(path_x) + list(path_leader[0][1:]), list(path_y) + list(path_leader[1][1:])]

        ### Clear of the scene objects by the reach of the avoidance (HOLGURA_RUTA_AGENTE_LIBRE_M) ###

        path = list(self.path_with_clearance(rectangles, path[0], path[1], CLEARANCE_PATH_AGENT_FREE_M))

        print(f"[incorporation] {AGENT_FREE} from ({x_measured[index]:.2f}, {y_measured[index]:.2f}) "
              f"towards ({goal[0]:.2f}, {goal[1]:.2f}), route of {len(path[0])} points", flush=True)

        Run_Record.event("agente_libre_ruta", robot=AGENT_FREE,
                                since=[round(x_measured[index], 3), round(y_measured[index], 3)],
                                toward=[round(goal[0], 3), round(goal[1], 3)], points=len(path[0]))

        return path

    def Regroup_swarm(self, path_leader, type_formation_base_data, AU_swarm,
                           AU_path_planning, select_function, select_scene,
                           square_value_x, square_value_y, signal_formation,
                           stage=None, total_stages=None):

        """"
        Brings the followers back around the leader before the formation phase.

        See REGROUP_BEFORE_FORMATION for why. The positions are read from the
        simulator rather than taken from the routes of the inspection: a robot can
        end an inspection half a metre away from the point it was sent to.

        Arguments:

            as plan_regrouping, plus
            stage, total_stages (Integer, optional) : only used for the progress log

        Return:

            none

        """""

        clientID, robots = self.connect_EVA()

        x_measured, y_measured = EVA_Class_bioinspired.EVA_robot().Position_Robots(
            clientID, robots)

        motions, _formation = self.plan_regrouping(
            path_leader, x_measured, y_measured, type_formation_base_data, AU_swarm,
            AU_path_planning, select_function, select_scene, square_value_x,
            square_value_y, signal_formation)

        ### One follower at a time, the rest holding still (see plan_regrouping) ###

        for paths_x, paths_y in motions:
            self.Simulation_EVA(paths_x, paths_y, stage=stage, total_stages=total_stages,
                                label="reagrupamiento", Scene=select_scene)

    def rectangles_of_the_scene(self, Scene):

        """"
        Obstacle rectangles of a scenario, read once and then kept.

        The same list the path planner and the training set are built from, so
        the selector cannot be looking at a different floor from the one the
        robots drive on. Reading it costs a call into Scenery.py, which is why it
        is cached: the control loop asks for it every step.

        Arguments:

            Scene (String) : scenario key of Scenery.py

        Return:

            (List Tuple) = obstacles as (x0, x1, y0, y1)

        """""

        if not hasattr(self, "rectangulos_por_escena"):
            self.rectangles_per_scene = {}

        if Scene not in self.rectangles_per_scene:
            self.rectangles_per_scene[Scene] = \
                Free_Space.rectangles_of_scene(Scene)

        return self.rectangles_per_scene[Scene]

    def Formation_controller(self, Particles, Scene, x_swarm, y_swarm):

        """"
        Formation the selector proposes for the space around the swarm.

        What this replaces
        ------------------
        The three descriptors used to come from two hand-written tables per
        scenario: a chain of coordinate tests that turned the position into a
        zone index, and a list that gave that index an area, an x span and a y
        span typed in by hand. That had three consequences. The numbers did not
        agree with the ones the network had been trained on, so the network was
        deployed on inputs it had never seen. The divisor used to normalise them
        did not agree either. And a scenario with no entry in the tables could
        not be run at all, which is why testing on an unseen layout still needed
        a person to look at it and write three numbers.

        They are now measured from the scenario geometry by the same code that
        built the training set, so training and execution share one definition by
        construction. It costs about 0.4 ms per call, negligible against a
        control step.

        Arguments:

            Particles       (Float list) : the 17 weights and biases
            Scene           (String)     : scenario key of Scenery.py
            x_swarm, y_swarm(Float)      : where the swarm is, in metres

        Return:

            output_NN (Integer) = index into type_formation_base_data,
                                  0 = n-gon, 1 = Line_x, 2 = Line_y

        """""

        ### Ablation: the selector is not asked (see FORMACION_FIJA) ###

        if FORMATION_FIXED:
            return INDEX_FORMATION[FORMATION_FIXED]

        rectangles = self.rectangles_of_the_scene(Scene)

        entry_area, entry_x, entry_y = descriptors_at(x_swarm, y_swarm, rectangles)

        ### A position that reads as occupied gives spans of zero, which is not a
        ### description of anything. It happens transiently when the swarm brushes
        ### an obstacle, so the last valid reading is reused rather than feeding
        ### the network three zeros and letting it answer whatever that maps to.

        if not hasattr(self, "last_descriptors"):
            self.last_descriptors = None

        if entry_x <= 0.0 or entry_y <= 0.0:

            if self.last_descriptors is None:
                return 0

            entry_area, entry_x, entry_y = self.last_descriptors

        else:
            self.last_descriptors = (entry_area, entry_x, entry_y)

        return self.red_selector(Particles, entry_area, entry_x, entry_y)

    def formation_in_point(self, Particles, Scene, x, y):

        """"
        Formation the selector answers at one place, with no memory.

        Formation_controller keeps the last valid reading for the leader's
        anticipated point. Asking about several places through it would mix
        their readings, so the exit check comes here instead.

        Arguments:

            Particles (Float list) : the 17 weights and biases
            Scene     (String)     : scenario key of Scenery.py
            x, y      (Float)      : place to ask about, in metres

        Return:

            (Integer) = index into type_formation_base_data, or None where the
                        place is occupied and says nothing about the space

        """""

        ### Ablation: the selector is not asked (see FORMACION_FIJA) ###

        if FORMATION_FIXED:
            return INDEX_FORMATION[FORMATION_FIXED]

        rectangles = self.rectangles_of_the_scene(Scene)

        area, opening_x, opening_y = descriptors_at(x, y, rectangles)

        if opening_x <= 0.0 or opening_y <= 0.0:
            return None

        return self.red_selector(Particles, area, opening_x, opening_y)

    def index_in_path(self, path_leader, x, y, until):

        """"
        Waypoint of the leader's route closest to a robot, looking back only.

        Only the WINDOW_QUEUE_POINTS waypoints up to 'until' are searched, so a
        route that passes the same place twice cannot put a robot on the earlier
        pass.

        Arguments:

            path_leader (List)    : [x list, y list] of the leader's route
            x, y        (Float)   : measured position of the robot
            until       (Integer) : last waypoint to consider

        Return:

            (Integer) = waypoint index

        """""

        since = max(0, until - WINDOW_QUEUE_POINTS)

        return min(range(since, until + 1),
                   key=lambda j: (path_leader[0][j] - x) ** 2 + (path_leader[1][j] - y) ** 2)

    def block_for__relax(self, Particles, Scene, path_leader, k, index_decision,
                             x_robots, y_robots, names=None):

        """"
        First place along the swarm where n-gone still does not fit.

        Looks from the back of the swarm forward: every robot at its measured
        position, ordered by where it is along the leader's route, then every
        waypoint from the last robot up to the anticipated point. Occupied places
        are skipped, since they say nothing about the space.

        Arguments:

            Particles          (Float list) : the 17 weights and biases
            Scene              (String)     : scenario key of Scenery.py
            path_leader        (List)       : [x list, y list] of the leader's route
            k                  (Integer)    : current waypoint
            indice_decision    (Integer)    : anticipated waypoint the selector used
            x_robots, y_robots (Float list) : measured positions, leader last

        Return:

            (Tuple) = (place, x, y, formation index) of the first place that rules
                      n-gone out, or None when the whole swarm is clear

        """""

        indices = [self.index_in_path(path_leader, x_robots[i], y_robots[i], k)
                   for i in range(len(x_robots))]

        places = []

        for i in sorted(range(len(x_robots)), key=lambda i: indices[i]):

            if names is not None:
                name = names[i]
            else:
                name = NAMES_ROBOTS[i] if i < len(NAMES_ROBOTS) else "robot %d" % i

            places.append((name, x_robots[i], y_robots[i]))

        for j in range(min(indices), index_decision + 1):
            places.append(("route point %d" % (j + 1),
                            path_leader[0][j], path_leader[1][j]))

        for name, x, y in places:

            formation = self.formation_in_point(Particles, Scene, x, y)

            if formation is not None and formation != 0:
                return name, x, y, formation

        return None

    def red_selector(self, Particles, entry_area, entry_x, entry_y):

        """"
        The trained network, from raw descriptors to a formation index.

        Arguments:

            Particles    (Float list) : the 17 weights and biases
            entrada_area (Float)      : free area, m2
            entrada_x    (Float)      : free span along x, m
            entrada_y    (Float)      : free span along y, m

        Return:

            output_NN (Integer) = index into type_formation_base_data

        """""

        if SELECTOR_SOFTMAX:

            ### Same divisors as Selector_Data.py: the arena, not the sample
            ### maximum, so nothing about the test sets leaks into the scaling.

            entry_area = entry_area / NORMALIZATION_ENTRIES[0]
            entry_x = entry_x / NORMALIZATION_ENTRIES[1]
            entry_y = entry_y / NORMALIZATION_ENTRIES[2]

        ### Hidden layer (2 neurons) ###

        H1 = self.Sigmoid(
            Particles[0] * entry_area + Particles[1] * entry_x + Particles[2] * entry_y + Particles[3])
        H2 = self.Sigmoid(
            Particles[4] * entry_area + Particles[5] * entry_x + Particles[6] * entry_y + Particles[7])

        ### Output layer (3 neurons, one per candidate formation) ###

        logit_1 = Particles[8] * H1 + Particles[9] * H2 + Particles[10]    # n-gon
        logit_2 = Particles[11] * H1 + Particles[12] * H2 + Particles[13]  # Line_x
        logit_3 = Particles[14] * H1 + Particles[15] * H2 + Particles[16]  # Line_y

        if SELECTOR_SOFTMAX:

            ### Softmax (numerically stable) followed by argmax. The index it       ###
            ### returns maps one-to-one onto type_formation_base_data, so the       ###
            ### result is always a valid formation -- no lookup table, no gaps.     ###

            logits = [logit_1, logit_2, logit_3]
            larger = max(logits)
            exponential = [math.exp(v - larger) for v in logits]
            accum = sum(exponential)
            probabilities = [v / accum for v in exponential]

            output_NN = probabilities.index(max(probabilities))

            return output_NN

        ### --- Previous deployment scheme, kept for reproducibility --- ###

        NN_1 = self.Sigmoid(logit_1)
        NN_2 = self.Sigmoid(logit_2)
        NN_3 = self.Sigmoid(logit_3)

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



