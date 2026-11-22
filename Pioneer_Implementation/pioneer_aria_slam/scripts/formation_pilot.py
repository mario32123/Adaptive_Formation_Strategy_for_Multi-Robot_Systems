#!/usr/bin/env python3
"""
formation_pilot.py

First physical experiment of the adaptive formation strategy: the leader is
driven by hand, the follower holds the formation the trained selector asks for.

What this node does and does not do
-----------------------------------
It reads each robot's pose from TF, map to base_link, and their localisation
covariance from amcl_pose; it asks the occupancy grid for the three
free-space descriptors at the leader, passes them through the Formation Selector
trained for two Pioneers, and places the follower at the offset that formation
prescribes. It publishes velocities for the follower only. Nothing is sent to
the leader, which is teleoperated, so the leader route planner and the
CoppeliaSim control loop are both out of the picture for this run.

Why the leader is teleoperated
------------------------------
Two pieces of the simulation stack have no ROS2 side yet: the path planner still
reads Scenery.py, and the bio-inspired control law lives inside the CoppeliaSim
client. Driving the leader by hand removes both from the first experiment and
leaves exactly the part worth testing on real hardware: that the selector picks
the right formation from the real map, and that a real robot can hold it.

The formation geometry is the repository's
------------------------------------------
The offsets are the ones Swarm_controller_coppeliasim.py builds, for the two
robot case, read straight from its chain convention:

    rel[leader]   = (0, 0)
    rel[follower] = rel[leader] - optimum[0]

so the follower target is the leader position minus one offset. They are
world-axis aligned, not rotated into the leader body frame, because Line_x and
Line_y are defined against the map axes and the selector's descriptors measure
openings along those same axes.

    Line_x   offset = (spacing * sign_x,  0)
    Line_y   offset = (0,  spacing * sign_y)
    n-gone   offset = (spacing * sign_x, -spacing * sign_y)

n-gone with two robots is the first step of the zigzag, so the two robots sit on
a diagonal and their separation is spacing * sqrt(2), not spacing. That is what
the simulation does for n = 2; it is stated here because it surprises people who
expect every formation to put the robots the same distance apart.

The signs follow the sense in which the leader is advancing along each axis, the
same rule signs_per_direction uses, held through a deadband so that noise around
zero does not flip the formation.

Safety
------
This drives a real robot on its own. It refuses to move unless `enable` is true,
and it publishes a zero velocity whenever anything is not right: a pose older
than `pose_timeout_s`, a covariance above `max_sigma_m`, a target that falls on
an occupied cell, or the two robots closer than `min_separation_m`. Ctrl+C stops
the follower before exiting. Keep the leader in sight and keep a hand near the
leader's teleop keys: stopping the leader stops the experiment.

Usage:
    ros2 run pioneer_aria_slam formation_pilot.py --ros-args -p enable:=false
    ros2 run pioneer_aria_slam formation_pilot.py --ros-args \
        -p enable:=true -p log_csv:=formation_data/pilot_run_1.csv

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import ast
import csv
import math
import os
import signal
import sys
import time

import rclpy
import tf2_ros
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor

from geometry_msgs.msg import PoseStamped, Twist
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan, Range
from std_msgs.msg import String


FORMATIONS = ["n-gone", "Line_x", "Line_y"]

### Normalisation of the selector inputs. These are the arena dimensions the
### dataset was built with, not maxima of any sample, and they must match
### Selector_Data.py or the network sees inputs on a different scale.

AREA_MAX_M2 = 625.5
OPENING_MAX_M = 26.45


def load_weights(path, key):
    """
    The 17 parameters of the best run in a PSO campaign file.

    The file holds every experiment of the campaign, one per row, and the first
    row is not the best one. The run to deploy is the one whose own minimum is
    the lowest, which is how Swarm_controller_coppeliasim.py chooses it too.

    Arguments:

        path (String) = campaign csv
        key  (String) = algorithm suffix of the column names, e.g. PSO_2robots

    Return:

        (List Float, Float) = the 17 parameters and the cost they reached
    """
    csv.field_size_limit(10 ** 9)

    best, best_cost = None, None

    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cost = float(row["Min_value_exp_%s" % key])
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best = ast.literal_eval(row["Weights_and_biases_%s" % key])

    if best is None:
        raise RuntimeError("no rows in %s" % path)

    return [float(v) for v in best], best_cost


def selector(weights, area, x_max, y_max):
    """
    Forward pass of the 3-2-3 Formation Selector.

    Arguments:

        weights (List Float) = the 17 parameters
        area    (Float)      = free area at the point, in square metres
        x_max   (Float)      = free span along x through the point, in metres
        y_max   (Float)      = free span along y through the point, in metres

    Return:

        (String, List Float) = chosen formation and the three probabilities
    """
    w = weights
    a, x, y = area / AREA_MAX_M2, x_max / OPENING_MAX_M, y_max / OPENING_MAX_M

    h1 = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, w[0] * a + w[1] * x + w[2] * y + w[3]))))
    h2 = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, w[4] * a + w[5] * x + w[6] * y + w[7]))))

    logits = [w[8] * h1 + w[9] * h2 + w[10],
              w[11] * h1 + w[12] * h2 + w[13],
              w[14] * h1 + w[15] * h2 + w[16]]

    top = max(logits)
    exponentials = [math.exp(v - top) for v in logits]
    total = sum(exponentials)
    probabilities = [v / total for v in exponentials]

    return FORMATIONS[probabilities.index(max(probabilities))], probabilities


_METRICS = None


def formation_metrics():
    """
    Formation_Metrics of the swarm repository, imported once.

    The offsets are read from there rather than written here on purpose. The
    same function builds the footprints that set the admissibility thresholds of
    the training set, so a formation the node aims at and a formation the
    selector was taught about cannot drift apart. Writing them twice is exactly
    how they would.

    Return:

        (module) = Libraries.Formation_Metrics
    """
    global _METRICS

    if _METRICS is None:
        libraries = os.environ.get("ADAPTIVE_FORMATION_LIBRARIES") or os.path.normpath(os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "..", "..", "..",
            "Leader_follower_Bio_inspired_CoppeliaSim", "Libraries"))

        if libraries not in sys.path:
            sys.path.insert(0, libraries)

        import Formation_Metrics
        _METRICS = Formation_Metrics

    return _METRICS


def chain_of(formation, spacing, sign_x, sign_y, robots=2):
    """
    Where each robot of the swarm belongs, relative to the leader.

    The offsets are a chain: each robot is placed against the one ahead of it,
    not against the leader. Positions relative to the leader come from
    accumulating them backwards, which is the construction
    Swarm_Controller_Bioinspired uses:

        rel[last]  = (0, 0)              the leader
        rel[i]     = rel[i + 1] - offset[i]

    With two robots the chain has one link and the follower sits one offset
    behind, which is all the pilot ever needed. With three the middle robot
    keeps its distance from the one ahead and the last from the middle, and
    that chain is the part of the strategy a pair cannot exercise at all.

    Arguments:

        formation (String)  = n-gone, Line_x or Line_y
        spacing   (Float)   = ideal distance to the neighbour, in metres
        sign_x    (Integer) = sense the leader advances along x, +1 or -1
        sign_y    (Integer) = sense the leader advances along y, +1 or -1
        robots    (Integer) = how many robots are in the formation

    Return:

        (List Tuple) = (dx, dy) per robot against the leader, leader last and
                       at the origin
    """
    offsets_x, offsets_y = formation_metrics().offsets_formation(
        formation, robots, (sign_x, sign_y), value=spacing)

    relative_x = [0.0] * robots
    relative_y = [0.0] * robots

    for i in range(robots - 2, -1, -1):
        relative_x[i] = relative_x[i + 1] - offsets_x[i]
        relative_y[i] = relative_y[i + 1] - offsets_y[i]

    return list(zip(relative_x, relative_y))


def offset_of(formation, spacing, sign_x, sign_y):
    """
    The offset to subtract from the leader to place a single follower.

    Kept because the two-robot pilot, campaign A and the offline harnesses all
    read it. It is the two-robot case of chain_of, written against it so that
    there is one definition of the geometry and not two.

    Arguments:

        formation (String)  = n-gone, Line_x or Line_y
        spacing   (Float)   = ideal distance to the neighbour, in metres
        sign_x    (Integer) = sense the leader advances along x, +1 or -1
        sign_y    (Integer) = sense the leader advances along y, +1 or -1

    Return:

        (Float, Float) = offset to subtract from the leader position
    """
    follower_x, follower_y = chain_of(formation, spacing, sign_x, sign_y, 2)[0]

    return -follower_x, -follower_y


def yaw_of(orientation):
    """Yaw of a quaternion that only turns about z."""
    return math.atan2(2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
                      1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z))


def wrap(angle):
    """Angle folded onto -pi .. pi."""
    return math.atan2(math.sin(angle), math.cos(angle))


def write_rows(path, rows, append=False):
    """
    Writes the rows, and if it cannot, prints them instead.

    A run costs two robots, a corridor and an operator. Losing it to a missing
    directory is not acceptable, so the directory is created and any failure
    falls back to the terminal.

    The fields are the union of every row's keys and not the first row's, and
    the fallback catches everything and not only OSError. Both were learned on
    2026-10-29: campaign A writes a row per trial and a row per tape
    measurement, the tape rows carry three keys the trial rows do not, and
    DictWriter raised ValueError on the first of them. The header had been
    written from the trial row, two rows reached the file, the other twenty-five
    did not, and the fallback that exists precisely to print what could not be
    written never ran because ValueError is not OSError. Nine trials of tape
    readings, typed one by one by the operator, existed only in the terminal.

    Arguments:

        path   (String)    = destination csv
        rows   (List Dict) = what to write
        append (Bool)      = add to an existing file instead of replacing it

    Return:

        (Bool) = True when the file was written
    """
    if not rows:
        return False

    try:
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)

        new = not append or not os.path.exists(path)

        ### Union, in the order the keys first appear, so a row that carries
        ### more than the first one does not take the file down with it.

        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)

        with open(path, "a" if append else "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, restval="")
            if new:
                writer.writeheader()
            writer.writerows(rows)

        return True

    except Exception as problem:
        print("\n  COULD NOT WRITE %s: %s" % (path, problem))
        for row in rows:
            print("  %s" % row)
        return False


class FormationPilot(Node):

    def __init__(self, name="formation_pilot"):

        ### The name is an argument so that a node built on this one does not
        ### appear on the graph as a second formation_pilot, which would clash
        ### with a real one and make two different programs indistinguishable
        ### in a log.

        super().__init__(name)

        text = ParameterDescriptor(dynamic_typing=True)

        self.declare_parameter("leader", "leia", text)
        ### One name keeps the pair working as it always did. A list drives a
        ### chain, ordered from the robot behind the leader outwards, so
        ### followers:=[labrovis, cic] puts LABROVIS next to the leader and CIC
        ### at the tail. The repository numbers the chain the other way, leader
        ### last, and the mapping is done once where the records are built.

        self.declare_parameter("follower", "labrovis", text)
        self.declare_parameter("followers", [], text)
        self.declare_parameter("base_frame", "base_link", text)
        self.declare_parameter("spacing_m", 1.162, text)

        ### Which law places the follower.
        ###
        ###   proportional : the offset of the formation, straight from the
        ###                  chain convention. What the first pilot runs used.
        ###   bioinspired  : Swarm_Controller_Bioinspired of the repository, the
        ###                  PSO that the article is about. Costs 2.4 ms a call,
        ###                  measured, which is 5 % of a 50 ms step.
        ###
        ### Only the second produces numbers comparable with the simulation.
        ### The first is kept because it is a baseline worth reporting against,
        ### and because it is simple enough to debug a stack with.

        self.declare_parameter("control_law", "proportional", text)
        self.declare_parameter("enable", False, text)

        self.declare_parameter("map_yaml", "", text)
        self.declare_parameter("weights_csv", "", text)
        self.declare_parameter("weights_key", "PSO_2robots", text)

        ### The network of a swarm of a different size, loaded when the crew
        ### changes. The admissibility thresholds scale with the number of
        ### robots -- a chain of three needs 3.599 m of free span along an axis
        ### where a pair needs 2.437 m -- so a swarm that loses or gains a
        ### robot must read the policy trained for its new size or it keeps
        ### refusing shapes its body now fits. Left empty the crew can still
        ### change and the network simply stays as it was, which is wrong but
        ### is at least stated here rather than happening quietly.

        self.declare_parameter("weights_csv_pair", "", text)
        self.declare_parameter("weights_key_pair", "PSO_2robots", text)
        self.declare_parameter("swarm_libraries", "", text)

        self.declare_parameter("rate_hz", 10.0, text)
        self.declare_parameter("max_linear", 0.25, text)
        self.declare_parameter("max_angular", 0.6, text)
        self.declare_parameter("gain_linear", 0.8, text)
        self.declare_parameter("gain_angular", 1.5, text)
        self.declare_parameter("tolerance_m", 0.10, text)

        ### How near a DETOUR point counts as standing on it.
        ###
        ### Larger than tolerance_m on purpose. A slot is a destination and
        ### wants ten centimetres; a point on the leader's track is a step on
        ### the way and wants none of that precision. What it does want is to
        ### stop being steered at from close up: the bearing to a point 0.10 m
        ### away swings 27 degrees for every five centimetres of drift, so the
        ### heading error becomes noise and the robot turns for ever chasing
        ### it. That cost a whole leg on 2026-11-02, 3120 degrees of turning
        ### for 1.38 m of travel.

        self.declare_parameter("target_deadzone_m", 0.25, text)

        ### How fast a robot creeps forward while it is still correcting its
        ### heading, in a place too narrow to turn on the spot.
        ###
        ### Turning in place sweeps the circumscribed radius, 0.425 m. The
        ### doorway out of the vision room holds 0.35 m at its tightest, so a
        ### robot that stops there to face its target scrapes the frame, while
        ### the same robot moving along the passage needs only its half width,
        ### 0.28 m. Below the radius it keeps moving and turns as it goes.

        ### The avoidance law's two teammate distances, BETWEEN CENTRES.
        ###
        ### They used to be derived by subtracting twice the growth of the body
        ### disc from the library's own clearances, and that subtraction
        ### overshot: the block that does it documents "influence, the heading
        ### starts bending 1.050 m" and the code delivered 0.940 m, because
        ### 0.380 - 2 x 0.1452 is 0.090 and not the 0.200 that 1.050 m needs.
        ### The band between the law bending and the bodies touching at 0.850 m
        ### was therefore 0.09 m wide instead of 0.20 m. A robot closing at
        ### 0.2 m/s crosses 0.09 m in 0.45 s, under five control cycles, and on
        ### 2026-11-03 three separate guards were each written inside that band
        ### and each failed there: the swarm reached body overlap on tour_7,
        ### tour_8 and tour_9 in the same few centimetres.
        ###
        ### Stated outright, the intent is checkable and the arithmetic cannot
        ### drift from the comment that describes it.

        ### The follower allowed to move this cycle, or None for all of them.
        self.placing = None

        ### How little air to a wall the heading law tolerates before it bends.
        ###
        ### EVA's pioneer profile asks for 0.40 m of clearance from the edge of
        ### the avoidance disc, and raising that disc from 0.280 m to 0.425 m
        ### for the teammate rules quietly added 0.145 m to this one as well.
        ### The block that did it left the walls alone on purpose -- "a wall is
        ### not a teammate and a bigger disc is exactly the conservatism that
        ### was wanted" -- and the conservatism turned out to be unaffordable:
        ### the four planned legs give a mean of 0.258 m of air from the disc
        ### edge to the nearest wall, and only 7 of their 183 waypoints reach
        ### 0.40 m. The law was therefore in avoidance on 96 % of the route and
        ### never quiet, so the heading it returned never settled: on 2026-11-03
        ### LABROVIS spent 1963 of 2614 cycles of leg 1 "turning to face the
        ### target" with its angular rate saturated and no forward motion in
        ### 78 % of them -- about eleven full revolutions, and the leg timed out
        ### 10.30 m short.
        ###
        ### At 0.15 m the law is quiet over 86 % of the route and speaks in the
        ### tightest 14 %, the doorway among it, which is what a wall rule is
        ### for. The robot fits: the 0.64 by 0.56 m body passes the narrowest
        ### point with 0.07 m to spare when it is aligned with the corridor,
        ### and it is only the circumscribed DISC that does not. The creep rule,
        ### point_occupied and the four lidar slits at 0.68 m all still apply.

        ### How far along the track in front a follower aims.
        ###
        ### The cursor walks past every point the robot has already reached and
        ### the first one left over is whatever lies just beyond
        ### target_deadzone, so the robot was always steering at a point about
        ### a quarter of a metre away: on 2026-11-03, 1880 of LABROVIS's 2614
        ### cycles on leg 1 had its target between 0.25 m and 0.40 m, mean
        ### 0.359 m. The bearing to a point that close swings hugely for a few
        ### centimetres of pose noise, and since no forward motion is allowed
        ### until the heading is within align_rad, the robot turns instead of
        ### driving -- and turning about its own centre does not bring the
        ### point any nearer. With a wall pushing the heading the other way
        ### there is no fixed point at all: LABROVIS turned at its saturated
        ### 0.6 rad/s for 113 s one way, about eleven full revolutions, then
        ### 92 s the other, and the leg timed out 10.30 m short with the swarm
        ### in the same place it had been 222 s earlier.
        ###
        ### The leader never had this problem because it uses pure pursuit at
        ### lookahead_m and aims well ahead of itself. This is the same idea for
        ### the followers: the cursor still records what has been REACHED, and
        ### what is AIMED AT is a point a lookahead further on, whose bearing
        ### is stable. Two different questions again, answered with one number.

        ### Kept, and set at the deadzone, which is the behaviour it replaced.
        ###
        ### It was raised to 0.60 m on the theory that a point 0.36 m away was
        ### too close for a stable bearing. Simulating leg 1 over 0.15 m to
        ### 0.80 m settled it: the turn rate saturates on 0.0 % of cycles at
        ### EVERY value, so the lookahead never had anything to do with the
        ### spin -- taking the avoidance law out of the steering is what stops
        ### it. What the lookahead does do is chord across the bends, which is
        ### the fault retracing point by point was written to avoid, and the
        ### cost compounds down the chain: the tail's worst body clearance went
        ### from -0.046 m at 0.25 m to -0.285 m at 0.60 m and -0.425 m at
        ### 0.80 m. A knob that buys no stability and spends clearance belongs
        ### at the setting that spends none.

        self.declare_parameter("follower_lookahead_m", 0.25, text)

        ### Left at the library's own figure.
        ###
        ### It was lowered to 0.15 m on an analysis of how little air the legs
        ### leave against this distance. That analysis was about a code path
        ### that does not run: bend_around passes `rectangles` as an EMPTY list,
        ### so walls never reach the law at all when it places a follower, and
        ### this constant only sets how far away the LEADER is kept, since the
        ### leader is passed as `stopped`. Worse, 0.15 m is exactly
        ### MARGIN_HARD_AVOIDANCE_M in the pioneer profile, so the influence
        ### band was left with no width at all and anything entering it was
        ### already hard. The knob stays, because it is worth being able to
        ### reach, and it stays where the library put it.

        ### How long a robot may sit still with somewhere to be before the
        ### node says so out loud.
        ###
        ### Every failure of 2026-11-03 looked the same from outside: a robot
        ### stopped, with room around it, for as long as the leg lasted. The
        ### reason was in the account each time -- "bodies overlap", "turning to
        ### face the target", "going around (0 % speed)" -- but it was in a CSV
        ### nobody reads until afterwards, so each one cost a full 120 s or
        ### 261 s before anyone knew. A stall cannot always be prevented; being
        ### told about it in eight seconds instead of four minutes can.

        self.declare_parameter("stall_warn_s", 8.0, text)

        self.declare_parameter("wall_influence_m", 0.40, text)

        self.declare_parameter("teammate_hard_m", 0.90, text)
        self.declare_parameter("teammate_bend_m", 1.05, text)

        self.declare_parameter("creep_speed_ms", 0.06, text)
        self.declare_parameter("body_radius_m", 0.280, text)
        self.declare_parameter("follow_track", True, text)

        ### Whether a follower bends around what is in its way instead of
        ### stopping in front of it.
        ###
        ### Until 2026-11-01 this lived only in the mission's go_to, which
        ### drives the legs between points. The formation phase, which is what
        ### runs while the swarm travels, had no tangential avoidance at all:
        ### its only obstacle sense was the four forward slits of readings_ir
        ### at 55, 20, -15 and -42 degrees, and its only response to a teammate
        ### was the yield rule, which stops one robot and tells the other it has
        ### the right of way.

        self.declare_parameter("avoid_teammates", True, text)

        ### The sonar ring, as a second opinion at short range.
        ###
        ### The lidar is one plane 0.15 m ahead of the turning centre. The ring
        ### is on the body and covers it, which is where two robots of a chain
        ### actually meet, so it is read as a floor under everything else: no
        ### matter what the map and the poses say, a return closer than this
        ### stops the robot.

        ### Sixteen, measured on 2026-11-02: these robots carry the front ring
        ### and the rear one, and all three report the full set. It was written
        ### for eight on the assumption of a front ring only, which would have
        ### thrown away everything behind the robot, and behind is where the
        ### follower that was run into was standing.

        self.declare_parameter("use_sonar", True, text)
        self.declare_parameter("sonar_stop_m", 0.35, text)
        self.declare_parameter("sonar_count", 16, text)

        ### Only the arc the robot is driving into counts.
        ###
        ### The ring sees all round, and that is the wrong question for a stop:
        ### a wall 0.30 m off the left shoulder is not a reason to brake while
        ### driving forward along the passage it forms. Measured on 2026-11-02:
        ### with the floor applied all round, 1018 of the 2398 cycles of a leg
        ### were sonar stops, all of them on readings at +90, -90 and -30
        ### degrees, because the corridor is 0.35 m wide at its tightest and
        ### sonar_stop_m is 0.35 m. The same number. The swarm crawled 2.5 m in
        ### 120 s and the leg timed out.
        ###
        ### Sixty degrees either side of the heading keeps everything the robot
        ### can actually run into and discards the walls it is driving between.

        self.declare_parameter("sonar_arc_deg", 60.0, text)
        self.declare_parameter(
            "sonar_angles_deg",
            [90.0, 50.0, 30.0, 10.0, -10.0, -30.0, -50.0, -90.0,
             -90.0, -130.0, -150.0, -170.0, 170.0, 150.0, 130.0, 90.0], text)
        self.declare_parameter("align_rad", 0.5, text)
        ### Heading errors below this are not worth turning for. Tracking a slot
        ### that is itself moving, a plain proportional law reverses its turn
        ### every few tenths of a second: simulated over this map it reversed 92
        ### times in 28 s, and 46 % of the steps of the second pilot run were
        ### spent turning rather than closing. A deadband of 0.15 rad removed the
        ### reversals entirely without moving the held spacing off 1.165 m
        ### against a 1.162 m target, because what the formation needs is the
        ### position of the follower, not its heading.

        self.declare_parameter("turn_deadband_rad", 0.15, text)

        self.declare_parameter("switch_confirmations", 5, text)
        self.declare_parameter("relax_with_whole_swarm", True, text)
        self.declare_parameter("relax_wait_s", 20.0, text)
        self.declare_parameter("segment_step_m", 0.20, text)
        ### Swarm_controller_coppeliasim.py uses 0.5 m, and the reason matters
        ### here more than in simulation: the sign decides which side of the
        ### leader the slot sits on, so a sign that flips moves the target by
        ### twice the spacing, 2.3 m, straight across the leader. Five
        ### centimetres of wobble must not be able to do that.

        self.declare_parameter("direction_deadband_m", 0.5, text)
        self.declare_parameter("pose_timeout_s", 1.5, text)
        self.declare_parameter("max_sigma_m", 0.35, text)
        ### Raised from 0.70 m on 2026-10-21, after measuring the stopping
        ### distance. LEIA needs 0.134 m to stop from its top speed of
        ### 0.215 m/s, so a floor of 0.70 m left 0.566 m against the 0.560 m at
        ### which two bodies touch: six millimetres, and that assuming it closes
        ### on a leader standing still. 0.75 m leaves five centimetres of real
        ### margin. It costs more time held in narrow places, which is the
        ### trade, and 1.1 s of holding was enough to lose the follower in a
        ### doorway once, so this is a number to revisit with the data rather
        ### than a settled one.

        self.declare_parameter("min_separation_m", 0.75, text)

        ### Where the hard stop goes once something is steering around the
        ### neighbours instead of driving straight at a slot. min_separation_m
        ### is sized for a robot heading at another one: contact at 0.560 m plus
        ### the 0.134 m it needs to stop. Under the repository's law the inward
        ### part of the motion is removed near a teammate, so the figure that
        ### matters is contact, and keeping the larger floor deadlocks a pair:
        ### both stop below it and neither is commanded away. Campaign A spent
        ### 968 cycles frozen that way on 2026-10-29 and none at all after.
        ### Only used when control_law is bioinspired, which is what carries
        ### the avoidance.

        self.declare_parameter("contact_stop_m", 0.62, text)

        ### Who gives way to whom when two robots are inside the floor.
        ###
        ### Until 2026-10-30 the rule was: stop if the NEAREST robot, any robot,
        ### is inside the floor. That stops both halves of a pair, so neither is
        ### ever commanded away and the pair stays frozen until a human moves
        ### one. It happened on the first corridor attempt: CIC crossed 3.32 m
        ### towards its n-gone slot, its straight line passed over LABROVIS, the
        ### two closed to 0.535 m and both stopped for good.
        ###
        ### A robot now gives way only to a robot it is CLOSING ON. One moving
        ### away from its neighbour has no reason to stop, and by not stopping
        ### it opens the gap and releases the one that did. When both are
        ### closing on each other, which a directional rule alone cannot settle,
        ### the robot nearer the leader keeps going and the one further back
        ### gives way: the chain already orders them, so there is always exactly
        ### one that moves.

        self.declare_parameter("yield_directional", True, text)

        ### How much of the motion has to point at the neighbour to count as
        ### closing on it, as a cosine. Zero would stop a robot passing beside
        ### another on the faintest component towards it; 0.2 is about 78
        ### degrees, so only motion genuinely into the neighbour counts. The
        ### steering around it is the law's job, not this gate's: this is the
        ### last resort, not the avoidance.

        self.declare_parameter("closing_cosine", 0.2, text)

        ### The robot is not a disc, and treating it as one let two of them
        ### touch on 2026-10-30 while both were already giving way.
        ###
        ### contact_stop_m, 0.62 m between centres, comes from DISTANCE_SAFETY_M,
        ### which is two radii of 0.280 m: half the WIDTH. A Pioneer 3-AT is
        ### 0.64 by 0.56 m, so two of them touch anywhere between 0.56 m side to
        ### side and 0.850 m corner to corner, and the repository knows it: 0.850
        ### is the circumscribed diameter its selector dataset is labelled with,
        ### and the simulation keeps routes 0.90 m from a standing robot. At the
        ### contact the two headings were 47 degrees apart, which is the corner
        ### case, and 0.467 m between centres had them overlapping while the
        ### gate still read a comfortable margin.
        ###
        ### The gate now measures the air between the two bodies instead of the
        ### distance between their centres, so side to side they may close to
        ### 0.56 m without stopping and corner to corner they stop at 0.85 m,
        ### which is what the geometry asks for and a single number cannot say.

        self.declare_parameter("body_aware_floor", True, text)
        self.declare_parameter("body_length_m", 0.64, text)
        self.declare_parameter("body_width_m", 0.56, text)

        ### How much air to keep between the bodies. The worst stop measured on
        ### these three robots was 0.134 m, and the gate fires when the clearance
        ### is ALREADY below this, so anything less than the stopping distance is
        ### spent before the wheels react and the robots touch anyway.
        ###
        ### Lowered from 0.20 m on 2026-10-31. At 0.20 the gate fires between
        ### 0.84 m and 0.92 m between centres depending on how the two are
        ### turned, and the formation puts neighbours at 1.162 m: twenty-four
        ### centimetres of working room, which ordinary tracking error spends.
        ### A run that day had LABROVIS sitting a median 1.02 m from the leader
        ### and inside the gate 37 % of the time, so it gave way to the leader,
        ### CIC gave way to it, and the swarm never formed at all. At 0.14 m the
        ### gate fires between 0.78 m and 0.86 m, which leaves half as much
        ### again, and still more than the 0.134 m worst stop measured on these
        ### robots.

        self.declare_parameter("body_margin_m", 0.14, text)

        ### Stop every so many metres of leader travel and ask for the tape.
        ### Zero never stops. Section 7 of the protocol: the formation error is
        ### computed by differencing poses, so without an external check a
        ### driving run produces no evidence that any of it is true. The run of
        ### 2026-10-29 is the reason this exists: its internal numbers were
        ### excellent while a 0.15 m mechanical error sat inside them, and only
        ### the tape could see it.

        self.declare_parameter("tape_every_m", 0.0, text)
        self.declare_parameter("tape_units", "cm", text)
        self.declare_parameter("log_csv", "", text)

        get = lambda name: self.get_parameter(name).value

        self.leader_name = str(get("leader"))
        named = [str(name) for name in (get("followers") or [])]
        self.follower_names = named or [str(get("follower"))]
        self.robots = len(self.follower_names) + 1

        ### Kept for the messages and the logs of a two robot run, which read
        ### better naming the robot than saying "follower 0".
        self.follower_name = self.follower_names[0]
        self.base_frame = str(get("base_frame"))
        self.spacing = float(get("spacing_m"))
        self.control_law = str(get("control_law"))
        self.enabled = bool(get("enable"))

        self.rate_hz = float(get("rate_hz"))
        self.max_linear = float(get("max_linear"))
        self.max_angular = float(get("max_angular"))
        self.gain_linear = float(get("gain_linear"))
        self.gain_angular = float(get("gain_angular"))
        self.tolerance = float(get("tolerance_m"))
        self.body_radius = float(get("body_radius_m"))
        self.follow_track = bool(get("follow_track"))
        self.target_deadzone = float(get("target_deadzone_m"))
        self.creep_speed = abs(float(get("creep_speed_ms")))
        self.stall_warn_s = float(get("stall_warn_s"))
        self.avoid_teammates = bool(get("avoid_teammates"))
        self.use_sonar = bool(get("use_sonar"))
        self.sonar_stop = float(get("sonar_stop_m"))
        self.sonar_count = int(get("sonar_count"))
        self.sonar_arc = math.radians(abs(float(get("sonar_arc_deg"))))
        self.sonar_angles = [math.radians(a) for a in get("sonar_angles_deg")]

        ### Set by a subclass while it is driving a planned route, cleared
        ### otherwise. The pilot on its own never uses it.

        self.convoy = False
        self.align_rad = float(get("align_rad"))
        self.turn_deadband = float(get("turn_deadband_rad"))

        self.confirmations_needed = int(get("switch_confirmations"))
        self.relax_whole_swarm = bool(get("relax_with_whole_swarm"))
        self.relax_wait_s = float(get("relax_wait_s"))
        self.segment_step = float(get("segment_step_m"))
        self.deadband = float(get("direction_deadband_m"))

        ### A sign CHANGE mirrors the whole chain: the robot that was behind
        ### the leader is suddenly in front of it, and the two followers have
        ### to swap sides, crossing each other to do it. Keeping a sign costs
        ### nothing, so changing one is asked for much more than confirming it.
        ###
        ### Measured on 2026-10-31: a run manoeuvring into the room flipped the
        ### chain ten times, four of them within five seconds of each other,
        ### and the two followers spent 47 % of it closer than 0.85 m, which is
        ### the distance at which two Pioneers can touch. A run the day before,
        ### on a straighter approach, flipped once and never came inside
        ### 1.29 m. The flaw was always there; the route decided whether it
        ### showed.

        self.declare_parameter("sign_commit_m", 1.20, text)
        self.declare_parameter("sign_hold_s", 5.0, text)
        self.sign_commit = float(self.get_parameter("sign_commit_m").value)
        self.sign_hold = float(self.get_parameter("sign_hold_s").value)
        self.sign_changed_at = 0.0
        self.pose_timeout = float(get("pose_timeout_s"))
        self.max_sigma = float(get("max_sigma_m"))
        self.min_separation = float(get("min_separation_m"))
        self.contact_stop = float(get("contact_stop_m"))
        self.yield_directional = bool(get("yield_directional"))
        self.closing_cosine = float(get("closing_cosine"))
        self.body_aware = bool(get("body_aware_floor"))
        self.body_length = float(get("body_length_m"))
        self.body_width = float(get("body_width_m"))
        self.body_margin = float(get("body_margin_m"))

        self.tape_every = float(get("tape_every_m"))
        self.tape_units = str(get("tape_units")).lower()
        if self.tape_units not in ("cm", "m"):
            raise SystemExit("tape_units must be cm or m.")
        self.tape_scale = 0.01 if self.tape_units == "cm" else 1.0

        ### Where each lidar sits, read from the transform tree the first time
        ### it is needed, and how far the leader has driven since the last stop.

        self.offsets = {}
        self.travelled = 0.0
        self.last_tape_at = 0.0
        self.tape_rows = []
        self.log_path = str(get("log_csv"))

        ### ------------------------------------------------ occupancy grid

        libraries = str(get("swarm_libraries")) or os.environ.get("ADAPTIVE_FORMATION_LIBRARIES") or os.path.normpath(os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "..", "..", "..",
            "Leader_follower_Bio_inspired_CoppeliaSim", "Libraries"))

        if libraries not in sys.path:
            sys.path.insert(0, libraries)

        ### Kept so that a subclass can import another module of the same
        ### package without resolving the path a second time, which is how the
        ### two copies of it would drift apart.

        self.libraries = libraries

        try:
            from Occupancy_Grid import OccupancyGrid
        except ImportError as problem:
            raise SystemExit(
                "Cannot import Occupancy_Grid from %s (%s).\n"
                "Point -p swarm_libraries:= at the Libraries folder of the "
                "Adaptive_Formation_Strategy repository." % (libraries, problem))

        map_yaml = str(get("map_yaml"))
        if not map_yaml or not os.path.isfile(map_yaml):
            raise SystemExit("Pass -p map_yaml:= the same map the AMCLs use.")

        self.grid = OccupancyGrid(map_yaml)

        ### ------------------------------------------------------- avoidance

        ### EVA_Class_bioinspired is a module of the Libraries package, so its
        ### parent has to be importable and not Libraries alone. The pilot
        ### resolved that path already and kept it.

        self.eva = None
        self.eva_module = None

        if self.avoid_teammates:
            parent = os.path.dirname(self.libraries)
            if parent not in sys.path:
                sys.path.insert(0, parent)

            try:
                import Libraries.EVA_Class_bioinspired as EVA
            except ImportError as problem:
                raise SystemExit(
                    "avoid_teammates is true but %s could not be imported (%s)."
                    % (parent, problem))

            ### Bridge-side, like every other override of this module: the map
            ### is the one this mission localises on. The module's own default
            ### assumes the package sits beside the repository, a layout that a
            ### clone of the repository does not reproduce.
            EVA.MAP_OCCUPANCY = map_yaml

            ### The law and the gate have to measure the same robot, or they
            ### deadlock against each other.
            ###
            ### heading_with_avoidance keeps clear of a disc of
            ### RADIUS_ROBOT_EVA_M, 0.280 m, which is the half WIDTH of the
            ### Pioneer. The contact gate measures the real 0.64 by 0.56 m
            ### rectangle, whose radial extent reaches 0.425 m at the corners.
            ### So with a teammate 0.94 m away the law reads 0.38 m of
            ### clearance, comfortably outside its hard margin, and the gate
            ### reads 0.09 m and stops the robot. Offline that cost a follower
            ### its whole leg: the law steered it onto an arc 0.94 m from the
            ### parked leader, the gate refused it, backing out opened the gap,
            ### the law steered it back, and the two sat on the boundary for
            ### 240 s of simulated time.
            ###
            ### Telling the law the body is the circumscribed disc fixes it from
            ### the right end. It is conservative, it contains the rectangle at
            ### every heading, and it puts the law's hard margin at 1.00 m
            ### between centres against the gate's 0.99 m, so the law bends
            ### away before the gate ever has to stop anything. It is set on
            ### this process only.

            circumscribed = 0.5 * math.hypot(self.body_length, self.body_width)

            ### Changing the body changes every distance measured against it,
            ### and those have to move with it or the law starts avoiding the
            ### formation itself.
            ###
            ### The teammate distances are clearances from the EDGE of the
            ### disc, so raising the disc from 0.280 m to 0.425 m pushes every
            ### threshold 0.29 m further out in centre-to-centre terms. With
            ### the influence left at 0.38 m the law began bending at 1.23 m
            ### between centres, and a follower's slot in Line_y is 1.162 m
            ### from the leader: the law was pushing each robot away from the
            ### exact place it was trying to reach. On 2026-11-02 LABROVIS sat
            ### 0.89 m short of its regroup slot turning on the spot until the
            ### phase timed out, twice.
            ###
            ### So they are restated against the new disc, in the terms that
            ### matter, which are distances between centres:
            ###
            ###     bodies touch at                      0.850 m
            ###     hard margin, motion into it removed  0.900 m
            ###     influence, the heading starts bending 1.050 m
            ###     a Line_y slot sits at                1.162 m  -> quiet
            ###
            ### The wall distances are left alone: a wall is not a teammate and
            ### INFLUENCE_AVOIDANCE_M measured from a bigger disc is exactly the
            ### conservatism that was wanted.

            if EVA.RADIUS_ROBOT_EVA_M < circumscribed:
                touch = 2.0 * circumscribed

                ### Never inside the bodies, and never out at the slot itself:
                ### a law that reaches the slot pushes each robot off the exact
                ### place it is trying to reach, which is the fault this
                ### restatement was written for in the first place.

                hard_at = max(touch + 0.05,
                              float(self.get_parameter("teammate_hard_m").value))
                bend_at = min(max(float(self.get_parameter("teammate_bend_m").value),
                                  hard_at + 0.05),
                              self.spacing - 0.05)

                EVA.MARGIN_HARD_TEAMMATE_FORMATION_M = hard_at - touch
                EVA.INFLUENCE_TEAMMATE_FORMATION_M = bend_at - touch

                ### The walls, for the reason given with wall_influence_m.
                wall = float(self.get_parameter("wall_influence_m").value)

                if wall < EVA.INFLUENCE_AVOIDANCE_M:
                    self.get_logger().info(
                        "Wall influence %.2f m -> %.2f m of air from the disc "
                        "edge: the legs average %.2f m and the law was never "
                        "quiet." % (EVA.INFLUENCE_AVOIDANCE_M, wall, 0.258))
                    EVA.INFLUENCE_AVOIDANCE_M = wall

                self.get_logger().info(
                    "Teammate distances restated for the bigger body: bending "
                    "from %.2f m and hard at %.2f m between centres, against a "
                    "%.3f m slot."
                    % (2.0 * circumscribed + EVA.INFLUENCE_TEAMMATE_FORMATION_M,
                       2.0 * circumscribed + EVA.MARGIN_HARD_TEAMMATE_FORMATION_M,
                       self.spacing))

            if EVA.RADIUS_ROBOT_EVA_M < circumscribed:
                self.get_logger().info(
                    "Avoidance body: %.3f m -> %.3f m, the disc that contains "
                    "the %.2f by %.2f m footprint at any heading, so the law "
                    "and the contact gate measure the same robot."
                    % (EVA.RADIUS_ROBOT_EVA_M, circumscribed,
                       self.body_length, self.body_width))
                EVA.RADIUS_ROBOT_EVA_M = circumscribed

            if EVA.ROBOT_PROFILE != "pioneer":
                self.get_logger().warn(
                    "the avoidance loaded with the %s profile. Its distances "
                    "are sized for that robot, and the Pioneer is %.2fx its "
                    "radius." % (EVA.ROBOT_PROFILE,
                                 0.280 / max(EVA.RADIUS_ROBOT_EVA_M, 1e-6)))

            self.eva_module = EVA
            self.eva = EVA.EVA_robot()
            self.eva.ensure_robots(self.robots)

            ### The law's own thresholds in centre-to-centre terms, kept for
            ### the rest of the node to reason with. not_yet_formed needs them:
            ### a link tighter than the bend distance is one the law is
            ### actively fighting, whatever the slot says.

            self.teammate_bend = (2.0 * circumscribed
                                  + EVA.INFLUENCE_TEAMMATE_FORMATION_M)
            self.teammate_hard = (2.0 * circumscribed
                                  + EVA.MARGIN_HARD_TEAMMATE_FORMATION_M)

            self.get_logger().info(
                "Avoidance: heading_with_avoidance, profile %s, "
                "teammates from %.2f m of clearance and hard at %.2f m, walls "
                "from %.2f m."
                % (EVA.ROBOT_PROFILE, EVA.INFLUENCE_TEAMMATE_FORMATION_M,
                   EVA.MARGIN_HARD_TEAMMATE_FORMATION_M,
                   EVA.INFLUENCE_AVOIDANCE_M))

        ### ------------------------------------------- the repository's law

        self.swarm = None

        if self.control_law == "bioinspired":

            ### Swarm_controller_coppeliasim is a module of the Libraries
            ### package, so its parent has to be importable, not just Libraries.

            parent = os.path.dirname(libraries)
            if parent not in sys.path:
                sys.path.insert(0, parent)

            try:
                import Libraries.Swarm_controller_coppeliasim as SW
            except ImportError as problem:
                raise SystemExit(
                    "control_law is bioinspired but %s could not be imported "
                    "(%s)." % (parent, problem))

            ### Bridge-side, like every other override of this module: the map
            ### is the one this mission localises on. The module's own default
            ### assumes the package sits beside the repository, a layout that a
            ### clone of the repository does not reproduce.
            SW.MAP_OCCUPANCY = map_yaml

            if SW.ROBOT_PROFILE != "pioneer":
                self.get_logger().warn(
                    "the swarm controller loaded with the %s profile. Its "
                    "distances are sized for that robot." % SW.ROBOT_PROFILE)

            self.swarm_module = SW
            self.swarm = SW.Swarm_Controller()
            self.angles_ir = [math.radians(a) for a in SW.ANGLES_IR_DEG]

            self.get_logger().info(
                "Control law: Swarm_Controller_Bioinspired, profile %s, "
                "spacing %.3f m, safety %.3f m, obstacle threshold %.3f m."
                % (SW.ROBOT_PROFILE, SW.DISTANCE_FORMATION_M,
                   SW.DISTANCE_SAFETY_M, SW.THRESHOLD_IR_M))

        elif self.control_law != "proportional":
            raise SystemExit("control_law must be proportional or bioinspired.")

        ### ---------------------------------------------- selector weights

        weights_csv = str(get("weights_csv"))
        if not weights_csv or not os.path.isfile(weights_csv):
            raise SystemExit("Pass -p weights_csv:= the Formation_Selector campaign file.")

        ### Two networks, named by the size they were trained for rather than
        ### by when they are loaded. weights_csv is the full chain's and
        ### weights_csv_pair is a pair's; which of them the run starts on is
        ### decided by how many robots it starts with, not by which parameter
        ### carries it. That matters for a run that begins as a pair and grows:
        ### it has to begin on the pair's thresholds and move to the full
        ### chain's when the robot arrives, which is the mirror of a run that
        ### begins at full size and loses one.

        self.weights_full = (weights_csv, str(get("weights_key")))
        self.weights_pair = (str(get("weights_csv_pair")),
                             str(get("weights_key_pair")))

        self.weights, cost = load_weights(*self.weights_full)
        self.weights_now = "full"

        self.get_logger().info(
            "Formation Selector loaded from %s, best run cost %.3e."
            % (os.path.basename(weights_csv), cost))

        self.choose_network("the run starts with %d robots" % self.robots)
        self.get_logger().info(
            "Leader %s is teleoperated. Driven by this node, from the leader "
            "outwards: %s. Spacing %.3f m, %d robots in the chain."
            % (self.leader_name, ", ".join(self.follower_names),
               self.spacing, self.robots))

        if not self.enabled:
            self.get_logger().warn(
                "enable is false, so the follower will NOT move. The formation "
                "is still computed and logged, which is the safe way to watch "
                "the selector before letting it drive. The whole-swarm rule is "
                "still applied, against a virtual follower trailing the leader's "
                "own track, so this pass previews the live one.")

        ### ------------------------------------------------------- state

        self.leader_pose = None
        self.leader_sigma = None

        ### The records of robots that have been in the chain and are not in
        ### it now, by name. A robot that leaves keeps its record so that a
        ### robot that returns returns as itself, with the topics it was given
        ### the first time. Empty in a run whose crew never changes.

        self.retired = {}

        ### Everything that used to be a single follower's is a record now, so
        ### that adding a robot adds an entry rather than a parallel variable.

        self.crew = [{"name": name,
                      "chain": self.robots - 2 - index,
                      "pose": None,
                      "sigma": None,
                      "last_detour": None,
                      "scan": None,

                      ### One entry per sonar of the ring, by index.
                      "sonar": {},

                      ### Metres of track still missing before this robot can
                      ### follow the one ahead, zero when it has enough.
                      "wants_track": 0.0,

                      ### Where this robot has been, and how far along the
                      ### track of the robot ahead it has got. A column is
                      ### built out of these: each robot retraces the one in
                      ### front, so nobody needs more than a single link.
                      "track": [],
                      "cursor": 0,

                      ### Where this robot was last sent, so a neighbour can
                      ### ask whether it is coming towards it or leaving.

                      "target": None,
                      "command": None}
                     for index, name in enumerate(self.follower_names)]

        ### Robots the swarm no longer believes, and where each was last seen.
        ### A robot that fails does not vanish: it stays parked in the room and
        ### is still something to drive around, so its last pose is kept and
        ### the clearance checks read it as a body that never moves again.

        self.blind_to = set()
        self.ghosts = {}

        self.formation = None
        self.candidate = None
        self.confirmations = 0
        self.relax_waiting = 0
        self.relax_warned = False
        self.leader_track = []
        self.last_detour = None
        self.stopping = False
        self.sign_x = 1
        self.sign_y = 1
        self.last_direction_point = None
        self.rows = []
        self.started = time.time()

        ### One number per control cycle, written on every row of that cycle.
        ###
        ### Rows carry a wall-clock t taken as each one is built, so the robots
        ### of one cycle land microseconds apart and in tour_21 only 4.5 % of
        ### timestamps held both followers. Anything that needs the swarm AT AN
        ### INSTANT -- the centroid for Chang's distortion rate, the pairwise
        ### sum in Lee's formation error -- had to match rows by time and carry
        ### the error of doing so. A shared integer makes the grouping exact.
        ###
        ### A subclass that runs its own loop sets cycle_owned and counts for
        ### itself, so the number advances once per cycle and not twice.

        self.cycle = 0

        ### ------------------------------------------------- ros plumbing

        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, self)

        ### AMCL publishes amcl_pose transient local, so a subscriber that joins
        ### late still receives the last pose it sent. With the default volatile
        ### profile nothing arrives until the filter updates, and the filter only
        ### updates when the robot moves: the follower could never start, because
        ### it had to move to produce the covariance that would let it move.

        latched = QoSProfile(depth=1,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=QoSReliabilityPolicy.RELIABLE)

        self.create_subscription(
            PoseWithCovarianceStamped, "/%s/amcl_pose" % self.leader_name,
            self.on_leader, latched)

        for member in self.crew:
            self.wire_member(member)

        self.target_view = self.create_publisher(PoseStamped, "/formation_pilot/target", 10)
        self.state_view = self.create_publisher(String, "/formation_pilot/state", 10)

        self.create_timer(1.0 / self.rate_hz, self.step)

    def wire_member(self, member):
        """
        Gives one follower its topics: the pose it is read from and the
        velocity it is driven by.

        Separate from the constructor because the crew is not fixed for the
        life of the node. A robot admitted part way through a run gets its
        record from recrew, and a record is not a robot: until it has these
        it is a name in a list that nothing can hear and nothing can move.
        Before this existed the swarm could be grown, and the robot it grew
        by stood still for the rest of the run while the chain waited for it.

        Called for every member, and does nothing for one that is already
        wired, so a crew rebuilt around the records it already had does not
        end up with two subscriptions per topic. That is why recrew hands
        back the record of a robot that left rather than building a fresh
        one: the callbacks of the old record close over the old dictionary,
        and a second record for the same robot would leave half the messages
        being written somewhere nothing reads.

        Arguments:

            member (Dict) = the crew record to wire

        Return:

            none
        """
        if member.get("command") is not None:
            return

        ### The same profile the leader is read with, and for the same reason:
        ### amcl_pose is transient local, so a subscription created now still
        ### receives the covariance AMCL last published. A robot that has been
        ### parked since the run began has not moved, so its filter has not
        ### updated, so that last message is the only one there will ever be
        ### until it does move. With a volatile profile a newcomer would read
        ### as having no covariance at all and never pass the gate that lets
        ### it be admitted.

        latched = QoSProfile(depth=1,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=QoSReliabilityPolicy.RELIABLE)

        self.create_subscription(
            PoseWithCovarianceStamped, "/%s/amcl_pose" % member["name"],
            lambda message, who=member: self.on_follower(who, message), latched)

        if self.control_law == "bioinspired":
            self.create_subscription(
                LaserScan, "/%s/scan" % member["name"],
                lambda message, who=member: self.on_scan(who, message), 10)

        ### The ring, one topic per sonar. The bridge publishes them
        ### relative to its namespace, so they arrive as /<robot>/sonar_i.

        if self.use_sonar:
            for index in range(self.sonar_count):
                self.create_subscription(
                    Range, "/%s/sonar_%d" % (member["name"], index),
                    lambda message, who=member, i=index:
                        self.heard_sonar(who, i, message), 10)

        member["command"] = self.create_publisher(
            Twist, "/%s/cmd_vel" % member["name"], 10)

    def choose_network(self, reason=""):
        """
        Loads the selector trained for the number of robots now in the chain.

        One rule, applied when the node starts and again whenever the crew
        changes, because the two used to disagree. The reload only ran for a
        swarm that had shrunk to two: a swarm that grew kept whatever network
        it happened to be holding, which for a run that began as a pair is
        the pair's. Three robots reading a pair's admissibility thresholds
        accept shapes their body does not fit, and that is the one failure
        that would look like a result rather than like a fault.

        weights_csv is the network of the full chain and weights_csv_pair the
        network of a pair, whatever size the run happens to start at. Nothing
        is loaded when the right one is already in hand, so this is safe to
        call on every rebuild.

        Arguments:

            reason (String) = what changed, for the log

        Return:

            none
        """
        ### One robot left is not a size any network was trained for, and
        ### there is no formation to admit either: it has nobody to hold one
        ### with. It keeps the pair's, as the nearest thing to its body, and
        ### is never handed the full chain's on the way down.

        want = "pair" if self.robots <= 2 else "full"

        if want == self.weights_now:
            return

        path, key = (self.weights_pair if want == "pair" else self.weights_full)

        if not path or not os.path.isfile(path):
            self.get_logger().error(
                "The swarm is %d robots%s and no network was given for that "
                "size, so the selector keeps the one trained for %s. Its "
                "admissibility thresholds are wrong for this body."
                % (self.robots, " (%s)" % reason if reason else "",
                   "a pair" if self.weights_now == "pair" else "the full chain"))
            return

        self.weights, cost = load_weights(path, key)
        self.weights_now = want

        self.get_logger().info(
            "Formation Selector reloaded for %d robots from %s, best run "
            "cost %.3e.%s"
            % (self.robots, os.path.basename(path), cost,
               " (%s)" % reason if reason else ""))

    # ------------------------------------------------------------ callbacks

    def on_leader(self, message):
        """Covariance only; the pose itself comes from TF."""
        self.leader_sigma = math.sqrt(max(message.pose.covariance[0],
                                          message.pose.covariance[7], 0.0))

    def on_follower(self, member, message):
        """Covariance only; the pose itself comes from TF."""
        member["sigma"] = math.sqrt(max(message.pose.covariance[0],
                                        message.pose.covariance[7], 0.0))

    def on_scan(self, member, message):
        """Keeps that robot's last scan, for the obstacle term of the law."""
        member["scan"] = (message.ranges, message.angle_min, message.angle_increment)

    def heard_sonar(self, member, index, message):
        """One return of one sonar of one robot's ring."""
        member["sonar"][index] = message.range

    def readings_ir(self, member):
        """
        What the law's infrared ring would read, taken from the lidar.

        The optimizer charges for obstacles through four readings at
        ANGLES_IR_DEG, which on the EVA are four proximity sensors. A Pioneer
        has none, and it has something better: a full scan. Each angle is
        answered with the closest return within half the spacing between
        neighbouring angles, so the four readings cover the forward arc without
        overlapping, and a direction with nothing in it reads the threshold,
        which is what the ring reports when it sees nothing.

        Return:

            (List Float) or None = one range per angle, None without a scan
        """
        if not member["scan"]:
            return None

        ranges, angle_min, increment = member["scan"]

        if not ranges or not increment:
            return None

        threshold = self.swarm_module.THRESHOLD_IR_M
        window = math.radians(abs(self.swarm_module.ANGLES_IR_DEG[0]
                                  - self.swarm_module.ANGLES_IR_DEG[1])) / 2.0

        readings = []

        for centre in self.angles_ir:
            closest = threshold

            for index, measured in enumerate(ranges):
                if not math.isfinite(measured) or measured <= 0.0:
                    continue
                if measured >= closest:
                    continue
                bearing = angle_min + index * increment
                if abs(wrap(bearing - centre)) <= window:
                    closest = measured

            readings.append(closest)

        return readings

    def target_bioinspired(self, member, positions_x, positions_y):
        """
        Where the repository's law puts the follower this step.

        The chain convention of the controller has the leader last, so with two
        robots the follower is index 0 and the leader index 1. The law returns
        a position, not a velocity: it is the point the follower is then driven
        toward, bounded by the optimizer's own step, so a follower far from its
        slot is given a sequence of reachable points rather than one distant one.

        Arguments:

            lx, ly       (Float) = the leader
            fx, fy, fyaw (Float) = the follower

        Return:

            (Float, Float) = the point to drive to
        """
        new_x, new_y, _ = self.swarm.Swarm_Controller_Bioinspired(
            positions_x, positions_y, member["chain"], self.formation, "PSO",
            (self.sign_x, self.sign_y),
            phi_robot=member["pose"][2], readings_ir=self.readings_ir(member))

        return new_x, new_y

    # ----------------------------------------------------------------- poses

    def recrew(self, follower_names, reason=""):
        """
        Rebuild the swarm around a different set of followers.

        One function for both directions. Losing a robot and gaining one are
        the same operation on this node: the chain is numbered from the leader
        outwards, the selector is trained for a given number of robots, and
        every follower retraces the track of the one ahead of it. Change the
        crew and all three have to be rebuilt together, or the swarm keeps
        driving to slots of a formation it is no longer in.

        What is rebuilt, and why each one is not optional:

            chain index   chain_of lays the offsets out from the leader
                          outwards, so an index left over from the old crew
                          puts a robot at the slot of a robot that is gone.

            robot count   the admissibility thresholds scale with it. A pair
                          may hold a shape in a corridor where a chain of
                          three may not, and that is the behaviour these
                          experiments are run to show.

            the network   trained per swarm size, so choose_network picks the
                          one for the size the chain now is, in both
                          directions. Kept as it is when no file was given
                          for that size, and said out loud, because a silent
                          mismatch between the policy and the body is the one
                          failure that would look like a result.

            the topics    a name that was not in the crew has no subscription
                          and no publisher, so wire_member gives it them. A
                          robot admitted without this is in the chain, is
                          waited for, and cannot be heard or moved.

            the tracks    each robot retraces the one ahead. After a change
                          the robot ahead may be a different robot, so the
                          track it is retracing is somebody else's path. They
                          are cleared and rebuilt from where the robots are.

        The records of the robots that stay are kept rather than rebuilt, so a
        robot that was mid-detour keeps knowing it.

        Arguments:

            follower_names (List String) = the new followers, leader outwards
            reason         (String)      = what to write in the log

        Return:

            none
        """
        kept = {member["name"]: member for member in self.crew}
        before = list(self.follower_names)

        self.follower_names = list(follower_names)
        self.robots = len(self.follower_names) + 1

        crew = []
        for index, name in enumerate(self.follower_names):

            ### A robot that was in this swarm before keeps the record it had,
            ### even if it has been out of the crew in between. The record is
            ### what its subscriptions were created against, so a second one
            ### for the same robot would leave its poses and its scans being
            ### written to a dictionary nothing reads any more.

            member = kept.get(name) or self.retired.pop(name, None)

            if member is None:
                member = {"name": name, "pose": None, "sigma": None,
                          "last_detour": None, "scan": None, "sonar": {},
                          "wants_track": 0.0, "track": [], "cursor": 0,
                          "target": None, "command": None}

            ### A newcomer has no topics yet. Doing this here and not at the
            ### call site means every way of changing the crew goes through
            ### it, so a robot cannot end up in the chain unheard.

            self.wire_member(member)

            member["chain"] = self.robots - 2 - index

            ### Cleared for everyone and not only for the robots whose
            ### neighbour changed: the column is one chain of links, so a
            ### track kept by the robot at the front is retraced by every
            ### robot behind it.

            member["track"] = []
            member["cursor"] = 0
            member["wants_track"] = 0.0
            member["target"] = None

            crew.append(member)

        ### Whatever is no longer in the chain is kept rather than dropped, so
        ### that a robot which comes back comes back as itself. It is held by
        ### name and never driven: nothing reads these, and the one thing that
        ### matters about them is that their publisher and their subscriptions
        ### still exist and still point at this same dictionary.

        for name, member in kept.items():
            if name not in self.follower_names:
                self.retired[name] = member

        self.crew = crew
        self.leader_track = []

        ### The selector decides again from scratch. Holding the old answer
        ### through a change of size would carry a shape chosen under the old
        ### thresholds into a swarm those thresholds no longer describe.

        self.formation = None
        self.candidate = None
        self.confirmations = 0

        if self.eva is not None:
            self.eva.ensure_robots(self.robots)

        self.choose_network(reason or "the crew changed")

        self.get_logger().info(
            "Crew rebuilt%s: leader %s, followers %s. %d robots in the chain, "
            "was %d."
            % (" (%s)" % reason if reason else "", self.leader_name,
               ", ".join(self.follower_names) or "none", self.robots,
               len(before) + 1))

    def pose_from_tf(self, namespace):
        """
        Pose of a robot in the map frame.

        amcl_pose is only published when the filter updates, and the filter only
        updates when the robot moves, so a node that waits for that topic sees
        nothing at all while the robots stand still. The transform is always
        available instead: AMCL keeps map to odom corrected and the bridge
        publishes odom to base_link at odometry rate.

        Arguments:

            namespace (String) = robot namespace

        Return:

            (Float, Float, Float) or None = x, y, yaw, or None when TF is not ready
        """
        ### A robot the swarm has been told to stop believing. This is how a
        ### failure is injected: nothing else in the node knows the difference
        ### between a robot that is blind because its namespace was killed and
        ### one that is blind because this set names it, so the handling path
        ### a simulated loss exercises is the one a real disconnection would.
        ### The robot is still powered and still listening, which is why the
        ### caller that adds a name here publishes a zero velocity first.

        if namespace in self.blind_to:
            return None

        try:
            transform = self.buffer.lookup_transform(
                "map", "%s/%s" % (namespace, self.base_frame),
                Time(), timeout=Duration(seconds=0.2))

        except tf2_ros.TransformException:
            return None

        ### A bridge that dies leaves its last transform in the buffer, where it
        ### looks like a perfectly good pose. AMCL stamps map to odom slightly in
        ### the future, by its transform_tolerance, so only positive age counts.

        age = (self.get_clock().now() - Time.from_msg(transform.header.stamp)).nanoseconds * 1e-9

        if age > self.pose_timeout:
            return None

        return (transform.transform.translation.x,
                transform.transform.translation.y,
                yaw_of(transform.transform.rotation))

    # --------------------------------------------------------------- logic

    def update_direction(self, x, y):
        """
        Sense the leader is advancing along each axis.

        Two distances, not one. Confirming the sign the chain already has needs
        only the deadband, which is there so that jitter in the pose does not
        count as travel. Changing it needs `sign_commit_m`, because a change
        mirrors the formation and makes the followers swap sides, and a leader
        that reverses half a metre while lining up for a doorway has not
        decided to go the other way. A change is then held for `sign_hold_s`,
        so that two of them cannot chase each other.

        Arguments:

            x, y (Float) = current leader position

        Return:

            none
        """
        if self.last_direction_point is None:
            self.last_direction_point = (x, y)
            return

        dx = x - self.last_direction_point[0]
        dy = y - self.last_direction_point[1]
        now = time.time()
        settled = now - self.sign_changed_at > self.sign_hold

        for axis, moved in (("x", dx), ("y", dy)):

            wanted = 1 if moved > 0.0 else -1
            held = self.sign_x if axis == "x" else self.sign_y

            ### The same way it is already going: the deadband is enough.
            ### The other way: the leader has to commit, and not have just
            ### changed its mind.

            enough = self.deadband if wanted == held else self.sign_commit

            if abs(moved) <= enough:
                continue

            if wanted != held:
                if not settled:
                    continue
                self.sign_changed_at = now
                self.get_logger().info(
                    "The chain mirrors: sign_%s %+d -> %+d after %.2f m, so the "
                    "followers change sides." % (axis, held, wanted, abs(moved)))

            if axis == "x":
                self.sign_x = wanted
                self.last_direction_point = (x, self.last_direction_point[1])
            else:
                self.sign_y = wanted
                self.last_direction_point = (self.last_direction_point[0], y)

    def reachable(self, ax, ay, bx, by):
        """
        Whether a body fits along the straight line from one point to another.

        Arguments:

            ax, ay (Float) = where the follower is
            bx, by (Float) = where it wants to go

        Return:

            (Bool) = True when every sample keeps the body radius clear
        """
        span = math.hypot(bx - ax, by - ay)
        steps = max(1, int(span / self.grid.resolution))

        for i in range(steps + 1):
            share = i / float(steps)
            if self.grid.clearance(ax + (bx - ax) * share,
                                   ay + (by - ay) * share) < self.body_radius:
                return False

        return True

    def on_track(self, member):
        """
        The point of the leader's own track to head for when the slot is walled off.

        The formation offsets are straight lines from the neighbour, which is
        right in the open and wrong at a doorway: once the leader is through,
        the line to the slot crosses the wall and the follower drives into it.
        Simulated over this map that was seven thousand refused steps and an
        error that grew instead of closing. The leader has already shown the
        opening exists by going through it, so the follower aims at the furthest
        point of that track it can still reach directly.

        Arguments:

            fx, fy (Float) = the follower

        Return:

            (Float, Float) or None = the point, or None when nothing is known yet
        """
        fx, fy = member["pose"][0], member["pose"][1]

        for point in reversed(self.leader_track):

            ### Free of walls because the leader drove it, and that is all the
            ### reachability test knows. Whether a teammate is standing on it
            ### now is a separate question, and it went unasked until
            ### 2026-11-02, when the tail was sent onto the middle robot.

            if not self.clear_of_crew(point[0], point[1], member):
                continue

            if self.reachable(fx, fy, point[0], point[1]):
                member["last_detour"] = point
                return point

        return member["last_detour"]

    def clear_of_crew(self, x, y, member, room=None):
        """
        Whether a point is free of every robot but this one.

        The leader's track is free of WALLS by construction, because the leader
        drove it. It is not free of robots: the followers are on it too, and a
        point the leader passed a moment ago may have one standing on it now.

        Nothing asked this until 2026-11-02, and on that run the tail was sent
        to the oldest point of the track, which was where the leg had started
        and where the middle robot was passing. It closed obediently from
        1.19 m to 0.089 m of air and the sonar had to stop it.

        Arguments:

            x, y   (Float) = the point
            member (Dict)  = the robot that would go there
            room   (Float) = clearance to demand, the formation spacing by
                             default, so a robot sent there still has its place

        Return:

            (Bool) = True when nobody else is near enough to matter
        """
        if room is None:
            room = self.spacing * 0.75

        for other in self.crew:
            if other is member or other["pose"] is None:
                continue
            if math.hypot(x - other["pose"][0], y - other["pose"][1]) < room:
                return False

        if self.leader_pose is not None:
            if math.hypot(x - self.leader_pose[0],
                          y - self.leader_pose[1]) < room:
                return False

        return True

    def ahead_of(self, member):
        """
        The track of the robot immediately in front of this one.

        A column is a chain of one-link relationships: the robot nearest the
        leader follows the leader, and each one after that follows the robot in
        front of it. Nobody indexes into the leader's track by two or three
        spacings, which is what made the tail's place depend on how far the
        leader had driven.

        Arguments:

            member (Dict) = the robot being driven

        Return:

            (List Tuple) or None = that robot's track, newest last
        """
        ### chain counts from the tail: the robot nearest the leader has the
        ### highest index, so the one ahead of it is the leader itself.

        if member["chain"] == self.robots - 2:
            return self.leader_track

        for other in self.crew:
            if other["chain"] == member["chain"] + 1:
                return other["track"]

        return None

    def pose_ahead_of(self, member):
        """
        Where the robot immediately in front of this one is standing.

        Return:

            (Tuple) or None = its x, y, yaw
        """
        if member["chain"] == self.robots - 2:
            return self.leader_pose

        for other in self.crew:
            if other["chain"] == member["chain"] + 1:
                return other["pose"]

        return None

    def retrace_point(self, member):
        """
        The next point of the path of the robot ahead, for this robot to drive.

        It retraces rather than chases. Aiming straight at the robot in front,
        or at a point a whole link back along its track, cuts the corner
        between here and there, and the cut compounds down the chain: replayed
        on leg 1, straight pursuit put both followers through the wall at the
        two bends of the room's exit, and chording to a point one link back
        left the tail at 0.16 m of clearance against its own 0.28 m half width.
        Walking the path point by point left every robot above 0.35 m, more
        clearance than the leader had.

        It is also what makes the column independent of how far the leader has
        driven. The tail needs one link of the MIDDLE robot's track, not two
        links of the leader's, and it only ever goes where that robot has
        already been, so the point it is sent to cannot be occupied.

        Arguments:

            member (Dict) = the robot being driven

        Return:

            (Float, Float) or None = the point, or None while there is not
                                     enough track in front of it yet
        """
        path = self.ahead_of(member)

        if not path or len(path) < 2:
            member["wants_track"] = self.spacing
            return None

        cursor = min(member["cursor"], len(path) - 1)

        ### How much of that track still lies in front of this robot. Staying
        ### `spacing` behind its newest end is what sets the column's spacing.

        ahead = 0.0
        for i in range(len(path) - 1, max(cursor, 1) - 1, -1):
            ahead += math.hypot(path[i][0] - path[i - 1][0],
                                path[i][1] - path[i - 1][1])

        ### Any track at all is enough to start.
        ###
        ### Requiring a whole spacing of it first cannot be satisfied: the
        ### follower only gets that much once the robot ahead has driven a
        ### spacing, by which time the link between them is two spacings long
        ### and the chain cap stops the leader before the follower ever begins.
        ### The spacing is not kept by WAITING for track, it is kept by the
        ### speed law, which holds a robot whose gap to the one ahead has
        ### closed to the spacing. Availability of path and distance from the
        ### robot ahead are two different questions and were being answered
        ### with one test.

        if ahead <= 0.0:
            member["wants_track"] = self.spacing
            return None

        ### How much track is still missing, rather than simply "none".
        ###
        ### This said zero the moment any track existed at all. The point handed
        ### back is then the OLDEST point of a track shorter than the spacing,
        ### which lies just behind the robot ahead -- and the avoidance law
        ### forbids standing there, hard at 0.90 m between centres. So the
        ### follower was sent to a place it is not allowed to occupy, and
        ### falling_behind, seeing it 0.654 m from that place against 0.40 m of
        ### patience, called it behind and held the leader, whose driving was
        ### the only thing that could lay the track it was short of. On
        ### 2026-11-03 leg 1 ended 9.57 m short with all three cmd_vel at
        ### exactly zero for the whole 120 s, the column perfectly formed.
        ###
        ### The shortfall is what falling_behind's waiting-for-track guard
        ### already asks for, and it unwinds itself: the leader drives, the
        ### track grows, the shortfall reaches zero and the ordinary rule takes
        ### over. Availability of path and distance from the robot ahead are two
        ### different questions, which is what the note above sets out to say.

        member["wants_track"] = max(0.0, self.spacing - ahead)

        ### Walk past what it has already reached, so it follows the path and
        ### does not cut across it.

        fx, fy = member["pose"][0], member["pose"][1]

        ### The cursor advances at the SAME distance at which drive() calls the
        ### robot arrived, not a tighter one.
        ###
        ### Written as tolerance + 0.02 it was 0.12 m while the arrival test
        ### for a detour point is target_deadzone, 0.25 m. A robot inside
        ### 0.25 m stopped, and stopping it never got within 0.12 m, so the
        ### cursor never moved and the target never changed: the column froze
        ### on its first point and sat there until the leg timed out. The two
        ### numbers have to be the same number.

        while (cursor < len(path) - 1
               and math.hypot(path[cursor][0] - fx,
                              path[cursor][1] - fy) < self.target_deadzone):
            cursor += 1

        member["cursor"] = cursor

        ### The cursor records what has been reached; the aim point is further
        ### on, for the reason set out with follower_lookahead_m.

        look = float(self.get_parameter("follower_lookahead_m").value)
        aim = cursor

        while (aim < len(path) - 1
               and math.hypot(path[aim][0] - fx, path[aim][1] - fy) < look):
            aim += 1

        return path[aim]

    def convoy_point(self, member):
        """
        Superseded by retrace_point, and kept for the dry-run preview only.

        It places a robot by walking the LEADER's track back by this robot's
        share of the chain, which is what made the tail's place depend on how
        far the leader had driven and sent it onto the middle robot. The column
        uses retrace_point instead.

        behind_on_track walks back along whatever track exists and returns its
        oldest point when there is not enough of it. That is right for stepping
        around a parked teammate and wrong at the start of a planned leg: the
        track there is the path the leader took to GET to the place it is now
        leaving, which generally runs the other way. On 2026-11-01 that sent
        both followers back down the leader's approach, towards each other,
        and they met: 1.02 m of air at the moment the leg began and -0.45 m
        thirty seconds later.

        So the column waits. Until the leader has laid down as much track on
        this leg as the follower trails by, the follower keeps the slot it
        already holds and nothing is invented for it.

        Arguments:

            member (Dict) = the robot being driven

        Return:

            (Float, Float) or None = the point, or None while the track is short
        """
        if len(self.leader_track) < 2:
            return None

        walked = 0.0

        for i in range(len(self.leader_track) - 1, 0, -1):
            walked += math.hypot(
                self.leader_track[i][0] - self.leader_track[i - 1][0],
                self.leader_track[i][1] - self.leader_track[i - 1][1])

        links = self.robots - 1 - member["chain"]

        if walked < self.spacing * links:

            ### Not stuck: waiting for the leader to lay the track it is
            ### supposed to follow. The distinction matters because the leader
            ### holds for a follower that has fallen behind, and holding for
            ### this one is a deadlock — the thing it waits for is the leader
            ### moving. The flag lets the leader tell the two apart.

            member["wants_track"] = self.spacing * links - walked
            return None

        member["wants_track"] = 0.0
        return self.behind_on_track(member)

    def behind_on_track(self, member):
        """
        The point of the leader's track that keeps this robot's place in line.

        on_track aims at the furthest point of the track the robot can reach,
        which is almost where the leader is standing. That is right for a slot
        behind a wall, because the whole purpose is to thread the opening the
        leader has just shown exists. It is wrong for a robot going around a
        parked teammate: on 2026-10-31 it sent the tail robot to the head of
        the column, ahead of the robot it was supposed to be following.

        Going around keeps the order. The point is the one trailing the leader
        by this robot's own share of the chain, so the tail stays the tail.

        Arguments:

            member (Dict) = the robot being driven

        Return:

            (Float, Float) or None = the point, or None when the track is empty
        """
        if not self.leader_track:
            return None

        links = self.robots - 1 - member["chain"]
        fx, fy = member["pose"][0], member["pose"][1]

        ### Its own place in the line first. If a body does not fit along the
        ### straight line to it, walk further back down the track until one
        ### does, which keeps the order while refusing a run through a wall.

        wanted = self.trailing(self.spacing * links)

        if wanted is not None and self.reachable(fx, fy, wanted[0], wanted[1]):
            return wanted

        walked, step = self.spacing * links, self.spacing * 0.5

        while walked < self.spacing * (links + 3):
            walked += step
            point = self.trailing(walked)
            if point is None:
                break
            if self.reachable(fx, fy, point[0], point[1]):
                return point

        return None

    def virtual_crew(self):
        """
        Where a follower keeping the formation distance along the leader's own
        track would be standing.

        On a dry run the real follower is parked, so asking it whether n-gone
        fits reports on a place the formation left long ago, and the relax rule
        can never be satisfied: the first dry pass held Line_x for 181 s and
        never reached n-gone at all. Walking back along the track the leader has
        actually driven gives the point a follower would occupy, so the dry pass
        previews the live one instead of showing the raw selector.

        Return:

            (List Tuple) = one point per follower, each trailing the leader by
                           as many links of the chain as separate them from it
        """
        points = []

        for member in self.crew:

            ### How many links of the chain separate this robot from the
            ### leader: one for the robot behind it, two for the one behind
            ### that. A pair has a single link and this reduces to the spacing.

            links = self.robots - 1 - member["chain"]
            points.append(self.trailing(self.spacing * links))

        return points

    def trailing(self, distance, member=None):
        """
        The point of the leader's track that far back along it.

        Arguments:

            distance (Float) = how far back to walk, in metres
            member   (Dict)  = the robot it is for, so points another robot is
                               standing on are skipped; None keeps the old
                               behaviour for callers that do not care

        Return:

            (Float, Float) = that point, or the oldest known when the track is
                             still shorter than the distance asked for
        """
        walked = 0.0
        fallback = None

        for i in range(len(self.leader_track) - 1, 0, -1):
            walked += math.hypot(self.leader_track[i][0] - self.leader_track[i - 1][0],
                                 self.leader_track[i][1] - self.leader_track[i - 1][1])

            if walked < distance:
                continue

            point = self.leader_track[i - 1]

            if member is None or self.clear_of_crew(point[0], point[1], member):
                return point

            ### Somebody is standing on it. Keep walking back: the track is
            ### free of walls the whole way, so a point further along it is
            ### still a place this robot can be, and it keeps the order of the
            ### column rather than stopping it.

            if fallback is None:
                fallback = point

        if member is None:
            return self.leader_track[0]

        oldest = self.leader_track[0]

        if self.clear_of_crew(oldest[0], oldest[1], member):
            return oldest

        ### Every point of the track has somebody on it. There is nowhere to
        ### send this robot that is not already taken, so the caller is told
        ### so and falls back on holding position.

        return None

    def relax_confirmed(self, behind):
        """
        True when n-gone is the answer behind the leader as well.

        The selector is read at the leader, which reaches an opening before the
        robots behind it do. Adopting n-gone there puts the follower's slot
        against a wall while it is still inside the narrow part, which is what
        made Line_x and n-gone alternate three times in five seconds on the
        first run of the corridor.

        The simulation requires n-gone at the measured position of every robot
        and at every waypoint of the leader route in between. A teleoperated run
        has no route, so the straight segment between the two robots stands in
        for it: with one follower that segment is where the formation lives.

        Arguments:

            behind (List Tuple) = one point per follower, measured or virtual

        Return:

            (Bool) = True when every sampled point answers n-gone
        """
        lx, ly, _ = self.leader_pose

        ### Every robot of the chain, not just one. The repository asks for
        ### n-gone at the measured position of every robot and along the route
        ### between them; with a chain, a middle robot still inside a narrowing
        ### is reason enough to hold the formation as it is.

        for fx, fy in behind:

            steps = max(1, int(math.hypot(lx - fx, ly - fy) / self.segment_step))

            for i in range(steps + 1):
                share = i / float(steps)
                px, py = fx + (lx - fx) * share, fy + (ly - fy) * share

                if self.grid.point_occupied(px, py):
                    return False

                x_max, y_max, area = self.grid.descriptors(px, py)

                if selector(self.weights, area, x_max, y_max)[0] != "n-gone":
                    return False

        return True

    def update_formation(self, choice):
        """
        Adopts a new formation only after it has been asked for repeatedly.

        The selector is evaluated at the leader, which reaches an opening before
        the robots behind it do. Switching on the first sample made the formation
        alternate on consecutive steps in simulation, so a switch is held until
        the same answer arrives `switch_confirmations` times in a row.

        Arguments:

            choice (String) = what the selector answered this cycle

        Return:

            (Bool) = True when the formation changed
        """
        if self.formation is None:
            self.formation = choice
            self.candidate = choice
            self.confirmations = self.confirmations_needed
            return True

        if choice == self.formation:
            self.candidate = choice
            self.confirmations = 0
            self.relax_waiting = 0
            self.relax_warned = False
            return False

        ### Tightening is decided at the leader. Relaxing to n-gone is not, so
        ### that the follower is not given a slot it cannot reach yet. A robot
        ### that stays stuck would otherwise hold the pair in line for ever, so
        ### the wait has a limit and the log says when it fires.

        ### Measured follower when it is being driven, virtual one when it is
        ### parked, so that a dry pass answers the same question a live one does.

        behind = ([(member["pose"][0], member["pose"][1]) for member in self.crew]
                  if self.enabled else self.virtual_crew())

        if choice == "n-gone" and self.relax_whole_swarm:

            if self.relax_confirmed(behind):
                self.relax_waiting = 0

            else:
                self.relax_waiting += 1

                if self.relax_waiting / self.rate_hz < self.relax_wait_s:
                    self.candidate = None
                    self.confirmations = 0
                    return False

                ### Past the limit the switch goes through the ordinary
                ### confirmation below. The counter is deliberately NOT cleared
                ### here: clearing it sent the next cycle back into the wait and
                ### the confirmations could never accumulate.

                if not self.relax_warned:
                    self.get_logger().warn(
                        "n-gone is not confirmed behind the leader after %.0f s. "
                        "Adopting it anyway; check that the follower is not stuck."
                        % self.relax_wait_s)
                    self.relax_warned = True

        if choice == self.candidate:
            self.confirmations += 1
        else:
            self.candidate = choice
            self.confirmations = 1

        if self.confirmations >= self.confirmations_needed:
            self.get_logger().info("Formation %s -> %s." % (self.formation, choice))
            self.formation = choice
            self.confirmations = 0
            self.relax_waiting = 0
            self.relax_warned = False
            return True

        return False

    def stopped(self, member, reason):
        """Stops one robot and says why."""
        member["command"].publish(Twist())
        return reason

    def halt(self, reason):
        """Stops every robot being driven and says why."""
        for member in self.crew:
            member["command"].publish(Twist())
        return reason

    def reach_of_body(self, angle):
        """
        How far the footprint reaches from the centre, in one direction.

        Exact for a rectangle: the ray leaves either through the long side or
        through the short one, whichever it meets first.

        Arguments:

            angle (Float) = direction, in the robot's own frame, in radians

        Return:

            (Float) = metres from the centre to the edge that way
        """
        cos = abs(math.cos(angle))
        sin = abs(math.sin(angle))

        along = (self.body_length / 2.0) / cos if cos > 1e-9 else float("inf")
        across = (self.body_width / 2.0) / sin if sin > 1e-9 else float("inf")

        return min(along, across)

    def body_clearance(self, ax, ay, ayaw, bx, by, byaw):
        """
        The air between two robots, not the distance between their centres.

        Each body is measured along the line joining the centres, which is where
        they meet when they meet head on or corner to corner. Two bodies offset
        sideways can touch a little before this says so, which is why the gate
        keeps a margin on top rather than firing at zero.

        Arguments:

            ax, ay, ayaw (Float) = one robot
            bx, by, byaw (Float) = the other

        Return:

            (Float) = metres of air between the two footprints
        """
        dx, dy = bx - ax, by - ay
        gap = math.hypot(dx, dy)

        if gap < 1e-9:
            return 0.0

        bearing = math.atan2(dy, dx)

        return (gap - self.reach_of_body(bearing - ayaw)
                - self.reach_of_body(bearing + math.pi - byaw))

    def closing(self, ax, ay, target, bx, by):
        """
        Whether a robot at a, driving to target, is closing on the point b.

        A target of None means the robot is not ours to predict, which is the
        leader: assumed to be closing, so the chain decides and the follower is
        the one that gives way. A target already reached means it is going
        nowhere, so it is not closing on anything.

        Arguments:

            ax, ay (Float) = where that robot is
            target (Tuple) = where it is being sent, or None
            bx, by (Float) = the point it might be closing on

        Return:

            (Bool) = True when its motion points at b
        """
        if target is None:
            return True

        reach = math.hypot(target[0] - ax, target[1] - ay)
        gap = math.hypot(bx - ax, by - ay)

        if reach < 1e-6 or gap < 1e-9:
            return False

        ux, uy = (target[0] - ax) / reach, (target[1] - ay) / reach

        return ((bx - ax) * ux + (by - ay) * uy) / gap > self.closing_cosine

    def gives_way(self, member, fx, fy, target):
        """
        The robot this one has to stop for, and how far away it is.

        Three questions in order, for every robot inside the floor. Is this
        robot closing on it? If not, it is leaving and there is nothing to
        stop for. Is that robot closing back? If not, it is leaving or has
        arrived, and this one waits for it to clear. Both closing? Then the
        chain decides, and the robot nearer the leader has the right of way.

        Arguments:

            member (Dict)  = the robot being driven
            fx, fy (Float) = where it is
            target (Tuple) = where it is being sent

        Return:

            (String, Float) or (None, None) = whom to stop for, and the gap
        """
        floor = self.floor()

        ### The leader first. It is driven by hand, so it is never asked to
        ### give way, and its place in the chain is ahead of every follower.

        around = [(self.leader_name, self.leader_pose[0], self.leader_pose[1],
                   self.leader_pose[2], self.robots - 1, None)]

        around += [(m["name"], m["pose"][0], m["pose"][1], m["pose"][2],
                    m["chain"], m["target"])
                   for m in self.crew
                   if m is not member and m["pose"] is not None]

        fyaw = member["pose"][2]

        for name, ox, oy, oyaw, chain, other_target in around:

            gap = math.hypot(ox - fx, oy - fy)

            if gap < 1e-9:
                continue

            ### How much air there is, and how much there has to be. With the
            ### bodies measured, the threshold is the margin; without them it
            ### falls back to the old distance between centres.

            if self.body_aware:
                room = self.body_clearance(fx, fy, fyaw, ox, oy, oyaw)
                needed = self.body_margin
            else:
                room, needed = gap, floor

            if room >= needed:
                continue

            if not self.closing(fx, fy, target, ox, oy):
                continue

            if not self.closing(ox, oy, other_target, fx, fy):

                ### It is not coming this way, which means it is parked or
                ### leaving. Waiting for a robot that has arrived at its own
                ### slot is waiting for ever: on 2026-10-31 CIC spent a third
                ### of a run giving way to a LABROVIS that was "in formation"
                ### and never going to move again, and sat 2.47 m from its own
                ### slot for the whole of it. The caller goes around instead.

                return name, room, "parked"

            if chain > member["chain"]:
                return name, room, "chain"

        return None, None, None

    def bend_around(self, member, target):
        """
        The heading that reaches the target without walking through a teammate.

        The same call the mission's legs use, here for the formation phase. The
        swarm goes in the controller's own order, leader last, which is what
        `chain` counts in. The leader is listed as stopped: this node never
        commands it, so it will not move out of anybody's way and is avoided
        with the distances of a scene object.

        Arguments:

            member (Dict)  = the robot being driven
            target (Tuple) = the point it is driving to

        Return:

            (Float, Float) = heading to follow, fraction of the speed to keep
        """
        positions = [[0.0, 0.0] for _ in range(self.robots)]
        placed = [False] * self.robots

        for other in self.crew:
            if other["pose"] is None:
                continue
            positions[other["chain"]] = [other["pose"][0], other["pose"][1]]
            placed[other["chain"]] = True

        if self.leader_pose is not None:
            positions[self.robots - 1] = [self.leader_pose[0], self.leader_pose[1]]
            placed[self.robots - 1] = True

        here = member["chain"]
        positions[here] = [member["pose"][0], member["pose"][1]]
        placed[here] = True

        ### A robot with no pose must not be handed in at the origin of the
        ### map: the law would bend away from a place nobody is.
        for i in range(self.robots):
            if not placed[i]:
                positions[i] = list(positions[here])

        return self.eva.heading_with_avoidance(
            here, positions, [target[0], target[1]], [],
            heading_current=member["pose"][2], goals_robots=None,
            in_formation=True, stopped=[self.robots - 1])

    def sonar_floor(self, member):
        """
        The closest return of this robot's sonar ring, or None.

        A floor under everything else. The map can be stale, a pose can be
        wrong and the lidar reads one plane through four forward slits; the
        ring is on the body and sees all round it at short range, which is
        where two robots of a chain meet.

        Arguments:

            member (Dict) = the robot

        Return:

            (Float, Float) or None = the range and its bearing in the body
                                     frame, or None when nothing is heard
        """
        rings = member.get("sonar")

        if not rings:
            return None

        closest, bearing = None, 0.0

        for index, value in rings.items():
            if value is None or value <= 0.0:
                continue

            seen = (self.sonar_angles[index]
                    if index < len(self.sonar_angles) else 0.0)

            ### Outside the arc of travel it is scenery, not an obstacle.

            if abs(math.atan2(math.sin(seen), math.cos(seen))) > self.sonar_arc:
                continue

            if closest is None or value < closest:
                closest = value
                bearing = seen

        if closest is None:
            return None

        return closest, bearing

    def floor(self):
        """
        How close two robots may come before everything stops.

        Return:

            (Float) = metres between centres
        """
        return (self.contact_stop if self.control_law == "bioinspired"
                else self.min_separation)

    def laser_offset(self, namespace):
        """
        Where that robot carries its lidar, in its own frame, from the transform.

        The tape cannot find the turning centre, which is inside the machine and
        unmarked; it can find the lidar, whose head is a visible cylinder. So
        the stop asks for the distance between lidars and must know where they
        are mounted to compare. Reading the transform rather than carrying a
        copy means a remeasured mounting reaches this node by relaunching.

        Arguments:

            namespace (String) = robot namespace

        Return:

            (Float, Float) = ahead of, and to the left of, the turning centre
        """
        if namespace in self.offsets:
            return self.offsets[namespace]

        try:
            frame = self.buffer.lookup_transform(
                "%s/%s" % (namespace, self.base_frame), "%s/laser" % namespace,
                Time(), timeout=Duration(seconds=1.0))
            offset = (frame.transform.translation.x, frame.transform.translation.y)

        except tf2_ros.TransformException as problem:
            self.get_logger().warn(
                "Cannot read where %s carries its lidar (%s), assuming the "
                "turning centre." % (namespace, problem))
            offset = (0.0, 0.0)

        self.offsets[namespace] = offset
        return offset

    def lidar_at(self, namespace, pose):
        """
        Where that robot's lidar is, on the map.

        Arguments:

            namespace (String) = robot namespace
            pose      (Tuple)  = its x, y, yaw

        Return:

            (Float, Float) = the lidar, on the map
        """
        ahead, left = self.laser_offset(namespace)
        return (pose[0] + ahead * math.cos(pose[2]) - left * math.sin(pose[2]),
                pose[1] + ahead * math.sin(pose[2]) + left * math.cos(pose[2]))

    def links(self):
        """
        The chain as pairs, leader first, lidar to lidar and centre to centre.

        Return:

            (List Tuple) = name a, name b, metres between lidars, between centres
        """
        order = sorted(self.crew, key=lambda m: -m["chain"])
        robots = [(self.leader_name, self.leader_pose)] + [
            (m["name"], m["pose"]) for m in order]
        points = [(name, self.lidar_at(name, pose), pose) for name, pose in robots]

        return [(a[0], b[0],
                 math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1]),
                 math.hypot(a[2][0] - b[2][0], a[2][1] - b[2][1]))
                for a, b in zip(points, points[1:])]

    def in_units(self, metres):
        """
        A distance written the way the operator is typing them.

        Arguments:

            metres (Float) = the distance

        Return:

            (String) = the distance with its unit
        """
        if self.tape_units == "cm":
            return "%.1f cm" % (metres * 100.0)
        return "%.3f m" % metres

    def tape_stop(self):
        """
        Stops the swarm and asks for the distance along each link.

        Blocking here is safe: a zero is published before asking, and the bridge
        stops a robot on its own after cmd_vel_timeout_s anyway. The leader is
        not commanded by this node at all, so the operator has to stop driving
        it, which the prompt says.

        Return:

            none
        """
        self.halt("tape stop")

        unit = self.tape_units

        print("")
        print("  TAPE STOP after %.2f m of leader travel. Stop driving the" % self.travelled)
        print("  leader and leave everything still.")
        print("  Measure FROM THE CENTRE OF ONE LIDAR TO THE CENTRE OF THE")
        print("  OTHER. Enter %s, or just enter to skip."
              % ("whole centimetres" if unit == "cm" else "metres"))

        for name_a, name_b, lidars, centres in self.links():
            print("")
            print("  %s to %s, lidar to lidar. The swarm says %s."
                  % (name_a, name_b, self.in_units(lidars)))

            try:
                typed = input("  tape (%s): " % unit).strip()
            except (EOFError, KeyboardInterrupt):
                return

            if not typed:
                continue

            try:
                measured = float(typed.replace(",", ".")) * self.tape_scale
            except ValueError:
                print("  That is not a number, skipping this link.")
                continue

            self.tape_rows.append({
                "t": round(time.time() - self.started, 3),
                "travelled_m": round(self.travelled, 4),
                "formation": self.formation,
                "follower": "%s-%s" % (name_a, name_b),
                "reason": "tape",
                "tape_m": round(measured, 4),
                "lidars_m": round(lidars, 4),
                "centres_m": round(centres, 4),
                "tape_minus_lidars_m": round(measured - lidars, 4),
            })
            print("  noted: %s, which is %s against the swarm"
                  % (self.in_units(measured),
                     ("+" if measured >= lidars else "")
                     + self.in_units(measured - lidars)))

        self.last_tape_at = self.travelled
        print("")
        print("  Carry on driving the leader.")

    def announce(self, reason):
        """
        Reports a stop that happened before there was anything to report about.

        The gates that fire before both poses are known cannot go through
        publish_state, which reads those poses, but staying silent leaves the
        operator watching a robot that does nothing for no stated reason.

        Arguments:

            reason (String) = what is missing

        Return:

            none
        """
        message = String()
        message.data = "waiting | %s" % reason
        self.state_view.publish(message)

    def step(self):

        ### One cycle, one number, shared by every row this pass writes.
        ### A subclass driving its own loop counts for itself; see cycle.

        if not getattr(self, "cycle_owned", False):
            self.cycle += 1

        self.leader_pose = self.pose_from_tf(self.leader_name)

        for member in self.crew:
            member["pose"] = self.pose_from_tf(member["name"])

        blind = (([self.leader_name] if self.leader_pose is None else [])
                 + [m["name"] for m in self.crew if m["pose"] is None])

        if blind:
            self.announce(self.halt("no fresh map -> %s/%s transform"
                                    % (blind[0], self.base_frame)))
            return

        unheard = (([self.leader_name] if self.leader_sigma is None else [])
                   + [m["name"] for m in self.crew if m["sigma"] is None])

        if unheard:
            self.announce(self.halt("no amcl_pose yet from %s" % unheard[0]))
            return

        lx, ly, _ = self.leader_pose

        self.update_direction(lx, ly)

        ### Track of the leader, thinned so that a long run does not grow without
        ### bound and so that standing still does not fill it with one point.

        ### Each follower's own track, for whoever is behind it to retrace.

        for member in self.crew:
            if member["pose"] is None:
                continue
            here = (member["pose"][0], member["pose"][1])
            if (not member["track"]
                    or math.hypot(here[0] - member["track"][-1][0],
                                  here[1] - member["track"][-1][1]) > 0.02):
                member["track"].append(here)
                if len(member["track"]) > 500:
                    del member["track"][0]
                    member["cursor"] = max(0, member["cursor"] - 1)

        ### Trimming the leader's track shifts every index into it, so the
        ### cursor of the robot that retraces it has to shift with it. The
        ### followers' own tracks are trimmed with their cursor just above;
        ### this is the same thing for the leader's.

        if len(self.leader_track) > 500:
            for member in self.crew:
                if member["chain"] == self.robots - 2:
                    member["cursor"] = max(0, member["cursor"] - 1)

        if not self.leader_track or math.hypot(lx - self.leader_track[-1][0],
                                               ly - self.leader_track[-1][1]) > 0.02:
            self.travelled += math.hypot(lx - self.leader_track[-1][0],
                                         ly - self.leader_track[-1][1]) \
                if self.leader_track else 0.0
            self.leader_track.append((lx, ly))
            if len(self.leader_track) > 500:
                del self.leader_track[0]

        x_max, y_max, area = self.grid.descriptors(lx, ly)
        choice, probabilities = selector(self.weights, area, x_max, y_max)
        self.update_formation(choice)

        ### The tape, before anything is commanded this cycle, so the swarm is
        ### measured where the operator sees it standing.

        if (self.tape_every > 0.0
                and self.travelled - self.last_tape_at >= self.tape_every
                and all(m["pose"] is not None for m in self.crew)):
            self.tape_stop()

        ### The chain, once per cycle. Every robot reads its own place out of it.

        chain = chain_of(self.formation, self.spacing,
                         self.sign_x, self.sign_y, self.robots)

        ### Positions in the order the controller numbers them, leader last,
        ### because Swarm_Controller_Bioinspired reads the whole swarm and not
        ### just the robot it is placing.

        positions_x = [0.0] * self.robots
        positions_y = [0.0] * self.robots

        for member in self.crew:
            positions_x[member["chain"]] = member["pose"][0]
            positions_y[member["chain"]] = member["pose"][1]

        positions_x[self.robots - 1] = lx
        positions_y[self.robots - 1] = ly

        ### One bad estimate anywhere stops the whole formation, not only the
        ### robot that holds it: the others are being placed against it.

        worst_sigma = max([self.leader_sigma] + [m["sigma"] for m in self.crew])

        for member in self.crew:

            ### One follower at a time, when a subclass asks for it.
            ###
            ### Every phase of the mission that places robots one at a time has
            ### worked on every run: close_up, dispatch, regroup and reform, all
            ### of them go_to behind hold_followers. The route phase is the only
            ### one that drives two followers at once, and it is the only one
            ### that has ever failed -- three runs, three deadlocks, each of them
            ### two robots closing on each other until their bodies overlapped
            ### and the contact gate froze both with no way to make air again.
            ###
            ### Two robots never closing simultaneously is what removes that
            ### class of fault outright, rather than guarding against it. The
            ### robot whose turn it is not is held, and said to be held, so the
            ### account still has a row for it.

            if self.placing is not None and member["name"] != self.placing:
                dx, dy = chain[member["chain"]]
                error = math.hypot(lx + dx - member["pose"][0],
                                   ly + dy - member["pose"][1])
                near = self.pose_ahead_of(member)
                separation = (math.hypot(near[0] - member["pose"][0],
                                         near[1] - member["pose"][1])
                              if near is not None else 0.0)

                self.publish_state(
                    member, self.stopped(member, "waiting its turn"),
                    member.get("target"), error, 0.0, 0.0,
                    x_max, y_max, area, probabilities, separation,
                    (lx + dx, ly + dy))
                continue

            self.drive(member, chain, positions_x, positions_y, worst_sigma,
                       x_max, y_max, area, probabilities)

    def drive(self, member, chain, positions_x, positions_y, worst_sigma,
              x_max, y_max, area, probabilities):
        """
        One robot of the chain, for one cycle.

        Arguments:

            member        (Dict)       = the robot being driven
            chain         (List Tuple) = each robot's place against the leader
            positions_x, positions_y (List Float) = the swarm, leader last
            worst_sigma   (Float)      = the least certain estimate in the swarm
            x_max, y_max, area (Float) = descriptors at the leader, for the log
            probabilities (List Float) = what the selector answered, for the log

        Return:

            none
        """

        lx, ly, _ = self.leader_pose
        fx, fy, fyaw = member["pose"]

        ### The chain gives places relative to the leader, so the slot is the
        ### leader plus that place. The formation error of the protocol is the
        ### distance from the robot to it, which generalises to a chain without
        ### changing meaning: each robot against its own slot.

        dx, dy = chain[member["chain"]]
        nominal_x, nominal_y = lx + dx, ly + dy

        if self.control_law == "bioinspired":
            target_x, target_y = self.target_bioinspired(member, positions_x, positions_y)
        else:
            target_x, target_y = nominal_x, nominal_y

        detoured = False

        ### Convoy: on a planned route the chain is the leader's own track and
        ### not a pair of map-axis slots.
        ###
        ### The slots are right in a room and wrong in a doorway. A chain is
        ### 2.324 m long and a doorway is not, so a swarm whose route turns from
        ### a corridor into a room is asked to swing the whole chain through the
        ### opening: replayed on 2026-11-01 the tail came within 0.05 m of the
        ### frame on the last leg. The leader has already shown where the
        ### opening is by driving it, so each follower trails it by its own
        ### share of the chain and the column goes through in single file.

        if self.convoy:
            detour = self.retrace_point(member)
            if detour is not None:
                target_x, target_y = detour
                detoured = True

        elif self.follow_track and not self.reachable(fx, fy, nominal_x, nominal_y):
            detour = self.on_track(member)
            if detour is not None:
                target_x, target_y = detour
                detoured = True

        error = math.hypot(nominal_x - fx, nominal_y - fy)

        ### And how far it is from the point it is ACTUALLY driving to, which
        ### is a different thing whenever it has been handed a detour or a
        ### place in the column.

        to_target = math.hypot(target_x - fx, target_y - fy)

        ### Against every other robot, not only the leader. With a chain the
        ### robot most likely to be crowded is the neighbour, not the leader.

        others = ([(lx, ly)]
                  + [(m["pose"][0], m["pose"][1]) for m in self.crew if m is not member])
        separation = min(math.hypot(ox - fx, oy - fy) for ox, oy in others)

        ### Contact, measured before anything is decided about priority. A
        ### body that overlaps another is a fact, not a negotiation.

        touching, closest = None, 9.9

        for other in self.crew + [None]:
            if other is member:
                continue

            if other is None:
                ox, oy, oyaw = lx, ly, self.leader_pose[2]
                name = self.leader_name
            else:
                if other["pose"] is None:
                    continue
                ox, oy, oyaw = other["pose"]
                name = other["name"]

            air = (self.body_clearance(fx, fy, fyaw, ox, oy, oyaw)
                   if self.body_aware
                   else math.hypot(ox - fx, oy - fy) - self.floor())

            if air < closest:
                closest = air
                if air < 0.0:
                    touching = name

        if touching is None:
            closest = 9.9

        ### And the ring, which answers whether anything at all is against the
        ### body, including the things the map does not contain and the poses
        ### cannot see. It is a floor, not an opinion: below sonar_stop_m the
        ### robot stops whatever the geometry says.

        heard = self.sonar_floor(member) if self.use_sonar else None

        if heard is not None and heard[0] < self.sonar_stop:
            touching = "something the sonar hears at %+.0f deg" % math.degrees(heard[1])
            closest = heard[0] - self.sonar_stop

        if self.yield_directional:
            giving_way, gap_to_it, why = self.gives_way(member, fx, fy,
                                                        (target_x, target_y))
        else:
            giving_way = "the swarm" if separation < self.floor() else None
            gap_to_it, why = separation, "chain"

        ### Blocked by a robot that is going nowhere: go round it along the
        ### track the leader drove, which is ground known to be drivable, the
        ### same fallback a slot behind a wall already uses.
        ###
        ### The gate is then asked again about the NEW heading, and that is not
        ### a formality. Going around is only going around if it actually
        ### leaves: a detour whose straight line still runs into the robot in
        ### the way is a collision with extra steps, and the first version of
        ### this cleared the gate before checking, which would have driven one
        ### robot into another with nothing left to stop it.

        if giving_way is not None and why == "parked" and self.follow_track:
            detour = self.behind_on_track(member)

            if detour is not None and math.hypot(detour[0] - fx,
                                                 detour[1] - fy) > self.tolerance:
                again, gap_again, why_again = self.gives_way(member, fx, fy, detour)

                if again is None:
                    target_x, target_y = detour
                    detoured = True
                    giving_way = None
                else:
                    giving_way, gap_to_it, why = again, gap_again, why_again

        linear = angular = 0.0

        if worst_sigma > self.max_sigma:
            reason = self.stopped(member, "localisation too uncertain, sigma %.2f m"
                                  % worst_sigma)

        elif touching is not None:

            ### Right of way is not a licence to drive through anybody.
            ###
            ### gives_way decides WHO yields and it only looks at robots a
            ### follower is closing on. A robot already inside the margin and
            ### moving across its neighbour passes that test, and one with the
            ### right of way is told nothing at all. On 2026-11-01 that is what
            ### happened: CIC stopped dead and reported giving way for 355
            ### cycles while LABROVIS, the link nearer the leader and so the
            ### one with precedence, drove at 0.25 m/s and turned at 0.6 rad/s
            ### through it, down to -0.45 m of overlap.
            ###
            ### So contact is now its own rule, before priority and
            ### independent of direction: bodies that overlap stop, whoever
            ### they are and wherever they were going. Precedence still
            ### decides who moves first once there is air again, which is all
            ### it was ever for.

            reason = self.stopped(
                member, "bodies overlap %s by %.2f m: stopped regardless of "
                "the right of way" % (touching, -closest))

        elif self.grid.point_occupied(target_x, target_y):

            ### The point it is actually driving to, not the slot it is
            ### nominally assigned.
            ###
            ### These are the same thing in the open and different exactly when
            ### it matters. A follower whose slot is behind a wall is given the
            ### leader's track instead, which is a point the leader has already
            ### driven and so is free by construction; vetoing it on the slot
            ### refuses the one target that was known to work. On 2026-11-01
            ### the swarm deadlocked on this in the corridor mouth: both
            ### followers were stopped because their Line_y slots at (7.36,
            ### 0.96) and (7.36, -0.20) were inside the wall, while the track
            ### they were meant to follow ran down the middle of the doorway,
            ### and the leader stood waiting for followers that had been
            ### forbidden to move.

            reason = self.stopped(
                member, "%s (%.2f, %.2f) falls on an occupied cell"
                % ("the track point" if detoured else "the %s slot" % self.formation,
                   target_x, target_y))

        elif giving_way is not None:
            reason = self.stopped(
                member, "giving way to %s (%s), %.2f m of air between the "
                "bodies, below the %.2f m it has to keep"
                % (giving_way, why, gap_to_it,
                   self.body_margin if self.body_aware else self.floor()))

        elif not self.enabled:
            reason = self.stopped(member, "enable is false")

        elif error < self.tolerance and not self.convoy:

            ### Being near the map-axis slot means the formation is made, and
            ### that is a fact about a formation. In a column it is a
            ### coincidence: the slot is not where the robot is going, and a
            ### robot that stops on it leaves the column broken behind it.

            reason = self.stopped(member, "in formation")

        elif to_target < (self.target_deadzone if detoured else self.tolerance):

            ### Standing on the point it was sent to. Steering at a point you
            ### are already on is steering at nothing: at 0.10 m a drift of
            ### five centimetres swings the bearing by 27 degrees, so the
            ### heading error is noise and the robot turns for ever chasing it.
            ###
            ### On 2026-11-02 that is what a whole leg was: LABROVIS sat 0.10 m
            ### from its place in the column, turned through 3120 degrees -
            ### eight and a half revolutions - in 120 s, moved 1.38 m net, and
            ### the leg timed out. The arrival test was measuring the nominal
            ### slot, 0.949 m away, so it never counted as arrived; the same
            ### mistake the occupied-cell veto made, in the same function.
            ###
            ### Where it is standing is where the column wants it. The thing to
            ### do is wait for the leader to lay more track, not to spin.

            reason = self.stopped(
                member, "on its %s, %.2f m from it, waiting for the leader"
                % ("place in the column" if detoured else "target", to_target))

        else:
            bearing = math.atan2(target_y - fy, target_x - fx)

            ### The bearing says where the target is; the heading says how to
            ### get there without walking through a teammate. Until 2026-11-01
            ### the formation phase had only the bearing, so the answer to a
            ### robot in the way was to stop in front of it or, with the right
            ### of way, to drive on into it. The law bends round instead, and
            ### what it leaves of the speed comes back in `factor`.

            factor = 1.0

            if self.eva is not None and self.avoid_teammates:
                bent, bent_factor = self.bend_around(member, (target_x, target_y))

                ### On a leg the law keeps its say over the SPEED and loses it
                ### over the STEERING.
                ###
                ### Not from a mechanism -- four were proposed on 2026-11-03 and
                ### the code disproved all four -- but from a comparison inside
                ### one run. On leg 1 of tour_10, in the same corridor at the
                ### same instant, the leader steered on a plain bearing to its
                ### lookahead point and saturated its turn rate on 0.2 % of
                ### cycles; LABROVIS steered on what this law returned and
                ### saturated on 78.5 %, standing still for 222 s. The robots,
                ### the corridor and the localisation were the same; the
                ### heading calculation was not.
                ###
                ### `factor` still comes from the law, so it may still slow the
                ### robot or stop it dead. A veto has no loop in it and cannot
                ### wind up, which is the property that was wanted. Off a leg --
                ### close_up, dispatch, regroup, reform, formation -- the law
                ### steers as before, because that is where the geometry it was
                ### written for actually is.

                ### The factor goes with the heading, or neither.
                ###
                ### `factor` is the law's own speed scaling, and part of it is
                ### the cosine of the angle between the robot's heading and the
                ### heading the law advised -- "so a robot that has not yet
                ### turned onto the avoidance heading does not keep driving into
                ### what it is avoiding", as the library puts it. That is sound
                ### while the robot IS turning onto that heading. Steering by
                ### the plain bearing and keeping the law's factor is not: the
                ### robot points where it means to go, the law scores it against
                ### advice it was never given, the cosine collapses and the
                ### speed is vetoed to zero. On 2026-11-03 LABROVIS reported
                ### "going around (0 % speed)" for the whole of leg 1 while
                ### 2.3 cm from releasing the leader, and the leg crawled 0.44 m
                ### in 60 s. A veto has to be computed against what the robot is
                ### actually doing.
                ###
                ### On a leg the floor is held by the rules that measure the
                ### robot itself: the contact gate on overlapping bodies, the
                ### occupancy check on the point being driven to, the gap guard
                ### that refuses to close inside the law's bend distance, and
                ### the creep rule where there is no room to turn.

                if not self.convoy:
                    bearing = bent
                    factor = bent_factor

            heading_error = wrap(bearing - fyaw)

            angular = (0.0 if abs(heading_error) < self.turn_deadband
                       else max(-self.max_angular,
                                min(self.max_angular, self.gain_angular * heading_error)))

            if abs(heading_error) > self.align_rad:

                ### Stopping to turn is only safe where there is room to turn.
                ### Where there is not, the robot creeps along its own heading
                ### while it corrects, which needs the half width instead of
                ### the circumscribed radius. It is checked ahead against the
                ### grid first: creeping out of a doorway and into a wall is
                ### not an improvement.

                linear = 0.0
                reason = "turning to face the target"

                circumscribed = 0.5 * math.hypot(self.body_length, self.body_width)

                if (self.grid.clearance(fx, fy) < circumscribed
                        and abs(heading_error) < 0.5 * math.pi):

                    step = (fx + self.creep_speed * math.cos(fyaw),
                            fy + self.creep_speed * math.sin(fyaw))

                    if self.grid.clearance(step[0], step[1]) >= 0.5 * self.body_width:
                        linear = self.creep_speed
                        reason = "turning while creeping, too narrow to turn in place"
            else:
                ### Pure pursuit: the carrot gives the direction, the slot gives
                ### the urgency. Driving on the distance to the carrot stopped
                ### the follower dead in a doorway, a tolerance away from a
                ### waypoint it had no reason to treat as a destination.

                ### What sets the speed.
                ###
                ### The slot sets it in formation, and the comment above says
                ### why: driving on the distance to the carrot stopped a
                ### follower dead in a doorway, a tolerance away from a
                ### waypoint it had no reason to treat as a destination.
                ###
                ### In a column there is no slot worth the name. The map-axis
                ### place is not where the robot is going, and driving on the
                ### distance to it is how the tail came to run at full speed at
                ### a point 0.30 m away on 2026-11-02: it overshot, turned
                ### back, and overshot again. What a column has instead is a
                ### spacing, so the urgency is how far it has dropped behind
                ### the robot in front of it.

                urgency = error

                if detoured and self.convoy:

                    ### Two reasons to move, and the stronger wins.
                    ###
                    ### The target itself is one: the cursor sits at the
                    ### furthest point of the path within the deadzone, so
                    ### to_target is at least that and the column advances
                    ### because its target advances. Falling behind is the
                    ### other, and it only ADDS urgency; using it alone left
                    ### a perfectly spaced column with nothing to do, nobody
                    ### moving, and the leader waiting for a tail that had no
                    ### reason to catch up.

                    ### The path sets the pace; the robot ahead sets a floor.
                    ### Two separate jobs: driving on the distance to the
                    ### target makes the column advance because its target
                    ### advances, and the gap stops it closing in.

                    urgency = to_target
                    ahead = self.pose_ahead_of(member)

                    if ahead is not None:
                        gap = math.hypot(ahead[0] - fx, ahead[1] - fy)

                        ### Closer than the spacing is not a reason to stop
                        ### dead, it is a reason not to close further. Written
                        ### as a hard zero it froze a column that was merely
                        ### tight: on 2026-11-03 the tail sat 1.09 m behind
                        ### against a 1.162 m spacing, seven centimetres too
                        ### close, and never moved again because the robot in
                        ### front was not moving either. The body gate and the
                        ### overlap rule are what stop a robot that is actually
                        ### too close; this only takes the urgency out.

                        if gap < self.spacing:
                            urgency = min(urgency, 0.25 * urgency)

                        ### And a STOP, not merely a quarter speed, once the gap
                        ### reaches the distance the avoidance law bends at.
                        ###
                        ### Taking the urgency out was left to do the whole job,
                        ### on the grounds that "the body gate and the overlap
                        ### rule are what stop a robot that is actually too
                        ### close". They do -- but only once the bodies ALREADY
                        ### overlap, and that gate then stops BOTH robots
                        ### regardless of the right of way with nothing in the
                        ### node able to make air again. It is a trap, not a
                        ### safeguard. A quarter of 0.25 m/s is still 0.06 m/s,
                        ### and the whole distance from the bend at 0.94 m to the
                        ### discs touching at 0.85 m is 0.09 m, under two cycles
                        ### at that speed. On 2026-11-03 CIC crept down exactly
                        ### that corridor into LABROVIS and the two sat
                        ### overlapped by 0.05 m for 779 cycles each, until leg 1
                        ### timed out 10.20 m short.
                        ###
                        ### The stop is at the BEND distance, deliberately, not
                        ### at the spacing. Stopping at the spacing is stopping
                        ### where the robot BELONGS, and it froze a correctly
                        ### formed column on 2026-11-02 for being 7 cm too
                        ### close. 0.94 m is 0.22 m inside the slot, which a
                        ### column that is keeping its station never reaches.

                        ### The stop itself is further down, at the one point
                        ### every branch passes through. Written here it sat
                        ### inside "if detoured and self.convoy", under "if the
                        ### heading is already aligned", and a robot closing
                        ### from any other branch never met it: on 2026-11-03
                        ### CIC closed from 0.906 m to body overlap with the
                        ### rule sitting right there, unreached.

                linear = factor * max(0.0, min(self.max_linear,
                                                self.gain_linear * urgency
                                                * math.cos(heading_error)))

                if factor <= 0.99:
                    reason = "going around (%.0f %% speed)" % (100.0 * factor)
                else:
                    reason = ("detouring along the leader's track" if detoured
                              else "closing")

            ### Last word before the wheels: never COMMAND a robot into the
            ### band the avoidance law owns.
            ###
            ### Placed here, after every branch has had its say, because the
            ### same rule written inside one branch was simply bypassed by the
            ### others three runs in a row. The body gate below stops a robot
            ### whose body already overlaps, but it stops BOTH robots
            ### regardless of the right of way and nothing can then make air
            ### again, so it is a trap and not a safeguard. This is the rule
            ### that keeps the swarm out of it.
            ###
            ### Only motion that CLOSES the gap is refused. A robot already
            ### inside the band must still be able to drive out of it, and a
            ### flat stop on the gap alone is how the overlap became permanent.

            hold_at = getattr(self, "teammate_bend", 0.0)

            if hold_at > 0.0 and linear > 0.0 and member["pose"] is not None:
                ahead = self.pose_ahead_of(member)

                if ahead is not None:
                    gap = math.hypot(ahead[0] - member["pose"][0],
                                     ahead[1] - member["pose"][1])

                    if gap <= hold_at:
                        step = linear / max(getattr(self, "rate_hz", 10.0), 1.0)
                        yaw = member["pose"][2]
                        soon = math.hypot(
                            ahead[0] - (member["pose"][0] + step * math.cos(yaw)),
                            ahead[1] - (member["pose"][1] + step * math.sin(yaw)))

                        if soon < gap:
                            linear = 0.0
                            reason = ("%.2f m to the robot ahead, inside the "
                                      "law's %.2f m: holding rather than "
                                      "closing" % (gap, hold_at))

            ### Standing still with somewhere to be, for longer than it takes
            ### to notice. The reason is whatever the rules above decided, said
            ### in the robot's own words.

            adrift = math.hypot(target_x - member["pose"][0],
                                target_y - member["pose"][1])

            if linear <= 1e-6 and adrift > self.target_deadzone:
                since = member.get("stalled_since")

                if since is None:
                    member["stalled_since"] = time.time()

                elif (time.time() - since > self.stall_warn_s
                      and time.time() - member.get("stall_said", 0.0)
                      > self.stall_warn_s):
                    member["stall_said"] = time.time()
                    self.get_logger().warn(
                        "%s has not moved for %.0f s with its target %.2f m "
                        "away: %s" % (member["name"], time.time() - since,
                                      adrift, reason))
            else:
                member["stalled_since"] = None

            twist = Twist()
            twist.linear.x = linear
            twist.angular.z = angular
            member["command"].publish(twist)

        member["target"] = (target_x, target_y)

        self.publish_state(member, reason, (target_x, target_y), error, linear, angular,
                           x_max, y_max, area, probabilities, separation,
                           (nominal_x, nominal_y))

    # ------------------------------------------------------------- outputs

    def publish_state(self, member, reason, target, error, linear, angular,
                      x_max=0.0, y_max=0.0, area=0.0, probabilities=None,
                      separation=0.0, nominal=None):

        if target is not None:
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.pose.position.x = target[0]
            pose.pose.position.y = target[1]
            pose.pose.orientation.w = 1.0
            self.target_view.publish(pose)

        line = ("%s | %s | error %.3f m | separation %.3f m | signs %+d %+d | %s"
                % (self.formation, member["name"], error, separation,
                   self.sign_x, self.sign_y, reason))

        message = String()
        message.data = line
        self.state_view.publish(message)

        if self.log_path:
            self.rows.append({
                "t": round(time.time() - self.started, 3),
                "cycle": self.cycle,
                "formation": self.formation,

                ### One row per robot per cycle, named and numbered, so a chain
                ### reads as several rows of the same shape rather than as more
                ### and more columns. campaign_report groups on these two.

                "follower": member["name"],
                "chain_index": member["chain"],
                "reason": reason,
                "leader_x": round(self.leader_pose[0], 4),
                "leader_y": round(self.leader_pose[1], 4),
                "leader_yaw": round(self.leader_pose[2], 4),
                "follower_x": round(member["pose"][0], 4),
                "follower_y": round(member["pose"][1], 4),
                "follower_yaw": round(member["pose"][2], 4),
                "target_x": round(target[0], 4) if target else "",
                "target_y": round(target[1], 4) if target else "",
                "slot_x": round(nominal[0], 4) if nominal else "",
                "slot_y": round(nominal[1], 4) if nominal else "",
                "formation_error_m": round(error, 4),
                "separation_m": round(separation, 4),
                "x_max": round(x_max, 3),
                "y_max": round(y_max, 3),
                "area": round(area, 3),
                "p_ngone": round(probabilities[0], 4) if probabilities else "",
                "p_line_x": round(probabilities[1], 4) if probabilities else "",
                "p_line_y": round(probabilities[2], 4) if probabilities else "",
                "sigma_leader": round(self.leader_sigma, 4),
                "sigma_follower": round(member["sigma"], 4),
                "v": round(linear, 4),
                "w": round(angular, 4),

                ### Which phase the row belongs to, when a subclass has phases.
                ###
                ### Only the mission's own note() rows carried this, so every
                ### pilot row in the file had the field blank. Filtering the
                ### 2026-11-03 log by phase == "route" therefore returned the
                ### leader's rows and nothing else, and the followers' 1422 rows
                ### each -- the ones that named the fault outright -- looked like
                ### a hole in the logging that was never there.

                "phase": getattr(self, "phase", ""),
            })

    def finish(self):
        ### Stopping the robot comes first, but a stop that fails must not also
        ### cost the run: the first version published outside a try and the
        ### exception it raised skipped write_rows, losing a whole pass.

        try:
            for _ in range(5):
                for member in self.crew:
                    member["command"].publish(Twist())
                time.sleep(0.02)

        except Exception as problem:
            self.get_logger().error("could not publish the stop: %s" % problem)

        if self.log_path and self.rows:
            if self.tape_rows:
                self.rows.extend(self.tape_rows)

            if write_rows(self.log_path, self.rows):
                self.get_logger().info("%d samples written to %s"
                                       % (len(self.rows), self.log_path))


def main():
    ### rclpy's own handler tears the context down before any cleanup runs, so
    ### the stop command raised "publisher's context is invalid" instead of
    ### reaching the robot. The handler is ours now: it only raises a flag, the
    ### loop leaves, and the context is still alive while the robot is stopped.

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    node = FormationPilot()

    def requested_stop(signum, frame):
        node.stopping = True

    signal.signal(signal.SIGINT, requested_stop)
    signal.signal(signal.SIGTERM, requested_stop)

    try:
        while rclpy.ok() and not node.stopping:
            rclpy.spin_once(node, timeout_sec=0.1)

    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
