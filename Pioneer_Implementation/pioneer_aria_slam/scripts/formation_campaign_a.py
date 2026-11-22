#!/usr/bin/env python3
"""
formation_campaign_a.py

Campaign A of the pilot: reach and hold each formation standing still.

What it is for
--------------
The protocol puts this campaign first and says why: if a follower goes to the
wrong side of the leader, that is a sign convention, and it is cheaper to find
it with the robots standing still than at 0.2 m/s. The formation is forced here
rather than chosen, so each one is exercised deliberately instead of waiting for
the map to ask for it.

The leader is not commanded. Park it in an open area, leave it there, and this
node drives the followers.

Two robots or a chain
---------------------
`followers` takes a list, ordered from the robot behind the leader outwards, so
`followers:=[labrovis,cic]` puts LABROVIS next to the leader and CIC at the
tail. With one name it is the two-robot campaign, unchanged. With two it
exercises the chain, where the middle robot keeps its distance from the one
ahead and the last from the middle, which is the part of the strategy a pair
cannot test at all.

Each trial
----------
    scatter   every follower is driven away from its slot, by `scatter_m`, in a
              different direction on each repetition, so that the approach is
              not measured from the same side three times
    approach  the slots of the formation under test are commanded
    settle    every error has to stay under the tolerance for `settle_s`, which
              separates arriving from arriving and staying

and what it records, per robot, is time to converge, the error held during the
settle, the distance reached, and whether it ended on the side the offsets ask
for. That last column is the one the campaign exists for.

The formation error is the distance from each robot to its own slot, which is
the definition the protocol uses and the one that generalises to a chain without
changing meaning. The alternatives, error along each link or the shape of the
whole formation against the nominal one, are worth reporting but are not this.

Against the protocol
--------------------
Nine trials by default, three per formation. The success line is that every
formation is reached with every follower on the correct side; the 0.25 m error
threshold belongs to the driving campaigns, but it is reported here too, because
a formation that cannot hold 0.25 m standing still will not hold it moving.

Going around instead of stopping
--------------------------------
A follower driving straight at its slot crosses the ground its neighbour is
standing on, and in Line_y it does so every trial: the three slots sit on one
line, so the robot of the tail has to pass the robot of the middle. Driven by
bearing alone it arrives at `min_separation_m` and the gate stops it, and
nothing then moves it away again.

The simulated swarm never had that problem, because it does not drive by
bearing. It bends the heading around whatever is close and scales the speed,
which is `EVA_robot.heading_with_avoidance` in Libraries. This campaign calls
that same function, so what runs on the robots is what the article describes
rather than a reimplementation of it: teammates are obstacles with the
formation-phase distances, the parked leader is one with the distances of a
scene object because it will not move out of the way, and the walls come from
the occupancy grid.

`avoid_teammates:=false` restores the straight bearing, which is what the first
runs of this campaign used.

Safety
------
Same gates as formation_pilot: a stale transform, a covariance above
`max_sigma_m`, a slot on an occupied cell, or a robot closer than
`min_separation_m` to any other. The avoidance sits above that last one rather
than replacing it: it starts pushing at 0.94 m between centres and the gate
stops at 0.75 m, so the gate is now what it was meant to be, the thing that
catches an avoidance that did not work. Ctrl+C stops everything and writes the
log.

Usage:
    ros2 run pioneer_aria_slam formation_campaign_a.py --ros-args \
        -p enable:=true -p tape:=true \
        -p followers:='[labrovis,cic]' -p weights_key:=PSO_3robots \
        -p map_yaml:=<the map the AMCLs use> \
        -p weights_csv:=<the Formation_Selector campaign file> \
        -p log_csv:=formation_data/campaign_a.csv

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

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
from std_msgs.msg import String

### The geometry, the selector and the csv helper are the ones the pilot node
### uses, imported rather than copied so that a change to the offsets cannot
### leave this campaign measuring a different formation. Both files are
### installed side by side, so the directory of this one is enough to find it.

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from formation_pilot import (FORMATIONS, chain_of, load_weights, selector,
                             wrap, write_rows, yaw_of)

DRIVING = ("closing", "turning")


class CampaignA(Node):

    def __init__(self):
        super().__init__("formation_campaign_a")

        text = ParameterDescriptor(dynamic_typing=True)

        self.declare_parameter("leader", "leia", text)
        self.declare_parameter("follower", "labrovis", text)
        self.declare_parameter("followers", [], text)
        self.declare_parameter("base_frame", "base_link", text)
        self.declare_parameter("spacing_m", 1.162, text)

        ### Nine trials run unattended and the followers start moving on the
        ### first one. formation_pilot and stopping_distance_test both refuse to
        ### drive without this and so does the campaign: a node that moves a
        ### robot the moment it is launched is one launched by accident away
        ### from a problem.

        self.declare_parameter("enable", False, text)

        self.declare_parameter("map_yaml", "", text)
        self.declare_parameter("weights_csv", "", text)
        self.declare_parameter("weights_key", "PSO_2robots", text)
        self.declare_parameter("swarm_libraries", "", text)

        self.declare_parameter("formations", list(FORMATIONS), text)
        self.declare_parameter("repetitions", 3, text)
        self.declare_parameter("scatter_m", 1.0, text)
        self.declare_parameter("settle_s", 4.0, text)
        self.declare_parameter("trial_timeout_s", 90.0, text)

        self.declare_parameter("rate_hz", 20.0, text)
        self.declare_parameter("max_linear", 0.15, text)
        self.declare_parameter("max_angular", 0.6, text)
        self.declare_parameter("gain_linear", 0.8, text)
        self.declare_parameter("gain_angular", 1.5, text)
        self.declare_parameter("tolerance_m", 0.10, text)
        self.declare_parameter("align_rad", 0.5, text)

        ### Heading errors below this are not worth turning for. A plain
        ### proportional law reversed its turn 92 times in 28 s of station
        ### keeping; 0.15 rad removed the reversals without moving the held
        ### spacing, because what a formation needs is position, not heading.

        self.declare_parameter("turn_deadband_rad", 0.15, text)

        self.declare_parameter("pose_timeout_s", 1.5, text)
        self.declare_parameter("max_sigma_m", 0.35, text)

        ### Raised from 0.70 m on 2026-10-21, after measuring the stopping
        ### distance. The worst stop from top speed was 0.134 m, so a floor of
        ### 0.70 m left 0.566 m against the 0.560 m at which two bodies touch:
        ### six millimetres. 0.75 m leaves five centimetres of real margin.

        self.declare_parameter("min_separation_m", 0.75, text)

        ### The repository's own avoidance, on by default. False drives straight
        ### at the slot, which is what stopped the followers against each other.

        self.declare_parameter("avoid_teammates", True, text)

        ### Where the hard stop goes when the avoidance is driving.
        ###
        ### min_separation_m is sized for a robot heading straight at another
        ### one: 0.560 m of contact plus the 0.134 m it needs to stop. Under the
        ### avoidance a robot is not heading at anything, because inside
        ### MARGIN_HARD_TEAMMATE_FORMATION_M the part of the motion that points
        ### into a neighbour is removed, and the figure that matters is contact.
        ###
        ### Keeping 0.75 m here does not make the robots safer, it deadlocks
        ### them: both stop below it, neither is commanded away, and nothing
        ### moves again. Offline, two of the six formation changes ended that
        ### way, frozen 0.75 m apart for the whole 90 s of the trial, and the
        ### same two complete in 12 and 41 seconds with the stop at 0.62 m,
        ### never coming closer than 0.68 m. The avoidance was already keeping
        ### them apart; the gate was only freezing them.

        self.declare_parameter("contact_stop_m", 0.62, text)
        self.declare_parameter("leader_drift_warn_m", 0.15, text)

        ### Section 7 calls the tape the anchor that rescues the metric: without
        ### it the formation error is AMCL measuring itself. The robots held
        ### still at the end of a trial are the cheapest place in the campaign
        ### to take it, so the node stops and asks, once per link of the chain.

        self.declare_parameter("tape", False, text)

        ### Centimetres by default. Every reading of 2026-10-29 was typed as a
        ### number of metres with a decimal point, and a run whose instrument
        ### check later disagreed by 0.16 m cannot rule out a misplaced point.
        ### Whole centimetres have no point to misplace.

        self.declare_parameter("tape_units", "cm", text)

        ### How far from AMCL a reading may be before it is queried. The old
        ### value was a metre, which is a typo; this one is the error the
        ### campaign is allowed to have at all, so a reading further out than
        ### the whole error budget gets a second look. Queried readings are
        ### recorded as such rather than silently accepted.

        self.declare_parameter("tape_query_m", 0.25, text)
        self.declare_parameter("log_csv", "", text)

        get = lambda name: self.get_parameter(name).value

        self.leader_name = str(get("leader"))
        named = [str(name) for name in (get("followers") or [])]
        self.follower_names = named or [str(get("follower"))]
        self.robots = len(self.follower_names) + 1

        self.base_frame = str(get("base_frame"))
        self.spacing = float(get("spacing_m"))
        self.enabled = bool(get("enable"))

        self.repetitions = int(get("repetitions"))
        self.scatter_m = float(get("scatter_m"))
        self.settle_s = float(get("settle_s"))
        self.trial_timeout = float(get("trial_timeout_s"))

        self.rate_hz = float(get("rate_hz"))
        self.max_linear = float(get("max_linear"))
        self.max_angular = float(get("max_angular"))
        self.gain_linear = float(get("gain_linear"))
        self.gain_angular = float(get("gain_angular"))
        self.tolerance = float(get("tolerance_m"))
        self.align_rad = float(get("align_rad"))
        self.turn_deadband = float(get("turn_deadband_rad"))

        self.pose_timeout = float(get("pose_timeout_s"))
        self.max_sigma = float(get("max_sigma_m"))
        self.min_separation = float(get("min_separation_m"))
        self.avoid_teammates = bool(get("avoid_teammates"))
        self.contact_stop = float(get("contact_stop_m"))
        self.leader_drift_warn = float(get("leader_drift_warn_m"))
        self.tape = bool(get("tape"))
        self.tape_units = str(get("tape_units")).lower()
        if self.tape_units not in ("cm", "m"):
            raise SystemExit("tape_units must be cm or m.")
        self.tape_scale = 0.01 if self.tape_units == "cm" else 1.0
        self.tape_query = float(get("tape_query_m"))
        self.log_path = str(get("log_csv"))

        ### ------------------------------------------------ occupancy grid

        libraries = str(get("swarm_libraries")) or os.environ.get("ADAPTIVE_FORMATION_LIBRARIES") or os.path.normpath(os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "..", "..", "..",
            "Leader_follower_Bio_inspired_CoppeliaSim", "Libraries"))

        if libraries not in sys.path:
            sys.path.insert(0, libraries)

        try:
            from Occupancy_Grid import OccupancyGrid
        except ImportError as problem:
            raise SystemExit("Cannot import Occupancy_Grid from %s (%s)."
                             % (libraries, problem))

        map_yaml = str(get("map_yaml"))
        if not map_yaml or not os.path.isfile(map_yaml):
            raise SystemExit("Pass -p map_yaml:= the same map the AMCLs use.")

        self.grid = OccupancyGrid(map_yaml)

        ### ------------------------------------------------- the avoidance

        ### EVA_Class_bioinspired is a module of the Libraries package, so its
        ### parent has to be importable and not only Libraries itself. It reads
        ### its own occupancy grid, the same map this node is given.

        self.eva = None

        if self.avoid_teammates:

            parent = os.path.dirname(libraries)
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

            self.eva_module = EVA
            self.eva = EVA.EVA_robot()
            self.eva.ensure_robots(self.robots)

            self.get_logger().info(
                "Avoidance: heading_with_avoidance, teammates from %.2f m of "
                "clearance and hard at %.2f m, walls from %.2f m."
                % (EVA.INFLUENCE_TEAMMATE_FORMATION_M,
                   EVA.MARGIN_HARD_TEAMMATE_FORMATION_M,
                   EVA.INFLUENCE_AVOIDANCE_M))

        weights_csv = str(get("weights_csv"))
        if not weights_csv or not os.path.isfile(weights_csv):
            raise SystemExit("Pass -p weights_csv:= the Formation_Selector campaign file.")

        self.weights, cost = load_weights(weights_csv, str(get("weights_key")))

        ### -------------------------------------------------- trial plan

        wanted = [str(f) for f in get("formations")]
        unknown = [f for f in wanted if f not in FORMATIONS]
        if unknown:
            raise SystemExit("Unknown formations: %s. Pick from %s."
                             % (", ".join(unknown), ", ".join(FORMATIONS)))

        self.plan = [(f, r) for f in wanted for r in range(self.repetitions)]

        self.get_logger().info(
            "Campaign A: %d trials, %d formations x %d repetitions, %d robots, "
            "spacing %.3f m." % (len(self.plan), len(wanted), self.repetitions,
                                 self.robots, self.spacing))
        self.get_logger().info(
            "Leader %s must stay parked. Driven, from the leader outwards: %s."
            % (self.leader_name, ", ".join(self.follower_names)))
        self.get_logger().info("Selector loaded, best run cost %.3e." % cost)

        if not self.enabled:
            self.get_logger().warn(
                "enable is false, so nothing will move. The trials are planned "
                "and the slots are computed, which is a safe way to check the "
                "leader is parked where you meant. Pass -p enable:=true to run.")

        ### ------------------------------------------------------- state

        self.leader_pose = None
        self.offsets = {}
        self.leader_sigma = None
        self.leader_anchor = None

        ### The repository numbers the chain with the leader last, so the robot
        ### named first here, the one behind the leader, is the highest index.

        self.crew = [{"name": name,
                      "chain": self.robots - 2 - index,
                      "pose": None,
                      "sigma": None,
                      "scatter": None,
                      "avoid_factor": 1.0,
                      "held": [],
                      "command": None}
                     for index, name in enumerate(self.follower_names)]

        self.index = 0
        self.phase = "waiting"
        self.phase_started = time.time()
        self.settle_since = None
        self.rows = []
        self.results = []
        self.stopping = False

        ### ------------------------------------------------- ros plumbing

        self.buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buffer, self)

        latched = QoSProfile(depth=1,
                             durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=QoSReliabilityPolicy.RELIABLE)

        self.create_subscription(
            PoseWithCovarianceStamped, "/%s/amcl_pose" % self.leader_name,
            self.on_leader, latched)

        for member in self.crew:
            self.create_subscription(
                PoseWithCovarianceStamped, "/%s/amcl_pose" % member["name"],
                lambda message, who=member: self.on_follower(who, message), latched)
            member["command"] = self.create_publisher(
                Twist, "/%s/cmd_vel" % member["name"], 10)

        self.target_view = self.create_publisher(PoseStamped, "/formation_campaign_a/target", 10)
        self.state_view = self.create_publisher(String, "/formation_campaign_a/state", 10)

        self.create_timer(1.0 / self.rate_hz, self.step)

    # ------------------------------------------------------------ callbacks

    def on_leader(self, message):
        self.leader_sigma = math.sqrt(max(message.pose.covariance[0],
                                          message.pose.covariance[7], 0.0))

    def on_follower(self, member, message):
        member["sigma"] = math.sqrt(max(message.pose.covariance[0],
                                        message.pose.covariance[7], 0.0))

    def pose_from_tf(self, namespace):
        """Pose of a robot in the map frame, or None when TF is not fresh."""
        try:
            transform = self.buffer.lookup_transform(
                "map", "%s/%s" % (namespace, self.base_frame),
                Time(), timeout=Duration(seconds=0.2))
        except tf2_ros.TransformException:
            return None

        age = (self.get_clock().now() - Time.from_msg(transform.header.stamp)).nanoseconds * 1e-9
        if age > self.pose_timeout:
            return None

        return (transform.transform.translation.x,
                transform.transform.translation.y,
                yaw_of(transform.transform.rotation))

    # ---------------------------------------------------------------- places

    def chain(self, formation):
        """
        Where every robot belongs, relative to the leader.

        The signs are fixed at +1 on both axes. Campaign A has no sense of
        travel to take them from, and the point of the campaign is precisely to
        check that each robot lands where that convention says it should.
        """
        return chain_of(formation, self.spacing, 1, 1, self.robots)

    def slot_of(self, member, formation):
        """That robot's slot right now, in map coordinates."""
        dx, dy = self.chain(formation)[member["chain"]]
        return self.leader_pose[0] + dx, self.leader_pose[1] + dy

    def side_is_right(self, member, formation):
        """
        True when the robot sits in the quadrant the offsets ask for.

        Comparing the signs rather than the distance separates a sign error,
        which puts the robot on the wrong side of the leader, from a tracking
        error, which leaves it short on the right side.
        """
        dx, dy = self.chain(formation)[member["chain"]]
        gx = member["pose"][0] - self.leader_pose[0]
        gy = member["pose"][1] - self.leader_pose[1]

        for wanted, got in ((dx, gx), (dy, gy)):
            if abs(wanted) < 1e-6:
                continue
            if wanted * got <= 0.0:
                return False
        return True

    def pick_scatter(self, member, formation, repetition, taken=()):
        """
        A free point `scatter_m` from the slot, in a direction that changes with
        the repetition so the approach is not always from the same side.

        The ring is a metre around the slot, and a slot is one spacing from its
        neighbour, so part of that ring passes very close to another robot.
        Asking only for min_separation plus a little once sent a follower to
        1.09 m from the leader, closer than the slot it was about to be driven
        to, and the approach looked like it was charging its neighbour. No
        scatter point is allowed nearer another robot than the formation itself
        puts it.

        `taken` holds the points already chosen for the other robots of this
        same trial, and leaving it out is what made the run of 2026-10-28 stop
        968 times. Each point was checked against where the others were
        STANDING, not against where they were being SENT, so in Line_x and in
        Line_y both followers were given points 0.73 m apart, inside a floor of
        1.162 m. Driving to them the pair closed to 0.52 m, below the stop, and
        both froze; the trial only finished because the estimates jittered
        enough to free one of them.

        The floor is relaxed in steps rather than given up on. With three robots
        and a scatter ring that has to miss two neighbours, the walls and the
        points already taken, there are rings with nothing on them at the full
        spacing, and returning None there costs the scatter of the whole trial,
        not only this robot's.

        A point also needs room around it, which asking only whether the cell is
        occupied does not give. A scatter point with 0.45 m of clearance is free
        by that test and unreachable in practice: the body is 0.28 m and the
        avoidance stops pushing forward within MARGIN_HARD_AVOIDANCE_M of a
        wall, so the robot creeps the last centimetres and never enters the
        tolerance. Offline that timed out a whole scatter phase. The ring is
        therefore asked for clearance as well, generously first and then down to
        what the avoidance can still deliver.

        Arguments:

            member     (Dict)       = robot being placed
            formation  (String)     = formation under test
            repetition (Integer)    = which repetition, it turns the ring
            taken      (Sequence)   = points already given to the other robots

        Return:

            (Float, Float) or None = the scatter point
        """
        slot_x, slot_y = self.slot_of(member, formation)

        others = [(self.leader_pose[0], self.leader_pose[1])] + [
            (m["pose"][0], m["pose"][1]) for m in self.crew if m is not member]

        others += [tuple(point) for point in taken]

        ### Body plus what the avoidance needs. Without it the robot can be
        ### driven there, but not by the avoidance.

        body = (self.eva_module.RADIUS_ROBOT_EVA_M if self.eva is not None
                else 0.280)
        easy = body + (self.eva_module.INFLUENCE_AVOIDANCE_M
                       if self.eva is not None else 0.0)
        tight = body + (self.eva_module.MARGIN_HARD_AVOIDANCE_M
                        if self.eva is not None else 0.0)

        candidates = []

        for floor, room_needed in (
                (max(self.min_separation + 0.2, self.spacing), easy),
                (max(self.min_separation + 0.2, self.spacing), tight),
                (self.min_separation + 0.2, tight),
                (self.min_separation, tight)):

            for turn in range(24):
                angle = 2.0 * math.pi * ((repetition / float(max(1, self.repetitions)))
                                          + turn / 24.0)
                px = slot_x + self.scatter_m * math.cos(angle)
                py = slot_y + self.scatter_m * math.sin(angle)

                if self.grid.clearance(px, py) < room_needed:
                    continue

                away = min(math.hypot(px - ox, py - oy) for ox, oy in others)

                if away < floor:
                    continue

                candidates.append((turn, away, px, py))

            if candidates:
                if floor < max(self.min_separation + 0.2, self.spacing) \
                        or room_needed < easy:
                    self.get_logger().warn(
                        "%s scatters tight: %.2f m from the others and %.2f m "
                        "of clearance, because the comfortable ring was full."
                        % (member["name"], floor, room_needed))
                break

        if not candidates:
            self.get_logger().warn(
                "%s has no scatter point at all, so this trial starts from "
                "where the robots already are." % member["name"])
            return None

        ### Turn order keeps the repetitions approaching from different sides,
        ### which is the point of scattering at all. Among the first few that
        ### qualify, the one furthest from the others is taken, so the drive is
        ### away from the neighbours rather than across them.

        candidates.sort(key=lambda c: c[0])

        return max(candidates[:6], key=lambda c: c[1])[2:]

    # --------------------------------------------------------------- driving

    def bend_around(self, member, target):
        """
        The heading the repository's law gives, and what it leaves of the speed.

        The swarm is passed in the controller's own order, leader last, which is
        the order `chain` already counts in. The leader goes in `stopped`: this
        campaign never commands it, so it cannot be expected to give way, and it
        is avoided with the distances of a scene object rather than a teammate's.

        Arguments:

            member (Dict)       = the robot being driven
            target (Tuple)      = the point it is driving to

        Return:

            (Float, Float) = heading to follow, fraction of the speed to keep
        """
        positions = [[0.0, 0.0] for _ in range(self.robots)]

        for other in self.crew:
            positions[other["chain"]] = [other["pose"][0], other["pose"][1]]

        positions[self.robots - 1] = [self.leader_pose[0], self.leader_pose[1]]

        ### goals_robots is left out on purpose: the relaxation it feeds is off
        ### in the Pioneer profile, and without it every teammate is treated as
        ### something that might not move, which is the safe reading here.

        return self.eva.heading_with_avoidance(
            member["chain"], positions, [target[0], target[1]], [],
            heading_current=member["pose"][2], goals_robots=None,
            in_formation=True, stopped=[self.robots - 1])

    def drive_towards(self, member, target):
        """
        One step of the same control law the pilot node uses.

        Return:

            (Float, Float, String) = linear, angular and what it is doing
        """
        fx, fy, fyaw = member["pose"]

        error = math.hypot(target[0] - fx, target[1] - fy)
        bearing = math.atan2(target[1] - fy, target[0] - fx)

        ### The bearing is where the slot is; the heading is where to go to get
        ### there without walking through a neighbour. They differ only when
        ### something is close.

        factor = 1.0

        if self.eva is not None:
            bearing, factor = self.bend_around(member, target)

        member["avoid_factor"] = factor

        heading_error = wrap(bearing - fyaw)

        angular = (0.0 if abs(heading_error) < self.turn_deadband
                   else max(-self.max_angular,
                            min(self.max_angular, self.gain_angular * heading_error)))

        if abs(heading_error) > self.align_rad:
            linear, doing = 0.0, "turning"
        else:
            linear = factor * max(0.0, min(self.max_linear,
                                           self.gain_linear * error
                                           * math.cos(heading_error)))
            doing = "closing" if factor > 0.99 else "avoiding"

        twist = Twist()
        twist.linear.x = linear
        twist.angular.z = angular
        member["command"].publish(twist)

        return linear, angular, doing

    def stop(self, member):
        member["command"].publish(Twist())

    def halt(self):
        for member in self.crew:
            self.stop(member)

    def blocked(self, member, target):
        """The gate that is stopping this robot, or an empty string."""
        worst = max([self.leader_sigma] + [m["sigma"] for m in self.crew])

        if worst > self.max_sigma:
            return "localisation too uncertain, sigma %.2f m" % worst

        if self.grid.point_occupied(target[0], target[1]):
            return "target (%.2f, %.2f) falls on an occupied cell" % tuple(target)

        others = [(self.leader_pose[0], self.leader_pose[1])] + [
            (m["pose"][0], m["pose"][1]) for m in self.crew if m is not member]
        nearest = min(math.hypot(member["pose"][0] - ox, member["pose"][1] - oy)
                      for ox, oy in others)

        ### The avoidance steers around a neighbour, so the floor it has to
        ### respect is contact and not stopping distance. Without it the robot
        ### drives straight at the slot and needs the full floor.

        floor = self.contact_stop if self.eva is not None else self.min_separation

        if nearest < floor:
            return "robots %.2f m apart, below the %.2f m floor" % (nearest, floor)

        return ""

    # ----------------------------------------------------------------- step

    def step(self):
        if self.phase == "done":
            self.halt()
            return

        self.leader_pose = self.pose_from_tf(self.leader_name)
        for member in self.crew:
            member["pose"] = self.pose_from_tf(member["name"])

        blind = (([self.leader_name] if self.leader_pose is None else [])
                 + [m["name"] for m in self.crew if m["pose"] is None])

        if blind:
            self.halt()
            self.announce("no fresh map -> %s/%s transform" % (blind[0], self.base_frame))
            return

        unheard = (([self.leader_name] if self.leader_sigma is None else [])
                   + [m["name"] for m in self.crew if m["sigma"] is None])

        if unheard:
            self.halt()
            self.announce("waiting for the first amcl_pose of %s" % unheard[0])
            return

        if not self.enabled:
            self.halt()
            self.announce("enable is false")
            return

        if self.phase == "waiting":
            self.leader_anchor = (self.leader_pose[0], self.leader_pose[1])
            self.get_logger().info("Leader parked at (%.2f, %.2f). Starting."
                                   % self.leader_anchor)
            self.begin_trial()
            return

        formation, repetition = self.plan[self.index]

        drift = math.hypot(self.leader_pose[0] - self.leader_anchor[0],
                           self.leader_pose[1] - self.leader_anchor[1])

        ### Every robot is driven, and the trial only advances when all of them
        ### are where they should be. A chain that is two thirds in formation is
        ### not in formation.

        errors = []
        doings = []

        for member in self.crew:
            target = (member["scatter"] if self.phase == "scatter"
                      else self.slot_of(member, formation))

            if target is None:
                target = self.slot_of(member, formation)

            self.publish_target(target)

            reason = self.blocked(member, target)

            if reason:
                self.stop(member)
                self.record_sample(member, formation, repetition, target, 0.0, 0.0,
                                   reason, drift)
                errors.append(float("inf"))
                doings.append(reason)
                continue

            error = math.hypot(target[0] - member["pose"][0],
                               target[1] - member["pose"][1])
            errors.append(error)

            if error < self.tolerance:
                self.stop(member)
                self.record_sample(member, formation, repetition, target, 0.0, 0.0,
                                   "holding", drift)
                doings.append("holding")
            else:
                linear, angular, doing = self.drive_towards(member, target)
                self.record_sample(member, formation, repetition, target,
                                   linear, angular, doing, drift)
                doings.append(doing)

        together = max(errors)
        late = time.time() - self.phase_started > self.trial_timeout

        self.announce("%s rep %d | %s | worst error %s | %s"
                      % (formation, repetition + 1, self.phase,
                         "blocked" if together == float("inf") else "%.2f m" % together,
                         ", ".join(doings)))

        if self.phase == "scatter":
            if together < self.tolerance or late:
                self.halt()
                self.phase, self.phase_started = "approach", time.time()
                self.settle_since = None
                for member in self.crew:
                    member["held"] = []
                self.get_logger().info("  scattered, approaching the %s slots" % formation)
            return

        ### approach and settle share the same command; what differs is the clock

        if together < self.tolerance:
            if self.settle_since is None:
                self.settle_since = time.time()
                for member in self.crew:
                    member["held"] = []

            for member, error in zip(self.crew, errors):
                member["held"].append(error)

            if time.time() - self.settle_since >= self.settle_s:
                self.finish_trial(formation, repetition, "converged", drift)
            return

        ### left the tolerance again, so the settle clock restarts
        self.settle_since = None

        if late:
            self.finish_trial(formation, repetition,
                              "blocked" if together == float("inf") else "timed out",
                              drift)

    # ---------------------------------------------------------------- trials

    def begin_trial(self):
        formation, repetition = self.plan[self.index]

        ### Each point is handed to the next robot, so the second is not sent
        ### where the first is already going.

        taken = []

        for member in self.crew:
            member["scatter"] = self.pick_scatter(member, formation, repetition,
                                                  taken)
            if member["scatter"]:
                taken.append(tuple(member["scatter"]))
            member["held"] = []

        self.phase = "scatter" if all(m["scatter"] for m in self.crew) else "approach"
        self.phase_started = time.time()
        self.settle_since = None

        self.get_logger().info("Trial %d/%d: %s, repetition %d"
                               % (self.index + 1, len(self.plan), formation, repetition + 1))

    def finish_trial(self, formation, repetition, outcome, drift):
        self.halt()

        seconds = round(time.time() - self.phase_started, 1)

        for member in self.crew:
            slot = self.slot_of(member, formation)
            held = member["held"] or [float("nan")]

            others = [(self.leader_pose[0], self.leader_pose[1])] + [
                (m["pose"][0], m["pose"][1]) for m in self.crew if m is not member]
            nearest = min(math.hypot(member["pose"][0] - ox, member["pose"][1] - oy)
                          for ox, oy in others)

            dx, dy = self.chain(formation)[member["chain"]]

            result = {
                "formation": formation,
                "repetition": repetition + 1,
                "follower": member["name"],
                "chain_index": member["chain"],
                "outcome": outcome,
                "seconds_to_converge": seconds,
                "error_mean_m": round(sum(held) / len(held), 4),
                "error_max_m": round(max(held), 4),
                "to_leader_m": round(math.hypot(member["pose"][0] - self.leader_pose[0],
                                                member["pose"][1] - self.leader_pose[1]), 4),
                "to_leader_nominal_m": round(math.hypot(dx, dy), 4),
                "nearest_robot_m": round(nearest, 4),
                "side_correct": self.side_is_right(member, formation),
                "leader_drift_m": round(drift, 4),
                "sigma": round(member["sigma"], 4),
            }
            self.results.append(result)

            self.get_logger().info(
                "  %-9s %s, error %.3f m, %.3f m from the leader against %.3f, side %s"
                % (member["name"], outcome, result["error_mean_m"],
                   result["to_leader_m"], result["to_leader_nominal_m"],
                   "correct" if result["side_correct"] else "WRONG"))

        if drift > self.leader_drift_warn:
            self.get_logger().warn("  the leader moved %.2f m during this trial." % drift)

        if self.tape:
            self.ask_tape(formation, repetition)

        self.index += 1

        if self.index >= len(self.plan):
            self.phase = "done"
            self.report()
            self.stopping = True
            return

        self.begin_trial()

    def laser_offset(self, namespace):
        """
        Where that robot's lidar sits in its own frame, read from the transform.

        The tape cannot find the turning centre: it is inside the machine and
        nothing marks it. The lidar can be found, because its head is a visible
        cylinder with an axis. So the campaign asks for the distance between
        lidars and compares it with the distance between lidars, which it can
        only work out if it knows where they are mounted. The transform knows,
        and reading it rather than carrying a copy means a remeasured mounting
        reaches this node by relaunching and nothing else.

        Arguments:

            namespace (String) = robot namespace

        Return:

            (Float, Float) = the lidar ahead of and to the left of the centre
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
                "centre. Every tape reading of this run is then against the "
                "turning centres and not the lidars." % (namespace, problem))
            offset = (0.0, 0.0)

        self.offsets[namespace] = offset
        return offset

    def lidar_at(self, namespace, pose):
        """
        Where that robot's lidar is on the map.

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
        The chain as pairs, leader first, measured lidar to lidar.

        Return:

            (List Tuple) = (name a, name b, metres between the lidars,
                            metres between the turning centres)
        """
        order = sorted(self.crew, key=lambda m: -m["chain"])
        robots = [(self.leader_name, self.leader_pose)] + [
            (m["name"], m["pose"]) for m in order]

        points = [(name, self.lidar_at(name, pose), pose) for name, pose in robots]

        return [(a[0], b[0],
                 math.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1]),
                 math.hypot(a[2][0] - b[2][0], a[2][1] - b[2][1]))
                for a, b in zip(points, points[1:])]

    def ask_tape(self, formation, repetition):
        """
        Stops and asks for the distance along each link, measured by hand.

        The swarm is standing still and in formation, which is the one moment in
        the campaign when a tape can be laid between two chassis without chasing
        anything. Blocking here is safe: a zero was published before asking, and
        the bridge stops the robot on its own after cmd_vel_timeout_s anyway.
        """
        self.halt()

        print()
        unit = self.tape_units

        print("  TAPE, %s repetition %d. Measure along each link, FROM THE" % (
            formation, repetition + 1))
        print("  CENTRE OF ONE LIDAR TO THE CENTRE OF THE OTHER. That is the")
        print("  distance below: the turning centres are something else and")
        print("  nothing on the chassis marks them. Enter %s, or just enter to skip."
              % ("whole centimetres" if unit == "cm" else "metres"))

        for name_a, name_b, amcl, centres in self.links():
            print("\n  %s to %s, lidar to lidar. AMCL says %s."
                  % (name_a, name_b, self.in_units(amcl)))

            while True:
                try:
                    typed = input("  tape (%s): " % unit).strip()
                except (EOFError, KeyboardInterrupt):
                    return

                if not typed:
                    break

                try:
                    measured = float(typed.replace(",", ".")) * self.tape_scale
                except ValueError:
                    print("  That is not a number. Try again, or press enter to skip.")
                    continue

                ### A reading further from AMCL than the error the campaign is
                ### allowed to have at all is either a typo or a finding, and
                ### both deserve a second look rather than silent acceptance.

                queried = abs(measured - amcl) > self.tape_query

                if queried:
                    print("  That is %s from what AMCL reports. Enter it again to "
                          "confirm, or a different number."
                          % self.in_units(abs(measured - amcl)))
                    if input("  tape (%s): " % unit).strip() != typed:
                        continue

                self.results.append({
                    "formation": formation,
                    "repetition": repetition + 1,
                    "follower": "%s-%s" % (name_a, name_b),
                    "chain_index": -1,
                    "outcome": "tape",
                    "tape_m": round(measured, 4),
                    "amcl_m": round(amcl, 4),
                    "tape_minus_amcl_m": round(measured - amcl, 4),
                    "centres_m": round(centres, 4),
                    "queried": queried,
                })
                print("  noted: %s, which is %s against AMCL"
                      % (self.in_units(measured),
                         ("+" if measured >= amcl else "")
                         + self.in_units(measured - amcl)))
                break

    def in_units(self, metres):
        """
        A distance written the way the operator is typing them.

        Arguments:

            metres (Float) = the distance

        Return:

            (String) = the same distance with its unit
        """
        if self.tape_units == "cm":
            return "%.1f cm" % (metres * 100.0)
        return "%.3f m" % metres

    # --------------------------------------------------------------- outputs

    def announce(self, line):
        message = String()
        message.data = line
        self.state_view.publish(message)

    def publish_target(self, target):
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = target[0]
        pose.pose.position.y = target[1]
        pose.pose.orientation.w = 1.0
        self.target_view.publish(pose)

    def record_sample(self, member, formation, repetition, target,
                      linear, angular, doing, drift):
        if not self.log_path:
            return

        self.rows.append({
            "t": round(time.time() - self.phase_started, 3),
            "trial": self.index + 1,
            "formation": formation,
            "repetition": repetition + 1,
            "follower": member["name"],
            "chain_index": member["chain"],
            "phase": self.phase,
            "doing": doing,
            "leader_x": round(self.leader_pose[0], 4),
            "leader_y": round(self.leader_pose[1], 4),
            "follower_x": round(member["pose"][0], 4),
            "follower_y": round(member["pose"][1], 4),
            "follower_yaw": round(member["pose"][2], 4),
            "target_x": round(target[0], 4),
            "target_y": round(target[1], 4),
            "error_m": round(math.hypot(target[0] - member["pose"][0],
                                        target[1] - member["pose"][1]), 4),
            "leader_drift_m": round(drift, 4),
            "sigma": round(member["sigma"], 4),
            "v": round(linear, 4),
            "w": round(angular, 4),
            "avoid_factor": round(member.get("avoid_factor", 1.0), 4),
        })

    def report(self):
        trials = [r for r in self.results if r["outcome"] != "tape"]
        tape = [r for r in self.results if r["outcome"] == "tape"]

        print("\n" + "=" * 86)
        print("CAMPAIGN A RESULTS, %d robots" % self.robots)
        print("=" * 86)
        print("%-8s %4s %-10s %-13s %8s %9s %11s %6s" % (
            "formation", "rep", "robot", "outcome", "s", "error m",
            "to leader", "side"))

        for r in trials:
            print("%-8s %4d %-10s %-13s %8.1f %9.3f %5.3f/%5.3f %6s" % (
                r["formation"], r["repetition"], r["follower"][:10], r["outcome"],
                r["seconds_to_converge"], r["error_mean_m"],
                r["to_leader_m"], r["to_leader_nominal_m"],
                "ok" if r["side_correct"] else "WRONG"))

        print("-" * 86)
        for formation in sorted({r["formation"] for r in trials}):
            rows = [r for r in trials if r["formation"] == formation]
            converged = [r for r in rows if r["outcome"] == "converged"]
            wrong = [r for r in rows if not r["side_correct"]]
            errors = [r["error_mean_m"] for r in converged]
            print("%-8s %d/%d converged, mean error %s, %d on the wrong side" % (
                formation, len(converged), len(rows),
                "%.3f m" % (sum(errors) / len(errors)) if errors else "n/a",
                len(wrong)))

        if tape:
            print("-" * 86)
            print("TAPE AGAINST AMCL")
            print("  %-8s %4s %-22s %9s %9s %11s" % (
                "formation", "rep", "link", "tape", "amcl", "difference"))
            worst = 0.0
            for r in tape:
                worst = max(worst, abs(r["tape_minus_amcl_m"]))
                print("  %-8s %4d %-22s %9.3f %9.3f %+11.3f" % (
                    r["formation"], r["repetition"], r["follower"][:22],
                    r["tape_m"], r["amcl_m"], r["tape_minus_amcl_m"]))
            print("  worst disagreement %.3f m, against the 0.15 m of section 8: %s"
                  % (worst, "PASS" if worst < 0.15 else "FAIL"))

        all_right = all(r["side_correct"] for r in trials)
        all_converged = all(r["outcome"] == "converged" for r in trials)

        print("-" * 86)
        print("Campaign A passes if every formation is reached with every robot")
        print("on the correct side: %s" % (
            "PASS" if (all_right and all_converged) else "NOT PASSED - see the rows above"))
        print("=" * 86 + "\n")

    def finish(self):
        try:
            for _ in range(5):
                self.halt()
                time.sleep(0.02)
        except Exception as problem:
            self.get_logger().error("could not publish the stop: %s" % problem)

        if self.results and self.phase != "done":
            self.report()

        if self.log_path and self.rows:
            if write_rows(self.log_path, self.rows):
                self.get_logger().info("%d samples written to %s"
                                       % (len(self.rows), self.log_path))

            summary = os.path.splitext(self.log_path)[0] + "_trials.csv"
            if self.results and write_rows(summary, self.results):
                self.get_logger().info("%d rows written to %s"
                                       % (len(self.results), summary))


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    node = CampaignA()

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
