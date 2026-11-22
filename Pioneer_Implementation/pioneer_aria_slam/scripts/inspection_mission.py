#!/usr/bin/env python3
"""
inspection_mission.py

One station of the inspection mission, driven end to end.

What it does
------------
Five phases, in order:

    formation   the swarm travels as a formation while the leader is
                teleoperated. This is formation_pilot unchanged: the selector
                picks the formation from the free space, the followers hold
                their slots. It ends when the leader reaches the station's
                dispatch point and the operator says so.

    dispatch    each robot is sent to its own inspection point, ONE AT A TIME
                and in the station's order, the leader first. The next one does
                not set off until the previous has arrived and turned to the
                heading its point was recorded with. The others stand still.

    inspect     every robot holds its point for the station's window, which
                starts when the LAST of them arrives, not when the first does.
                The tape is asked for here, because this is the one moment of
                the mission when all three are still, on points whose
                coordinates are known, which is what section 7 of the protocol
                calls the anchor that rescues the metric.

    return      the leader is driven to the regroup point and turned to its
                heading.

    regroup     the followers take the formation the selector asks for around
                the leader, again one at a time, and the mission ends with the
                swarm formed.

Why it inherits formation_pilot
-------------------------------
Everything that keeps robots out of each other is in that node and was learned
the hard way: the gate that gives way only to a robot it is closing on, the
clearance measured between bodies rather than between centres, the rule that
holds a formation until every robot has left a narrowing, the fallback onto the
leader's track when a slot is walled off. A mission written beside it would
have none of them and would drift further from it with every fix.

What is different here, and it is the first time: **this node commands the
leader**. In every campaign so far the leader was the operator's. During
dispatch and return it is driven like any other robot, with the same gates.

Usage
-----
    ros2 run pioneer_aria_slam inspection_mission.py --ros-args \\
        -p enable:=true -p control_law:=bioinspired \\
        -p leader:=leia -p followers:='[labrovis,cic]' \\
        -p stations_yaml:=<config/inspection_points.yaml> \\
        -p lab:=vision_and_robotics -p station:=station_1 \\
        -p weights_csv:=<the Formation_Selector campaign file> \\
        -p map_yaml:=<the map the AMCLs use> \\
        -p log_csv:=formation_data/mission_1.csv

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
import yaml
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rcl_interfaces.msg import ParameterDescriptor
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from std_msgs.msg import String

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from formation_pilot import FormationPilot, chain_of, selector, wrap


class InspectionMission(FormationPilot):

    def __init__(self):
        super().__init__("inspection_mission")

        text = ParameterDescriptor(dynamic_typing=True)

        self.declare_parameter("stations_yaml", "", text)
        self.declare_parameter("lab", "vision_and_robotics", text)
        self.declare_parameter("station", "station_1", text)

        ### How close the leader has to be to the dispatch point before the
        ### mission offers to start. The operator confirms anyway, so this only
        ### decides when the offer appears, and a tight circle makes a
        ### teleoperated robot hard to park: on 2026-10-30 a run ended with the
        ### leader held 0.34 m away for five minutes against a 0.30 m circle,
        ### four centimetres short, with nothing on screen to say so.

        self.declare_parameter("dispatch_tolerance_m", 0.60, text)

        ### How close every follower has to be to its slot before the swarm
        ### counts as formed and the mission will offer to dispatch.
        ###
        ### Without this the mission starts as soon as the LEADER is in place,
        ### and the leader arrives first by construction: it is the one being
        ### driven and the others trail it. On 2026-10-30 that sent the tail
        ### robot, still outside the room, on a straight line to a point inside
        ### it, and the line went through the wall. go_to does not plan a path,
        ### it drives at the point, so where a robot STARTS is as much a part of
        ### the mission as where it is going.

        self.declare_parameter("formed_tolerance_m", 0.40, text)

        ### When a robot counts as standing on its point, and facing the right
        ### way. The position is the campaign's own tolerance; the heading is
        ### about six degrees, which is what the turn deadband can hold.

        self.declare_parameter("arrive_tolerance_m", 0.12, text)

        ### How far a robot that has already arrived may drift before it is
        ### told to drive again. Entering costs arrive_tolerance_m, leaving
        ### costs this: the gap between them is what stops the chattering.
        ###
        ### Arrival used to be one threshold in both directions, and a robot
        ### turning on the spot crosses it from the inside. A Pioneer pivots
        ### about the middle of its wheelbase, not about base_link, so turning
        ### to the recorded heading walks the logged centre a few millimetres
        ### per revolution. Enough of them and the distance passes 0.12 m
        ### again, which drops the robot back into the approach branch, aims
        ### it at the point instead of at the heading it was taking up, and
        ### starts the whole thing over.
        ###
        ### On 2026-11-06, in tour_21 at automation_laboratory, CIC did that
        ### for ninety seconds: it came within 0.110 m, inside the tolerance,
        ### never stopped, and bounced between 0.11 and 0.28 m with v exactly
        ### 0.000 and w pinned at the 0.600 clamp, its sign flipping each time
        ### it changed branch. The station timed out with the robot 0.14 m
        ### from a point it had already reached.

        self.declare_parameter("arrive_release_m", 0.25, text)
        self.declare_parameter("heading_tolerance_rad", 0.10, text)

        ### Losing a robot mid-mission.
        ###
        ### lose_robot names the robot the swarm stops believing and lose_at
        ### the station at which it happens, counted from the moment that
        ### station's inspection closes. That moment is chosen and not the
        ### arrival, for two reasons that are both physical. The robot has by
        ### then inspected its own point, so no point is lost under a body
        ### that cannot be moved. And the others are standing on their points,
        ### which is the geometry the promotion rule reads; while the chain is
        ### formed the inner follower is nearer the leader by construction and
        ### the rule can only ever answer one thing.
        ###
        ### Nothing here fakes the handling. The name goes into blind_to, the
        ### transform lookup starts returning None for it, and the loss is
        ### then found by the same watch a killed namespace would trip. Left
        ### empty the mission runs exactly as it did before.

        self.declare_parameter("lose_robot", "", text)
        self.declare_parameter("lose_at", "", text)

        ### How long a robot may have no usable pose before the swarm gives up
        ### on it. Well above pose_timeout_s, which is 1.5 s: AMCL can miss a
        ### few updates while a robot turns on the spot and that is not a
        ### failure. A robot that has said nothing for five seconds is.

        self.declare_parameter("lost_after_s", 5.0, text)

        ### Gaining a robot mid-mission.
        ###
        ### The mirror of the three above, and deliberately the same shape.
        ### join_robot names a robot that is parked, powered and localised but
        ### is not in the chain. It is admitted at the tail when the swarm
        ### comes within join_radius_m of it, which is the condition a loss
        ### states the other way round: a robot leaves the swarm when it can
        ### no longer be placed, and joins it when it can be placed and is
        ### near. Nothing else triggers it, so there is no geofence to survey
        ### and no pose to keep in step with the station file: where the
        ### operator parks the robot is where the join happens.
        ###
        ### join_at restricts it to one room, read the same way lose_at is,
        ### and is there for a tour that passes the parked robot more than
        ### once. Left empty the first pass takes it.
        ###
        ### 2.5 m is chosen against the body and not against the room. Two of
        ### these bodies touch at 0.850 m and a follower's slot is 1.162 m
        ### from the robot ahead, so a robot parked nearer than about 2.0 m to
        ### the swarm's path is one the formation can already be standing on.
        ### The radius is set just outside that, so the robot is admitted as
        ### the swarm reaches it rather than after it has gone past.

        self.declare_parameter("join_robot", "", text)
        self.declare_parameter("join_at", "", text)
        self.declare_parameter("join_radius_m", 2.5, text)

        ### How near the newcomer has to be to the slot it would take.
        ###
        ### Added after join_1 on 2026-11-15, which this alone would have
        ### prevented. Being near the SWARM is not the same as being near a
        ### place in it. The chain was held at Line_x along the east-west
        ### stretch of leg 1, where the tail slot of a chain of THREE lands at
        ### (13.93, 0.39) and (12.94, 0.97) -- both inside the block east of
        ### the corridor, 0.00 m of clearance. CIC was admitted 2.99 m from
        ### the leader and 4.68 m from that slot, set off across the leader's
        ### nose to reach it, clipped the corner of the block, and came to
        ### rest 0.555 m from the leader where the contact gate stopped it
        ### dead. The leader was already held because the tail was behind, so
        ### neither could move again.
        ###
        ### formation_fits does not cover this. It is asked when a formation
        ### CHANGES, against the number of robots there are at the time, and
        ### Line_x fits a pair on that stretch perfectly well. It is the
        ### arrival of a third robot that puts a slot in a wall, and the only
        ### moment at which that can be checked is here.
        ###
        ### 1.20 m is a little over one spacing. Near enough that the newcomer
        ### is admitted into a place it is practically standing in, which is
        ### what makes the join a join and not a cross-country drive through
        ### the middle of the swarm.

        self.declare_parameter("join_slot_m", 1.20, text)

        ### A leg that does not finish in this many seconds stops the mission.
        ### It does not skip to the next phase: half a swarm on known points and
        ### half somewhere else is the state in which nothing can be trusted.

        self.declare_parameter("leg_timeout_s", 90.0, text)

        self.declare_parameter("tape_at_inspection", True, text)

        ### How far a reading may sit from the swarm's own figure before it is
        ### queried. Same meaning as campaign A's: the whole error budget.

        self.declare_parameter("tape_query_m", 0.25, text)

        ### Whether the legs of this mission bend around what is in the way.
        ###
        ### go_to drove straight lines and had nothing but the contact gate: it
        ### stopped rather than went around, which is the opposite of what the
        ### simulated swarm does. The gate is a last resort and belongs where it
        ### is, but a robot whose slot is behind a parked teammate should get
        ### there. The same law the formation phase already uses does it, so it
        ### is wired in here rather than written again.

        ### avoid_teammates is declared by FormationPilot, which owns the
        ### avoidance object now that the formation phase uses it too.

        ### Whether the swarm closes up one follower at a time when the mission
        ### starts. Off, and the reason is measured rather than assumed.
        ###
        ### The argument for it is good: converging onto the chain happens once,
        ### from wherever the robots are standing, the paths to the two slots
        ### can cross, and on 2026-10-31 two followers met while doing it. One
        ### at a time removes the crossing by construction.
        ###
        ### Replaying it offline says the opposite. Three starts at the
        ### vision_and_robotics dispatch point, n-gone, the node's own
        ### distances: both followers moving converged in all three, including
        ### one where each stood on the other's slot and one where they began
        ### 0.09 m of body air apart. One at a time stalled in all three.
        ###
        ### The reason is that yielding is mutual. heading_with_avoidance is
        ### given the robots that are not being driven as `stopped`, and a
        ### stopped robot is avoided with the distances of a scene object,
        ### because it will not move out of the way. That is the honest reading
        ### and it is what makes sequential release worse: the one follower that
        ### is moving gets pinned between the parked leader and the parked
        ### follower, with no room to pass either, while two moving followers
        ### each give way and both get through.
        ###
        ### What made 2026-10-31 unsafe was found elsewhere: the avoidance law
        ### measured a disc of 0.280 m where the contact gate measured the real
        ### rectangle, up to 0.425 m in the diagonal, so the law was steering
        ### robots into paths the gate had to refuse. The two agree now.
        ###
        ### The phase is kept and switchable, because a station tight enough
        ### that two movers cannot both fit would want it.

        self.declare_parameter("close_up_one_at_a_time", False, text)

        ### How a robot gets out of the contact margin when it starts inside it.
        ###
        ### The speed is deliberately a crawl: this is a robot moving with a
        ### teammate within 0.14 m of its body, and the only thing it has to
        ### achieve is a few centimetres. The hold distance is what counts as
        ### "it is already where it was sent", in which case it stops instead,
        ### because then the station's geometry is the thing to fix and backing
        ### away from its own point would only oscillate.

        ### The leader's own speed ceiling, separate from max_linear.
        ###
        ### The leader was driven with max_linear, the SAME parameter the
        ### followers are capped by, and with gain_linear at 0.8 it saturated
        ### there: 0.25 m/s, exactly the ceiling of the robots meant to keep up
        ### with it. A follower whose ceiling equals the leader's speed cannot
        ### close a gap, only match it, and in practice it is always slower --
        ### its speed is cut by cos(heading_error), by the avoidance law bending
        ### that heading, by the quarter-speed rule below the spacing and by the
        ### creep rule in a tight passage. So the column can only ever lose
        ### ground. On 2026-11-03 the leader-to-LABROVIS separation grew
        ### monotonically from 1.026 m to 2.023 m, past the 1.562 m cap, and the
        ### leader spent 1078 of 1193 cycles held for a follower it had itself
        ### outrun.
        ###
        ### Lowering max_linear instead would lower the FOLLOWERS' ceiling too
        ### and leave the closing margin at zero, which is the trap in reaching
        ### for the one number that was already there.

        self.declare_parameter("leader_speed_ms", 0.10, text)

        self.declare_parameter("escape_speed_ms", 0.05, text)
        self.declare_parameter("escape_hold_m", 0.30, text)

        ### How far one leg may back out in total before the mission gives up
        ### on it.
        ###
        ### Backing out has to be bounded, because the avoidance law and the
        ### gate can want opposite things. Offline a follower sent around the
        ### parked leader was steered south by the law, found the other parked
        ### follower there, backed north out of the margin, was steered south
        ### again, and shuffled on that boundary for the whole leg. Capping the
        ### distance turns that limit cycle into one clear stop: it is enough to
        ### climb out of a start that overlaps, and not enough to shuffle.
        ###
        ### What it reveals is real and not fixable here. Going around a parked
        ### robot in a room is a route, and this node drives straight lines at
        ### points. Section 6.3 of the protocol owns it.

        self.declare_parameter("escape_limit_m", 0.25, text)

        ### How much closer to its goal a robot has to get before its backing
        ### out allowance is given back.

        self.declare_parameter("escape_progress_m", 0.10, text)

        ### Breaking the deadlock. Spending the allowance above used to end the
        ### leg: the robot published a zero and stood there until the timeout.
        ### On 2026-11-12, tour 21, LABROVIS held one pose at laboratorio_3 for
        ### 100 s with 0.9 m of free floor beside it, because back_out only
        ### reverses along the body axis and nothing in it ever looks sideways.
        ###
        ### escape_clear_m is the body air at which the robot is far enough
        ### from its neighbour to turn without sweeping its corners into it, so
        ### reversing continues, uncharged, until it has that much.
        ###
        ### escape_sidestep_m is how far the recovery may go to get round.
        ### 0.80 m was tried first and was not enough: replayed against the
        ### tour 21 deadlock it found nothing, because from there the open
        ### ground starts 1.2 m away. At 1.20 m it finds a spot 1.20 m south
        ### from which the line back to the point passes the robot in the way
        ### at 1.26 m instead of 0.78 m.
        ###
        ### escape_tries is how many times it may do this on one point before
        ### giving up for real. Set escape_tries to 0 for the old behaviour.

        self.declare_parameter("escape_clear_m", 0.30, text)
        self.declare_parameter("escape_sidestep_m", 1.20, text)
        self.declare_parameter("escape_tries", 2, text)

        ### The planned routes between stations, from plan_routes.py.
        ###
        ### Without this the mission does one station and stops, which is what
        ### it did until now: go_to drives at a point, and every straight line
        ### between a regroup pose and the next dispatch pose has between 2.5 m
        ### and 7.6 m of itself inside a wall. With it the leader drives the
        ### planned waypoints and the swarm travels the building on its own.

        self.declare_parameter("routes_yaml", "", text)

        ### Lets the tour be entered at a room that is not the one it is
        ### planned to start from, for picking a cycle up where it was left.
        ###
        ### Off by default, and that is the point. The check it unlocks exists
        ### to catch a lab passed by mistake, which would run the tour from the
        ### middle while the operator waited for the beginning. Resuming on
        ### purpose is a different thing, and saying so explicitly is what
        ### separates the two. The run announces which leg it picked, because
        ### a room the tour enters twice leaves a real choice to be checked.

        self.declare_parameter("resume_mid_tour", False, text)

        ### How many times round the tour before the mission stops itself.
        ###
        ### One by default. The cycle used to repeat for ever, which meant a
        ### finished experiment went on driving robots with nobody watching:
        ### tour_21 closed its cycle, started a second, and was still going
        ### when it failed in a room the operator was no longer standing in.
        ###
        ### It stops the moment the leader reaches the dispatch point of the
        ### room the tour started from, and before inspecting it again. That
        ### point is chosen on purpose: the station there was already done at
        ### the beginning, and leaving the leader standing on the spot the
        ### next run starts from means relaunching costs nothing.
        ###
        ### 0 restores the old behaviour and never stops on its own.

        self.declare_parameter("laps", 1, text)

        ### How far ahead on the route the leader steers for.
        ###
        ### Pure pursuit rather than a point at a time: aiming at each waypoint
        ### in turn makes the leader stop and swing at every one of the forty to
        ### fifty of them, and a chain of three behind it cannot follow that.
        ### Larger cuts corners, smaller wanders.
        ###
        ### It is not one number, because the legs are not one kind of place. A
        ### fixed 0.60 m was tried first and it cut the corners: the routes are
        ### planned to keep 0.40 m and the leader drove them at 0.18 m to
        ### 0.32 m, under its own 0.28 m half width, because a lookahead longer
        ### than the turn simply crosses it. So the distance is scaled by how
        ### much room there is: short where the route pinches, long on the open
        ### runs where a short one would make the leader wag.

        self.declare_parameter("lookahead_m", 0.60, text)
        self.declare_parameter("lookahead_least_m", 0.25, text)
        self.declare_parameter("lookahead_per_clearance", 0.7, text)

        ### Close enough to the end of a leg to call it arrived. The dispatch
        ### circle is 0.60 m, so this has to be inside it.

        self.declare_parameter("route_arrive_m", 0.35, text)

        ### How far a follower may fall behind its slot before the leader waits.
        ###
        ### A leader that runs at its own pace stretches the chain, and a chain
        ### stretched through a doorway is how a follower ends up planning a
        ### straight line through the wall it has not reached yet.
        ###
        ### This one number governs the column twice over: directly, against
        ### the distance from a follower to its slot, and through the cap in
        ### falling_behind, which is the chain's length plus this. They are the
        ### same idea said against two references, and keeping them one number
        ### is deliberate. A separate, tighter cap was proposed on 2026-11-02;
        ### it would have become the binding rule and left this one dead, which
        ### is how two reasonable rules end up fighting.
        ###
        ### Tightened from 0.90 m on 2026-11-02 to pull the column in. It
        ### cannot go below formed_tolerance_m, 0.40 m: a swarm the mission has
        ### just called formed would otherwise be called behind in the same
        ### breath, which is that same fight in miniature. So 0.40 m is the
        ### floor and this sits on it.

        self.declare_parameter("chain_patience_m", 0.40, text)

        ### The order the followers are placed in, one at a time.
        ###
        ### "station" takes the station's own order: the leader, then
        ### follower_1, then follower_2, at every station and in every
        ### formation. Asked for on 2026-11-05, and the reason is sound: a
        ### sequence that is the same everywhere is one that can be watched,
        ### and an order that changes with the formation cannot be checked
        ### against anything.
        ###
        ### "outermost_first" sends the robot whose slot lies furthest out
        ### first. It is the safer of the two in a line and filling_order
        ### carries the run that proves it. Change to this if a follower
        ### starts holding a body length short of the robot already placed.

        self.declare_parameter("regroup_order", "station", text)

        ### Whether the dispatch waits for the followers to be in formation
        ### before it starts, or begins the moment the leader is on the point.
        ###
        ### False since 2026-11-05, asked for after a station where the wait
        ### never ended. The wait was not arbitrary: a follower still in a
        ### doorway has a straight line to its inspection point that goes
        ### through a wall, and these drives steer around teammates but not
        ### around walls. But not_yet_formed also calls a follower unformed
        ### when its link is TIGHTER than the law's bend distance, so a pair
        ### that has closed up too much reports forever and nothing dispatches.
        ### A gate that cannot clear is worse than no gate: the swarm went
        ### nowhere at all.
        ###
        ### What replaces it is a check of the hazard itself rather than of
        ### formation: before dispatching, each robot's straight line to its
        ### point is walked against the map and a crossing is said out loud.
        ### It warns, it does not hold, because only the operator can judge
        ### whether to let it run.

        self.declare_parameter("dispatch_waits_for_swarm", False, text)

        ### Whether the formation follows the route's own direction.
        ###
        ### What a corridor costs a formation is not its size but its ALIGNMENT.
        ### The chain is 2.324 m long and the slots lie on the map axes, so what
        ### a corridor has to hold is the chain's extent ACROSS the direction of
        ### travel, and that depends on which way the swarm is going:
        ###
        ###     formation   going north   going east   diagonally
        ###     Line_y         0.28 m       2.60 m       1.92 m
        ###     Line_x         2.60 m       0.28 m       1.92 m
        ###     n-gone         2.60 m       1.44 m       1.92 m
        ###
        ### These legs pinch to 0.40 m, so a chain aligned with the way it is
        ### going fits and one across it does not, by a factor of nine. And no
        ### single formation covers a whole leg: they run 69 to 84 per cent
        ### north to south and 8 to 14 per cent east to west, so the formation
        ### has to turn with the route.
        ###
        ### The selector cannot answer this. It reads the free space around the
        ### leader, which is the right question in a room and says nothing about
        ### which way the swarm is about to go. So while a leg is being driven,
        ### the formation is the one lying along the route here, and the
        ### selector's answer is logged instead of obeyed.

        self.declare_parameter("hold_route_formation", True, text)

        ### How long the swarm is held closed up on a station's dispatch point
        ### before the robots are sent to their inspection points.
        ###
        ### Without it n-gone can never be reached anywhere on this tour. The
        ### selector asks for it at the vision and robotics dispatch pose, and
        ### it fits there in all four chain orientations with 0.74 m in the
        ### tightest slot. The one phase that would obey it is this one, since
        ### the veto below only covers route and reform. But on 2026-11-12, in
        ### tour 21, that phase lasted 0.06 s at every station: the leg ends on
        ### the dispatch point, the swarm is still in the Line_y it travelled
        ### in, not_yet_formed finds nobody out of place and the mission goes
        ### straight to dispatching. update_formation needs more than one cycle
        ### -- confirmations, and up to relax_wait_s = 20 s when the followers
        ### do not confirm n-gone themselves -- so the switch never began. The
        ### run recorded Line_y 62.2 %, Line_x 32.5 %, n-gone 0.0 %, with the
        ### selector asking for n-gone 33 times.
        ###
        ### 30 s clears the 20 s wait and leaves room to drive the slots. Set
        ### it to 0.0 for the old behaviour.

        self.declare_parameter("formation_dwell_s", 30.0, text)

        get = lambda name: self.get_parameter(name).value

        self.dispatch_tolerance = float(get("dispatch_tolerance_m"))
        self.formed_tolerance = float(get("formed_tolerance_m"))
        self.arrive_tolerance = float(get("arrive_tolerance_m"))
        self.arrive_release = max(float(get("arrive_release_m")),
                                  self.arrive_tolerance)

        ### Which robot has arrived where. Keyed by the point itself, so
        ### a new target clears it without anything having to remember to.

        self.settled = {}
        self.heading_tolerance = float(get("heading_tolerance_rad"))
        self.lose_robot = str(get("lose_robot")).strip()
        self.lose_at = str(get("lose_at")).strip()
        self.lost_after = float(get("lost_after_s"))

        self.join_robot = str(get("join_robot")).strip()
        self.join_at = str(get("join_at")).strip()
        self.join_radius = float(get("join_radius_m"))
        self.join_slot = float(get("join_slot_m"))

        ### The covariance of the robot waiting to join, from its own watch
        ### below. None until AMCL has published one for it.

        self.join_sigma = None
        self.join_watch = None

        ### When each standing refusal was last written, by reason, and how
        ### long one is kept quiet for. See say_join.

        self.join_said = {}
        self.join_say_every = 10.0
        self.leg_timeout = float(get("leg_timeout_s"))
        self.regroup_order = str(get("regroup_order"))
        self.laps = int(get("laps"))

        ### Legs finished so far, which is how the lap is counted: the
        ### tour returns to where it began by construction, so the count
        ### says the cycle is closed without comparing room names.

        self.legs_driven = 0
        self.dispatch_waits = bool(get("dispatch_waits_for_swarm"))
        self.tape_at_inspection = bool(get("tape_at_inspection"))
        self.tape_query = float(get("tape_query_m"))
        self.close_up_singly = bool(get("close_up_one_at_a_time"))
        self.leader_speed = abs(float(get("leader_speed_ms")))
        self.escape_speed = abs(float(get("escape_speed_ms")))
        self.escape_hold = float(get("escape_hold_m"))
        self.escape_limit = float(get("escape_limit_m"))
        self.escape_progress_m = float(get("escape_progress_m"))
        self.escape_clear = float(get("escape_clear_m"))
        self.escape_sidestep = float(get("escape_sidestep_m"))
        self.escape_tries = int(get("escape_tries"))
        self.lookahead = float(get("lookahead_m"))
        self.lookahead_least = float(get("lookahead_least_m"))
        self.lookahead_per_clearance = float(get("lookahead_per_clearance"))
        self.route_arrive = float(get("route_arrive_m"))
        self.chain_patience = float(get("chain_patience_m"))
        self.hold_route_formation = bool(get("hold_route_formation"))
        self.formation_dwell = float(get("formation_dwell_s"))

        ### ---------------------------------------------------- the tour

        ### These three come first because load_tour checks the tour against
        ### the room the swarm is starting in, and a check needs the thing it
        ### checks against to exist. They were below it until 2026-11-01, when
        ### the node died on its own guard.

        self.stations_path = str(get("stations_yaml"))
        self.station_name = str(get("station"))
        self.lab_now = str(get("lab"))

        self.tour = self.load_tour(str(get("routes_yaml")))
        self.tour_leg = None
        self.route = None
        self.route_at = 0
        self.route_formation = None

        ### Metres backed out so far, per robot, since it last made progress,
        ### and the closest it has been to its goal in this leg. enter() clears
        ### both, and so does arriving.

        self.backed_out = {}
        self.best_to_go = {}
        self.detour = {}
        self.detours_used = {}
        self.straight = {}
        self.said = {}



        ### stations_path, station_name and lab_now were read with the tour,
        ### further up, because its check needs them. A tour reloads a station
        ### mid-run, which is what they are kept for.

        self.station = self.load_station(self.stations_path, self.lab_now,
                                         self.station_name)

        ### Kept so a station that raises the localisation limit for its own
        ### geometry can hand the asked-for one back on the way out.

        self.max_sigma_asked = self.max_sigma
        self.apply_station_limits()

        self.route_timeout = 240.0   ### until take_leg sizes it for real

        ### The leader has never been commanded by this family of nodes, so it
        ### has no publisher. It gets one here, and with it the same duty of
        ### care as the followers.

        self.leader_command = self.create_publisher(
            Twist, "/%s/cmd_vel" % self.leader_name, 10)

        ### Latched, so anything that subscribes later is told the current
        ### phase immediately instead of waiting for the next change.

        latched = QoSProfile(depth=1)
        latched.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        latched.reliability = QoSReliabilityPolicy.RELIABLE

        self.phase_view = self.create_publisher(
            String, "/inspection_mission/phase", latched)

        ### The robot waiting to join, watched before it is in the swarm.
        ###
        ### Admission is refused to a robot whose localisation is no better
        ### than the station would accept from a robot already in the chain,
        ### and that number comes from amcl_pose, which nothing in this node
        ### subscribes to for a robot outside the crew. So the reserve gets a
        ### watch of its own until it is admitted, at which point the crew
        ### record carries one and this is torn down.
        ###
        ### Transient local for the reason the followers' is: a robot that
        ### has been parked since before the run began has not moved, its
        ### filter has not updated, and the covariance AMCL last published is
        ### the only one that will arrive until it does move.

        if self.join_robot:
            reserve = QoSProfile(depth=1)
            reserve.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
            reserve.reliability = QoSReliabilityPolicy.RELIABLE

            self.join_watch = self.create_subscription(
                PoseWithCovarianceStamped,
                "/%s/amcl_pose" % self.join_robot, self.on_reserve, reserve)

        self.phase = "close_up" if self.close_up_singly else "formation"
        self.phase_started = time.time()

        ### Set once the station is finished, so the swarm can be driven away
        ### in formation without the mission offering to dispatch all over
        ### again at the point it has just left.

        self.station_done = False
        self.leg = 0
        self.inspect_from = None

        ### A station is normally one pass: every robot is sent to its own
        ### point, then the swarm holds. When a robot is gone its point has
        ### nobody registered against it, and covering it takes a second pass
        ### by a survivor AFTER the first inspection window rather than
        ### alongside it, so that each point still gets its own hold and its
        ### own tape reading. extra_plan carries that second pass and
        ### covered_here remembers what this station has already had, which is
        ### what next_point_to_cover reads to decide whether anything is owed.

        self.extra_plan = None
        self.covered_here = set()

        ### Which robots have been declared lost, and since when each one
        ### stopped having a pose. The mission writes the loss once and then
        ### lets the watch find it, so these are the only two pieces of state
        ### the failure needs.

        self.lost = []
        self.blind_since = {}
        self.last_seen = {}

        ### Whose inspection points a robot answers for, when that is not its
        ### own. A point belongs to the robot it was surveyed with, and that is
        ### the right rule while the swarm is whole, but it is the wrong rule
        ### after a leader is replaced: the station's order and its geometry
        ### were laid out around the robot at the head going to the head's
        ### point first, and a new leader that keeps its old point leaves the
        ### leader's point to be picked up at the end by the robot behind it.
        ###
        ### On 2026-11-14 that is what it cost at laboratorio_3. CIC took over
        ### and drove to middle_west, its own point, which sits 0.159 m off the
        ### straight line from the dispatch point to south_centre, where
        ### LABROVIS was going next. Two of these bodies touch at 0.850 m, and
        ### south_centre is the one point in the building that asks for the
        ### avoidance to be switched off, so LABROVIS drove at it with nothing
        ### to stop it and the two nearly met. With the leader's point taken by
        ### the leader, middle_west stands empty and that line is clear.
        ###
        ### Empty between runs, so a swarm that never loses its head reads
        ### exactly as it did before.

        self.answers_for = {}

        ### When step() last ran. The watch measures blindness against the
        ### wall clock, and the wall clock keeps running while the control
        ### loop does not: every operator prompt in this node is a blocking
        ### read, and nothing is serviced during it, so the newest transform
        ### in the buffer ages past pose_timeout_s and EVERY pose reads as
        ### missing. On 2026-11-14 the tape prompt at the automation station
        ### took 5.3 s to answer and the first cycle after it declared CIC and
        ### LEIA lost 0.14 s apart, on a stall rather than on a failure: the
        ### swarm went from three robots to one, LABROVIS was promoted to the
        ### head of nobody, and there was no one left to regroup with. See
        ### watch_for_loss.

        self.stepped_at = None
        self.stepped_at_before = None
        self.announced = False
        self.waiting_said = False
        self.mission_rows = []

        ### False until the operator has released the swarm at the first
        ### station. Named apart from the parent's `started`, which is the
        ### run's start TIMESTAMP: assigning a bool to that one turns every
        ### logged t into Unix epoch seconds. It belongs to the RUN and not
        ### to the station, so nothing
        ### that resets per-station state may touch it: clearing it would ask
        ### for the keypress again and put the leader back under teleoperation
        ### halfway round the tour.

        self.released = False

        ### This node runs the loop, so it counts the cycles: FormationPilot
        ### would otherwise count again when a phase calls its step.

        self.cycle_owned = True

        ### The NAME of the point each robot is driving to. go_to is given
        ### coordinates, and a row with only coordinates has to be matched back
        ### against the station file to say which point it was. That matching
        ### breaks the moment a point moves, and two of them moved on
        ### 2026-11-06: tour_19 and tour_21 would now resolve to different
        ### names against the same file. The metric that wants the arrival
        ### distance reported per point needs the name as it was at the time.

        self.going_to = {}

        self.get_logger().info(
            "Mission: station %s of %s, %d points, %.0f s of inspection once the "
            "last robot is in place."
            % (str(get("station")), str(get("lab")),
               len(self.station["points"]), self.station["inspect_seconds"]))

        for who, point in self.plan_of_the_station():
            self.get_logger().info("   %-9s -> %-14s (%.2f, %.2f) facing %.0f deg"
                                   % (who, point["name"], point["x"], point["y"],
                                      math.degrees(point["yaw"])))

        ### Said out loud because it is a choice and not a constant, and
        ### because the failure it can bring back is one an operator watching
        ### the swarm could mistake for a stuck robot.

        if self.regroup_order == "outermost_first":
            self.get_logger().info(
                "Followers are placed outermost slot first, so the order "
                "changes with the formation. Nobody has to pass anybody.")
        else:
            self.get_logger().info(
                "Followers are placed in the station's order every time: %s. "
                "In a line the near slot is filled first, so the robot behind "
                "has to reach a slot on the far side of it: watch for one "
                "holding a body length short. -p regroup_order:=outermost_first "
                "reverses it." % ", ".join(self.follower_names))

    # ------------------------------------------------------------- the station

    def load_tour(self, path):
        """
        The planned legs between stations, or None when none was given.

        Arguments:

            path (String) = the file plan_routes.py wrote

        Return:

            (Dict) or None = the tour
        """
        if not path:
            self.get_logger().info(
                "No routes_yaml: this runs one station and stops there.")
            return None

        if not os.path.isfile(path):
            raise SystemExit("routes_yaml %s does not exist." % path)

        with open(path) as handle:
            tour = yaml.safe_load(handle)

        if not tour or not tour.get("legs"):
            raise SystemExit("%s holds no legs." % path)

        ### Set before the checks below, not after this returns: they call
        ### leg_leaving, which reads it. Returning it as well keeps the caller
        ### reading the way it does for everything else.

        self.tour = tour

        self.get_logger().info(
            "Tour: %d legs, %.1f m per cycle, planned with %s."
            % (len(tour["legs"]), tour.get("cycle_length_m", 0.0),
               tour.get("planner", "an unnamed planner")))

        for leg in tour["legs"]:
            self.get_logger().info(
                "   %d  %-22s -> %-22s  %5.1f m, fits %s"
                % (leg["leg"], leg["from"]["lab"], leg["to"]["lab"],
                   leg["length_m"],
                   ", ".join(leg.get("formations_that_fit", [])) or "nothing"))

        ### A cycle has no start of its own, so the room the swarm is set down
        ### in is the one that decides where it begins. Starting anywhere else
        ### is not a small mistake: leg_leaving would hand the swarm whichever
        ### leg happens to leave that room, and the tour would run from the
        ### middle with the operator expecting it to run from the beginning.

        begins = tour.get("starts_at")

        if begins and begins != self.lab_now:
            if not bool(self.get_parameter("resume_mid_tour").value):
                raise SystemExit(
                    "This tour starts at %s and lab is %s. The swarm is always "
                    "set down in %s, so either drive it there, or pass "
                    "-p lab:=%s, or say -p resume_mid_tour:=true if you mean "
                    "to pick the cycle up from here."
                    % (begins, self.lab_now, begins, begins))

            self.get_logger().warn(
                "Resuming mid-tour: this cycle is planned from %s and the "
                "swarm is in %s. Check the leg named below is the one meant: "
                "a room the tour enters twice leaves a choice."
                % (begins, self.lab_now))

        first = self.leg_leaving(self.lab_now)

        if first is None:
            raise SystemExit(
                "No leg of the tour leaves %s, so the swarm would inspect it "
                "and stop. Check lab against the legs above." % self.lab_now)

        self.get_logger().info(
            "Starting at %s. It will leave on leg %d, and the cycle repeats "
            "from there." % (self.lab_now, tour["legs"][first]["leg"]))

        return tour

    def leg_leaving(self, lab, after=None):
        """
        Which leg of the tour leaves this laboratory.

        A tour may enter one place twice, as this one does with laboratorio_3,
        so the leg is found by position and not by name: the first time by the
        name it leaves from, and after that by the index of the one that just
        finished. Looking it up by name alone would send the swarm round the
        same two legs for ever.

        Arguments:

            lab   (String)  = where the swarm is now
            after (Integer) = index of the leg just finished, or None

        Return:

            (Integer) or None = index into tour["legs"]
        """
        if self.tour is None:
            return None

        legs = self.tour["legs"]

        if after is not None:
            nxt = (after + 1) % len(legs)
            if legs[nxt]["from"]["lab"] == lab:
                return nxt

        for index, leg in enumerate(legs):
            if leg["from"]["lab"] == lab:
                return index

        return None

    def load_station(self, path, lab, name):
        """
        The station this mission runs, read from the recorded points.

        Arguments:

            path (String) = the yaml of measured stations
            lab  (String) = which building
            name (String) = which station of it

        Return:

            (Dict) = that station
        """
        if not path or not os.path.isfile(path):
            raise SystemExit("Pass -p stations_yaml:= the recorded points.")

        with open(path, encoding="utf-8") as handle:
            everything = yaml.safe_load(handle)

        if lab not in everything:
            raise SystemExit("%s holds no lab called %s." % (path, lab))

        for station in everything[lab]["stations"]:
            if station["name"] == name:
                return station

        raise SystemExit("%s has no station called %s in %s." % (path, name, lab))

    def apply_station_limits(self):
        """
        The localisation limit this station works under.

        Most stations use the one the parameter asked for. A station whose
        geometry leaves an axis unobservable says so in its own entry, because
        the limit belongs to the room and not to the run, and it is handed back
        the moment the swarm leaves for somewhere that can be seen properly.

        The warning is deliberate and loud: while a raised limit applies, a
        genuine failure of the across-corridor estimate passes unnoticed too,
        since the gate reads the worse of the two axes and cannot tell which
        one grew.
        """
        asked = getattr(self, "max_sigma_asked", self.max_sigma)
        local = self.station.get("max_sigma_m")

        self.max_sigma = float(local) if local is not None else asked

        if local is not None:
            self.get_logger().warn(
                "%s raises the localisation limit to %.2f m, from %.2f, "
                "because one of its axes cannot be seen. While this applies "
                "the across-corridor estimate is not checked any tighter."
                % (self.lab_now, self.max_sigma, asked))

    def inspects_as(self, who):
        """
        The robot whose inspection points `who` is responsible for.

        Itself, for every robot in a swarm that still has the head it started
        with. A robot promoted to leader answers for the leader it replaced
        instead, and stops answering for its own points, which are then owed
        and covered in a second pass like any other orphan. See answers_for.

        Arguments:

            who (String) = robot namespace

        Return:

            (String) = the namespace whose points it takes
        """
        return self.answers_for.get(who, who)

    def point_owners(self):
        """The set of surveyed owners the swarm currently answers for."""
        return set(self.inspects_as(name)
                   for name in [self.leader_name] + self.follower_names)

    def plan_of_the_station(self):
        """
        Who goes where, in the order the station sends them.

        The point each robot takes is the one it was recorded with, which is the
        assignment the operator made by driving them there. The order comes from
        the station: the leader first, then the chain outwards.

        Read through inspects_as, so that a robot promoted to the head of the
        chain is sent to the head's point and not to the one it was surveyed
        with. That is both the order the station was laid out in and the only
        arrangement that keeps the paths between these three points clear of
        each other.

        Return:

            (List Tuple) = (robot name, point) in the order they are sent
        """
        order = self.station.get("order", ["leader", "follower_1", "follower_2"])

        ### The chain numbers the leader last and the robot behind it highest,
        ### so "follower_1" is the one next to the leader.

        by_place = {"leader": self.leader_name}
        for index, name in enumerate(self.follower_names):
            by_place["follower_%d" % (index + 1)] = name

        points = {p.get("recorded_with"): p for p in self.station["points"]}
        owners = self.point_owners()
        spare = [p for p in self.station["points"]
                 if p.get("recorded_with") not in owners]

        plan = []
        for place in order:
            who = by_place.get(place)
            if who is None:
                continue
            point = (points.get(self.inspects_as(who))
                     or (spare.pop(0) if spare else None))
            if point is None:
                raise SystemExit("No inspection point for %s." % who)
            plan.append((who, point))

        return plan

    # ------------------------------------------------------------ one robot

    def publisher_of(self, who):
        """The command publisher of one robot, leader included."""
        if who == self.leader_name:
            return self.leader_command
        for member in self.crew:
            if member["name"] == who:
                return member["command"]
        return None

    def nearest_teammate(self, who, pose):
        """
        Centre-to-centre distance to the closest other robot, leader included.

        room_around answers the same question in body air, which is what the
        contact gate needs. The avoidance law is written in centre-to-centre
        terms, so deciding whether the law has anything to say takes the
        distance in the units the law itself uses.

        Arguments:

            who  (String) = the robot being driven
            pose (Tuple)  = its x, y, yaw

        Return:

            (Float) = metres between centres, or a large number when alone
        """
        least = 99.0

        for _, there in self.bodies_other_than(who):
            least = min(least, math.hypot(there[0] - pose[0],
                                          there[1] - pose[1]))

        return least

    def bodies_other_than(self, who):
        """
        Every other robot that occupies floor, with where it is.

        A robot that has failed is still a body. It keeps its place in the
        room, it cannot be asked to move, and driving into it costs the same
        as driving into a wall, so it is listed here at the pose it was last
        seen at rather than dropped the moment the swarm stopped believing it.
        That is the whole of the ghost: a frozen pose in the clearance checks.

        Arguments:

            who (String) = the robot being driven, which is left out

        Return:

            (List Tuple) = (name, pose) for each other body
        """
        bodies = []

        for other in [self.leader_name] + self.follower_names:
            if other == who:
                continue

            there = self.pose_from_tf(other)

            if there is not None:
                bodies.append((other, there))

        for name, there in self.ghosts.items():
            if name != who and there is not None:
                bodies.append((name, there))

        return bodies

    def room_around(self, who, pose):
        """
        The least air between this robot and any other, in metres.

        Only one robot moves at a time in these phases, so this cannot deadlock:
        the one that is driving is the only one that can be asked to stop, and
        the ones standing still are not going to close the gap themselves.

        Arguments:

            who  (String) = the robot being driven
            pose (Tuple)  = its x, y, yaw

        Return:

            (Float) = metres of clearance, or a large number when alone
        """
        least = 99.0

        for _, there in self.bodies_other_than(who):
            least = min(least, self.body_clearance(pose[0], pose[1], pose[2],
                                                   there[0], there[1], there[2]))
        return least

    def log_leg(self, who, pose, target, reason, linear=0.0, angular=0.0):
        """
        One row of the account, from a phase go_to drives.

        drive() has always written a row per robot per cycle; go_to has written
        nothing. So the formation phase was legible and the dispatch, the
        inspection, the return, the reform and the regroup were a black box:
        the whole of a 90 s regroup that timed out on 2026-11-02 left not one
        line with a position in it. Twice that day the gap was filled with a
        guess instead of a measurement, which is worse than not knowing.

        Arguments:

            who     (String) = the robot being driven
            pose    (Tuple)  = its x, y, yaw
            target  (Tuple)  = where it is being sent, or None
            reason  (String) = what it is doing
            linear  (Float)  = commanded speed
            angular (Float)  = commanded turn
        """
        if not self.log_path:
            return

        least = 9.9

        for other in [self.leader_name] + self.follower_names:
            if other == who:
                continue
            there = self.pose_from_tf(other)
            if there is None:
                continue
            least = min(least, math.hypot(there[0] - pose[0],
                                          there[1] - pose[1]))

        leader = self.leader_pose if self.leader_pose else (0.0, 0.0, 0.0)

        self.rows.append({
            "t": round(time.time() - self.started, 3),
            "cycle": self.cycle,
            "phase": self.phase,
            "formation": self.formation,
            "follower": who,
            "target_name": self.going_to.get(who, ""),
            "reason": reason,
            "leader_x": round(leader[0], 4),
            "leader_y": round(leader[1], 4),
            "leader_yaw": round(leader[2], 4),
            "follower_x": round(pose[0], 4),
            "follower_y": round(pose[1], 4),
            "follower_yaw": round(pose[2], 4),
            "target_x": round(target[0], 4) if target else "",
            "target_y": round(target[1], 4) if target else "",
            "separation_m": round(least, 4) if least < 9.9 else "",
            "v": round(linear, 4),
            "w": round(angular, 4),
        })

    def back_out(self, who, pose, publisher, room, to_go, goal):
        """
        What to do with a robot that is already inside the contact margin.

        The gate used to publish a zero here and say so. That is right when the
        robot has arrived and its point is simply too close to a neighbour, and
        wrong everywhere else: a robot inside the margin could not move at all,
        not even away, so whatever phase it was in could only time out. The
        close-up is where that bites, because the followers reach the leader
        trailing it and can easily be standing closer than the margin before
        anything has been commanded.

        So the gate stops closing in, not moving. Two cases, told apart by how
        far the robot still has to go:

            near its goal   it is where it was sent and the geometry of the
                            station is the problem, not the path. Stop, and let
                            the leg time out with the distances in the log,
                            which is what makes the configuration visible.

            far from it      something is in the way. Reverse straight out,
                            with no rotation at all, until there is margin
                            again and the ordinary law can take over.

        Backing out does not turn on purpose. Rotating at 0.10 m from a
        neighbour sweeps the corners of a 0.64 by 0.56 m body through 0.425 m,
        which is how a robot that is trying to get clear hits the thing it is
        getting clear of. Reversing along the body axis opens the gap without
        sweeping anything.

        Arguments:

            who       (String) = the robot being driven
            pose      (Tuple)  = its x, y, yaw
            publisher (Object)  = its cmd_vel
            room      (Float)  = body air it has now
            to_go     (Float)  = how far it still is from its goal
            goal      (Tuple)  = the x, y it is trying to reach, for sidestep

        Return:

            (String) = what it is doing, for the log
        """
        if to_go <= self.escape_hold:
            publisher.publish(Twist())
            return ("%.2f m of air to another robot, below %.2f, and %.2f m "
                    "from the goal: the point itself is too close"
                    % (room, self.body_margin, to_go))

        ### The allowance is against standing still, not against distance. A
        ### leg that genuinely gets somewhere may need to back out more than
        ### once, and resetting on progress lets it; a robot shuffling on the
        ### edge of the margin makes no progress and runs out.

        best = self.best_to_go.get(who)

        if best is None or to_go < best - self.escape_progress_m:
            self.best_to_go[who] = min(to_go, best if best is not None else to_go)
            self.backed_out[who] = 0.0

        spent = self.backed_out.get(who, 0.0)
        over = spent >= self.escape_limit

        ### Which way is out. The nearest teammate decides it, and only whether
        ### it is in front or behind: forward or back, never a turn.

        nearest, bearing = None, 0.0

        for other in [self.leader_name] + self.follower_names:
            if other == who:
                continue

            there = self.pose_from_tf(other)
            if there is None:
                continue

            air = self.body_clearance(pose[0], pose[1], pose[2],
                                      there[0], there[1], there[2])

            if nearest is None or air < nearest:
                nearest = air
                bearing = math.atan2(there[1] - pose[1], there[0] - pose[0])

        if nearest is None:
            publisher.publish(Twist())
            return "inside the margin with nobody to be inside it of"

        ### Out of allowance, and now far enough off the neighbour to turn
        ### without sweeping into it. Go round rather than stand still.

        if over and room >= self.escape_clear:
            tries = self.detours_used.get(who, 0)

            if tries >= self.escape_tries:
                publisher.publish(Twist())
                return ("%.2f m of air to another robot and %.2f m already "
                        "backed out: it cannot reach this point in a straight "
                        "line and has no route" % (room, spent))

            spot = self.sidestep(who, pose, bearing, goal)

            if spot is None:
                publisher.publish(Twist())
                return ("%.2f m of air to another robot and no open ground to "
                        "either side of it: it cannot get round" % room)

            self.detour[who] = spot
            self.detours_used[who] = tries + 1
            self.backed_out[who] = 0.0
            self.best_to_go.pop(who, None)
            publisher.publish(Twist())

            return ("%.2f m of air to another robot: going round by way of "
                    "(%.2f, %.2f), attempt %d of %d"
                    % (room, spot[0], spot[1], tries + 1, self.escape_tries))

        ahead = abs(wrap(bearing - pose[2])) < 0.5 * math.pi
        sense = -1.0 if ahead else 1.0

        ### And not into a wall. Reversing out of a neighbour and into the
        ### plaster is not an improvement, so the step is checked against the
        ### same grid the clearances come from.

        step = sense * self.escape_speed * 1.0
        ahead_x = pose[0] + step * math.cos(pose[2])
        ahead_y = pose[1] + step * math.sin(pose[2])

        if self.grid.clearance(ahead_x, ahead_y) < 0.5 * self.body_width:
            publisher.publish(Twist())
            return ("%.2f m of air to another robot and a wall %s: nowhere to "
                    "back out to" % (room, "behind" if ahead else "ahead"))

        twist = Twist()
        twist.linear.x = sense * self.escape_speed
        twist.angular.z = 0.0
        publisher.publish(twist)

        if over:
            ### The allowance is gone; this is the run-up to going round, and
            ### charging it again would only end the leg sooner.

            return ("%.2f m of air to another robot: backing %s at %.2f m/s "
                    "to the %.2f m it needs before it can turn"
                    % (room, "out" if ahead else "forward",
                       self.escape_speed, self.escape_clear))

        self.backed_out[who] = spent + self.escape_speed / self.rate_hz

        return ("%.2f m of air to another robot, below %.2f: backing %s at "
                "%.2f m/s, %.2f m of %.2f spent"
                % (room, self.body_margin, "out" if ahead else "forward",
                   self.escape_speed, self.backed_out[who], self.escape_limit))

    def sidestep(self, who, pose, bearing, target):
        """
        Somewhere to stand from which the straight line to the point works.

        back_out can only reverse, so a robot that has spent its allowance has
        been up and down one line and has learnt nothing about the room it is
        standing in. On 2026-11-12 that was the whole of the laboratorio_3
        failure: LABROVIS never went further west than x = 7.808 in 150 s with
        free floor out to x = 6.5, because nothing ever looked sideways.

        Picking a side is not enough either. The first version of this tried
        the two right angles to the robot in the way, and at that pose neither
        of them pointed at the open floor: it chose a spot from which the line
        to the point still passed the same teammate at 0.71 m, which is the
        squeeze it was escaping. So the whole circle is swept instead, and the
        candidates are scored by the thing that actually matters, which is how
        wide the straight line FROM there to the point would pass.

        A candidate has to be clear of the walls, reachable without scraping,
        and far enough from everybody that the contact gate will not shut again
        on arrival. Among those, the one whose onward line passes widest wins,
        and it has to beat the line the robot has now or there is no point
        going.

        Arguments:

            who     (String) = the robot being driven
            pose    (Tuple)  = its x, y, yaw
            bearing (Float)  = direction to the teammate in the way
            target  (Tuple)  = the point it is trying to reach

        Return:

            (Tuple or None) = x, y to go round by, or None if nowhere helps
        """
        need = 0.5 * self.body_width + 0.05
        keep = getattr(self, "teammate_bend", 1.05)
        others = []

        for other in [self.leader_name] + self.follower_names:
            if other == who:
                continue

            there = self.pose_from_tf(other)

            if there is not None:
                others.append((there[0], there[1]))

        if not others:
            return None

        def passes(frm):
            """How near the closest teammate the line from here to the point goes."""
            ux, uy = target[0] - frm[0], target[1] - frm[1]
            span = math.hypot(ux, uy)

            if span < 1e-6:
                return min(math.hypot(frm[0] - o[0], frm[1] - o[1]) for o in others)

            ux, uy = ux / span, uy / span
            worst = None

            for o in others:
                vx, vy = o[0] - frm[0], o[1] - frm[1]
                along = max(0.0, min(span, vx * ux + vy * uy))
                gap = math.hypot(vx - along * ux, vy - along * uy)

                if worst is None or gap < worst:
                    worst = gap

            return worst

        def along(frm):
            """The narrowest the walls come to the line from here to the point."""
            span = math.hypot(target[0] - frm[0], target[1] - frm[1])
            steps = max(2, int(span / 0.05))

            return min(self.grid.clearance(
                frm[0] + (i / float(steps)) * (target[0] - frm[0]),
                frm[1] + (i / float(steps)) * (target[1] - frm[1]))
                for i in range(steps + 1))

        ### What it has now, and what it would have to beat. The walls matter
        ### as much as the teammate: the first run of this chose a spot due
        ### west whose onward line to the point cut a corner clean through a
        ### wall, which is a worse answer than standing still. So a candidate
        ### has to widen the pass AND not make the walls narrower, and a point
        ### whose own approach is already tight, as south_centre is at 0.30 m,
        ### sets the bar rather than the body width alone.

        now = passes((pose[0], pose[1]))
        bar = min(along((pose[0], pose[1])), 0.5 * self.body_width)
        best, best_gap = None, now + 0.10

        for step in range(36):
            angle = wrap(step * math.pi / 18.0)

            ### Never towards the robot it is trying to get away from.

            if abs(wrap(angle - bearing)) < 0.9:
                continue

            for share in (1.0, 0.85, 0.7, 0.55):
                reach = share * self.escape_sidestep
                spot = (pose[0] + reach * math.cos(angle),
                        pose[1] + reach * math.sin(angle))

                if self.grid.clearance(spot[0], spot[1]) < need:
                    continue

                ### The way there as well as the place: a sidestep that clears
                ### at the far end and scrapes in the middle is no use.

                steps = max(2, int(reach / 0.05))
                clear = True

                for i in range(1, steps + 1):
                    part = (i / float(steps)) * reach

                    if self.grid.clearance(
                            pose[0] + part * math.cos(angle),
                            pose[1] + part * math.sin(angle)) < need:
                        clear = False
                        break

                if not clear:
                    continue

                ### Not so near anybody that the gate shuts again on arrival.

                if min(math.hypot(spot[0] - o[0], spot[1] - o[1])
                       for o in others) < keep:
                    continue

                gap = passes(spot)

                if gap > best_gap and along(spot) >= bar:
                    best, best_gap = spot, gap

                break

        return best

    def bend_around_robot(self, who, pose, target):
        """
        The heading the law gives for a robot named rather than a crew record.

        FormationPilot.bend_around takes a crew member and is what the
        formation phase uses. This one takes a name and a pose because go_to
        also drives the LEADER, which has no crew record. They were both called
        bend_around until 2026-11-01, when the subclass's quietly shadowed the
        parent's and the formation phase called it with the wrong arguments.

        The swarm goes in the controller's own order, leader last, which is what
        `chain` already counts in. Every robot but the one being driven goes in
        `stopped`: in these phases they really are held, so they will not move
        out of the way and are avoided with the distances of a scene object
        rather than a teammate's. That is the difference from the formation
        phase, where everyone is moving and gives way to everyone else.

        Arguments:

            who    (String) = the robot being driven
            pose   (Tuple)  = its x, y, yaw
            target (Tuple)  = the point it is driving to

        Return:

            (Float, Float) = heading to follow, fraction of the speed to keep
        """
        index = self.chain_index(who)

        if index is None:
            return math.atan2(target[1] - pose[1], target[0] - pose[0]), 1.0

        positions = [[0.0, 0.0] for _ in range(self.robots)]
        placed = [False] * self.robots

        for other in self.crew:
            if other["pose"] is not None:
                positions[other["chain"]] = [other["pose"][0], other["pose"][1]]
                placed[other["chain"]] = True

        if self.leader_pose is not None:
            positions[self.robots - 1] = [self.leader_pose[0],
                                          self.leader_pose[1]]
            placed[self.robots - 1] = True

        positions[index] = [pose[0], pose[1]]
        placed[index] = True

        ### A robot whose pose is missing must not be passed in at the origin:
        ### the law would read a teammate standing at (0, 0) of the map and bend
        ### away from a place nobody is. It is dropped from the obstacles
        ### instead, which is what the contact gate is for.

        stopped = [i for i in range(self.robots)
                   if i != index and placed[i]]

        for i in range(self.robots):
            if not placed[i]:
                positions[i] = [pose[0], pose[1]]

        return self.eva.heading_with_avoidance(
            index, positions, [target[0], target[1]], [],
            heading_current=pose[2], goals_robots=None,
            in_formation=True, stopped=stopped)

    def chain_index(self, who):
        """
        Where a robot sits in the controller's chain, leader last.

        Return:

            (Integer) or None = the index, or None when the name is unknown
        """
        if who == self.leader_name:
            return self.robots - 1

        for member in self.crew:
            if member["name"] == who:
                return member["chain"]

        return None

    def go_to(self, who, x, y, yaw):
        """
        Drive one robot to a point, then turn it to a heading.

        The same law the formation uses: the heading error turns, and the
        distance drives, with no forward motion until the robot is roughly
        facing where it is going.

        Arguments:

            who     (String) = robot namespace
            x, y    (Float)  = where to go
            yaw     (Float)  = how to end up facing

        Return:

            (Bool, String) = whether it is there, and what it is doing
        """
        publisher = self.publisher_of(who)
        pose = self.pose_from_tf(who)

        if pose is None:
            publisher.publish(Twist())
            return False, "no fresh pose for %s" % who

        if self.leader_sigma is not None:
            worst = max([self.leader_sigma]
                        + [m["sigma"] for m in self.crew if m["sigma"] is not None])
            if worst > self.max_sigma:
                publisher.publish(Twist())
                why = "localisation too uncertain, sigma %.2f m" % worst
                self.log_leg(who, pose, (x, y), why)
                return False, why

        ### Driven straight at the point, by that point's own request: no
        ### bend, no gate, no way round. See plan_of_the_station.

        straight = self.straight.get(who, False)

        ### A way round, set by the escape when backing out alone could not
        ### free it. It is driven first and dropped on arrival, so the ordinary
        ### approach resumes from a place the straight line works from.

        spot = None if straight else self.detour.get(who)

        if spot is not None:
            if math.hypot(spot[0] - pose[0],
                          spot[1] - pose[1]) <= self.arrive_tolerance:
                self.detour.pop(who, None)
                self.backed_out.pop(who, None)
                self.best_to_go.pop(who, None)
                spot = None

        if spot is not None:
            x, y = spot[0], spot[1]

        room = self.room_around(who, pose)

        if room < self.body_margin and not straight:
            why = self.back_out(who, pose, publisher, room,
                                math.hypot(x - pose[0], y - pose[1]), (x, y))
            self.log_leg(who, pose, (x, y), why)
            return False, why

        if not self.enabled:
            publisher.publish(Twist())
            self.log_leg(who, pose, (x, y), "enable is false")
            return False, "enable is false"

        error = math.hypot(x - pose[0], y - pose[1])
        twist = Twist()

        ### Arrival is sticky, and it is held against the point rather than
        ### against the robot: a different target is a different key, so being
        ### sent somewhere new clears it with no bookkeeping.

        goal = (round(x, 3), round(y, 3))

        if self.settled.get(who) != goal:
            self.settled.pop(who, None)

        arrived = (error <= self.arrive_tolerance
                   or (self.settled.get(who) == goal
                       and error <= self.arrive_release))

        if not arrived:
            self.settled.pop(who, None)

            ### The bearing is where the point is; the heading is where to go
            ### to get there without walking through a teammate. They differ
            ### only when something is close, and the factor is what the law
            ### leaves of the speed when it is.
            ###
            ### So the law is asked only when something IS close. It used to be
            ### asked every cycle and its answer taken whether or not there was
            ### anything to avoid, which meant the law steered even across an
            ### empty room. On 2026-11-06, in tour_21 at automation_laboratory,
            ### 39 % of CIC's turn commands pointed the wrong way round: the
            ### true bearing error read -33 degrees and the command came out at
            ### +0.600, the clamp, with the nearest robot 2.5 m away and the
            ### path clear. It turned for ninety seconds and the station timed
            ### out 0.14 m from a point it had already touched.
            ###
            ### Inside the band the law governs, which is what it is for: it
            ### knows how to go round a teammate and this code does not. Beyond
            ### it there is nothing to go round, and the straight line to the
            ### point is both the right answer and the one that converges.
            ###
            ### This is the same correction the convoy got on 2026-11-05, where
            ### keeping the law's speed factor while steering by plain bearing
            ### scored the robot against advice it was no longer following and
            ### vetoed it to a standstill for 60 % of LABROVIS's cycles.

            bearing = math.atan2(y - pose[1], x - pose[0])
            factor = 1.0

            band = getattr(self, "teammate_bend", 0.0)

            if self.eva is not None and band > 0.0 and not straight:
                if self.nearest_teammate(who, pose) < band:
                    bearing, factor = self.bend_around_robot(who, pose, (x, y))

            heading_error = wrap(bearing - pose[2])

            twist.angular.z = (0.0 if abs(heading_error) < self.turn_deadband
                               else max(-self.max_angular,
                                        min(self.max_angular,
                                            self.gain_angular * heading_error)))

            if abs(heading_error) <= self.align_rad:
                twist.linear.x = factor * max(0.0, min(self.max_linear,
                                                       self.gain_linear * error
                                                       * math.cos(heading_error)))

            publisher.publish(twist)

            why = ("%.2f m to go" % error if factor > 0.99
                   else "%.2f m to go, going around (%.0f %% speed)"
                        % (error, 100.0 * factor))
            self.log_leg(who, pose, (x, y), why,
                         twist.linear.x, twist.angular.z)
            return False, why

        ### There. Now the heading, because an inspection is a direction.
        ###
        ### Latched here and not at the top: this is the one path that means
        ### the robot is on its point, and turning from here may walk it out
        ### to arrive_release without being sent back to drive at the point.

        self.settled[who] = goal

        heading_error = wrap(yaw - pose[2])

        if abs(heading_error) > self.heading_tolerance:
            twist.angular.z = max(-self.max_angular,
                                  min(self.max_angular,
                                      self.gain_angular * heading_error))
            publisher.publish(twist)
            why = ("turning %.0f deg to face the point"
                   % math.degrees(heading_error))
            self.log_leg(who, pose, (x, y), why,
                         twist.linear.x, twist.angular.z)
            return False, why

        publisher.publish(Twist())
        self.backed_out.pop(who, None)
        self.best_to_go.pop(who, None)
        self.log_leg(who, pose, (x, y), "in place")
        return True, "in place"

    def hold_everyone(self, except_for=None):
        """Stops every robot that is not the one being driven."""
        for who in [self.leader_name] + self.follower_names:
            if who != except_for:
                publisher = self.publisher_of(who)
                if publisher is not None:
                    publisher.publish(Twist())

    # ----------------------------------------------------------------- tape

    def ask_tape(self, headline):
        """
        Stops and asks for the distance along each link, lidar to lidar.

        Blocking is safe here: everything was told to stop first, and the bridge
        stops a robot on its own after cmd_vel_timeout_s anyway.

        Arguments:

            headline (String) = what to say before asking

        Return:

            none
        """
        self.hold_everyone()

        unit = self.tape_units

        print("")
        print("  %s" % headline)
        print("  Measure FROM THE CENTRE OF ONE LIDAR TO THE CENTRE OF THE OTHER.")
        print("  Enter %s, or just enter to skip."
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

            ### The check campaign A has and this did not, until the run of
            ### 2026-10-30 recorded 0.004 m and 4.200 m for two robots standing
            ### 1.37 m and 1.76 m apart: the values were typed in metres into a
            ### prompt asking for centimetres, and nothing said a word. A
            ### reading further from the swarm's own figure than the error the
            ### campaign is allowed to have at all is either a typo or a
            ### finding, and both deserve a second look.

            queried = abs(measured - lidars) > self.tape_query

            if queried:
                print("  That is %s from what the swarm reports. Enter it again"
                      " to confirm, or a different number."
                      % self.in_units(abs(measured - lidars)))
                try:
                    again = input("  tape (%s): " % unit).strip()
                except (EOFError, KeyboardInterrupt):
                    return
                if again != typed:
                    print("  Not recorded. Measure it again.")
                    continue

            self.mission_rows.append({
                "queried": queried,
                "t": round(time.time() - self.started, 3),
                "phase": self.phase,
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

    # ---------------------------------------------------------------- phases

    def enter(self, phase):
        """
        Moves to a phase, says so in the log, and publishes it.

        The phase was only ever visible in the terminal that launched the
        mission. Everything else had to infer it from whether drive() was
        publishing state, which is a side effect and not a fact: on 2026-11-02
        that inference called a dispatch a route and read a swarm closing up as
        a swarm crossing a doorway. A latched topic says it outright.
        """
        ### Only while a leg is actually being driven. During reform the chain
        ### is being made, not followed, and there is no track yet.
        self.convoy = (phase == "route")
        self.phase = phase
        self.phase_started = time.time()

        ### A target name belongs to the phase that set it. Left alone it
        ### would label the next phase's rows with the last phase's point.

        self.going_to = {}
        self.dwell_from = None
        self.backed_out = {}
        self.best_to_go = {}
        self.detour = {}
        self.detours_used = {}
        self.straight = {}
        self.said = {}
        self.placing = None
        self.get_logger().info("--- %s ---" % phase)

        if getattr(self, "phase_view", None) is not None:
            message = String()
            message.data = "%s | %s | leg %s" % (
                phase, self.lab_now,
                "none" if self.tour_leg is None
                else str(self.tour["legs"][self.tour_leg]["leg"]))
            self.phase_view.publish(message)

    def say_once(self, key, message):
        """
        Logs a standing fact about the phase the first time it is said.

        The regroup worked out its formation and its signs every cycle and
        announced both every cycle. On 2026-11-03 a 47 s regroup wrote the same
        two sentences 233 times each and a one-minute log reached 73 KB, which
        buries the events that matter in the noise of the ones that do not. The
        statements are about the phase, not the cycle, so they are said when
        they are decided and again only if the answer changes.

        Arguments:

            key (String)     = what the statement is about
            message (String) = the statement itself
        """
        if self.said.get(key) == message:
            return

        self.said[key] = message
        self.get_logger().info(message)

    def note(self, what):
        """One row of the mission's own account, beside the pilot's."""
        self.mission_rows.append({
            "t": round(time.time() - self.started, 3),
            "phase": self.phase,
            "reason": what,
        })

    def step(self):

        self.cycle += 1

        ### Every pose, once, before any phase runs.
        ###
        ### Five of the seven phases never refreshed them. They worked anyway
        ### because go_to and room_around read the transform directly, so the
        ### staleness was invisible until something used member["pose"] — and
        ### take_leg does, to seed the tracks the column retraces. On
        ### 2026-11-03 it seeded LABROVIS's new track with where LABROVIS had
        ### been 120 s earlier, (3.12, -1.02), so the tail was handed that as
        ### its place in the column, sat 2.6 m from it, was called behind, and
        ### the leader was held for the whole leg without ever moving once.
        ###
        ### Refreshing in each phase is what left five of them out. Refreshing
        ### here is one line that none of them can forget.

        self.leader_pose = self.pose_from_tf(self.leader_name)

        for member in self.crew:
            member["pose"] = self.pose_from_tf(member["name"])

        ### Before any phase, so that no phase runs a cycle against a crew
        ### that has one robot too many, or one too few.

        self.watch_for_loss()
        self.watch_for_join()

        if self.phase == "close_up":
            self.close_up_phase()

        elif self.phase in ("formation", "travel"):
            self.formation_phase()

        elif self.phase == "dispatch":
            self.dispatch_phase()

        elif self.phase == "inspect":
            self.inspect_phase()

        elif self.phase == "return":
            self.return_phase()

        elif self.phase == "regroup":
            self.regroup_phase()

        elif self.phase == "reform":
            self.reform_phase()

        elif self.phase == "route":
            self.route_phase()

        else:
            self.hold_everyone()

    def formation_fits(self, choice):
        """
        Whether every slot of a formation is on free floor where the leader is.

        The route veto below covers a leg. It does not cover a station, and a
        station can ask for something that does not fit either: the selector
        answers n-gone on the automation laboratory dispatch pose, where the
        two follower slots land on walls at 0.00 m to 0.20 m of clearance in
        all four chain orientations. Obeying it there would drive both
        followers into plaster, and the relax wait makes that worse rather than
        better, because after relax_wait_s it adopts the formation anyway and
        says so in a warning.

        So the shape is measured against the map before it is adopted.

        Arguments:

            choice (String) = the formation the selector asked for

        Return:

            (Bool) = True when every follower slot is clear
        """
        if self.leader_pose is None or self.grid is None:
            return True

        chain = chain_of(choice, self.spacing, self.sign_x, self.sign_y,
                         self.robots)

        ### The leader is last in the chain and is already where it is.

        for dx, dy in chain[:-1]:
            if self.grid.clearance(self.leader_pose[0] + dx,
                                   self.leader_pose[1] + dy) < self.body_radius:
                return False

        return True

    def update_formation(self, choice):
        """
        The pilot's rule, with the route's veto on top.

        The selector answers from where the leader stands and the leader reaches
        an opening first. On a planned leg that is not a nicety: every one of
        them pinches to between 0.40 m and 0.43 m, the chain is 0.56 m across in
        Line_y and 2.88 m across in n-gone and Line_x, so a leader told n-gone
        on its way into a corridor would hand two robots a slot inside a wall.
        While a leg is being driven the formation is the one the route admits,
        and the selector's answer is logged rather than obeyed.

        Arguments:

            choice (String) = what the selector asked for

        Return:

            (Bool) = True when the formation changed
        """
        ### Nothing is adopted that does not fit where the leader stands.

        if (self.formation is not None and choice != self.formation
                and not self.formation_fits(choice)):
            now = time.time()

            if now - getattr(self, "misfit_at", 0.0) > 5.0:
                self.misfit_at = now
                self.get_logger().info(
                    "Selector asks for %s; its slots are inside a wall here, "
                    "so the chain is held at %s." % (choice, self.formation))

            return FormationPilot.update_formation(self, self.formation)

        if self.phase in ("route", "reform") and self.hold_route_formation:
            along = self.formation_along_route()

            if along is not None:
                if choice != along:
                    now = time.time()
                    if now - getattr(self, "vetoed_at", 0.0) > 5.0:
                        self.vetoed_at = now
                        self.get_logger().info(
                            "Selector asks for %s; the route runs %s here, so "
                            "the chain is held at %s."
                            % (choice, self.heading_name, along))

                return FormationPilot.update_formation(self, along)

        return FormationPilot.update_formation(self, choice)

    def formation_along_route(self, over=1.2):
        """
        The formation whose chain lies along the route where the leader is.

        Looked at over more than a metre of route rather than one segment: the
        waypoints are a tenth of a metre apart and a single pair of them says
        more about the planner's step than about where the swarm is going.

        Return:

            (String) or None = Line_y or Line_x, or None off a route
        """
        if self.route is None or self.leader_pose is None:
            return None

        here = min(self.route_at, len(self.route) - 1)
        start = self.route[here]
        ahead = self.route[-1]

        for point in self.route[here:]:
            if math.hypot(point[0] - start[0], point[1] - start[1]) >= over:
                ahead = point
                break

        dx, dy = ahead[0] - start[0], ahead[1] - start[1]

        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return None

        ### The axis the route mostly runs along here. A diagonal stretch takes
        ### the nearer of the two: neither fits a 0.40 m pinch on its own, and
        ### the follower that cannot reach its slot falls back on the leader's
        ### own track, which is what follow_track is for.

        if abs(dy) >= abs(dx):
            self.heading_name = "north to south"
            return "Line_y"

        self.heading_name = "east to west"
        return "Line_x"

    def filling_order(self, chain):
        """
        Which robot takes its slot first. Set by `regroup_order`.

        "station", the default, is the station's own order: the leader, then
        follower_1, then follower_2, at every station and in every formation.

        "outermost_first" sends the robot whose slot lies furthest out first.
        Filling from the far end inwards, nobody ever has to pass anybody: the
        furthest slot is reached across empty floor, and each robot after that
        stops short of the one already placed.

        WHAT THE SECOND ORDER WAS FOR, because it was not a preference.

        Nearest the leader first is wrong for a line, and a line is what a
        corridor demands. In Line_y the three slots are collinear and the
        middle robot's lies BETWEEN the leader and the tail's, so filling the
        near slot first puts a robot squarely between the tail and where the
        tail has to go. On 2026-11-02 that cost a whole regroup: LABROVIS
        settled into the near slot, CIC spent 676 cycles with its forward sonar
        reading LABROVIS and the two sat 0.01 m apart until the phase timed out.
        Every safety rule did its job; the order was the fault.

        All four legs of the tour form Line_y, so under "station" that geometry
        recurs at every regroup. What it looks like: a follower holding, cycle
        after cycle, about a body length short of the robot already placed,
        with its own slot on the far side of it. If that appears, this is the
        one parameter to change back.

        Arguments:

            chain (List Tuple) = the chain offsets, as chain_of returns them

        Return:

            (List Dict) = the crew, in the order they should be sent
        """
        if self.regroup_order == "outermost_first":
            return sorted(
                self.crew,
                key=lambda m: -math.hypot(chain[m["chain"]][0],
                                          chain[m["chain"]][1]))

        ### self.crew is built from the followers parameter, so its own order
        ### is already follower_1, follower_2.

        return list(self.crew)

    def formation_of_next_leg(self, over=1.2):
        """
        The shape the leg leaving this place will want, or None if none leaves.

        Read off the route rather than the selector, because what a corridor
        costs a chain is its alignment and the selector is answering a question
        about the room.

        Return:

            (String) or None = Line_y or Line_x
        """
        index = self.leg_leaving(self.lab_now, after=self.tour_leg)

        if index is None:
            return None

        waypoints = self.tour["legs"][index]["waypoints"]
        start = waypoints[0]
        ahead = waypoints[-1]

        for point in waypoints[1:]:
            if math.hypot(point[0] - start[0], point[1] - start[1]) >= over:
                ahead = point
                break

        dx, dy = ahead[0] - start[0], ahead[1] - start[1]

        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return None

        return "Line_y" if abs(dy) >= abs(dx) else "Line_x"

    def reform_phase(self):
        """
        The chain changes shape with the leader standing still, one at a time.

        Between a station and the leg that leaves it the formation usually has
        to change, and a change of formation is robots crossing each other. The
        close-up solved this once already, for the start of a mission; this is
        the same problem at the start of every leg, and it is solved the same
        way: nobody moves except the robot whose turn it is, nearest the leader
        first, and the leader does not set off until the shape is made.
        """
        self.leader_pose = self.pose_from_tf(self.leader_name)

        for member in self.crew:
            member["pose"] = self.pose_from_tf(member["name"])

        if self.leader_pose is None:
            self.hold_everyone()
            return

        ### The leader is parked for this, so it is held too.
        self.leader_command.publish(Twist())

        wanted = self.formation_along_route()

        if wanted is None:
            wanted = self.formation

        if wanted != self.formation:
            self.get_logger().info(
                "Re-forming from %s to %s before the leg starts."
                % (self.formation, wanted))
            self.note("re-forming %s to %s" % (self.formation, wanted))
            self.formation = wanted
            self.candidate = wanted
            self.confirmations = self.confirmations_needed

        yaw = self.departure_bearing()

        if yaw is not None:
            self.sign_x = 1 if math.cos(yaw) >= 0.0 else -1
            self.sign_y = 1 if math.sin(yaw) >= 0.0 else -1

        chain = chain_of(self.formation, self.spacing, self.sign_x, self.sign_y,
                         self.robots)

        behind = self.not_yet_formed()

        if not behind:
            self.hold_followers()
            self.get_logger().info(
                "Formed in %s. Driving leg %d."
                % (self.formation, self.tour["legs"][self.tour_leg]["leg"]))
            self.note("formed in %s for the leg" % self.formation)
            self.enter("route")
            return

        order = self.filling_order(chain)
        driving = None

        for member in order:
            if member["name"] in behind:
                driving = member
                break

        if driving is None:
            return

        self.hold_followers(except_for=driving["name"])

        dx, dy = chain[driving["chain"]]
        there, doing = self.go_to(driving["name"],
                                  self.leader_pose[0] + dx,
                                  self.leader_pose[1] + dy,
                                  self.leader_pose[2])

        if there:
            self.get_logger().info("%s is in its %s slot"
                                   % (driving["name"], self.formation))
            self.phase_started = time.time()
            return

        now = time.time()

        if now - getattr(self, "reform_said", 0.0) > 3.0:
            self.reform_said = now
            self.get_logger().info("%s re-forming: %s" % (driving["name"], doing))

        if now - self.phase_started > self.leg_timeout:
            self.hold_everyone()
            self.get_logger().error(
                "%s did not reach its %s slot in %.0f s (%s). The leg is not "
                "started." % (driving["name"], self.formation, self.leg_timeout,
                              doing))
            self.note("timed out re-forming %s" % driving["name"])
            self.enter("done")

    def whose_turn(self):
        """
        The one follower allowed to move this cycle while a leg is driven.

        Nearest the leader first, because the robot behind retraces the track
        of the robot in front and cannot be given a place to stand until that
        one has laid some.

        Return:

            (String) or None = its name, or None when nobody needs to move
        """
        order = sorted(self.crew, key=lambda m: -m["chain"])

        ### A parted link takes the turn. The leader is already being held for
        ### that robot, so the one in front of it has nothing to gain by
        ### advancing, and the whole column is waiting on this one.

        for member in order:
            if member["pose"] is None:
                return member["name"]

            ahead = self.pose_ahead_of(member)

            if ahead is None:
                continue

            if math.hypot(ahead[0] - member["pose"][0],
                          ahead[1] - member["pose"][1]) > (self.spacing
                                                           + self.chain_patience):
                return member["name"]

        ### Otherwise the front of the column fills first.

        for member in order:
            place = member.get("target")

            if place is None:
                return member["name"]

            if math.hypot(place[0] - member["pose"][0],
                          place[1] - member["pose"][1]) > self.target_deadzone:
                return member["name"]

        return None

    def column_parted(self):
        """
        Followers whose link to the robot in front has stretched too far.

        Return:

            (List String) = their names

        The leader's own reason to wait. While the followers are placed one at
        a time, the distance from a follower to its own target is not one: by
        construction the robot whose turn it is NOT has a target it has not
        reached, so falling_behind would hold the leader on every cycle of
        every leg and nothing would ever move. Only a link that has actually
        parted means the column is coming apart, and a leader that waits is
        the cure for exactly that.
        """
        parted = []

        for member in self.crew:
            if member["pose"] is None:
                parted.append(member["name"])
                continue

            ahead = self.pose_ahead_of(member)

            if ahead is None:
                continue

            if math.hypot(ahead[0] - member["pose"][0],
                          ahead[1] - member["pose"][1]) > (self.spacing
                                                           + self.chain_patience):
                parted.append(member["name"])

        return parted

    def route_phase(self):
        """
        The leader drives the planned leg; the swarm holds formation behind it.

        This is the one phase where the leader is commanded while the swarm is
        travelling, and the division of labour is the same as everywhere else:
        the followers are placed by formation_pilot, which never touches the
        leader, and the leader is steered here.

        Pure pursuit, not waypoint by waypoint. The legs carry forty to fifty
        waypoints ten centimetres apart, and aiming at each in turn would have
        the leader stop and swing fifty times. Instead it steers at the point
        one lookahead ahead along the route, which gives a continuous arc the
        chain can follow.

        It waits for the swarm. A leader that runs at its own pace stretches the
        chain, and these legs pass through 0.40 m pinches where a follower that
        has fallen behind is a follower about to cut a corner into a wall.
        """
        ### The chain is the leader's track while a leg is being driven.
        self.convoy = True

        ### Decided from the poses InspectionMission.step refreshed at the top
        ### of this cycle, before the parent is asked to act on them.
        self.placing = self.whose_turn()

        FormationPilot.step(self)

        if self.leader_pose is None or self.route is None:
            return

        publisher = self.leader_command
        lx, ly, lyaw = self.leader_pose
        goal = self.route[-1]

        ### Arrived, so the next station becomes the current one.

        if math.hypot(goal[0] - lx, goal[1] - ly) <= self.route_arrive:
            publisher.publish(Twist())
            self.arrive_at_station()
            return

        if time.time() - self.phase_started > self.route_timeout:
            publisher.publish(Twist())
            self.get_logger().error(
                "The leader did not finish leg %d in %.0f s, %.2f m short."
                % (self.tour["legs"][self.tour_leg]["leg"], self.route_timeout,
                   math.hypot(goal[0] - lx, goal[1] - ly)))
            self.note("timed out on leg %d" % self.tour["legs"][self.tour_leg]["leg"])
            self.enter("done")
            return

        ### The swarm first. Nothing is commanded to the leader while a
        ### follower is still closing up.

        behind = self.column_parted()

        if behind:
            publisher.publish(Twist())
            self.log_leg(self.leader_name, self.leader_pose, goal,
                         "held: %s is behind" % ", ".join(behind))
            now = time.time()
            if now - getattr(self, "waited_said", 0.0) > 3.0:
                self.waited_said = now
                self.get_logger().info("Holding the leader: %s is behind."
                                       % ", ".join(behind))
            return

        ### The contact gate applies to the leader too. It is the robot with a
        ### chain behind it, so it is the one that can reverse into a follower
        ### that has closed up faster than expected.

        room = self.room_around(self.leader_name, self.leader_pose)

        if room < self.body_margin:
            publisher.publish(Twist())
            self.log_leg(self.leader_name, self.leader_pose, goal,
                         "held: %.2f m of air to a follower" % room)
            self.get_logger().warn(
                "Leader held: %.2f m of air to a follower, below %.2f."
                % (room, self.body_margin))
            return

        target = self.look_ahead(lx, ly)

        bearing = math.atan2(target[1] - ly, target[0] - lx)
        heading_error = wrap(bearing - lyaw)

        twist = Twist()
        twist.angular.z = (0.0 if abs(heading_error) < self.turn_deadband
                           else max(-self.max_angular,
                                    min(self.max_angular,
                                        self.gain_angular * heading_error)))

        if abs(heading_error) <= self.align_rad:
            left = math.hypot(goal[0] - lx, goal[1] - ly)
            twist.linear.x = max(0.0, min(self.leader_speed,
                                          self.gain_linear * min(left, 1.0)
                                          * math.cos(heading_error)))

        publisher.publish(twist)

        ### The leader is driven here and was logged nowhere, which left the
        ### one robot that decides whether a leg happens invisible. On
        ### 2026-11-03 its commands were zero for the whole of a leg and
        ### nothing in the account said why.

        self.log_leg(self.leader_name, self.leader_pose, target,
                     "driving the leg, %.2f m to the end"
                     % math.hypot(goal[0] - lx, goal[1] - ly),
                     twist.linear.x, twist.angular.z)

    def look_ahead(self, x, y):
        """
        The point on the route one lookahead in front of the leader.

        The index only ever moves forward. Letting it search the whole route
        each cycle lets a leg that doubles back on itself, as legs 2 and 3 do
        around the corridor mouth, capture the leader onto the wrong strand.

        Arguments:

            x, y (Float) = where the leader is

        Return:

            (Tuple) = the point to steer at
        """
        nearest, best = self.route_at, None

        for index in range(self.route_at, len(self.route)):
            away = math.hypot(self.route[index][0] - x, self.route[index][1] - y)
            if best is None or away < best:
                best, nearest = away, index
            if away > 2.0 * self.lookahead and best is not None:
                break

        self.route_at = nearest

        reach = max(self.lookahead_least,
                    min(self.lookahead,
                        self.lookahead_per_clearance * self.grid.clearance(x, y)))

        for index in range(nearest, len(self.route)):
            if math.hypot(self.route[index][0] - x,
                          self.route[index][1] - y) >= reach:
                return self.route[index]

        return self.route[-1]

    def falling_behind(self):
        """
        Followers further from their slot than the chain's patience allows.

        Return:

            (List String) = their names
        """
        if self.formation is None or self.leader_pose is None:
            return []

        chain = chain_of(self.formation, self.spacing, self.sign_x, self.sign_y,
                         self.robots)
        behind = []

        for member in self.crew:
            if member["pose"] is None:
                behind.append(member["name"])
                continue

            ### The column has a length, and the leader may never be further
            ### from anybody than that.
            ###
            ### This is checked before anything else and whatever the reason,
            ### because every other rule here is about WHY a robot is behind
            ### and this one is about the column existing at all. Beyond the
            ### chain's own length the robot at the back has no track in front
            ### of it to follow, so the thing it is waiting for can never
            ### arrive. On 2026-11-02 the leader reached 3.42 m from CIC and
            ### 1.98 m from LABROVIS while both were held, because the
            ### waiting-for-track case below let it go unbounded.

            ### The cap is the chain's length PLUS the patience, not the
            ### chain's length.
            ###
            ### Written as the bare chain length it deadlocked a perfectly
            ### formed swarm: the tail of a Line_y chain belongs at exactly
            ### spacing x (robots - 1) from the leader, so on 2026-11-02 CIC
            ### sat 2.37 m away against a 2.324 m cap, four centimetres of pose
            ### noise over its own nominal place, and the leader never started
            ### the leg at all. The number has to say "the column has parted",
            ### which is beyond where the tail belongs, not at it.

            ### Measured against the robot IN FRONT, one link at a time.
            ###
            ### A column is a chain of links and the leader-to-tail distance is
            ### only their sum, so capping that sum caps the wrong thing. Worse,
            ### it cannot be satisfied at the start of a leg: the tail has no
            ### track to follow until the robot ahead of it has laid some, which
            ### needs the leader to have driven two spacings, and a cap on the
            ### leader-to-tail distance stops the leader well before that. The
            ### budget ran out before the tail could begin. A per-link cap is
            ### local, matches how the column is actually built, and cannot
            ### deadlock that way: each robot only ever waits for the one in
            ### front of it, which is the one laying its path.

            ahead = self.pose_ahead_of(member)

            if ahead is not None:
                link = math.hypot(ahead[0] - member["pose"][0],
                                  ahead[1] - member["pose"][1])

                if link > self.spacing + self.chain_patience:
                    behind.append(member["name"])
                    continue

            ### A robot waiting for track is not a robot that has fallen
            ### behind, and holding the leader for it deadlocks the swarm: what
            ### it is waiting for is the leader to drive. On 2026-11-01 that
            ### pair of rules met in the corridor mouth and neither side moved
            ### again. It is allowed to wait while the leader covers what it is
            ### short of, and no further, so the chain still cannot stretch.

            short = member.get("wants_track", 0.0)

            if short > 0.0:
                if self.leader_ahead_by() <= short + self.chain_patience:
                    continue

            ### In a column the map-axis slot is not where the robot belongs:
            ### its place is on the leader's track. Measuring the slot while
            ### convoying is what kept the leader waiting for a follower that
            ### was already exactly where the column wanted it, 0.949 m from a
            ### slot it had no intention of visiting.

            if self.convoy:

                ### The point drive() actually sent it to this cycle, read and
                ### not recomputed. retrace_point advances the cursor as a side
                ### effect, so asking it here ran the column at double speed:
                ### a question that changes the thing it asks about.

                place = member.get("target")

                if place is None:
                    continue

                away = math.hypot(place[0] - member["pose"][0],
                                  place[1] - member["pose"][1])
            else:
                dx, dy = chain[member["chain"]]
                away = math.hypot(self.leader_pose[0] + dx - member["pose"][0],
                                  self.leader_pose[1] + dy - member["pose"][1])

            if away > self.chain_patience:
                behind.append(member["name"])

        return behind

    def leader_ahead_by(self):
        """
        How far the leader has driven since this leg began.

        Return:

            (Float) = metres of track laid on this leg
        """
        walked = 0.0

        for a, b in zip(self.leader_track, self.leader_track[1:]):
            walked += math.hypot(b[0] - a[0], b[1] - a[1])

        return walked

    def departure_bearing(self, over=1.0):
        """
        Which way the next leg of the tour sets off, or None when there is none.

        Measured over the first metre of the route rather than its first
        waypoint, which is ten centimetres away and carries more noise than
        direction.

        Arguments:

            over (Float) = how far along the route to look

        Return:

            (Float) or None = the bearing, in radians
        """
        index = self.leg_leaving(self.lab_now, after=self.tour_leg)

        if index is None:
            return None

        waypoints = self.tour["legs"][index]["waypoints"]

        if len(waypoints) < 2:
            return None

        start = waypoints[0]

        for point in waypoints[1:]:
            if math.hypot(point[0] - start[0], point[1] - start[1]) >= over:
                return math.atan2(point[1] - start[1], point[0] - start[0])

        last = waypoints[-1]
        return math.atan2(last[1] - start[1], last[0] - start[0])

    def take_leg(self, index):
        """Loads one leg of the tour and enters the phase that drives it."""
        leg = self.tour["legs"][index]

        self.tour_leg = index
        self.route = [(float(x), float(y)) for x, y in leg["waypoints"]]
        self.route_at = 0

        self.route_formation = None
        self.heading_name = "along the route"

        ### Sized against the leader's actual ceiling, not a guess.
        ###
        ### Six seconds a metre assumes an average of 0.167 m/s, which was
        ### under the old 0.25 m/s ceiling and is now FASTER THAN THE LEADER CAN
        ### GO: at leader_speed_ms the leg could not finish inside the budget
        ### however well it went, and every leg would end in the same timeout
        ### for a reason that has nothing to do with the swarm. So the budget is
        ### the time the leg takes at full speed, doubled for the turns and for
        ### the waiting the column does at every bend.

        at_speed = leg["length_m"] / max(self.leader_speed, 0.01)
        self.route_timeout = max(240.0, 2.0 * at_speed)

        self.get_logger().info(
            "Leg %d: %s to %s, %.1f m over %d waypoints, tightest %.2f m."
            % (leg["leg"], leg["from"]["lab"], leg["to"]["lab"],
               leg["length_m"], len(self.route), leg["worst_clearance_m"]))

        if self.hold_route_formation:
            self.get_logger().info(
                "   the chain follows the route's direction: Line_y where it "
                "runs north to south, Line_x where it runs east to west. The "
                "leg pinches to %.2f m, which only an aligned chain clears."
                % leg["worst_clearance_m"])

        self.note("leg %d, %s to %s" % (leg["leg"], leg["from"]["lab"],
                                        leg["to"]["lab"]))

        ### Every track of the previous phase is the path INTO this place, and
        ### the column must not follow any of them out again.
        ###
        ### Clearing only the leader's was not enough. Each follower retraces
        ### the track of the robot in front of it, so a stale follower track is
        ### a stale path handed to the robot behind: on 2026-11-02 the tail was
        ### sent to walk LABROVIS's whole trip out to north_centre and back,
        ### twenty minutes old, while reporting itself correctly on its place
        ### in the column 0.12 m away. It was obeying; the place was wrong.

        self.leader_track = [(self.leader_pose[0], self.leader_pose[1])] \
            if self.leader_pose is not None else []

        for member in self.crew:
            member["track"] = ([(member["pose"][0], member["pose"][1])]
                               if member["pose"] is not None else [])
            member["cursor"] = 0

        ### And the chain is re-formed before a wheel turns, not while the
        ### leader drives away. A regroup ends in whatever the selector asked
        ### for at the station, which here was n-gone with the two followers
        ### 1.643 m apart on a diagonal; a leg running north wants Line_y, with
        ### them 1.162 m apart in a line. Getting from one to the other means
        ### the tail crosses the robot ahead of it. On 2026-11-01 both moved at
        ### once while the leader was already pulling away, and they met eight
        ### seconds into the leg: -0.45 m at the worst of it.

        self.enter("reform")

    def arrive_at_station(self):
        """Makes the leg's destination the station the mission now works."""
        leg = self.tour["legs"][self.tour_leg]
        lab = leg["to"]["lab"]

        self.station = self.load_station(self.stations_path, lab,
                                         self.station_name)
        self.lab_now = lab
        self.apply_station_limits()
        self.legs_driven += 1

        ### Everything the previous station left behind.
        self.station_done = False
        self.announced = False
        self.waiting_said = False
        self.leg = 0
        self.inspect_from = None
        self.route = None
        self.route_formation = None

        self.get_logger().info(
            "Leg %d done. %s is the station now: drive on to its dispatch "
            "point or let the mission offer to start." % (leg["leg"], lab))
        self.note("arrived at %s" % lab)

        for who, point in self.plan_of_the_station():
            self.get_logger().info("   %-9s -> %-14s (%.2f, %.2f)"
                                   % (who, point["name"], point["x"], point["y"]))

        self.enter("formation")

    def close_up_phase(self):
        """
        The followers take the chain one at a time, before the swarm travels.

        Why this is its own phase
        -------------------------
        The formation phase is the travelling controller and commands every
        follower every cycle, which is what holding a formation behind a moving
        leader requires. Converging onto the chain is a different problem: it
        happens once, from wherever the robots are standing, and the paths to
        the two slots can cross. On 2026-10-31 they did.

        So the convergence is done here, one robot at a time, nearest the
        leader first, so the robot that is furthest out closes up against a
        neighbour that is already where it belongs rather than against a moving
        one. Once everyone is inside formed_tolerance_m the mission hands over
        to the formation phase and never comes back: travelling is the other
        problem, and the pilot solves it.

        The leader is not commanded. The operator may be driving it, and the
        slots are read fresh every cycle, so a leader that moves while this runs
        simply moves the slots; what it must not do is have its own wheels
        stopped by this node.
        """
        self.leader_pose = self.pose_from_tf(self.leader_name)

        for member in self.crew:
            member["pose"] = self.pose_from_tf(member["name"])

        if self.leader_pose is None:
            self.hold_followers()
            return

        ### The formation is the one the selector asks for where the leader is
        ### standing, and the signs come from its heading, so the chain falls
        ### behind it. Both are read every cycle here: nothing has committed to
        ### a formation yet, and the leader may still be being parked.

        x_max, y_max, area = self.grid.descriptors(self.leader_pose[0],
                                                   self.leader_pose[1])
        choice, _ = selector(self.weights, area, x_max, y_max)

        yaw = self.leader_pose[2]
        self.sign_x = 1 if math.cos(yaw) >= 0.0 else -1
        self.sign_y = 1 if math.sin(yaw) >= 0.0 else -1

        if choice != self.formation:
            self.get_logger().info(
                "Closing up in %s, signs (%+d, %+d)."
                % (choice, self.sign_x, self.sign_y))

        self.formation = choice

        chain = chain_of(self.formation, self.spacing, self.sign_x, self.sign_y,
                         self.robots)

        ### Nearest the leader first, same order the regroup uses and for the
        ### same reason.

        order = self.filling_order(chain)

        behind = self.not_yet_formed()

        if not behind:
            self.hold_followers()
            self.get_logger().info(
                "Closed up in %s. Drive the leader to the dispatch point."
                % self.formation)
            self.note("closed up in %s" % self.formation)
            self.enter("formation")
            return

        ### The one being driven is the first in the order that is not yet in
        ### its slot. Taking the first unformed robot rather than counting legs
        ### means a robot nudged out of place later in this phase is picked up
        ### again instead of being left behind.

        driving = None

        for member in order:
            if member["name"] in behind:
                driving = member
                break

        if driving is None:
            return

        self.hold_followers(except_for=driving["name"])

        dx, dy = chain[driving["chain"]]
        slot_x = self.leader_pose[0] + dx
        slot_y = self.leader_pose[1] + dy

        there, doing = self.go_to(driving["name"], slot_x, slot_y, yaw)

        if there:
            self.get_logger().info("%s is in its %s slot"
                                   % (driving["name"], self.formation))
            self.note("%s closed up into %s" % (driving["name"], self.formation))
            self.phase_started = time.time()
            return

        now = time.time()

        if now - getattr(self, "closing_said", 0.0) > 2.0:
            self.closing_said = now
            self.get_logger().info("%s closing up: %s" % (driving["name"], doing))

        if now - self.phase_started > self.leg_timeout:
            self.hold_followers()
            self.get_logger().error(
                "%s did not reach its %s slot in %.0f s (%s)."
                % (driving["name"], self.formation, self.leg_timeout, doing))
            self.note("timed out closing %s up" % driving["name"])
            self.enter("done")

    def hold_followers(self, except_for=None):
        """
        Stops every follower but one, and leaves the leader alone.

        hold_everyone stops the leader too, which is right once it is parked on
        a point of the station. It is wrong while the operator is still driving
        it: a zero published at odometry rate against a teleoperated robot is a
        robot that will not move.
        """
        for member in self.crew:
            if member["name"] != except_for:
                publisher = self.publisher_of(member["name"])
                if publisher is not None:
                    publisher.publish(Twist())

    def formation_phase(self):
        """
        The swarm travels. This is formation_pilot, unchanged.

        The leader is the operator's here, which is why the mission waits to be
        told rather than deciding on its own that the swarm has arrived: a
        leader that passes near the dispatch point on its way somewhere else
        would otherwise start the whole sequence.
        """
        FormationPilot.step(self)

        if self.leader_pose is None:
            return

        point = self.station["dispatch"]
        away = math.hypot(point["x"] - self.leader_pose[0],
                          point["y"] - self.leader_pose[1])

        ### A finished station is a place to leave, not to dispatch from.

        if self.station_done:
            return

        if away > self.dispatch_tolerance:
            self.announced = False
            self.waiting_said = False

            ### Once the run has started the mission closes this gap itself.
            ###
            ### The operator places the swarm once, at the beginning, because
            ### only they know the robots have been set down and are facing a
            ### sensible way. Everything after that is what the planner is for:
            ### a leg ends on the next station's dispatch point, and whatever
            ### it leaves over is the mission's to drive, not a reason to stand
            ### at the keyboard. On 2026-11-05 leg 1 ended 0.34 m out, inside
            ### the circle by luck rather than by design; a leg that ended a
            ### metre out would have waited for a person who had been told they
            ### were no longer needed.

            if self.released:
                there, doing = self.go_to(self.leader_name, point["x"],
                                          point["y"], point["yaw"])

                if there:
                    return

                if time.time() - self.phase_started > self.leg_timeout:
                    self.hold_everyone()
                    self.get_logger().error(
                        "The leader did not close the last %.2f m to the %s "
                        "dispatch point in %.0f s (%s)."
                        % (away, self.lab_now, self.leg_timeout, doing))
                    self.note("timed out approaching the dispatch point")
                    self.enter("done")

                return

            ### Still the first station, so the leader is teleoperated. Say how
            ### far it is while it is getting close, so the operator is never
            ### parked just outside a circle they cannot see. Once a second,
            ### and only inside three metres, so it is guidance and not noise.

            now = time.time()

            if away < 3.0 and now - getattr(self, "last_said", 0.0) > 1.0:
                self.last_said = now
                self.get_logger().info(
                    "%.2f m from the dispatch point, %.2f m to go before the "
                    "mission can offer to start."
                    % (away, away - self.dispatch_tolerance))
            return

        ### The tour is over, and this is where it ends.
        ###
        ### The leader is standing on the dispatch point of the room the tour
        ### started from, having driven every leg. Inspecting here again would
        ### repeat the station the run opened with and leave the leader at the
        ### regroup point instead of this one, so the next run would start by
        ### driving it back. Stopping on arrival leaves it exactly where the
        ### next launch wants it.

        if self.laps > 0 and self.legs_driven >= self.laps * len(self.tour["legs"]):
            self.hold_everyone()
            self.get_logger().info(
                "Tour complete: %d legs, %.1f m, back on the %s dispatch "
                "point %.2f m from where it was measured. Stopping here, with "
                "the leader placed for the next run."
                % (self.legs_driven,
                   self.laps * self.tour.get("cycle_length_m", 0.0),
                   self.lab_now, away))
            self.note("tour complete, %d legs driven" % self.legs_driven)
            self.enter("done")
            self.stopping = True
            return

        ### The leader is on the point. Hold the close-up here before sending
        ### anybody to an inspection point, so that the formation the selector
        ### asks for at this pose has time to be adopted and driven. Without
        ### this the phase is one cycle long and the answer is thrown away
        ### unused. See formation_dwell_s.

        if self.formation_dwell > 0.0:
            if getattr(self, "dwell_from", None) is None:
                self.dwell_from = time.time()
                self.dwell_said = False

            waited = time.time() - self.dwell_from

            if waited < self.formation_dwell:
                if not self.dwell_said:
                    self.dwell_said = True
                    self.get_logger().info(
                        "On the %s dispatch point in %s. Holding the close-up "
                        "for %.0f s before dispatching, so the formation can "
                        "settle." % (self.lab_now, self.formation,
                                     self.formation_dwell))
                return

            if getattr(self, "dwell_said", False):
                self.dwell_said = False
                self.get_logger().info(
                    "Held %.0f s and closed up in %s. Dispatching."
                    % (waited, self.formation))
                self.note("held %.0f s in %s before dispatching"
                          % (waited, self.formation))

        if self.announced:
            return

        ### The leader is there. The swarm may not be: it arrives behind, and a
        ### robot still in the doorway is a robot whose straight line to its
        ### inspection point goes through a wall.

        behind = self.not_yet_formed()

        if behind and self.dispatch_waits:
            if not self.waiting_said:
                self.waiting_said = True
                self.get_logger().info(
                    "The leader is on the dispatch point. Waiting for %s to "
                    "close up before offering to dispatch." % ", ".join(behind))
            return

        if behind and not self.waiting_said:
            self.waiting_said = True
            self.get_logger().info(
                "Dispatching on the leader's arrival. Not in formation: %s. "
                "They are sent to their own points one at a time, so the shape "
                "they are standing in now does not have to be right."
                % ", ".join(behind))

        self.announced = True
        self.hold_everyone()

        ### Asked once, for the station the operator set the swarm down in.
        ###
        ### The keypress is there so nobody is still walking beside a robot
        ### when it sets off. That is a question about the moment the run
        ### begins, and asking it again at every station only means a tour
        ### cannot finish unless someone is sitting at the terminal, which
        ### defeats having planned the route in the first place.

        if not self.released:
            print("")
            print("  THE LEADER IS ON THE DISPATCH POINT, %.2f m from it." % away)
            print("  Stop driving it. The mission will send the robots to their")
            print("  inspection points one at a time, the leader first.")
            print("  From here the tour runs on its own: it will drive the")
            print("  leader to every later station itself, and only stop to")
            print("  ask for the tape.")

            try:
                input("  Press enter to begin, or Ctrl+C to stay in formation: ")
            except (EOFError, KeyboardInterrupt):
                self.stopping = True
                return

            self.released = True

        else:
            self.get_logger().info(
                "On the %s dispatch point, %.2f m from it. Dispatching."
                % (self.lab_now, away))

        self.warn_of_blocked_runs()
        self.note("dispatch point reached, %.2f m from it" % away)
        self.leg = 0
        self.covered_here = set()
        self.extra_plan = None
        self.enter("dispatch")

    def warn_of_blocked_runs(self):
        """
        Says which robots have a wall on the straight line to their point.

        This is what waiting for the formation was really protecting against.
        These drives bend around teammates, not around walls, so a robot set
        off from the wrong side of a doorway heads into one and is saved only
        by the back-out reflex.

        It reports and does not hold. A run that clips a corner of inflated
        map is usually fine and a wait that cannot clear is not, so the call
        belongs to whoever is watching the swarm.
        """
        if self.grid is None or self.leader_pose is None:
            return

        for who, point in self.plan_of_the_station():
            pose = (self.leader_pose if who == self.leader_name
                    else next((m["pose"] for m in self.crew
                               if m["name"] == who), None))

            if pose is None:
                continue

            run = math.hypot(point["x"] - pose[0], point["y"] - pose[1])

            if run < 1e-3:
                continue

            ### Every 5 cm, which is the map's own resolution: finer only
            ### samples the same cell twice.

            steps = max(1, int(run / 0.05))
            hits = 0

            for i in range(1, steps + 1):
                t = i / float(steps)
                if self.grid.point_occupied(pose[0] + t * (point["x"] - pose[0]),
                                            pose[1] + t * (point["y"] - pose[1])):
                    hits += 1

            if hits:
                self.get_logger().warn(
                    "%s has %.2f m of occupied map on its straight line to %s "
                    "(%d of %d samples). These drives do not plan around "
                    "walls: watch it, and stop the run if it heads into one."
                    % (who, hits * 0.05, point["name"], hits, steps))

    def not_yet_formed(self):
        """
        The followers that are not yet standing in their slots.

        Return:

            (List String) = their names, empty when the swarm is formed
        """
        if self.formation is None or self.leader_pose is None:
            return [m["name"] for m in self.crew]

        chain = chain_of(self.formation, self.spacing, self.sign_x, self.sign_y,
                         self.robots)

        behind = []

        for member in self.crew:
            if member["pose"] is None:
                behind.append(member["name"])
                continue

            dx, dy = chain[member["chain"]]
            away = math.hypot(self.leader_pose[0] + dx - member["pose"][0],
                              self.leader_pose[1] + dy - member["pose"][1])

            if away > self.formed_tolerance:
                behind.append(member["name"])
                continue

            ### Formed also means the avoidance law is quiet about it.
            ###
            ### The tolerance is a radius around the slot, so it accepted a
            ### follower 0.40 m INSIDE its slot just as readily as 0.40 m
            ### outside: 1.162 - 0.40 = 0.762 m from the robot ahead, while the
            ### law bends from 0.94 m and is hard at 0.90 m. Every link between
            ### 0.762 m and 0.94 m was formed and a violation in the same
            ### breath. On 2026-11-03 the regroup closed at 0.769 m and 0.830 m,
            ### the mission announced "Formed in Line_y", and CIC's own state
            ### read "giving way to labrovis (parked), 0.11 m of air between the
            ### bodies" at that same moment. A swarm is not formed while the law
            ### is still pushing it apart.

            bend = getattr(self, "teammate_bend", 0.0)

            if bend > 0.0:
                ahead = self.pose_ahead_of(member)

                if ahead is not None:
                    link = math.hypot(ahead[0] - member["pose"][0],
                                      ahead[1] - member["pose"][1])

                    if link < bend:
                        behind.append(member["name"])

        return behind

    def watch_for_loss(self):
        """
        Notices a robot the swarm can no longer place, and gives up on it.

        Driven by the absence of a pose and by nothing else, so a namespace
        killed from the console, a robot that drops off the network and the
        injected loss of lose_robot all arrive here by the same road. A robot
        is only watched once it has been seen at least once: at start-up TF is
        not ready for a second or two and a watch without that guard declares
        the whole swarm lost before it has moved.

        The watch also trusts its own clock only while the control loop is
        running at its rate. A cycle longer than pose_timeout_s is long enough
        to make every pose in the swarm read as missing on its own, whatever
        the robots are doing: the operator prompts in this node are blocking
        reads, and while one is open no transform is received, so the newest
        one in the buffer simply gets old. A stall of that size therefore
        proves nothing about any robot and the count starts again from it. It
        does not weaken the real detection it is there for, because a robot
        that drops off the network leaves the loop running at full rate and
        only its own lookups failing.

        Return:

            none
        """
        now = time.time()

        ### 10 Hz nominal, so pose_timeout_s is fifteen cycles. Nothing but a
        ### stall reaches it.

        stalled = (self.stepped_at is not None
                   and now - self.stepped_at > self.pose_timeout)

        self.stepped_at_before = self.stepped_at
        self.stepped_at = now

        if stalled:
            ### Said out loud. A watch that quietly refuses to judge is a watch
            ### nobody can tell apart from one that is not running, and this is
            ### also the only record of how long the swarm stood unattended.

            self.get_logger().info(
                "The loop stopped for %.1f s, which is longer than the %.1f s "
                "a pose stays good for, so every pose reads as missing. "
                "Nothing is concluded from it and the watch starts again."
                % (now - self.stepped_at_before, self.pose_timeout))
            self.blind_since.clear()
            return

        watched = [(member["name"], member["pose"]) for member in self.crew]
        watched.append((self.leader_name, self.leader_pose))

        for name, pose in watched:
            if pose is not None:
                self.last_seen[name] = pose
                self.blind_since.pop(name, None)
                continue

            if name not in self.last_seen or name in self.lost:
                continue

            since = self.blind_since.setdefault(name, now)

            if now - since >= self.lost_after:
                self.declare_lost(name, "no pose for %.1f s" % (now - since))

    def declare_lost(self, name, reason):
        """
        Takes a robot out of the swarm and leaves its body on the floor.

        Order matters here. The robot is stopped first, while its publisher
        still exists, because a robot that is dropped mid-command keeps the
        last velocity it was given until something else stops it. Its last
        pose is kept before the record goes, because that pose is what the
        clearance checks will drive around for the rest of the run. Only then
        is the crew rebuilt.

        Arguments:

            name   (String) = the robot to give up on
            reason (String) = what to write in the log

        Return:

            none
        """
        if name in self.lost:
            return

        command = self.publisher_of(name)

        if command is not None:
            for _ in range(5):
                command.publish(Twist())
                time.sleep(0.02)

        self.lost.append(name)
        self.ghosts[name] = self.last_seen.get(name)
        self.blind_to.add(name)

        where = self.ghosts[name]
        self.get_logger().warn(
            "%s is lost (%s). It is left at %s and the swarm will drive "
            "around it."
            % (name, reason,
               "(%.2f, %.2f)" % (where[0], where[1]) if where else "an unknown pose"))
        self.note("%s lost: %s" % (name, reason))

        if name == self.leader_name:
            self.promote_new_leader(name)
            return

        self.recrew([member["name"] for member in self.crew
                     if member["name"] != name],
                    "%s lost" % name)

    def promote_new_leader(self, dead):
        """
        Hands the head of the chain to the follower nearest the failed leader.

        The criterion is the one the methodology states: proximity to the
        robot that failed. It is read against the pose the leader was last
        seen at, not against where it would have been, because the swarm
        stopped commanding it the moment it went blind and the bridge holds a
        robot that is given nothing within half a second. The body is within a
        few centimetres of where it failed, and that is the geometry the rule
        is meant to read.

        What has to move with the role. The leader is not a crew record: its
        pose, its covariance, its track and its publisher are fields of the
        node, because one robot is driven differently from the rest. Promoting
        a follower means filling those fields from its record and then taking
        that record out of the crew, which is why this is not simply a call to
        recrew.

        The track is NOT carried over. The old leader's track is the path a
        robot took that is no longer in the swarm, and every follower retraces
        the one ahead of it; handing it to the new head would have the
        survivor retrace a dead robot.

        Arguments:

            dead (String) = the leader that failed

        Return:

            none
        """
        candidates = [member for member in self.crew
                      if member["name"] != dead and member["name"] not in self.lost]

        if not candidates:
            self.hold_everyone()
            self.get_logger().error(
                "%s was lost and there is no follower left to take over. The "
                "mission stops here." % dead)
            self.note("leader lost with no follower to promote")
            self.enter("done")
            return

        where = self.ghosts.get(dead)

        if where is None:
            ### Without a pose for the failed leader there is nothing to
            ### measure proximity against. The inner link of the chain is the
            ### robot that was nearest it while the chain was formed, which is
            ### the same answer the rule gives whenever it can be computed.

            chosen = max(candidates, key=lambda m: m["chain"])
            how = "no pose for %s, so the inner link of the chain takes over" % dead

        else:
            def gap(member):
                there = member["pose"] or self.last_seen.get(member["name"])

                if there is None:
                    return 99.0

                return math.hypot(there[0] - where[0], there[1] - where[1])

            chosen = min(candidates, key=gap)
            how = "nearest %s at %.3f m" % (dead, gap(chosen))
            self.get_logger().info(
                "Promotion by proximity to %s: %s."
                % (dead, ", ".join("%s %.3f m" % (m["name"], gap(m))
                                   for m in candidates)))

        name = chosen["name"]

        ### The head's points go with the head. Chained through answers_for so
        ### that a second promotion inherits the points of the robot the first
        ### one was already answering for, rather than the points of a robot
        ### that is itself no longer in the swarm.

        self.answers_for[name] = self.answers_for.get(dead, dead)

        self.leader_name = name
        self.leader_command = chosen["command"]
        self.leader_pose = chosen["pose"] or self.last_seen.get(name)
        self.leader_sigma = chosen["sigma"]
        self.leader_track = []

        ### It is being driven as the head now, not towards a slot or a point
        ### it was sent to as a follower.

        self.going_to.pop(name, None)
        self.straight.pop(name, None)

        ### The phase it is in was timed for the robot that used to be driving
        ### it, and the new head starts from its own inspection point.

        self.phase_started = time.time()

        self.get_logger().warn(
            "%s is the leader now (%s). %s stays where it fell. From here %s "
            "inspects the points surveyed with %s, and its own are covered "
            "like any other point left without a robot."
            % (name, how, dead, name, self.answers_for[name]))
        self.note("%s promoted to leader after %s was lost" % (name, dead))

        self.recrew([member["name"] for member in self.crew
                     if member["name"] not in (dead, name)],
                    "%s lost, %s promoted" % (dead, name))

    def inject_loss_here(self):
        """
        The failure this run was launched to produce, if this is its station.

        Nothing is faked beyond the cause. The name goes into blind_to, the
        transform lookup starts returning None for it, and watch_for_loss
        finds it lost_after_s later exactly as it would find a robot whose
        namespace had been killed. The robot is stopped first and then left
        alone: it stays powered, parked and in the way.

        Return:

            (Bool) = whether the loss was injected on this call
        """
        if not self.lose_robot or self.lose_robot in self.blind_to:
            return False

        if self.lose_at and self.lose_at != self.lab_now:
            return False

        command = self.publisher_of(self.lose_robot)

        if command is None:
            self.get_logger().error(
                "lose_robot names %s, which is not in this swarm."
                % self.lose_robot)
            self.lose_robot = ""
            return False

        for _ in range(5):
            command.publish(Twist())
            time.sleep(0.02)

        self.blind_to.add(self.lose_robot)
        self.get_logger().warn(
            "%s is being dropped from the swarm now, at %s, with its "
            "inspection of this station already done. It stays where it is."
            % (self.lose_robot, self.lab_now))
        self.note("loss injected: %s at %s" % (self.lose_robot, self.lab_now))
        return True

    def on_reserve(self, message):
        """Covariance of the robot waiting to join; its pose comes from TF."""
        self.join_sigma = math.sqrt(max(message.pose.covariance[0],
                                        message.pose.covariance[7], 0.0))

    def say_join(self, key, message):
        """
        Says why the robot waiting to join has not been admitted, now and then.

        Rate limited per reason and NOT compared by text, which is how the
        first version of this was written and why run join_2 of 2026-11-15
        logged the same refusal 359 times in 47 s and came out at 101 KB. The
        message carries the distances, the distances change every cycle, and
        so the test for "have I already said this" was never true. The reason
        is the thing that is standing, not the sentence, so the reason is what
        is kept.

        Said again every join_say_every seconds while it still holds, because
        the numbers in it are the operator's only view of how close the robot
        is to being let in, and a single line at the start of a two-minute
        leg is not a view of anything.

        Arguments:

            key     (String) = what is standing in the way
            message (String) = the sentence to write
        """
        now = time.time()

        if now - self.join_said.get(key, 0.0) < self.join_say_every:
            return

        self.join_said[key] = now
        self.get_logger().warn(message)

    def watch_for_join(self):
        """
        Admits the robot held in reserve when the swarm reaches it.

        The mirror of watch_for_loss, and written against the same fact. A
        robot leaves the swarm when it can no longer be placed; it joins when
        it can be placed and the swarm is beside it. Nothing is faked on this
        side either: the robot is a real one, parked and powered, that the
        chain has simply not been told about, and admitting it is the same
        rebuild a loss performs in the other direction.

        What has to be true, and why each one is not optional:

            placeable     a pose from TF, fresh by pose_timeout_s. Without it
                          the robot cannot be driven to a slot and the chain
                          would hold for a robot that will never arrive.

            localised     its covariance under the station's own limit. A
                          robot admitted on a 0.71 m estimate is one the
                          sigma gate then refuses to drive, so it would be
                          admitted into the chain and immediately stick.

            near          within join_radius_m of the leader, which is what
                          makes this a join and not a teleport: the robot
                          takes the tail slot, and the tail slot is behind
                          the swarm that is passing it.

            clear         not already inside the contact gate of a robot in
                          the swarm. Admitting a body that is touching one
                          starts the new chain in the state the gate exists
                          to prevent, and the pair would freeze nose to nose.

        Refused for a robot the swarm has declared lost. Bringing one of
        those back is a different thing from admitting a robot that was never
        in the chain: its name is in blind_to and its body is a ghost in
        every clearance check, and clearing those is the operator's decision
        and not this watch's.

        Return:

            none
        """
        if not self.join_robot:
            return

        if (self.join_robot == self.leader_name
                or self.join_robot in self.follower_names):
            return

        if self.join_robot in self.lost:
            self.get_logger().error(
                "join_robot names %s, which this swarm has already declared "
                "lost. A robot that failed is not readmitted by this watch: "
                "its body is still a ghost in every clearance check. Nothing "
                "will be joined on this run."
                % self.join_robot)
            self.note("join refused: %s is lost" % self.join_robot)
            self.join_robot = ""
            return

        if self.join_at and self.join_at != self.lab_now:
            return

        ### Only where a crew change cannot land in the middle of something
        ### that was planned for the old crew. dispatch and inspect hold a
        ### plan built from the crew and an index into it, and return is the
        ### leader driving away from a station the others have finished; a
        ### robot arriving in any of those changes who owns which point while
        ### the station is being worked. Everything else here is the chain
        ### being formed, held or driven, which is what a rebuild does anyway.

        if self.phase not in ("close_up", "formation", "travel",
                              "regroup", "reform", "route"):
            return

        there = self.pose_from_tf(self.join_robot)

        if there is None:
            self.say_join(
                "pose",
                "%s is held in reserve but has no pose, so it cannot be "
                "admitted. Check that its stack is up and that it has been "
                "given a position estimate." % self.join_robot)
            return

        if self.leader_pose is None:
            return

        gap = math.hypot(there[0] - self.leader_pose[0],
                         there[1] - self.leader_pose[1])

        if gap > self.join_radius:
            return

        ### From here the swarm is beside it, so a refusal is a thing the
        ### operator standing there needs to hear rather than a state the
        ### watch is simply waiting out.

        if self.join_sigma is None:
            self.say_join(
                "sigma",
                "%s is %.2f m away and could join, but AMCL has never "
                "published a covariance for it. The filter only updates when "
                "the robot moves: drive it half a metre and it will be "
                "admitted on the next pass." % (self.join_robot, gap))
            return

        if self.join_sigma > self.max_sigma:
            self.say_join(
                "sigma",
                "%s is %.2f m away and could join, but its localisation is "
                "uncertain, sigma %.2f m against the %.2f m this room "
                "allows. It is not admitted."
                % (self.join_robot, gap, self.join_sigma, self.max_sigma))
            return

        room = self.room_around(self.join_robot, there)

        if room < self.body_margin:
            self.say_join(
                "room",
                "%s is %.2f m away and could join, but it has only %.2f m of "
                "air to the nearest body, below the %.2f m gate. Admitting it "
                "would start the chain already touching. Move it clear."
                % (self.join_robot, gap, room, self.body_margin))
            return

        slot, reach = self.tail_slot_for_newcomer(there)

        if slot is None:
            self.say_join(
                "slot",
                "%s is %.2f m away and could join, but the chain has not "
                "settled on a formation yet, so there is no slot to put it "
                "in." % (self.join_robot, gap))
            return

        if reach > self.join_slot:
            self.say_join(
                "slot",
                "%s is %.2f m from the leader but %.2f m from the %s slot it "
                "would take, at (%.2f, %.2f), against a %.2f m limit. It is "
                "near the swarm and not near a place in it, so it waits."
                % (self.join_robot, gap, reach, self.formation,
                   slot[0], slot[1], self.join_slot))
            return

        if self.grid is not None:
            air = self.grid.clearance(slot[0], slot[1])

            if air < self.body_radius:
                self.say_join(
                    "slot",
                    "%s is %.2f m from the leader, but the %s slot it would "
                    "take, at (%.2f, %.2f), has %.2f m of clearance against a "
                    "body needing %.2f m. The chain this robot would make does "
                    "not fit where the chain is standing. It waits."
                    % (self.join_robot, gap, self.formation, slot[0], slot[1],
                       air, self.body_radius))
                return

        self.admit_newcomer(there, gap, slot, reach)

    def tail_slot_for_newcomer(self, there):
        """
        Where the reserve robot would stand, and how far that is from it.

        Read for a chain one robot LONGER than the present one, because that
        is the chain the admission would make. A pair holding Line_x in a
        corridor is in a formation that fits a pair; the slot this returns is
        the one that does not exist until the robot is let in.

        The tail is chain index 0, the far end of the offsets chain_of lays
        out from the leader backwards.

        Arguments:

            there (Tuple) = x, y, yaw of the reserve robot

        Return:

            (Tuple, Float) = the slot in map metres and the distance to it,
                             or (None, None) when no formation is held yet
        """
        if self.formation is None or self.leader_pose is None:
            return None, None

        chain = chain_of(self.formation, self.spacing, self.sign_x,
                         self.sign_y, self.robots + 1)

        dx, dy = chain[0]
        slot = (self.leader_pose[0] + dx, self.leader_pose[1] + dy)

        return slot, math.hypot(slot[0] - there[0], slot[1] - there[1])

    def admit_newcomer(self, there, gap, slot, reach):
        """
        Puts the reserve robot at the tail of the chain.

        At the tail and nowhere else. The chain is numbered from the leader
        outwards and every follower retraces the track of the one ahead of
        it, so inserting a robot in the middle would hand an existing
        follower a new robot to follow and a track that robot has not laid.
        The tail is the one place a robot can be added without changing
        anybody else's neighbour, which is the same reason losing the tail is
        the cheapest loss.

        The points follow from the crew. plan_of_the_station reads
        follower_names, so from the next station the newcomer is sent to the
        point it was surveyed with, and the second pass that was covering
        that point while the swarm was short stops being owed.

        Arguments:

            there (Tuple) = x, y, yaw of the newcomer
            gap   (Float) = metres from the leader when it was admitted
            slot  (Tuple) = the tail slot it is admitted into
            reach (Float) = metres from the newcomer to that slot

        Return:

            none
        """
        name = self.join_robot

        self.get_logger().warn(
            "%s joins the swarm now, at the tail, %.2f m from the leader in "
            "%s with sigma %.2f m. It was parked at (%.2f, %.2f), %.2f m from "
            "the %s slot at (%.2f, %.2f) that it takes. The chain is %d "
            "robots from here and the selector moves to the network trained "
            "for that size."
            % (name, gap, self.lab_now, self.join_sigma, there[0], there[1],
               reach, self.formation, slot[0], slot[1], self.robots + 1))
        self.note("%s joined at %s, %.2f m from the leader, %.2f m from its "
                  "%s slot" % (name, self.lab_now, gap, reach, self.formation))

        ### Before the rebuild, so that the first cycle of the new chain is
        ### not also the cycle in which the watch declares the newcomer
        ### missing for never having been seen.

        self.last_seen[name] = there

        self.recrew([member["name"] for member in self.crew] + [name],
                    "%s joined" % name)

        ### The crew record carries a subscription of its own now, so the
        ### reserve watch has nothing left to tell anyone.

        if self.join_watch is not None:
            self.destroy_subscription(self.join_watch)
            self.join_watch = None

        ### The phase was timed for a swarm that did not have to wait for
        ### this robot to close up. A leg in particular is held the moment
        ### the column parts, and it parts as soon as the tail is added.

        self.phase_started = time.time()
        self.join_robot = ""

    def next_point_to_cover(self):
        """
        A point of this station that no robot of the swarm is registered for.

        Each point belongs to the robot it was surveyed with, so when that
        robot is gone its point has nobody. It is covered by a survivor in a
        pass of its own rather than being dropped, and the pose it is driven
        to is the one that was recorded, unchanged.

        Asked of the same owners plan_of_the_station assigns, so the two
        cannot disagree about what has a robot. After a promotion the head's
        points are answered for and the new head's own are the ones owed.

        Return:

            (Dict) or None = the next point still owed, or None
        """
        if not self.crew:
            return None

        here = self.point_owners()

        for point in self.station["points"]:
            if point.get("recorded_with") in here:
                continue

            if point["name"] in self.covered_here:
                continue

            return point

        return None

    def dispatch_phase(self):
        """One robot at a time, to its own point, in the station's order."""
        plan = self.extra_plan or self.plan_of_the_station()

        if self.leg >= len(plan):
            self.hold_everyone()
            self.inspect_from = None
            self.enter("inspect")
            return

        who, point = plan[self.leg]
        self.hold_everyone(except_for=who)
        self.going_to[who] = point["name"]

        ### A point may ask to be driven at in a straight line, with the
        ### teammate avoidance and the contact gate both switched off for that
        ### run only. south_centre at laboratorio_3 is the one that needs it:
        ### it sits in a slot whose only approach passes the robot standing on
        ### middle_east at 0.78 m, inside the 1.05 m band, and on 2026-11-12
        ### five runs died on that approach. Three different things stopped it
        ### there -- the contact gate freezing it at 0.05 m of air, the law
        ### orbiting at "going around (36 % speed)" for 150 s without closing a
        ### metre, and the go_to spin -- while the floor beside it was 1.4 m
        ### wider than the robot. The operator drives this station in sight of
        ### the robots and asked for the law to be taken out of the way here.
        ###
        ### It is per point and never global. Switching it on anywhere else is
        ### a separate decision, and every other run keeps both protections.

        self.straight[who] = bool(point.get("no_avoidance", False))

        there, doing = self.go_to(who, point["x"], point["y"], point["yaw"])

        if there:
            self.get_logger().info("%s is on %s" % (who, point["name"]))
            self.note("%s reached %s" % (who, point["name"]))
            self.covered_here.add(point["name"])
            self.leg += 1
            self.phase_started = time.time()
            return

        if time.time() - self.phase_started > self.leg_timeout:
            self.hold_everyone()
            self.get_logger().error(
                "%s did not reach %s in %.0f s (%s). The mission stops here."
                % (who, point["name"], self.leg_timeout, doing))
            self.note("timed out sending %s to %s" % (who, point["name"]))
            self.enter("done")

    def inspect_phase(self):
        """Everyone holds, for the station's window, counted from the last arrival."""
        self.hold_everyone()

        if self.inspect_from is None:
            self.inspect_from = time.time()
            ### Not "all three": a swarm that has lost a robot inspects with
            ### two, and the second pass over a point left without a robot
            ### inspects with the one that went there standing in place.

            self.get_logger().info(
                "Everyone is in place (%d robots). Inspecting for %.0f s."
                % (1 + len(self.follower_names),
                   self.station["inspect_seconds"]))

            if self.tape_at_inspection:
                self.ask_tape("TAPE, with the swarm on its inspection points.")
                self.inspect_from = time.time()

        held = time.time() - self.inspect_from

        if held >= float(self.station["inspect_seconds"]):
            self.note("inspection held for %.1f s" % held)

            ### The station is done, which is the moment the failure is
            ### injected: the robot has inspected its own point and the others
            ### are standing on theirs.

            self.inject_loss_here()

            ### A point left without a robot is covered now, by the tail of
            ### what is left of the chain, in a pass of its own. Returning to
            ### the inspect phase afterwards gives that point the same hold
            ### and the same tape reading as every other.

            owed = self.next_point_to_cover()

            if owed is not None:
                who = self.crew[-1]["name"]
                self.get_logger().info(
                    "%s has nobody left to inspect it. Sending %s there "
                    "before the swarm regroups." % (owed["name"], who))
                self.note("%s covers %s" % (who, owed["name"]))
                self.extra_plan = [(who, owed)]
                self.leg = 0
                self.inspect_from = None
                self.enter("dispatch")
                return

            self.extra_plan = None
            self.enter("return")

    def return_phase(self):
        """The leader goes to the regroup point; the followers wait."""
        point = self.station["regroup"]
        self.hold_everyone(except_for=self.leader_name)
        self.going_to[self.leader_name] = "regroup"

        there, doing = self.go_to(self.leader_name, point["x"], point["y"],
                                  point["yaw"])

        if there:
            self.note("leader on the regroup point")
            self.leg = 0
            self.enter("regroup")
            return

        if time.time() - self.phase_started > self.leg_timeout:
            self.hold_everyone()
            self.get_logger().error(
                "The leader did not reach the regroup point in %.0f s (%s)."
                % (self.leg_timeout, doing))
            self.note("timed out returning the leader")
            self.enter("done")

    def regroup_phase(self):
        """
        The followers take their slots around the parked leader, one at a time.

        The formation is the one the selector asks for where the leader is
        standing, read once on arriving rather than every cycle: the swarm is
        not travelling any more, so there is nothing for it to change its mind
        about, and a formation that changed halfway through a regroup would
        send the robot already placed somewhere else.
        """
        ### The leader has moved since the formation phase set this, and that
        ### phase is not running any more to refresh it. Reading it here is not
        ### a nicety: the slots are built on it, so a stale pose would place the
        ### whole formation where the leader used to be.

        self.leader_pose = self.pose_from_tf(self.leader_name)

        if self.leader_pose is None:
            self.hold_everyone()
            self.note("no fresh pose for the leader, cannot place the slots")
            return

        if self.formation is None or self.leg == 0:
            x_max, y_max, area = self.grid.descriptors(self.leader_pose[0],
                                                       self.leader_pose[1])
            choice, _ = selector(self.weights, area, x_max, y_max)

            ### And if there is a leg to drive next, the swarm forms in the
            ### shape that leg needs rather than the one the room allows.
            ###
            ### A regroup is not an end in itself, it is the preparation for
            ### leaving. Forming in the room's own answer and changing shape
            ### afterwards means the followers swap places, and they swap them
            ### next to each other. At the vision and robotics regroup the room
            ### asks for n-gone, which puts the two followers 1.643 m apart on a
            ### diagonal, while the leg north wants Line_y, which puts them
            ### 1.162 m apart in a line: getting from one to the other crosses
            ### the tail over the robot ahead of it. On 2026-11-01 that was done
            ### while the leader was already pulling away and the two met, by
            ### 0.45 m at the worst of it. Line_y clears 0.71 m at that pose, so
            ### there was never any need to form n-gone there first.

            leaving = self.formation_of_next_leg()

            if leaving is not None and leaving != choice:
                self.say_once("regroup_formation",
                              "The room asks for %s; forming %s instead, which "
                              "is what the next leg needs." % (choice, leaving))
                choice = leaving

            self.formation = choice

            ### The slots are laid out on the map's axes, and which side counts
            ### as behind is decided by the signs. While the swarm travels those
            ### come from the direction the leader is MOVING, which is right:
            ### the formation trails it.
            ###
            ### Here it is not. The leader has arrived, turned to the heading
            ### its regroup point was recorded with, and stopped, so the
            ### travelling signs are left over from a journey that ended and
            ### have nothing to do with where it is now facing. On 2026-10-30
            ### that put the whole chain in FRONT of the leader. Facing is the
            ### only reference a stationary leader has, so the signs are taken
            ### from it and the followers fall in behind, which is what a
            ### regroup means.

            yaw = self.leader_pose[2]

            ### Unless there is a leg to drive next, in which case the chain is
            ### formed on the side it will need rather than the side the pose
            ### happens to face.
            ###
            ### At the automation laboratory the regroup pose faces +87.6 deg
            ### and its onward leg leaves south west. Forming behind the facing
            ### and then setting off mirrors the whole chain across the leader
            ### in the first metre, in the tightest place of the leg: replayed,
            ### the tail crossed to the other side and came within 0.05 m of a
            ### wall. Taking the signs from where the route goes costs nothing
            ### and the swarm leaves already pointing the right way.

            leaving = self.departure_bearing()

            if leaving is not None:
                yaw = leaving

            self.sign_x = 1 if math.cos(yaw) >= 0.0 else -1
            self.sign_y = 1 if math.sin(yaw) >= 0.0 else -1

            self.say_once(
                "regroup_chain",
                "Regrouping in %s behind the leader, which faces %.0f deg, so "
                "the chain runs to %s and %s."
                % (self.formation, math.degrees(yaw),
                   "-x" if self.sign_x > 0 else "+x",
                   "-y" if self.sign_y > 0 else "+y"))

        chain = chain_of(self.formation, self.spacing, self.sign_x, self.sign_y,
                         self.robots)

        ### Nearest the leader first, so the far robot keeps its spacing from a
        ### neighbour that is already where it belongs.

        order = self.filling_order(chain)

        if self.leg >= len(order):
            self.hold_everyone()
            self.note("regrouped in %s, station finished" % self.formation)
            self.station_done = True

            ### With a tour loaded the swarm leaves on its own. Without one it
            ### holds formation behind whoever drives it, which is what this
            ### phase did before the routes existed.

            index = self.leg_leaving(self.lab_now, after=self.tour_leg)

            if index is not None:
                self.get_logger().info(
                    "Regrouped in %s. Leaving %s on leg %d."
                    % (self.formation, self.lab_now,
                       self.tour["legs"][index]["leg"]))
                self.take_leg(index)
                return

            self.get_logger().info(
                "Regrouped in %s. The station is finished: drive the leader "
                "away and the swarm will hold formation behind it. Ctrl+C when "
                "you are done." % self.formation)
            self.enter("travel")
            return

        member = order[self.leg]
        self.hold_everyone(except_for=member["name"])

        dx, dy = chain[member["chain"]]
        slot_x = self.leader_pose[0] + dx
        slot_y = self.leader_pose[1] + dy

        there, doing = self.go_to(member["name"], slot_x, slot_y,
                                  self.leader_pose[2])

        if there:
            self.get_logger().info("%s is in its %s slot"
                                   % (member["name"], self.formation))
            self.note("%s took its %s slot" % (member["name"], self.formation))
            self.leg += 1
            self.phase_started = time.time()
            return

        if time.time() - self.phase_started > self.leg_timeout:
            self.hold_everyone()
            self.get_logger().error("%s did not reach its slot in %.0f s (%s)."
                                    % (member["name"], self.leg_timeout, doing))
            self.note("timed out regrouping %s" % member["name"])
            self.enter("done")

    # ---------------------------------------------------------------- outputs

    def finish(self):
        """Stops everything and writes both accounts."""
        self.hold_everyone()

        if self.mission_rows:
            self.rows.extend(self.mission_rows)

        FormationPilot.finish(self)


def main():
    ### Same reason as the pilot: rclpy's own handler tears the context down
    ### before the stop command can reach the robots.

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    node = InspectionMission()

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
