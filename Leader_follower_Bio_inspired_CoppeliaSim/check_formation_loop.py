#!/usr/bin/env python3
"""
check_formation_loop.py

Runs the whole follower loop over the real map, with the repository's law.

What this closes
----------------
Swarm_Controller_Bioinspired was checked one call at a time: from 0.6 m, 3 m and
8 m off its slot, in each formation, every call moved the follower closer. That
is not the same claim as "the loop converges, holds station and does not
oscillate", and the second is the one that matters on a floor. check_avoidance_
on_map.py does close a loop, but around its own copy of the avoidance law, not
around the controller the article is about.

So this drives a scripted leader along a route through the building and lets the
real pieces do the rest: the trained selector reads the descriptors at the
leader and names a formation, the whole-swarm rule decides when the switch is
adopted, Swarm_Controller_Bioinspired places the follower, and the same heading
law the ROS2 node uses drives it there.

What it reports is what the protocol asks for: where the formation changed, the
error held against the slot, the closest the pair came, and whether the heading
chattered.

Kinematics only. No mass, no slip, no skid-steer asymmetry, and a leader that
follows its waypoints perfectly. A loop that fails here fails on the floor; one
that works here still has to be driven.

Usage:
    python check_formation_loop.py
    python check_formation_loop.py --law proportional
    python check_formation_loop.py --trace loop.csv

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..",
                                "install", "pioneer_aria_slam", "lib",
                                "pioneer_aria_slam"))

import Libraries.Occupancy_Grid as OG
import Libraries.Swarm_controller_coppeliasim as SW

from formation_pilot import FORMATIONS, load_weights, offset_of, selector, wrap


RADIUS_BODY_M = 0.280
SPEED_MAX_MS = 0.25
TURN_MAX_RADS = 0.6
GAIN_LINEAR = 0.8
GAIN_ANGULAR = 1.5
TURN_DEADBAND_RAD = 0.15
TOLERANCE_M = 0.10
ALIGN_RAD = 0.5
PERIOD_S = 0.05

LEADER_SPEED_MS = 0.15
SWITCH_CONFIRMATIONS = 5
RELAX_WAIT_S = 20.0
SEGMENT_STEP_M = 0.20
DIRECTION_DEADBAND_M = 0.5

### The floor formation_pilot refuses to drive below. Simulating it here is the
### point: a gate that stops the follower at the worst moment is only safe if
### the pair recovers afterwards instead of deadlocking.

MIN_SEPARATION_M = 0.70


def route_clear(grid, waypoints):
    """Warns about any waypoint a body would not fit at."""
    bad = [(x, y, grid.clearance(x, y)) for x, y in waypoints
           if grid.clearance(x, y) < RADIUS_BODY_M]
    for x, y, clear in bad:
        print("  WARNING: leader waypoint (%+.2f, %+.2f) has %.2f m of clearance"
              % (x, y, clear))
    return not bad


class Loop:

    def __init__(self, grid, weights, law):
        self.grid = grid
        self.weights = weights
        self.law = law
        self.swarm = SW.Swarm_Controller()
        self.spacing = SW.DISTANCE_FORMATION_M

        self.formation = None
        self.candidate = None
        self.confirmations = 0
        self.relax_waiting = 0
        self.sign_x, self.sign_y = 1, 1
        self.last_direction_point = None
        self.last_detour = None

    # ------------------------------------------------------------- selector

    def choose(self, x, y):
        x_max, y_max, area = self.grid.descriptors(x, y)
        return selector(self.weights, area, x_max, y_max)[0]

    def update_direction(self, x, y):
        if self.last_direction_point is None:
            self.last_direction_point = (x, y)
            return
        dx = x - self.last_direction_point[0]
        dy = y - self.last_direction_point[1]
        if abs(dx) > DIRECTION_DEADBAND_M:
            self.sign_x = 1 if dx > 0 else -1
            self.last_direction_point = (x, self.last_direction_point[1])
        if abs(dy) > DIRECTION_DEADBAND_M:
            self.sign_y = 1 if dy > 0 else -1
            self.last_direction_point = (self.last_direction_point[0], y)

    def relax_confirmed(self, leader, follower):
        steps = max(1, int(math.hypot(leader[0] - follower[0],
                                      leader[1] - follower[1]) / SEGMENT_STEP_M))
        for i in range(steps + 1):
            share = i / float(steps)
            px = follower[0] + (leader[0] - follower[0]) * share
            py = follower[1] + (leader[1] - follower[1]) * share
            if self.grid.point_occupied(px, py) or self.choose(px, py) != "n-gone":
                return False
        return True

    def update_formation(self, choice, leader, follower):
        if self.formation is None:
            self.formation = self.candidate = choice
            self.confirmations = SWITCH_CONFIRMATIONS
            return True

        if choice == self.formation:
            self.candidate, self.confirmations, self.relax_waiting = choice, 0, 0
            return False

        if choice == "n-gone" and not self.relax_confirmed(leader, follower):
            self.relax_waiting += 1
            if self.relax_waiting * PERIOD_S < RELAX_WAIT_S:
                self.candidate, self.confirmations = None, 0
                return False

        if choice == self.candidate:
            self.confirmations += 1
        else:
            self.candidate, self.confirmations = choice, 1

        if self.confirmations >= SWITCH_CONFIRMATIONS:
            self.formation = choice
            self.confirmations = self.relax_waiting = 0
            return True

        return False

    # ------------------------------------------------------------- the slot

    def reachable(self, follower, target):
        """
        Whether a body fits along the straight line from here to the slot.

        segment_free reads the occupancy grid now, so this is the real building.
        """
        return self.swarm.segment_free(None, follower[0], follower[1],
                                       target[0], target[1], RADIUS_BODY_M)

    def on_track(self, track, follower):
        """
        The point of the leader's own track the follower should be heading for.

        The formation offsets are straight lines from the neighbour, which is
        right in the open and wrong at a doorway: once the leader is through,
        the straight line to the slot crosses the wall and the follower drives
        into it. The leader has already shown that the opening exists by going
        through it, so when the direct line is blocked the follower aims at the
        furthest point of that track it can still reach directly, which is the
        doorway itself while it is the only way through.

        Arguments:

            track    (List Tuple) = where the leader has been, oldest first
            follower (List Float) = the follower

        Return:

            (Float, Float) or None = the point to aim for
        """
        for point in reversed(track):
            if self.reachable(follower, point):
                self.last_detour = point
                return point

        ### Nothing on the track can be reached from here. This happens after
        ### the follower is held for a moment at a doorway: the leader goes
        ### through, the geometry moves on, and the follower is left where no
        ### part of the route is in a straight line. Returning None sent it back
        ### to aiming at the slot through the wall, and it stayed there for the
        ### remaining 340 s. The last point that did work is still the way out,
        ### because the follower has not moved since it was reachable.

        return self.last_detour

    def slot(self, leader, follower, follower_yaw):
        if self.law == "bioinspired":
            new_x, new_y, _ = self.swarm.Swarm_Controller_Bioinspired(
                [follower[0], leader[0]], [follower[1], leader[1]], 0,
                self.formation, "PSO", (self.sign_x, self.sign_y),
                phi_robot=follower_yaw, readings_ir=None)
            return new_x, new_y

        offset_x, offset_y = offset_of(self.formation, self.spacing,
                                        self.sign_x, self.sign_y)
        return leader[0] - offset_x, leader[1] - offset_y

    def nominal_slot(self, leader):
        """Where the formation says the follower belongs, for the error."""
        offset_x, offset_y = offset_of(self.formation, self.spacing,
                                        self.sign_x, self.sign_y)
        return leader[0] - offset_x, leader[1] - offset_y


def run(grid, weights, law, waypoints, trace=None, limit_s=400.0,
        follow_track=False, gate=False):
    loop = Loop(grid, weights, law)

    leader = list(waypoints[0])
    target_index = 1

    follower = [waypoints[0][0], waypoints[0][1] - SW.DISTANCE_FORMATION_M]
    yaw = math.atan2(waypoints[1][1] - leader[1], waypoints[1][0] - leader[0])

    track = [(follower[0], follower[1])]
    changes, errors, rows = [], [], []
    contacts = 0
    gated_steps = 0
    reversals = 0
    previous_turn = 0.0
    closest_pair = 99.0
    least_clearance = 99.0

    for step in range(int(limit_s / PERIOD_S)):

        ### ------------------------------------------------- the leader
        if target_index < len(waypoints):
            goal = waypoints[target_index]
            reach = math.hypot(goal[0] - leader[0], goal[1] - leader[1])
            if reach < 0.10:
                target_index += 1
            else:
                leader[0] += LEADER_SPEED_MS * PERIOD_S * (goal[0] - leader[0]) / reach
                leader[1] += LEADER_SPEED_MS * PERIOD_S * (goal[1] - leader[1]) / reach

        if math.hypot(leader[0] - track[-1][0], leader[1] - track[-1][1]) > 0.10:
            track.append((leader[0], leader[1]))
            if len(track) > 400:
                del track[0]

        loop.update_direction(leader[0], leader[1])

        choice = loop.choose(leader[0], leader[1])
        if loop.update_formation(choice, leader, follower):
            changes.append((round(step * PERIOD_S, 1), loop.formation,
                            round(leader[0], 2), round(leader[1], 2)))

        ### ----------------------------------------------- the follower
        target = loop.slot(leader, follower, yaw)
        nominal = loop.nominal_slot(leader)

        ### The slot is where the formation wants the follower. Reaching it is a
        ### separate question, and in a building the answer is sometimes no.
        ###
        ### The test has to be against the slot, not against whatever the law
        ### returned. Swarm_Controller_Bioinspired answers with a point at most
        ### STEP_MAX_FOLLOWER_M away, which is almost always reachable, so
        ### testing that instead left the detour switched off and the follower
        ### walked into the wall 0.4 m at a time.

        if follow_track and not loop.reachable(follower, nominal):
            detour = loop.on_track(track, follower)
            if detour is not None:
                target = detour

        error = math.hypot(nominal[0] - follower[0], nominal[1] - follower[1])
        errors.append(error)

        separation = math.hypot(leader[0] - follower[0], leader[1] - follower[1])
        closest_pair = min(closest_pair, separation)

        clearance = grid.clearance(follower[0], follower[1])
        least_clearance = min(least_clearance, clearance)

        ### Pure pursuit: the carrot gives the direction, the slot gives the
        ### urgency. Driving on the distance to the carrot stopped the follower
        ### dead in the doorway, 0.10 m from a waypoint it had no reason to
        ### treat as a destination, and it stayed there for the remaining 340 s.

        distance = math.hypot(target[0] - follower[0], target[1] - follower[1])
        to_slot = math.hypot(nominal[0] - follower[0], nominal[1] - follower[1])

        held_by_gate = gate and separation < MIN_SEPARATION_M
        if held_by_gate:
            gated_steps += 1

        if to_slot > TOLERANCE_M and distance > 1e-6 and not held_by_gate:
            bearing = math.atan2(target[1] - follower[1], target[0] - follower[0])
            heading_error = wrap(bearing - yaw)

            turn = (0.0 if abs(heading_error) < TURN_DEADBAND_RAD
                    else max(-TURN_MAX_RADS,
                             min(TURN_MAX_RADS, GAIN_ANGULAR * heading_error)))

            speed = (0.0 if abs(heading_error) > ALIGN_RAD
                     else max(0.0, min(SPEED_MAX_MS,
                                       GAIN_LINEAR * to_slot * math.cos(heading_error))))

            if turn * previous_turn < 0 and abs(turn) > 0.1:
                reversals += 1
            previous_turn = turn

            yaw = wrap(yaw + turn * PERIOD_S)

            next_x = follower[0] + speed * math.cos(yaw) * PERIOD_S
            next_y = follower[1] + speed * math.sin(yaw) * PERIOD_S

            if grid.clearance(next_x, next_y) < RADIUS_BODY_M:
                contacts += 1
            else:
                follower[0], follower[1] = next_x, next_y

        if trace is not None:
            rows.append({"t": round(step * PERIOD_S, 2),
                         "formation": loop.formation,
                         "leader_x": round(leader[0], 4), "leader_y": round(leader[1], 4),
                         "follower_x": round(follower[0], 4), "follower_y": round(follower[1], 4),
                         "target_x": round(target[0], 4), "target_y": round(target[1], 4),
                         "error_m": round(error, 4),
                         "separation_m": round(separation, 4)})

        if target_index >= len(waypoints) and error < TOLERANCE_M:
            break

    if trace and rows:
        with open(trace, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    settled = errors[len(errors) // 2:]

    return {"law": law, "seconds": round(step * PERIOD_S, 1),
            "changes": changes, "contacts": contacts,
            "error_mean_m": round(sum(errors) / len(errors), 3),
            "error_settled_m": round(sum(settled) / len(settled), 3),
            "error_max_m": round(max(errors), 3),
            "closest_pair_m": round(closest_pair, 3),
            "least_clearance_m": round(least_clearance, 3),
            "turn_reversals": reversals,
            "gated_steps": gated_steps,
            "gated_s": round(gated_steps * PERIOD_S, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default=os.path.join(
        HERE, "..", "..", "pioneer_aria_slam", "maps",
        "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("--weights", default=os.path.join(
        HERE, "..", "Selector_Controller_Bio-inspired",
        "results_bio_inspired_selector_controller",
        "Formation_Selector_PSO_2robots.csv"))
    parser.add_argument("--law", default="both",
                        choices=["both", "bioinspired", "proportional"])
    parser.add_argument("--trace", default=None)
    parser.add_argument("--gate", action="store_true",
                        help="refuse to drive below MIN_SEPARATION_M, as the node does")
    parser.add_argument("--follow-track", action="store_true",
                        help="aim at the leader's own track when the slot "
                             "cannot be reached in a straight line")
    arguments = parser.parse_args()

    grid = OG.OccupancyGrid(arguments.map)
    weights, cost = load_weights(arguments.weights, "PSO_2robots")

    print("profile %s, spacing %.3f m, swarm radius %.2f m, selector cost %.3e"
          % (SW.ROBOT_PROFILE, SW.DISTANCE_FORMATION_M, SW.RADIUS_SWARM_M, cost))

    ### Up the corridor, through the 0.80 m doorway, into the west room.
    waypoints = [(8.35, -2.00), (8.35, 1.60), (8.35, 2.08), (7.46, 2.05),
                 (6.60, 1.95), (5.00, 1.00), (3.02, -0.01)]

    print("\nleader route, %d waypoints:" % len(waypoints))
    route_clear(grid, waypoints)

    laws = (["bioinspired", "proportional"] if arguments.law == "both"
            else [arguments.law])

    for law in laws:
        result = run(grid, weights, law, waypoints, trace=arguments.trace,
                     follow_track=arguments.follow_track, gate=arguments.gate)

        print("\n%s" % law.upper())
        print("  %-28s %s" % ("finished in", "%.1f s" % result["seconds"]))
        print("  %-28s %s" % ("formation changes",
                              " -> ".join(c[1] for c in result["changes"]) or "none"))
        for t, formation, x, y in result["changes"]:
            print("        t=%6.1f s  %-7s  leader at (%+6.2f, %+6.2f)" % (t, formation, x, y))
        print("  %-28s %.3f m" % ("error, mean", result["error_mean_m"]))
        print("  %-28s %.3f m" % ("error, second half", result["error_settled_m"]))
        print("  %-28s %.3f m" % ("error, worst", result["error_max_m"]))
        print("  %-28s %.3f m" % ("closest the pair came", result["closest_pair_m"]))
        print("  %-28s %.3f m" % ("least clearance to a wall", result["least_clearance_m"]))
        print("  %-28s %d" % ("contacts refused", result["contacts"]))
        print("  %-28s %d" % ("turn reversals", result["turn_reversals"]))
        print("  %-28s %.1f s" % ("held by the 0.70 m gate", result["gated_s"]))


if __name__ == "__main__":
    main()
