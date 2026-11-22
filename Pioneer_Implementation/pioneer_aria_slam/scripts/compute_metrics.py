#!/usr/bin/env python3
"""
compute_metrics.py

The evaluation metrics of a tour, computed from the samples it wrote.

What it is for
--------------
inspection_mission writes one row per robot per control cycle and nothing else:
positions, slots, separations, phases, reasons. That is the right thing for it
to do, and it is not a results table. This turns those rows into the quantities
the thesis reports and the ones the related studies are compared against, so
the numbers come from the run rather than from a reading of it.

Definitions, as agreed on 2026-11-07
------------------------------------
    arrival window      the whole dispatch attempt of a robot, from the cycle
                        it is given its inspection point to the one where it
                        arrives or the station ends. NOT the inspect phase:
                        that holds two or three samples per station, because
                        the node blocks there asking for the tape, and a window
                        that starts at the tolerance circle cannot describe a
                        robot that never reached it.

    tour completion     every robot inside the arrival tolerance at its own
                        point, at every station of the tour.

    task completion     over the mission as a whole, not per station.

    distortion centroid the centroid of the measured positions of the group.

What it cannot do
-----------------
Classification performance (accuracy, macro F1, Cohen's kappa, MCC) is not in
these samples and does not belong here: it scores the selector against labelled
decks, offline, and Evaluation_Formation_Selector.py already computes all four.

Usage
-----
    python3 pioneer_aria_slam/scripts/compute_metrics.py \\
        formation_data/tour_22.csv

    python3 pioneer_aria_slam/scripts/compute_metrics.py \\
        formation_data/tour_2*.csv -o formation_data/campaign_metrics.csv

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import bisect
import csv
import math
import os
import sys
from collections import defaultdict, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(
    ROOT, "..",
    "Leader_follower_Bio_inspired_CoppeliaSim", "Libraries"))

### Defaults that match the mission's own parameters. Passing them rather than
### hard-coding them keeps a run scored against the thresholds it ran under.

SPACING_M = 1.162
ARRIVE_TOLERANCE_M = 0.12
### The distance below which a pair counts as close. The published figure is
### 1.20 m, which belongs to another robot and another spacing: ours is
### 1.162 m, so a perfectly formed chain sits under 1.20 by construction and
### the metric would report that the formation works rather than that anything
### came close. Scored against our own spacing instead, as agreed on
### 2026-11-07: a pair below it is a pair tighter than the formation asks for.

PAIR_CLOSE_M = None
ARRIVAL_RADIUS_M = 0.95
TOLERANCE_FRACTION = 0.20
BODY_LENGTH_M = 0.64
BODY_WIDTH_M = 0.56

### How far a follower-follower pair may reach to find a partner
### sample. A robot that has arrived stops being logged, so its last
### pose has to stand in for the time it spends parked; it is not
### moving, which is why it stopped being logged, but the assumption
### is still an assumption. Three minutes covers a whole inspection
### without letting a pose from one leg leak into the next.

STALE_MATCH_S = 180.0

### The phases in which the swarm is travelling as a formation. Outside them
### each robot drives to a point of its own and a formation error is undefined,
### not merely unmeasured.

NAVIGATION_PHASES = ("route", "formation", "reform")

### The shapes the selector chooses between, named as the mission
### writes them into the samples.

### Spelled as the mission writes them into the samples: n-gone carries
### a hyphen and the lines carry underscores. Spelling them any other
### way here produced a second entry that normalised onto the same
### column and overwrote the measured Line_x with a zero.

FORMATIONS = ("n-gone", "Line_x", "Line_y")


# --------------------------------------------------------------- reading


def number(row, key):
    """A float, or None where the row did not carry that column."""
    value = row.get(key, "")

    if value is None or value == "":
        return None

    try:
        return float(value)
    except ValueError:
        return None


def load(path):
    """The rows of one run, with the pair rows of the tape left out."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    ### A tape row names a LINK, "leia-labrovis", not a robot, and carries no
    ### pose. It is a measurement of the swarm, not a sample of a robot.

    return [r for r in rows
            if r.get("follower") and "-" not in r["follower"]
            and number(r, "follower_x") is not None]


def load_notes(path):
    """
    The mission's own account: the rows note() wrote, which carry no pose.

    They hold the verdict that matters for completion. A robot's closest
    approach says how near it got; only the mission knows whether it accepted
    that as an arrival, because arriving means the heading as well as the
    place, and a robot can touch its tolerance circle and be turned the wrong
    way. In tour_21 CIC came within 0.096 m of north_west, inside the circle,
    and the station still timed out.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    ### note() writes "<robot> reached <point>", with the robot first, and
    ### the formation phase writes "dispatch point reached, N m from it",
    ### which is about the LEADER touching the dispatch circle and is not an
    ### arrival at an inspection point.

    return [r for r in rows
            if (" reached " in r.get("reason", "")
                or r.get("reason", "").startswith("timed out sending"))
            and not r.get("reason", "").startswith("dispatch point reached")]


def leader_of(rows):
    """
    Which robot is the leader.

    Every row carries the leader's pose in leader_x/leader_y as well as the
    subject's own in follower_x/follower_y. On the leader's own rows the two
    are the same number, and on nobody else's are they ever.
    """
    agree = defaultdict(lambda: [0, 0])

    for r in rows:
        lx, ly = number(r, "leader_x"), number(r, "leader_y")
        fx, fy = number(r, "follower_x"), number(r, "follower_y")

        if None in (lx, ly, fx, fy):
            continue

        agree[r["follower"]][1] += 1

        if abs(lx - fx) < 1e-6 and abs(ly - fy) < 1e-6:
            agree[r["follower"]][0] += 1

    best, score = None, 0.0

    for name, (hits, total) in agree.items():
        if total and hits / total > score:
            best, score = name, hits / total

    return best if score > 0.9 else None


def by_cycle(rows):
    """
    The run as a list of cycles, each a {robot: row} of one control pass.

    Runs from 2026-11-07 carry a cycle number and the grouping is exact. Older
    ones do not: their rows were stamped as each was built, microseconds apart,
    so they are grouped by a time window instead. At a tenth of a second and a
    tenth of a metre per second that costs about a centimetre, which is stated
    rather than hidden because two of the metrics here are sums over the swarm
    at an instant.
    """
    exact = all(r.get("cycle") not in (None, "") for r in rows)
    groups = OrderedDict()

    if exact:
        for r in rows:
            groups.setdefault(int(r["cycle"]), {})[r["follower"]] = r

        return list(groups.values()), True

    window = 0.06

    for r in rows:
        t = number(r, "t")

        if t is None:
            continue

        groups.setdefault(round(t / window), {})[r["follower"]] = r

    return list(groups.values()), False


# ------------------------------------------------------------- geometry


def corners(x, y, yaw, length=BODY_LENGTH_M, width=BODY_WIDTH_M):
    """The four corners of the body, in the map frame."""
    cos, sin = math.cos(yaw), math.sin(yaw)

    return [(x + dx * cos - dy * sin, y + dx * sin + dy * cos)
            for dx, dy in ((length / 2, width / 2), (length / 2, -width / 2),
                           (-length / 2, -width / 2), (-length / 2, width / 2))]


def footprint_overlaps(grid, x, y, yaw):
    """Whether the oriented body covers any occupied cell of the map."""
    pts = corners(x, y, yaw)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    ### Walk the bounding box at the map's own resolution and test the cells
    ### that fall inside the rectangle. Sampling the outline would miss a body
    ### sitting squarely on top of a pillar.

    step = getattr(grid, "resolution", 0.05) or 0.05
    cos, sin = math.cos(-yaw), math.sin(-yaw)

    gx = min(xs)
    while gx <= max(xs):
        gy = min(ys)
        while gy <= max(ys):
            dx, dy = gx - x, gy - y
            lx = dx * cos - dy * sin
            ly = dx * sin + dy * cos

            if (abs(lx) <= BODY_LENGTH_M / 2 and abs(ly) <= BODY_WIDTH_M / 2
                    and grid.point_occupied(gx, gy)):
                return True

            gy += step
        gx += step

    return False


def path_length(points):
    """Metres walked through a list of positions."""
    total = 0.0

    for (ax, ay), (bx, by) in zip(points, points[1:]):
        total += math.hypot(bx - ax, by - ay)

    return total


# -------------------------------------------------- mission performance


def mission_performance(rows, leader, out):
    """Duration, distance walked, and where each robot got to."""
    times = [number(r, "t") for r in rows if number(r, "t") is not None]
    out["mission_duration_s"] = round(max(times) - min(times), 1) if times else 0.0

    ### Per phase as well as in total. Summed over the EPISODES of each
    ### phase, not taken as the span from its first sample to its last: a tour
    ### visits five stations, so every phase happens five times and the span
    ### of any one of them is very nearly the whole run. Scored that way the
    ### phases added to four times the mission and said nothing.

    spent = defaultdict(float)
    ordered = sorted((r for r in rows if number(r, "t") is not None),
                     key=lambda r: number(r, "t"))
    phase, start, prev = None, None, None

    for r in ordered:
        t = number(r, "t")
        here = r.get("phase", "")

        if here != phase:
            if phase is not None and start is not None:
                spent[phase] += prev - start

            phase, start = here, t

        prev = t

    if phase is not None and start is not None and prev is not None:
        spent[phase] += prev - start

    for name, seconds in spent.items():
        if name:
            out["duration_%s_s" % name] = round(seconds, 1)

    ### Distance is integrated along consecutive positions of each robot.
    ### Straight-line displacement saturates on a curve and understates a
    ### robot that went out and came back, which is every robot here.

    walked = defaultdict(list)

    for r in rows:
        x, y = number(r, "follower_x"), number(r, "follower_y")

        if x is not None:
            if not walked[r["follower"]] or walked[r["follower"]][-1] != (x, y):
                walked[r["follower"]].append((x, y))

    for name, pts in walked.items():
        out["distance_%s_m" % name] = round(path_length(pts), 2)


def known_points(points_yaml):
    """
    Every surveyed inspection point, as (x, y) -> "lab_point".

    The point names are NOT unique across the laboratories: south_east and
    south_west each exist in two of them, and until the points moved on
    2026-11-12 south_east was in all three. Keyed on the name alone, places
    metres apart collapse into one column and the metric reports the worst of
    all of them under whichever name they share. The
    coordinates are what distinguishes them, so the label carries the
    laboratory as well.

    Arguments:

        points_yaml (String) = the stations file, or None

    Return:

        (Dict) = (x, y) rounded to centimetres -> label
    """
    if not points_yaml or not os.path.isfile(points_yaml):
        return {}

    try:
        import yaml

        with open(points_yaml) as handle:
            tree = yaml.safe_load(handle)
    except Exception as problem:
        print("  could not read the points (%s); arrivals keyed by name alone"
              % problem)
        return {}

    found = {}

    for lab, body in (tree or {}).items():
        if not isinstance(body, dict):
            continue

        stations = body.get("stations") or []

        ### A list of stations in this file, each with its own name; a mapping
        ### keyed by name would work too and costs one line to accept.

        if isinstance(stations, dict):
            stations = list(stations.values())

        for station in stations:
            if not isinstance(station, dict):
                continue

            for point in (station.get("points") or []):
                if not isinstance(point, dict):
                    continue

                x, y = point.get("x"), point.get("y")
                name = point.get("name")

                if None in (x, y) or not name:
                    continue

                found[(round(float(x), 2), round(float(y), 2))] = "%s_%s" % (
                    lab, name)

    return found


def label_of(places, tx, ty, name):
    """The label for a target, preferring the surveyed lab and point name."""
    best, gap = None, 0.30

    for (px, py), label in places.items():
        d = math.hypot(px - tx, py - ty)

        if d <= gap:
            best, gap = label, d

    if best:
        return best

    ### Nothing surveyed within 0.30 m. Say where it was rather than guess a
    ### laboratory, so a point that moved is visible instead of silent.

    return "%s_at_%.1f_%.1f" % (name or "point", tx, ty)


def arrival(rows, leader, out, tolerance, notes=None, places=None):
    """
    How close each robot got to each inspection point it was sent to.

    One attempt is a run of consecutive dispatch rows with the same target. The
    minimum distance over that attempt is what the robot achieved, whether or
    not the mission accepted it, and the worst of the robots is what the metric
    reports for the station.
    """
    attempts = []
    current = None

    for r in rows:
        if r.get("phase") != "dispatch":
            current = None
            continue

        tx, ty = number(r, "target_x"), number(r, "target_y")
        x, y = number(r, "follower_x"), number(r, "follower_y")

        if None in (tx, ty, x, y):
            continue

        key = (r["follower"], round(tx, 2), round(ty, 2))

        if current is None or current["key"] != key:
            current = {"key": key, "robot": r["follower"],
                       "name": r.get("target_name", "") or "",
                       "closest": 9.9, "arrived": False}
            attempts.append(current)

        d = math.hypot(x - tx, y - ty)
        current["closest"] = min(current["closest"], d)
        current["arrived"] = current["arrived"] or d <= tolerance

    if not attempts:
        out["arrival_attempts"] = 0
        return attempts

    out["arrival_attempts"] = len(attempts)
    out["arrival_worst_m"] = round(max(a["closest"] for a in attempts), 3)
    out["arrival_mean_m"] = round(
        sum(a["closest"] for a in attempts) / len(attempts), 3)

    ### Per point, which is how the table reports it. The name comes from the
    ### row; runs written before 2026-11-07 have none and are grouped under
    ### their coordinates instead, said plainly rather than guessed.

    per = defaultdict(list)

    for a in attempts:
        label = label_of(places or {}, a["key"][1], a["key"][2], a["name"])
        per[label].append(a["closest"])

    for label, values in sorted(per.items()):
        out["arrival_%s_m" % label] = round(max(values), 3)

    ### Deng's comparison counts robot-waypoint pairs inside 0.95 m.

    reached = sum(1 for a in attempts if a["closest"] <= ARRIVAL_RADIUS_M)
    out["robot_arrival_rate_pct"] = round(100.0 * reached / len(attempts), 1)

    ### Completion is the mission's verdict, not the closest approach. Scored
    ### on distance alone tour_21 came out as a finished tour: CIC touched
    ### 0.096 m of north_west, inside the circle, and the station still timed
    ### out because arriving means facing the right way as well. A metric that
    ### calls that run complete is worse than no metric.

    out["arrival_touched_circle_pct"] = round(
        100.0 * sum(1 for a in attempts if a["arrived"]) / len(attempts), 1)

    if notes is not None:
        accepted = sum(1 for n in notes if " reached " in n.get("reason", ""))
        out["arrivals_accepted"] = accepted
        out["task_completion_pct"] = round(
            100.0 * accepted / len(attempts), 1)
        out["tour_completed"] = int(accepted >= len(attempts))

    return attempts


# ------------------------------------------ formation and navigation


def formation_quality(rows, cycles, leader, out, spacing):
    """Neighbour error, tolerance, usage, and the errors against each slot."""
    navigating = [r for r in rows if r.get("phase") in NAVIGATION_PHASES]

    ### Neighbour error is the shape of the chain: each link against what the
    ### formation asks of THAT link. separation_m is the distance to the robot
    ### ahead, so the leader has none and is not counted.
    ###
    ### The ideal is read off the slots of the cycle, not taken as the spacing.
    ### The spacing is the length of one offset, and only in a line is a link
    ### one offset long: chain_of lays n-gone out as (-1.162, +1.162) and
    ### (-2.324, 0), so both of its links are 1.643 m, the diagonal. Scored
    ### against 1.162 a perfectly formed triangle reports 0.48 m of error. In
    ### tour_21 n-gone was only 2.2 % of the steps, which is enough to set the
    ### maximum and wrong either way.
    ###
    ### Reading it from the slots also means a formation added later needs no
    ### change here: whatever the pilot laid out is what it is scored against.

    errors = []

    ### The leader sits one past the last follower in the chain. Knowing which
    ### index that is matters: without it a cycle that happens to be missing
    ### the middle robot falls back to the leader as the one ahead, and scores
    ### the tail's 1.16 m link against the leader's 2.32 m slot. That alone
    ### turned a 0.10 m mean into 0.17 m and a 0.60 m worst case into 1.30.

    indices = [int(r["chain_index"]) for r in rows
               if r.get("chain_index") not in (None, "")]
    leader_index = (max(indices) + 1) if indices else None

    for cycle in cycles:
        if not any(r.get("phase") in NAVIGATION_PHASES for r in cycle.values()):
            continue

        place = {}

        for name, r in cycle.items():
            index = r.get("chain_index", "")
            sx, sy = number(r, "slot_x"), number(r, "slot_y")

            if name == leader:
                ### The leader's nominal place is where it is: the chain is
                ### built from it, so it is the origin of its own formation.
                lx, ly = number(r, "leader_x"), number(r, "leader_y")

                if None not in (lx, ly):
                    place["leader"] = (lx, ly)

            elif index != "" and None not in (sx, sy):
                place[int(index)] = (sx, sy)

        for name, r in cycle.items():
            index = r.get("chain_index", "")
            real = number(r, "separation_m")

            if name == leader or index == "" or real is None:
                continue

            ### The robot ahead is the next link towards the leader. Only
            ### when that next link IS the leader does the leader stand in;
            ### a cycle missing the robot in between is skipped, because a
            ### link measured against the wrong neighbour is not a smaller
            ### sample, it is a wrong one.

            nxt = int(index) + 1
            ahead = (place.get("leader") if nxt == leader_index
                     else place.get(nxt))
            mine = place.get(int(index))

            if ahead is None or mine is None:
                continue

            ideal = math.hypot(mine[0] - ahead[0], mine[1] - ahead[1])

            if ideal > 1e-6:
                errors.append(abs(real - ideal))

    if errors:
        out["neighbour_error_mean_m"] = round(sum(errors) / len(errors), 4)
        out["neighbour_error_max_m"] = round(max(errors), 4)
        inside = sum(1 for e in errors if e <= TOLERANCE_FRACTION * spacing)
        out["neighbour_error_median_m"] = round(
            sorted(errors)[len(errors) // 2], 4)
        out["formation_tolerance_pct"] = round(100.0 * inside / len(errors), 1)

    ### Formation usage counts control steps, so one cycle counts once however
    ### many robots wrote a row in it.

    shapes = defaultdict(int)
    steps = 0

    for cycle in cycles:
        shape = next((r.get("formation") for r in cycle.values()
                      if r.get("phase") in NAVIGATION_PHASES and r.get("formation")),
                     None)

        if shape:
            shapes[shape] += 1
            steps += 1

    ### Every formation the selector can choose gets a number, including the
    ### ones a run never adopted. A blank cell and a zero read the same way in
    ### a table but mean different things: "not measured" and "measured, never
    ### used". Tour_26 never left a line and its n-gon cell came out empty.

    counted = defaultdict(int)

    for shape, n in shapes.items():
        counted[shape.replace("-", "_")] += n

    for shape in FORMATIONS:
        counted.setdefault(shape.replace("-", "_"), 0)

    for shape in sorted(counted):
        out["usage_%s_pct" % shape] = round(100.0 * counted[shape] / steps, 1)

    ### Error against the slot: the same quantity Gonzalez-Yances and Lee both
    ### define as the mean distance from each robot to the place the formation
    ### prescribes. They are the same formula and are reported under both
    ### names on purpose, so a reader of either paper finds theirs.

    to_slot, dx_max, dy_max = [], 0.0, 0.0

    for r in navigating:
        sx, sy = number(r, "slot_x"), number(r, "slot_y")
        x, y = number(r, "follower_x"), number(r, "follower_y")

        if None in (sx, sy, x, y):
            continue

        to_slot.append(math.hypot(x - sx, y - sy))
        dx_max = max(dx_max, abs(x - sx))
        dy_max = max(dy_max, abs(y - sy))

    if to_slot:
        ordered = sorted(to_slot)
        mean = sum(to_slot) / len(to_slot)

        ### Both papers define a mean, so a mean is what is reported. The
        ### median goes beside it because this swarm changes formation inside
        ### a leg: when the chain mirrors, every slot jumps to the other side
        ### of the leader and the robots are legitimately metres from them
        ### until they arrive. In tour_21 that tail pulled the mean to 0.95 m
        ### while the median sat at 0.26. Whether those transients belong in
        ### a comparison against a fixed formation is a question about the
        ### experiment, not about the arithmetic, so both numbers are given.

        out["tracking_error_lee_m"] = round(mean, 4)
        out["tracking_error_lee_median_m"] = round(ordered[len(ordered) // 2], 4)
        out["formation_error_gonzalez_m"] = round(mean, 4)
        out["formation_error_gonzalez_median_m"] = round(
            ordered[len(ordered) // 2], 4)
        out["slot_error_max_m"] = round(ordered[-1], 4)
        out["max_position_error_x_m"] = round(dx_max, 4)
        out["max_position_error_y_m"] = round(dy_max, 4)


def pairwise_and_distortion(cycles, leader, out):
    """
    Lee's pairwise formation error and Chang's distortion rate.

    Both are sums over the swarm AT AN INSTANT, which is what the cycle number
    is for. The leader has no slot of its own, so its prescribed place is the
    point it was being driven to; where it has none either, the cycle is left
    out rather than completed with a guess.
    """
    lee, rho = [], []

    for cycle in cycles:
        place, want = {}, {}

        for name, r in cycle.items():
            x, y = number(r, "follower_x"), number(r, "follower_y")

            if None in (x, y):
                continue

            sx, sy = number(r, "slot_x"), number(r, "slot_y")

            if sx is None and name == leader:
                sx, sy = number(r, "target_x"), number(r, "target_y")

            if sx is None or sy is None:
                continue

            place[name] = (x, y)
            want[name] = (sx, sy)

        if len(place) < 2:
            continue

        names = sorted(place)
        terms = []

        for i, a in enumerate(names):
            for b in names[i + 1:]:
                mx = place[a][0] - place[b][0]
                my = place[a][1] - place[b][1]
                wx = want[a][0] - want[b][0]
                wy = want[a][1] - want[b][1]
                terms.append(math.hypot(mx - wx, my - wy))

        lee.append(sum(terms) / len(terms))

        ### Chang: how far the group sits from its own best shape, against how
        ### big that shape is. The centroid is of the MEASURED positions, as
        ### agreed, so rho is scale free and comparable between formations.

        cx = sum(p[0] for p in place.values()) / len(place)
        cy = sum(p[1] for p in place.values()) / len(place)

        top = sum(math.hypot(want[n][0] - place[n][0],
                             want[n][1] - place[n][1]) for n in names)
        bottom = sum(math.hypot(want[n][0] - cx, want[n][1] - cy) for n in names)

        if bottom > 1e-6:
            rho.append(100.0 * top / bottom)

    if lee:
        out["formation_error_lee_pairwise_m"] = round(sum(lee) / len(lee), 4)

    if rho:
        out["distortion_rate_chang_pct"] = round(sum(rho) / len(rho), 2)
        out["distortion_rate_chang_max_pct"] = round(max(rho), 2)

        ### And the median, because this distribution is not symmetric. Every
        ### change of formation moves all three targets at once, so rho spikes
        ### for the seconds the swarm spends crossing to the new shape and the
        ### mean carries those transients. Quoting the mean alone describes a
        ### formation that is being rebuilt rather than one that is holding;
        ### the pair says which of the two is being looked at.

        out["distortion_rate_chang_median_pct"] = round(
            sorted(rho)[len(rho) // 2], 2)


def separation_and_convergence(rows, cycles, leader, out, spacing, close):
    """Distance between every pair, and how long the chain took to form."""

    ### Two different things are measured here and they must not be mixed.
    ###
    ### A PAIR is the distance between two named robots over time. No row
    ### carries both robots' own poses, and a robot that has arrived stops
    ### being logged altogether, so a pair cannot be read off a row or matched
    ### by cycle: matching by cycle silently drops the very samples that
    ### matter, the ones where one robot sat parked at its inspection point
    ### while another manoeuvred around it. Every pair is therefore matched by
    ### nearest time, in both directions, within STALE_MATCH_S.
    ###
    ### The separation_m column is NOT a pair. The mission writes the distance
    ### to the CLOSEST teammate there, whichever robot that is at the time,
    ### measured live against every other robot's transform. That makes it the
    ### authoritative minimum-separation figure for a run, and it is kept
    ### under its own "nearest" name. An earlier version of this script
    ### labelled it as the distance to the robot AHEAD in the chain, which is
    ### wrong twice over: it reported tour_24's 0.528 m as a leader-follower
    ### distance when the two robots 0.528 m apart were the two FOLLOWERS, and
    ### it skipped the leader's own readings entirely, hiding that the leader
    ### came to 0.660 m of a teammate in the same run.

    pairs = defaultdict(list)
    tracks = defaultdict(list)
    gaps = defaultdict(list)

    for r in rows:
        name = r["follower"]
        t = number(r, "t")
        x, y = number(r, "follower_x"), number(r, "follower_y")
        lx, ly = number(r, "leader_x"), number(r, "leader_y")

        if None not in (t, x, y):
            tracks[name].append((t, x, y))

        ### The leader's pose rides on every row, whoever the row is about, so
        ### its track is the densest of the three and a follower sample always
        ### finds a leader sample at its own instant: the leader-follower pairs
        ### come out exact, with no time matching in practice.

        if None not in (t, lx, ly) and name != leader:
            tracks[leader].append((t, lx, ly))

        least = number(r, "separation_m")

        if least is not None and least > 0.0:
            pairs["nearest_%s" % name].append((t, least))

    def nearest_in(track, stamps, t):
        """The sample of `track` closest in time to `t`, or None."""
        k = bisect.bisect_left(stamps, t)
        near = None

        for j in (k - 1, k):
            if 0 <= j < len(track):
                gap = abs(track[j][0] - t)

                if near is None or gap < near[0]:
                    near = (gap, track[j])

        return None if near is None or near[0] > STALE_MATCH_S else near[1]

    names = sorted(tracks)

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            one, two = sorted(tracks[a]), sorted(tracks[b])
            first, second = [s[0] for s in one], [s[0] for s in two]
            matched = 0

            ### Both directions. Walking one robot's samples alone misses
            ### every instant at which the OTHER was the only one logging,
            ### and that is precisely when a parked robot is being driven
            ### around: in tour_24 labrovis closed to 0.53 m of a parked cic
            ### over seven seconds in which cic wrote no row at all.

            for mine, mate, stamps in ((one, two, second), (two, one, first)):
                for t, x, y in mine:
                    found = nearest_in(mate, stamps, t)

                    if found is None:
                        continue

                    matched += 1
                    gaps[(a, b)].append(
                        (math.hypot(x - found[1], y - found[2]),
                         abs(found[0] - t)))
                    pairs[(a, b)].append(
                        (t, math.hypot(x - found[1], y - found[2])))

            pairs[(a, b)].sort()
            out["separation_%s_%s_matched" % (a, b)] = matched

            ### How old the partner pose was at the closest approach. A pair
            ### minimum found against a pose tens of seconds old rests on the
            ### robot having been parked, not on a measurement, so the figure
            ### is published beside the distance rather than buried. It stays
            ### checkable: the "nearest" series below is the mission's own live
            ### reading against every teammate's transform, and where the two
            ### agree the parked assumption held.

            if gaps[(a, b)]:
                out["separation_%s_%s_min_match_gap_s" % (a, b)] = round(
                    min(gaps[(a, b)])[1], 1)

    for key, series in pairs.items():
        label = key if isinstance(key, str) else "%s_%s" % key
        values = [d for _, d in series]

        if not values:
            continue

        out["separation_%s_min_m" % label] = round(min(values), 3)
        tight = sum(1 for d in values if d < close)
        out["separation_%s_below_%.3f_pct" % (label, close)] = round(
            100.0 * tight / len(values), 1)

        ### The longest unbroken spell below the threshold, in seconds: a
        ### hundred scattered samples and one long squeeze are not the same
        ### risk, and a percentage alone cannot tell them apart.

        longest, start, prev = 0.0, None, None

        for t, d in series:
            if t is None:
                continue

            if d < close:
                start = t if start is None else start
                longest = max(longest, t - start)
            else:
                start = None

            prev = t

        out["separation_%s_longest_below_s" % label] = round(longest, 1)

    ### One headline figure for the comparison table: the closest any two
    ### robots came at any moment of the run, taken from the live nearest-
    ### teammate readings rather than from a pair, because the closest pair is
    ### not the same pair throughout. Two circumscribed circles of radius
    ### 0.425 m touch at 0.850 m, so that is the bound to read it against,
    ### while the bodies themselves, 0.64 by 0.56 m, can legitimately sit
    ### closer than 0.850 m without touching.

    closest = [min(d for _, d in series)
               for label, series in pairs.items()
               if isinstance(label, str) and label.startswith("nearest_")
               and series]

    if closest:
        out["separation_min_any_m"] = round(min(closest), 3)
        out["separation_min_any_under_touch"] = int(min(closest) < 0.850)

    ### Convergence: from the first cycle of a regroup or reform to the first
    ### at which every link is inside the tolerance. Measured on the links
    ### rather than on the slots, because the slot columns are not written in
    ### the regroup and the link is what the definition asks about anyway.

    episodes, current = [], None

    for r in rows:
        phase, t = r.get("phase"), number(r, "t")

        if phase not in ("regroup", "reform") or t is None:
            if current:
                episodes.append(current)
                current = None
            continue

        if current is None:
            current = {"start": t, "done": None}

        link = number(r, "separation_m")

        if (current["done"] is None and link is not None
                and abs(link - spacing) <= TOLERANCE_FRACTION * spacing):
            current["done"] = t

    if current:
        episodes.append(current)

    took = [e["done"] - e["start"] for e in episodes if e["done"] is not None]

    if took:
        out["convergence_time_mean_s"] = round(sum(took) / len(took), 1)
        out["convergence_time_max_s"] = round(max(took), 1)
        out["convergence_episodes"] = len(episodes)
        out["convergence_converged"] = len(took)


def obstacle_overlap(rows, out, map_yaml):
    """How often a body sat on an occupied cell of the map."""
    if not map_yaml or not os.path.isfile(map_yaml):
        out["obstacle_overlap_pct"] = ""
        return

    try:
        from Occupancy_Grid import OccupancyGrid
        grid = OccupancyGrid(map_yaml)
    except Exception as problem:
        print("  could not read the map (%s); overlap left blank" % problem)
        out["obstacle_overlap_pct"] = ""
        return

    ### One sample in ten. The footprint test walks a bounding box per sample
    ### and a long run holds forty thousand of them; the tenth is enough to
    ### place the percentage and it keeps this runnable after every tour.

    hits = seen = 0

    for r in rows[::10]:
        x, y = number(r, "follower_x"), number(r, "follower_y")
        yaw = number(r, "follower_yaw")

        if None in (x, y, yaw):
            continue

        seen += 1

        if footprint_overlaps(grid, x, y, yaw):
            hits += 1

    if seen:
        out["obstacle_overlap_pct"] = round(100.0 * hits / seen, 2)
        out["obstacle_overlap_samples"] = seen


# ------------------------------------------------------------------ main


def score(path, map_yaml, spacing, tolerance, close, places=None):
    """Every metric of one run."""
    rows = load(path)
    notes = load_notes(path)

    if not rows:
        print("  %s holds no robot samples" % path)
        return None

    leader = leader_of(rows)
    cycles, exact = by_cycle(rows)

    out = OrderedDict()
    out["run"] = os.path.splitext(os.path.basename(path))[0]
    out["spacing_m"] = spacing
    out["arrive_tolerance_m"] = tolerance
    out["pair_close_m"] = close
    out["samples"] = len(rows)
    out["cycles"] = len(cycles)
    out["cycles_exact"] = int(exact)
    out["leader"] = leader or "unknown"

    mission_performance(rows, leader, out)
    arrival(rows, leader, out, tolerance, notes, places)
    formation_quality(rows, cycles, leader, out, spacing)
    pairwise_and_distortion(cycles, leader, out)
    separation_and_convergence(rows, cycles, leader, out, spacing, close)
    obstacle_overlap(rows, out, map_yaml)

    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="tour_N.csv files")
    parser.add_argument("-o", "--out", default=None,
                        help="where to write; beside a single run by default")
    parser.add_argument("-m", "--map", default=os.path.join(
        ROOT, "pioneer_aria_slam", "maps",
        "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("-s", "--spacing", type=float, default=SPACING_M)
    parser.add_argument("-t", "--tolerance", type=float,
                        default=ARRIVE_TOLERANCE_M)
    parser.add_argument("-c", "--close", type=float, default=None,
                        help="pair-proximity threshold; the spacing by default")
    parser.add_argument("-p", "--points", default=os.path.join(
        ROOT, "pioneer_aria_slam", "config", "inspection_points.yaml"),
        help="surveyed stations, so an arrival is named by its laboratory")
    args = parser.parse_args()

    close = args.close if args.close is not None else args.spacing
    places = known_points(args.points)

    if places:
        print("  %d surveyed inspection points" % len(places))

    scored = []

    for path in args.runs:
        if not os.path.isfile(path):
            print("  missing: %s" % path)
            continue

        row = score(path, args.map, args.spacing, args.tolerance,
                    close, places)

        if row:
            scored.append(row)
            print("  %s: %d samples, %d cycles%s"
                  % (row["run"], row["samples"], row["cycles"],
                     "" if row["cycles_exact"] else " (grouped by time)"))

    if not scored:
        raise SystemExit("nothing to score")

    out = args.out

    if out is None:
        out = (os.path.splitext(args.runs[0])[0] + "_metrics.csv"
               if len(scored) == 1
               else os.path.join(os.path.dirname(args.runs[0]) or ".",
                                 "campaign_metrics.csv"))

    fields = []

    for row in scored:
        for key in row:
            if key not in fields:
                fields.append(key)

    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(scored)

    ### Across runs, which is the only level at which a completion RATE means
    ### anything: one run either finished or did not.

    if len(scored) > 1:
        done = sum(int(r.get("tour_completed", 0)) for r in scored)
        print("\n  tour completion rate: %d of %d  (%.1f %%)"
              % (done, len(scored), 100.0 * done / len(scored)))

    print("\n  wrote %s" % out)


if __name__ == "__main__":
    main()
