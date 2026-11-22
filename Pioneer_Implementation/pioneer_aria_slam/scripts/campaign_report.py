#!/usr/bin/env python3
"""
campaign_report.py

Turns the runs of campaigns B and C into the table the protocol asks for.

Why this is a report and not a driver
-------------------------------------
Campaigns B and C are driven: the leader is teleoperated, so nothing here can
run them. What was missing was everything around the driving. The protocol says
each run is recorded whole and an interrupted run is discarded rather than
patched, it asks for the formation error against distance covered, and section 8
fixes the thresholds in advance. None of that was counted anywhere, which left
the operator keeping it in their head between runs.

So one run is one invocation of formation_pilot.py with its own log, and this
reads the lot and answers the protocol.

What it reports, per run and then per campaign
----------------------------------------------
The formation error is the distance from the follower to the slot its formation
prescribes, which formation_pilot writes as formation_error_m. It is reported
per formation as well as overall, because the three are not the same problem:
each robot sits at a different distance from the leader. With three robots in
n-gone the middle one is 1.643 m away and the tail 2.324 m, so the same 0.2 m of
error is a different fraction of each, and a single nominal spacing would
describe neither. The distances are read from the chain rather than written
here, so they cannot drift from what the controller aims at.

Separation is checked against two body radii. Below that the robots are inside
each other, which on a floor is a contact, and contacts are a pass or fail
criterion rather than a number to average.

The time each gate held the follower is reported too. A run that spent a third
of itself refusing to drive is not a run of the controller, whatever its error
says, and section 8's criteria assume the controller was driving.

The tape
--------
Section 7 calls the tape measurements the anchor that rescues the metric, since
everything else is AMCL measuring itself. Give them in a csv of run,t,tape_m and
each is compared with the separation AMCL reported at that moment.

Usage:
    python campaign_report.py formation_data/campaign_b_*.csv
    python campaign_report.py --campaign C --tape tape.csv formation_data/campaign_c_*.csv
    python campaign_report.py --guide --campaign B

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import argparse
import csv
import math
import os
import re
import sys

### The chain is the controller's, imported rather than restated: the nominal
### distance of each robot depends on how many there are and on where it sits,
### and a copy of that geometry here would be a second definition to keep.

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from formation_pilot import chain_of


BODY_RADIUS_M = 0.280
SPACING_M = 1.162

### Section 8, fixed before the runs rather than after seeing them.

ERROR_MEAN_LIMIT_M = 0.25
TAPE_AGREEMENT_LIMIT_M = 0.15
PERIOD_LIMIT_S = 0.05

### A run that spent this much of itself held by a gate was not a run of the
### controller. It is reported rather than silently averaged in.

GATE_SHARE_WARN = 0.20


DRIVING_REASONS = ("closing", "turning to face the target", "in formation",
                   "detouring along the leader's track")


def group_reason(reason):
    """
    A gate's reason without the numbers, so the same gate groups as one.

    "target (5.75, 2.17) falls on an occupied cell" and the same gate one
    centimetre later are the same thing happening, and listing them apart
    buried a gate that fired for 2 % of a run under twenty rows of coordinates.
    """
    return re.sub(r"\s*\(?-?\d[\d.,\s+-]*\)?", " ", reason).strip()


def percentile(values, share):
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def read_run(path):
    """
    One run, with everything the protocol asks of it.

    Arguments:

        path (String) = csv written by formation_pilot.py

    Return:

        (Dict) = the run, or None when the file holds no usable samples
    """
    rows = [r for r in csv.DictReader(open(path)) if r.get("formation")]

    if not rows:
        return None

    def number(row, key):
        try:
            return float(row[key])
        except (KeyError, ValueError, TypeError):
            return float("nan")

    times = [number(r, "t") for r in rows]
    errors = [number(r, "formation_error_m") for r in rows]
    separations = [number(r, "separation_m") for r in rows]

    ### Distance covered, which is what campaign B plots the error against.

    leader_m = follower_m = 0.0
    for a, b in zip(rows, rows[1:]):
        leader_m += math.hypot(number(b, "leader_x") - number(a, "leader_x"),
                               number(b, "leader_y") - number(a, "leader_y"))
        follower_m += math.hypot(number(b, "follower_x") - number(a, "follower_x"),
                                 number(b, "follower_y") - number(a, "follower_y"))

    ### Only the samples where the follower was actually being driven describe
    ### the controller. The rest describe a gate.

    driving = [r for r in rows if r.get("reason") in DRIVING_REASONS]

    held = {}
    for row in rows:
        reason = row.get("reason", "")
        if reason and reason not in DRIVING_REASONS:
            key = group_reason(reason)
            held[key] = held.get(key, 0) + 1

    ### A pass with enable false is a dry run: the selector is exercised and the
    ### follower never moves. It is a useful thing to record and it is not a
    ### campaign run, and averaging its error in reported 2.6 m for a pair that
    ### was never asked to close.

    dry = held.get("enable is false", 0) > 0.5 * len(rows)

    changes = []
    previous = None
    for row in rows:
        if row["formation"] != previous:
            if previous is not None:
                changes.append((number(row, "t"), previous, row["formation"]))
            previous = row["formation"]

    ### A run of a chain carries one row per robot per cycle. Older runs, from
    ### the pair, have no follower column at all and are read as one unnamed
    ### robot at the only place a pair has.

    crew = sorted({row.get("follower", "") or "follower" for row in rows})
    robots = len(crew) + 1

    places = {}
    for row in rows:
        name = row.get("follower", "") or "follower"
        try:
            places[name] = int(row.get("chain_index", 0) or 0)
        except ValueError:
            places[name] = 0

    per_formation = {}
    for row in rows:
        name = row.get("follower", "") or "follower"
        per_formation.setdefault((row["formation"], name), []).append(
            number(row, "formation_error_m"))

    period = ((times[-1] - times[0]) / (len(times) - 1)) if len(times) > 1 else float("nan")

    return {
        "name": os.path.basename(path),
        "samples": len(rows),
        "seconds": times[-1] - times[0],
        "period_s": period,
        "leader_m": leader_m,
        "follower_m": follower_m,
        "error_mean": sum(errors) / len(errors),
        "error_p90": percentile(errors, 0.90),
        "error_max": max(errors),
        "separation_min": min(separations),
        "sigma_leader_max": max(number(r, "sigma_leader") for r in rows),
        "sigma_follower_max": max(number(r, "sigma_follower") for r in rows),
        "changes": changes,
        "crew": crew,
        "robots": robots,
        "places": places,
        "per_formation": {key: (sum(v) / len(v), max(v))
                          for key, v in per_formation.items()},
        "driving_share": len(driving) / float(len(rows)),
        "dry": dry,
        "held": held,
        "rows": rows,
    }


def read_tape(path):
    """Tape measurements as {run: [(t, metres)]}."""
    by_run = {}
    for row in csv.DictReader(open(path)):
        by_run.setdefault(row["run"].strip(), []).append(
            (float(row["t"]), float(row["tape_m"])))
    return by_run


def compare_tape(run, stops):
    """
    Each tape measurement against the separation AMCL reported at that moment.

    Return:

        (List Tuple) = (t, tape, amcl, difference)
    """
    out = []
    for when, tape in stops:
        nearest = min(run["rows"], key=lambda r: abs(float(r["t"]) - when))
        amcl = float(nearest["separation_m"])
        out.append((when, tape, amcl, amcl - tape))
    return out


def guide(campaign):
    runs = 5
    print("\nCampaign %s: %d runs, each recorded whole.\n" % (campaign, runs))
    print("Before the first run")
    print("  - battery of both robots above 50 %, noted")
    print("  - stationary_drift_check.py on both, 45 s")
    print("  - the lane clear, and inside the area the map says is reachable")
    print("  - RViz closed. It took 243 % of a core and starved the bridges.\n")

    if campaign == "B":
        print("Each run: a straight transit. Park the pair in formation, start")
        print("the pilot, drive the leader in a straight line, stop, end the run.")
    else:
        print("Each run: the route with its inspection points. At every stop,")
        print("measure the distance between the two robots with a tape against a")
        print("fixed point on each chassis and write it down with the time.")
        print("Section 7 calls this the anchor that rescues the metric.\n")
        print("Do not cross the 0.80 m doorway. Section 2.3: the pair closes to")
        print("0.48 m there, which is inside two body radii, and with the 0.70 m")
        print("floor on it deadlocks.")

    print("\nOne command per run, changing only the number:\n")
    for index in range(1, runs + 1):
        print("  ros2 run pioneer_aria_slam formation_pilot.py --ros-args \\")
        print("    -p enable:=true -p control_law:=bioinspired \\")
        print("    -p map_yaml:=<the map the AMCLs use> \\")
        print("    -p weights_csv:=<the Formation_Selector campaign file> \\")
        print("    -p log_csv:=formation_data/campaign_%s_run%d.csv"
              % (campaign.lower(), index))
        if index == 1:
            print("    ... and the same for runs 2 to %d\n" % runs)
            break

    print("\nA run that is interrupted is discarded, not patched. Delete its csv.")
    print("\nThen:\n  python campaign_report.py formation_data/campaign_%s_run*.csv"
          % campaign.lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", help="csv files written by formation_pilot.py")
    parser.add_argument("--campaign", default="B", choices=["B", "C"])
    parser.add_argument("--tape", default=None, help="csv of run,t,tape_m")
    parser.add_argument("--guide", action="store_true",
                        help="print the runs to make instead of reading them")
    arguments = parser.parse_args()

    if arguments.guide:
        guide(arguments.campaign)
        return

    if not arguments.runs:
        raise SystemExit("Give the run csv files, or --guide to see how to make them.")

    every = [r for r in (read_run(p) for p in arguments.runs) if r]

    if not every:
        raise SystemExit("None of those files held usable samples.")

    runs = [r for r in every if not r["dry"]]
    dry = [r for r in every if r["dry"]]

    if dry:
        print("\nSet aside as dry runs, the follower was never driven:")
        for run in dry:
            print("  %s" % run["name"])

    if not runs:
        raise SystemExit("\nEvery file given is a dry run. Nothing to report on.")

    tape = read_tape(arguments.tape) if arguments.tape else {}

    print("\n" + "=" * 78)
    print("CAMPAIGN %s, %d runs" % (arguments.campaign, len(runs)))
    print("=" * 78)

    print("\n%-26s %7s %8s %9s %9s %9s %9s" % (
        "run", "s", "led m", "err mean", "err p90", "err max", "sep min"))

    for run in runs:
        print("%-26s %7.1f %8.2f %9.3f %9.3f %9.3f %9.3f" % (
            run["name"][:26], run["seconds"], run["leader_m"],
            run["error_mean"], run["error_p90"], run["error_max"],
            run["separation_min"]))

    ### Every run of a campaign has the same swarm, so the largest tells us how
    ### many robots to read the chain for. A mixture would be a mistake worth
    ### saying out loud rather than averaging over.

    sizes = {r["robots"] for r in runs}
    if len(sizes) > 1:
        print("\n  WARNING: these runs do not all have the same number of robots: %s."
              % ", ".join(str(v) for v in sorted(sizes)))
    robots = max(sizes)

    places = {}
    for run in runs:
        places.update(run["places"])

    print("\nPer formation and robot, error in metres (mean / worst), all runs together")
    print("  %-8s %-12s %9s %9s %11s %8s" % (
        "formation", "robot", "mean", "worst", "nominal", "of it"))

    pooled = {}
    for run in runs:
        for key, (mean, worst) in run["per_formation"].items():
            pooled.setdefault(key, []).append((mean, worst))

    for formation, name in sorted(pooled):
        values = pooled[(formation, name)]
        means = [m for m, _ in values]
        worst = max(w for _, w in values)
        mean = sum(means) / len(means)

        ### Where the chain puts this robot, and therefore how far from the
        ### leader it belongs. The signs do not matter for a distance.

        dx, dy = chain_of(formation, SPACING_M, 1, 1, robots)[places.get(name, 0)]
        nominal = math.hypot(dx, dy)

        print("  %-8s %-12s %9.3f %9.3f %9.3f m %7.0f %%" % (
            formation, name[:12], mean, worst, nominal,
            100.0 * mean / nominal if nominal > 1e-9 else float("nan")))

    ### With a chain there is a second thing worth seeing: the links. Each robot
    ### keeps its distance from the one ahead, not from the leader, so a chain
    ### can hold every link and still sit as a whole away from where it belongs.

    if robots > 2:
        print("\n  The links of the chain, nominal:")
        for formation in sorted({f for f, _ in pooled}):
            ch = chain_of(formation, SPACING_M, 1, 1, robots)
            gaps = [math.hypot(ch[i][0] - ch[i + 1][0], ch[i][1] - ch[i + 1][1])
                    for i in range(robots - 1)]
            print("    %-8s %s" % (formation,
                                   "  ".join("%.3f m" % g for g in gaps)))

    print("\nWhat held the robots")
    for run in runs:
        if run["driving_share"] < 1.0 - 1e-9:
            share = 1.0 - run["driving_share"]
            flag = "  <-- over %.0f %%" % (100 * GATE_SHARE_WARN) if share > GATE_SHARE_WARN else ""
            print("  %-26s driving %.0f %% of the time%s" % (
                run["name"][:26], 100.0 * run["driving_share"], flag))
            for reason, count in sorted(run["held"].items(), key=lambda kv: -kv[1])[:3]:
                print("        %5.1f %%  %s" % (100.0 * count / run["samples"], reason))

    if tape:
        print("\nTape against AMCL")
        print("  %-26s %7s %9s %9s %11s" % ("run", "t", "tape", "amcl", "difference"))
        worst_tape = 0.0
        for run in runs:
            key = os.path.splitext(run["name"])[0]
            for when, measured, amcl, difference in compare_tape(run, tape.get(key, [])):
                worst_tape = max(worst_tape, abs(difference))
                print("  %-26s %7.1f %9.3f %9.3f %+11.3f" % (
                    run["name"][:26], when, measured, amcl, difference))
    else:
        worst_tape = None

    ### ------------------------------------------------- section 8

    overall_error = sum(r["error_mean"] for r in runs) / len(runs)
    worst_separation = min(r["separation_min"] for r in runs)
    worst_period = max(r["period_s"] for r in runs)
    contact = worst_separation < 2.0 * BODY_RADIUS_M

    print("\n" + "-" * 78)
    print("AGAINST SECTION 8, which was written before these runs")
    print("-" * 78)

    def verdict(ok):
        return "PASS" if ok else "FAIL"

    print("  %-44s %8.3f m   %s" % (
        "formation error, mean below %.2f m" % ERROR_MEAN_LIMIT_M,
        overall_error, verdict(overall_error < ERROR_MEAN_LIMIT_M)))

    print("  %-44s %8.3f m   %s" % (
        "no contact: separation above %.2f m" % (2.0 * BODY_RADIUS_M),
        worst_separation, verdict(not contact)))

    print("  %-44s %8.3f s   %s" % (
        "control period holds at %.0f ms" % (PERIOD_LIMIT_S * 1000),
        worst_period, verdict(worst_period <= PERIOD_LIMIT_S * 1.2)))

    if worst_tape is not None:
        print("  %-44s %8.3f m   %s" % (
            "tape and AMCL agree within %.2f m" % TAPE_AGREEMENT_LIMIT_M,
            worst_tape, verdict(worst_tape < TAPE_AGREEMENT_LIMIT_M)))
    else:
        print("  %-44s %10s   %s" % (
            "tape and AMCL agree within %.2f m" % TAPE_AGREEMENT_LIMIT_M,
            "no tape", "NOT ANSWERED"))
        print("        Section 7: without it the formation error is AMCL")
        print("        measuring itself. Pass --tape with run,t,tape_m.")

    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
