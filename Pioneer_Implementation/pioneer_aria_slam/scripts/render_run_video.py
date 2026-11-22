"""
Top-down video of one recorded run: the map, and the robots as moving dots.

Why this exists
---------------
Each robot carries a camera, so a run can be watched from inside it, looking
forward. What that cannot show is the thing the mission is actually about: the
shape the swarm holds, who is where with respect to whom, and what happens to
the column when a robot joins it or leaves it. This replays a recorded run from
above, from the samples the mission wrote, with nothing added and nothing
simulated.

What is drawn
-------------
The occupancy grid of the building in three states, the surveyed poses of the
tour, and one dot per robot with a stub for its heading and a short trail
behind it. The robot at the head of the chain carries a ring, because the head
is a role and not an identity: in a run that loses its leader the ring moves to
another dot. A robot that has not joined yet is hollow, and a robot that has
been lost is crossed out and left where it stopped.

The panel on the right reports the mission clock, the phase, the formation in
force, the size of the chain and the distance between each pair of robots, all
read from the same samples.

How the poses are recovered
---------------------------
The log writes one row per robot per control step while the swarm travels, but
during a station it writes only the robot it is driving. The pose of the head
of the chain is carried on every row in the leader columns, so the head is
recovered from there, and which robot is the head is decided from the data
itself: whenever a logged robot's own pose equals the leader columns of the
same row, that robot is the head from then on. A robot that is not being
driven is held at its last pose, which is what it is physically doing.

Usage:
    python3 render_run_video.py formation_data/tour_23.csv
    python3 render_run_video.py formation_data/join_4.csv --speed 25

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
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROBOTS = ("leia", "labrovis", "cic")

### The three hues that separate from each other for a reader with a colour
### vision deficiency. Role is carried by shape, never by a fourth hue.

COLOUR = {"leia": "#2a78d6", "labrovis": "#eb6834", "cic": "#1baf7a"}

WALL = "#3f3f3d"
UNKNOWN = "#e8e8e4"
FREE = "#ffffff"
INK = "#101010"
INK_SOFT = "#5a5a56"
PANEL = "#f7f7f4"

DISPATCH = "#2a78d6"
INSPECT = "#eb6834"
REGROUP = "#1baf7a"
ROUTE = "#7a4fbf"

### How long after a robot's LAST sample the replay waits before crossing it
### out. It matches the lost_after_s of the mission, which is the interval the
### swarm itself waits before declaring a robot gone.

HOLD_S = 5.0

TRAIL_S = 22.0

### A robot whose first sample is this far into the run was admitted rather
### than started with, and one whose last sample is this far from the end left
### rather than simply finished.

JOINED_AFTER_S = 30.0
LOST_BEFORE_S = 60.0


def read_map(path):
    """The occupancy grid in three states, with the extent it covers."""
    with open(path) as handle:
        meta = yaml.safe_load(handle)

    image = os.path.join(os.path.dirname(path), meta["image"])

    with open(image, "rb") as handle:
        magic = handle.readline().split()[0]
        fields = []

        while len(fields) < 3:
            line = handle.readline()

            if line.startswith(b"#"):
                continue

            fields += line.split()

        width, height, maximum = (int(f) for f in fields[:3])

        if magic == b"P5":
            data = np.frombuffer(handle.read(width * height), dtype=np.uint8)
        else:
            data = np.array(handle.read().split(), dtype=np.uint8)

    grid = data.reshape((height, width))

    ### The three values map_saver writes, read as themselves rather than
    ### through the thresholds of the yaml, which put the never-observed
    ### cells on the free side and would draw floor where no scan has been.

    shown = np.full(grid.shape, 1, dtype=np.uint8)
    shown[grid == 0] = 0
    shown[grid >= 250] = 2

    resolution = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])

    return shown, (ox, ox + width * resolution, oy, oy + height * resolution)


def read_run(path):
    """
    Per-robot pose tracks, the head of the chain over time, and the context.

    Return:

        (Dict, List, List) = tracks by robot, head changes, context samples
    """
    tracks = {name: {"t": [], "x": [], "y": [], "yaw": []} for name in ROBOTS}
    head = []
    context = []
    seen = set()

    with open(path) as handle:
        for row in csv.DictReader(handle):
            try:
                when = float(row["t"])
            except (TypeError, ValueError):
                continue

            who = row["follower"]

            ### The leader columns carry the head of the chain on every row.
            ### Which robot that is, is decided by the rows in which a logged
            ### robot's own pose and the leader columns are the same point.

            try:
                lx, ly = float(row["leader_x"]), float(row["leader_y"])
                lyaw = float(row["leader_yaw"])
            except (TypeError, ValueError):
                lx = ly = lyaw = None

            if who in ROBOTS:
                try:
                    fx, fy = float(row["follower_x"]), float(row["follower_y"])
                    fyaw = float(row["follower_yaw"])
                except (TypeError, ValueError):
                    fx = fy = fyaw = None

                if fx is not None:
                    track = tracks[who]
                    track["t"].append(when)
                    track["x"].append(fx)
                    track["y"].append(fy)
                    track["yaw"].append(fyaw)
                    seen.add(who)

                    if (lx is not None and abs(fx - lx) < 1e-9
                            and abs(fy - ly) < 1e-9):
                        if not head or head[-1][1] != who:
                            head.append((when, who))

            if row.get("phase"):
                context.append({"t": when, "phase": row["phase"],
                                "formation": row.get("formation") or "",
                                "leader": (lx, ly, lyaw)})

    ### The head's own pose is logged only while it is being driven, so the
    ### leader columns are folded into its track to fill the rest.

    for when, who in head:
        pass

    if head:
        fold_leader(path, tracks, head)

    return tracks, head, context


def fold_leader(path, tracks, head):
    """Add the leader columns to the track of whichever robot is the head."""
    changes = [(w, n) for w, n in head]

    with open(path) as handle:
        for row in csv.DictReader(handle):
            try:
                when = float(row["t"])
                lx, ly = float(row["leader_x"]), float(row["leader_y"])
                lyaw = float(row["leader_yaw"])
            except (TypeError, ValueError):
                continue

            who = None

            for at, name in changes:
                if at <= when:
                    who = name
                else:
                    break

            if who is None:
                who = changes[0][1]

            track = tracks[who]
            track["t"].append(when)
            track["x"].append(lx)
            track["y"].append(ly)
            track["yaw"].append(lyaw)

    for track in tracks.values():
        order = np.argsort(np.array(track["t"]))

        for key in ("t", "x", "y", "yaw"):
            track[key] = list(np.array(track[key])[order])


def stations(path):
    """Every surveyed pose of the tour, flattened for drawing."""
    with open(path) as handle:
        raw = yaml.safe_load(handle)

    out = []

    for key, block in raw.items():
        if not isinstance(block, dict) or "stations" not in block:
            continue

        group = block["stations"]
        station = group[0] if isinstance(group, list) else group

        out.append((station["dispatch"], DISPATCH, "s"))
        out.append((station["regroup"], REGROUP, "^"))

        for point in station["points"]:
            out.append((point, INSPECT, "o"))

    return out


def at_time(track, when, grace):
    """
    The pose a robot holds at a moment, or None when it is not there yet.

    A robot is NOT called gone merely because it has not been logged for a
    while. The log writes only the robot it is driving during a station, so a
    robot that is standing on its inspection point goes unlogged for minutes
    while being exactly where the replay should keep drawing it. It is gone
    only once the moment is past the last sample it ever produced, which is
    what a robot dropped from the swarm actually looks like in the record.

    Getting this wrong is not cosmetic: a plain gap test crossed LABROVIS out
    in the middle of a station and left LEIA drawn alive for the first
    twenty-five seconds after it had been failed, which is the opposite of
    what the run did.
    """
    times = track["t"]

    if not times or when < times[0]:
        return None, "waiting"

    index = bisect.bisect_right(times, when) - 1
    pose = (track["x"][index], track["y"][index], track["yaw"][index])

    if when > times[-1] + grace:
        return pose, "gone"

    return pose, "live"


def trail_of(track, when, span):
    """The piece of a robot's path over the last stretch of mission time."""
    times = track["t"]

    if not times:
        return [], []

    stop = bisect.bisect_right(times, when)
    start = bisect.bisect_left(times, when - span)

    return track["x"][start:stop], track["y"][start:stop]


def context_at(context, when):
    """The phase and formation in force at a moment."""
    if not context:
        return "", ""

    times = [c["t"] for c in context]
    index = min(bisect.bisect_right(times, when), len(context) - 1)

    return context[index]["phase"], context[index]["formation"]


def build(figure, shown, extent, poses, title, subtitle):
    """The static part of every frame, drawn once.

    Three regions. The building is tall and narrow, so on its own it leaves
    half of a wide frame empty; the follow view fills that half with the thing
    a reader actually wants to see, which is the shape of the swarm at the
    scale of the swarm rather than at the scale of the floor.
    """
    grid = figure.add_gridspec(2, 2, width_ratios=[0.62, 1.0],
                               height_ratios=[1.0, 0.44],
                               left=0.045, right=0.985, top=0.895,
                               bottom=0.105, wspace=0.14, hspace=0.14)

    whole = figure.add_subplot(grid[:, 0])
    close = figure.add_subplot(grid[0, 1])
    side = figure.add_subplot(grid[1, 1])

    rows, cols = np.where(shown != 1)
    left, right, bottom, top = extent
    height, width = shown.shape
    per_x = (right - left) / width
    per_y = (top - bottom) / height

    bounds = (left + per_x * (cols.min() - 6), left + per_x * (cols.max() + 6),
              top - per_y * (rows.max() + 6), top - per_y * (rows.min() - 6))

    for axes, label in ((whole, "the whole building"),
                        (close, "following the swarm")):
        axes.imshow(shown, cmap=ListedColormap([WALL, UNKNOWN, FREE]),
                    vmin=0, vmax=2, origin="upper", extent=extent,
                    interpolation="nearest", zorder=0)

        for pose, colour, marker in poses:
            axes.plot([pose["x"]], [pose["y"]], marker, color=colour,
                      markersize=5.0 if axes is close else 4.0,
                      markeredgecolor="white", markeredgewidth=0.5,
                      alpha=0.7, zorder=2)

        axes.set_aspect("equal")
        axes.tick_params(labelsize=7.5, colors=INK_SOFT)
        axes.grid(True, color="#dedeDA", linewidth=0.4)
        axes.set_axisbelow(True)
        axes.set_title(label, fontsize=9.5, color=INK_SOFT, pad=5)

        for spine in axes.spines.values():
            spine.set_color("#c9c9c4")

    whole.set_xlim(bounds[0], bounds[1])
    whole.set_ylim(bounds[2], bounds[3])
    whole.set_xlabel("x (m)", fontsize=8.5, color=INK_SOFT)
    whole.set_ylabel("y in the map frame (m)", fontsize=8.5, color=INK_SOFT)

    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    side.set_xticks([])
    side.set_yticks([])
    side.set_facecolor(PANEL)

    for spine in side.spines.values():
        spine.set_color("#dcdcd6")

    figure.suptitle(title, fontsize=14, color=INK, y=0.985)

    if subtitle:
        figure.text(0.5, 0.952, subtitle, ha="center", va="top",
                    fontsize=9.5, color=INK_SOFT)

    return whole, close, side


### What each kind of run is, so that a viewer who did not run it knows what
### it is watching. Matched on the prefix of the file name.

STORY = {
    "tour": "nominal tour: a chain of three inspects nine points over three "
            "laboratories",
    "loss_leader": "the leader is failed after the first station; the nearest "
                   "follower takes the head",
    "join": "the run starts as a pair and a third robot is admitted at the "
            "tail during the first leg",
}


def story_of(run):
    """The one-line description that belongs to a run of this name."""
    for prefix in sorted(STORY, key=len, reverse=True):
        if run.startswith(prefix):
            return STORY[prefix]

    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="the sample log of one run")
    parser.add_argument("-o", "--out", default=None)
    parser.add_argument("--speed", type=float, default=20.0,
                        help="seconds of mission per second of video")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--label", default=None,
                        help="name shown on the video, when the file name of "
                             "the run is ambiguous between campaigns")
    parser.add_argument("--follow", type=float, default=4.2,
                        help="half width of the follow view, in metres")
    parser.add_argument("--map", default=os.path.join(
        HERE, "maps", "mapa_pioneer_2026_10_04_edit.yaml"))
    parser.add_argument("--stations", default=os.path.join(
        HERE, "config", "inspection_points.yaml"))
    args = parser.parse_args()

    import cv2

    run = os.path.splitext(os.path.basename(args.csv))[0]
    out = args.out or os.path.join(HERE, "..", "videos", "%s.mp4" % run)
    out = os.path.abspath(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)

    print("  run      %s" % args.csv)

    shown, extent = read_map(args.map)
    tracks, head_changes, context = read_run(args.csv)
    poses = stations(args.stations)

    spans = [(t["t"][0], t["t"][-1]) for t in tracks.values() if t["t"]]
    start = min(s for s, _ in spans)
    stop = max(e for _, e in spans)

    print("  robots   %s"
          % ", ".join("%s %d samples" % (n, len(v["t"]))
                      for n, v in tracks.items() if v["t"]))

    ### The two events worth captioning are read from the samples and not
    ### from the log: a robot that first appears has joined, and a robot whose
    ### samples stop while the run goes on has been lost.

    ### A head is only RECOGNISED in the samples when it is being driven to a
    ### point of its own, which in a run that loses its leader is not until
    ### long after the handover. The role cannot belong to a robot that has
    ### left, so a change is pulled back to the moment the previous head was
    ### last seen. Without this the ring vanishes for the fifty seconds in
    ### which the handover is the thing worth watching.

    for position in range(1, len(head_changes)):
        leaving = tracks[head_changes[position - 1][1]]["t"]

        if leaving and leaving[-1] < head_changes[position][0]:
            head_changes[position] = (leaving[-1], head_changes[position][1])

    events = []

    for name, track in tracks.items():
        if not track["t"]:
            continue

        if track["t"][0] > start + JOINED_AFTER_S:
            events.append((track["t"][0], "%s joins the chain" % name.upper()))

        if track["t"][-1] < stop - LOST_BEFORE_S:
            events.append((track["t"][-1], "%s is lost" % name.upper()))

    for position, (at, name) in enumerate(head_changes):
        if position:
            events.append((at, "%s takes the head of the chain" % name.upper()))

    events.sort()

    print("  head     %s"
          % " -> ".join("%s at %.0f s" % (n, w - start)
                        for w, n in head_changes))

    for when, what in events:
        print("  event    %6.1f s  %s" % (when - start, what))

    print("  mission  %.1f s, at %.0fx -> %.1f s of video"
          % (stop - start, args.speed, (stop - start) / args.speed))

    figure = plt.figure(figsize=(args.width / 100.0, args.height / 100.0),
                        dpi=100, facecolor="white")

    whole, close, side = build(figure, shown, extent, poses,
                               args.label or run, story_of(run))

    ### Every artist that changes is made once and updated in place. Each
    ### robot carries one set in the overview and one in the follow view.

    art = {}

    for name in ROBOTS:
        colour = COLOUR[name]
        art[name] = {}

        for key, axes, big in (("whole", whole, False), ("close", close, True)):
            trail, = axes.plot([], [], "-", color=colour,
                               linewidth=2.0 if big else 1.5, alpha=0.55,
                               zorder=4)
            stub, = axes.plot([], [], "-", color=colour,
                              linewidth=3.0 if big else 2.2,
                              solid_capstyle="round", zorder=6)
            dot, = axes.plot([], [], "o", color=colour,
                             markersize=15 if big else 9,
                             markeredgecolor="white", markeredgewidth=1.5,
                             zorder=7)
            tag = axes.annotate("", (0, 0), textcoords="offset points",
                                xytext=(12, 9), fontsize=9.5, color=colour,
                                fontweight="bold", zorder=8)
            tag.set_visible(big)
            art[name][key] = {"trail": trail, "stub": stub, "dot": dot,
                              "tag": tag}

    rings = {}

    for key, axes, big in (("whole", whole, False), ("close", close, True)):
        rings[key], = axes.plot([], [], "o", color="none",
                                markersize=26 if big else 17,
                                markeredgecolor=INK, markeredgewidth=2.0,
                                zorder=6)

    readout = side.text(0.045, 0.90, "", ha="left", va="top", fontsize=11,
                        family="monospace", color=INK, linespacing=1.55)

    gaps_text = side.text(0.55, 0.90, "", ha="left", va="top", fontsize=11,
                          family="monospace", color=INK, linespacing=1.55)

    banner = figure.text(0.5, 0.062, "", ha="center", va="bottom",
                         fontsize=12.5, color=INK, fontweight="bold")

    keys = [Line2D([], [], marker="o", color=COLOUR[n], linestyle="",
                   markersize=9, markeredgecolor="white", label=n.upper())
            for n in ROBOTS]
    keys.append(Line2D([], [], marker="o", color="none", linestyle="",
                       markersize=12, markeredgecolor=INK,
                       label="head of the chain"))
    keys.append(Line2D([], [], marker="X", color="#b9b9b4", linestyle="",
                       markersize=10, label="lost, left where it stopped"))
    figure.legend(handles=keys, loc="lower center", ncol=5,
                  bbox_to_anchor=(0.5, -0.004), frameon=False, fontsize=9.5,
                  handlelength=1.6, columnspacing=2.0)

    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (args.width, args.height))

    if not writer.isOpened():
        print("  could not open the writer for %s" % out)
        sys.exit(1)

    step = args.speed / float(args.fps)
    frames = int(math.ceil((stop - start) / step))
    began = time.time()
    centre = None

    for index in range(frames):
        when = start + index * step
        phase, formation = context_at(context, when)
        live = []

        for name in ROBOTS:
            pose, state = at_time(tracks[name], when, HOLD_S)
            pieces = art[name]

            if pose is None:
                ### Not admitted yet. It is standing where its first sample
                ### puts it, which is where it was parked.
                rest = (tracks[name]["x"][0], tracks[name]["y"][0]) \
                    if tracks[name]["t"] else None

                for key in ("whole", "close"):
                    bit = pieces[key]

                    if rest is None:
                        bit["dot"].set_data([], [])
                    else:
                        bit["dot"].set_data([rest[0]], [rest[1]])
                        bit["dot"].set_marker("o")
                        bit["dot"].set_markerfacecolor("none")
                        bit["dot"].set_markeredgecolor(COLOUR[name])
                        bit["tag"].xy = rest
                        bit["tag"].set_text("%s waiting" % name.upper())

                    bit["stub"].set_data([], [])
                    bit["trail"].set_data([], [])

                continue

            x, y, yaw = pose
            gone = state == "gone" and when < stop - 5.0
            trail_x, trail_y = trail_of(tracks[name], when, TRAIL_S)

            for key in ("whole", "close"):
                bit = pieces[key]
                big = key == "close"

                bit["dot"].set_data([x], [y])
                bit["dot"].set_marker("X" if gone else "o")
                bit["dot"].set_markerfacecolor("#b9b9b4" if gone
                                               else COLOUR[name])
                bit["dot"].set_markeredgecolor("white")
                bit["tag"].xy = (x, y)
                bit["tag"].set_text("%s%s" % (name.upper(),
                                              " lost" if gone else ""))

                if gone:
                    bit["stub"].set_data([], [])
                    bit["trail"].set_data([], [])
                else:
                    bit["stub"].set_data([x, x + 0.55 * math.cos(yaw)],
                                         [y, y + 0.55 * math.sin(yaw)])
                    bit["trail"].set_data(trail_x, trail_y)

            if not gone:
                live.append((name, x, y))

        alive = set(name for name, _, _ in live)

        ### The head of the chain is a role, and in a run that loses its
        ### leader this ring moves to the robot that takes over. The timeline
        ### it reads has already been corrected at load time.

        who = head_changes[0][1] if head_changes else None

        for at, name in head_changes:
            if at <= when:
                who = name
            else:
                break

        placed = dict((n, (x, y)) for n, x, y in live)

        for key in ("whole", "close"):
            if who in placed:
                rings[key].set_data([placed[who][0]], [placed[who][1]])
            else:
                rings[key].set_data([], [])

        ### The follow view keeps the swarm inside it and is eased towards the
        ### centroid, because a window that snaps every frame is unwatchable.

        if live:
            want = (sum(p[1] for p in live) / len(live),
                    sum(p[2] for p in live) / len(live))
            centre = want if centre is None else (
                centre[0] + 0.18 * (want[0] - centre[0]),
                centre[1] + 0.18 * (want[1] - centre[1]))

            spread = max([math.hypot(a[1] - b[1], a[2] - b[2])
                          for a in live for b in live] + [0.0])
            half = max(args.follow, spread / 2.0 + 1.6)

            close.set_xlim(centre[0] - half, centre[0] + half)
            close.set_ylim(centre[1] - half, centre[1] + half)

        gaps = []

        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, b = live[i], live[j]
                gaps.append("  %-3s-%-3s %5.2f m"
                            % (a[0][:3].upper(), b[0][:3].upper(),
                               math.hypot(a[1] - b[1], a[2] - b[2])))

        readout.set_text(
            "mission    %6.1f s\n"
            "of         %6.1f s\n"
            "replay     %5.0fx\n"
            "\n"
            "phase      %s\n"
            "formation  %s"
            % (when - start, stop - start, args.speed, phase or "-",
               formation or "-"))

        gaps_text.set_text(
            "head     %s\n"
            "chain    %d robots\n"
            "\n"
            "between centres\n%s"
            % (who.upper() if who else "-", len(live),
               "\n".join(gaps) or "  -"))

        ### An event is announced for a few seconds of mission time after it
        ### happens, which at these speeds is a readable moment of video.

        ### Two things can happen at the same instant, and in the run that
        ### loses its leader they do: the robot goes and the role moves.

        said = [what for at, what in events if 0.0 <= when - at <= 30.0]

        banner.set_text("   ".join(said))

        figure.canvas.draw()
        buffer = np.frombuffer(figure.canvas.tostring_rgb(), dtype=np.uint8)
        image = buffer.reshape(figure.canvas.get_width_height()[::-1] + (3,))
        writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        if index % 250 == 0:
            print("    %5.1f %%  %6.1f s elapsed"
                  % (100.0 * (index + 1) / frames, time.time() - began))

    writer.release()
    plt.close(figure)

    print("  wrote %s  (%d frames, %.0f s of video, %.0f s to render)"
          % (out, frames, frames / float(args.fps), time.time() - began))


if __name__ == "__main__":
    main()
