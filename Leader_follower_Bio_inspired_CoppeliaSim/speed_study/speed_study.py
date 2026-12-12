"""
speed_study.py

What changes when the swarm moves at a higher translational speed. Written for the thirteenth
comment of reviewer 1 in the IEEE Access review.

The experiment multiplied the forward speed of every robot by 2, 3 and 4, with five complete
missions per factor in each test scenario (scenes 1, 9 and 6, which are test scenarios 1, 2 and 3),
45 missions in all, filed in ../run_records/5_vel.zip. The reference at x1 is the 15 noiseless runs
of the article (../run_records/1_sin_ruido_articulo.zip). Only the forward speed was scaled. The
heading PID, the arrival radius, the cap of 300 iterations per waypoint and the infrared constraint
are those of the article.

Mission level, every run. Whether the four stages were completed, how many of the twelve
inspection points were reached, how long the completed missions took, the formation error and
cohesion over every recorded sample, contacts and clearances.

Stage 1, every run. All 60 runs completed the formation phase of stage 1, even those that aborted
later, so stage 1 compares like with like without keeping only the missions that survived.

Mechanism, per formation step
    leader_speed_moving_m_s,    median speed while moving (above 0.01 m/s)
    follower_speed_moving_m_s
    cross_track_*               largest distance of the executed path from the straight segment
                                between the start of the step and its goal
    steps_at_cap_pct            formation steps that hit the cap of 300 iterations before every
                                robot arrived (event waypoint_no_alcanzado)
    pinned                      one contact lasted more than 60 s
    dispersion_pct              formation samples with a follower more than 1.5 m from the leader,
                                while no formation places a follower farther than 0.85 m
    sentinel                    the path planner returned its 1e10 sentinel as a goal (|x| or
                                |y| above 11 m), and where the robot was when it did

Statistics are two-sided Mann-Whitney tests against x1, with the function of analyze_noise.py,
and a two-sided Fisher exact test for the share of completed missions.

Before running, extract ../run_records/1_sin_ruido_articulo.zip and ../run_records/5_vel.zip into
../run_records/, keeping the folder names, which Windows needs short.

Usage, from this folder or from anywhere:

    python speed_study.py
    python speed_study.py --figure-only     # redraw from the saved results

Output, in this folder:

    speed_runs.csv       one row per run
    speed_summary.csv    one row per factor and scenario, and per factor over the three scenarios
    speed.pdf            (a) missions completed, (b) neighbor error, (c) longest contact,
                         (d) cross-track deviation

The names inside the run folders (resumen.json, trayectorias.csv, fase, etapa...) are those the
controller writes, and they are kept as recorded.
"""

import argparse
import csv
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONTROLLER = os.path.dirname(HERE)
os.chdir(CONTROLLER)
sys.path.insert(0, CONTROLLER)
sys.path.insert(0, os.path.join(CONTROLLER, "Libraries"))

import analyze_noise as NOISE   # noqa: E402
import run_paths                # noqa: E402
import Free_Space as FS         # noqa: E402

SCENES = (1, 9, 6)
FACTORS = (10, 20, 30, 40)          # tenths, as in the folder tag -velNN-
LEADER = "EVA_0"
INSPECTION_POINTS = 12              # four stages, three robots
THRESHOLD_MOVING = 0.01             # m/s
THRESHOLD_DISPERSION = 1.5          # m
SENTINEL = 11.0                     # m, beyond any arena of the test scenes
STEP_MIN = 0.05                     # m, shorter steps carry no direction to deviate from
PINNED_S = 60.0                     # s, a single contact longer than this pins the robot


def read_csv(folder, name):
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def clearance_center(x, y, rectangles):
    """Distance from a point to the nearest scene object, negative inside it."""
    best = float("inf")
    for x0, x1, y0, y1 in rectangles:
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        if dx == 0.0 and dy == 0.0:
            d = -min(x - x0, x1 - x, y - y0, y1 - y)
        else:
            d = math.hypot(dx, dy)
        best = min(best, d)
    return best


def deviation_from_segment(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def percentile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    i = int(math.floor(k))
    j = min(i + 1, len(xs) - 1)
    return xs[i] + (xs[j] - xs[i]) * (k - i)


def mean(xs):
    return st.mean(xs) if xs else None


def runs():
    """(factor, scene, folder) of the 15 runs of the article and the 45 of the speed experiment."""
    out = []
    for scene in SCENES:
        out += [(10, scene, p) for p in NOISE.clean(scene)]
    for p in run_paths.find("*-vel??-et4-rep*_scene_*"):
        m = re.search(r"-vel(\d\d)-et4-rep\d+_scene_(\d+)$", p)
        if m and os.path.isfile(os.path.join(p, "resumen.json")):
            out.append((int(m.group(1)), int(m.group(2)), p))
    return out


def measure(factor, scene, folder):
    with open(os.path.join(folder, "resumen.json"), encoding="utf-8") as fh:
        everything = json.load(fh)
    r = everything["resumen"]
    rectangles = FS.rectangles_of_scene(r["escena"])

    row = {"factor": factor / 10.0, "scene": scene, "repetition": r["repeticion"],
           "run": os.path.basename(folder),
           "stages_completed": r["etapas_completadas"],
           "completed": int(r["etapas_completadas"] == 4),
           "failure": r["fallo"],
           "duration_s": r["duracion_total_s"],
           "neighbor_error_mean_m": r["error_formacion_medio_m"],
           "cohesion_pct": r["cohesion_pct"],
           "contacts_total": r["contactos_total"],
           "contacts_obstacle": r["contactos_obstaculo"],
           "contacts_robot": r["contactos_robot"],
           "time_in_contact_s": r["tiempo_en_contacto_s"],
           "min_obstacle_clearance_m": r["holgura_min_obstaculo_m"],
           "min_robot_clearance_m": r["holgura_min_robots_m"],
           "failed_arrivals": r["llegadas_fallidas"]}

    ### Inspection points and regrouping moves (llegadas.csv mixes both phases) ###

    arrivals = read_csv(folder, "llegadas.csv")
    inspection = [a for a in arrivals if a["fase"] == "inspeccion"]
    regroup = [a for a in arrivals if a["fase"] == "reagrupamiento"]
    row["inspection_points_reached"] = sum(1 for a in inspection if a["llego"] == "True")
    row["regrouping_arrivals_pct"] = (100.0 * sum(1 for a in regroup if a["llego"] == "True") / len(regroup)
                                      if regroup else None)

    ### Stage 1, formation phase ###

    metrics = read_csv(folder, "metricas_formacion.csv")
    s1 = [m for m in metrics if m["etapa"] == "1" and m["fase"] == "formacion"]
    row["stage1_error_m"] = mean([float(m["error"]) for m in s1])
    row["stage1_cohesion_pct"] = mean([100.0 * float(m["en_tolerancia"]) for m in s1])
    row["stage1_duration_s"] = next((p["duracion_s"] for p in everything.get("por_etapa_y_fase", [])
                                     if p["etapa"] == 1 and p["fase"] == "formacion"), None)
    contacts = read_csv(folder, "contactos.csv")
    row["stage1_time_in_contact_s"] = sum(float(c["duracion_s"]) for c in contacts
                                          if c["etapa"] == "1" and c["fase"] == "formacion")

    ### A robot pinned against a machine or a teammate, one contact longer than a minute ###

    row["longest_contact_s"] = max([float(c["duracion_s"]) for c in contacts] or [0.0])
    row["pinned"] = int(row["longest_contact_s"] > PINNED_S)

    ### Steps that hit the iteration cap ###

    steps = {(m["etapa"], m["paso"]) for m in metrics if m["fase"] == "formacion"}
    events = read_csv(folder, "eventos.csv")
    at_cap = sum(1 for e in events if e["tipo"] == "waypoint_no_alcanzado" and e["fase"] == "formacion")
    row["formation_steps"] = len(steps)
    row["steps_at_cap_pct"] = 100.0 * at_cap / len(steps) if steps else None

    ### Trajectories: speed, cross-track deviation, dispersion, sentinel ###

    v_leader, v_followers, deviations = [], [], []
    group, previous = {}, {}
    instants = {}
    sentinel = None

    def close(key):
        g = group.pop(key, None)
        if not g:
            return
        ax, ay, bx, by = g["start"] + g["goal"]
        if math.hypot(bx - ax, by - ay) > STEP_MIN:
            deviations.append(max(deviation_from_segment(px, py, ax, ay, bx, by) for px, py in g["points"]))

    with open(os.path.join(folder, "trayectorias.csv"), newline="", encoding="utf-8") as fh:
        for f in csv.DictReader(fh):
            robot = f["robot"]
            x, y = float(f["x"]), float(f["y"])
            try:
                gx, gy = float(f["x_meta"]), float(f["y_meta"])
            except ValueError:
                gx = gy = None
            bad = gx is not None and (abs(gx) > SENTINEL or abs(gy) > SENTINEL)
            if bad and sentinel is None:
                leader = previous.get(LEADER, (x, y, None))
                sentinel = {"t_s": float(f["t_s"]), "stage": int(f["etapa"]), "phase": f["fase"],
                            "robot": robot, "clearance_m": clearance_center(x, y, rectangles),
                            "distance_to_leader_m": math.hypot(x - leader[0], y - leader[1])}

            if f["fase"] == "formacion" and f["paso"] != "0":
                key_step = (f["etapa"], f["paso"])

                ### Speed between consecutive samples of the same robot and step ###

                p = previous.get(robot)
                if p is not None and p[2] == key_step:
                    dt = float(f["t_s"]) - p[3]
                    if 0.0 < dt < 1.0:
                        v = math.hypot(x - p[0], y - p[1]) / dt
                        if v > THRESHOLD_MOVING:
                            (v_leader if robot == LEADER else v_followers).append(v)

                ### Cross-track deviation, one group per robot, step and goal ###

                key = (robot,)
                g = group.get(key)
                if g is not None and (g["step"] != key_step or g["goal"] != (gx, gy)):
                    close(key)
                    g = None
                if g is None and gx is not None and not bad:
                    group[key] = {"step": key_step, "start": (x, y), "goal": (gx, gy), "points": []}
                if key in group:
                    group[key]["points"].append((x, y))

                ### Positions of the three robots at the same control iteration ###

                instants.setdefault((f["etapa"], f["paso"], f["iteracion"]), {})[robot] = (x, y)
            else:
                close((robot,))

            previous[robot] = (x, y, (f["etapa"], f["paso"]) if f["fase"] == "formacion" else None,
                               float(f["t_s"]))

    for key in list(group):
        close(key)

    dispersed = total = 0
    distance_max = 0.0
    for pos in instants.values():
        if LEADER not in pos or len(pos) < 2:
            continue
        lx, ly = pos[LEADER]
        d = max(math.hypot(px - lx, py - ly) for r_, (px, py) in pos.items() if r_ != LEADER)
        distance_max = max(distance_max, d)
        total += 1
        dispersed += d > THRESHOLD_DISPERSION

    row["leader_speed_moving_m_s"] = st.median(v_leader) if v_leader else None
    row["follower_speed_moving_m_s"] = st.median(v_followers) if v_followers else None
    row["cross_track_median_m"] = st.median(deviations) if deviations else None
    row["cross_track_p90_m"] = percentile(deviations, 0.9)
    row["dispersion_pct"] = 100.0 * dispersed / total if total else None
    row["max_follower_leader_distance_m"] = distance_max
    row["sentinel"] = int(sentinel is not None)
    for k in ("t_s", "stage", "phase", "robot", "clearance_m", "distance_to_leader_m"):
        row["sentinel_" + k] = sentinel[k] if sentinel else None

    ### Why an aborted mission stopped ###

    if row["completed"]:
        row["abort_cause"] = ""
    elif sentinel is not None:
        row["abort_cause"] = "sentinel"
    else:
        row["abort_cause"] = "blockage"
    return row


def p_fisher(a_yes, a_n, b_yes, b_n):
    from scipy.stats import fisher_exact
    return fisher_exact([[a_yes, a_n - a_yes], [b_yes, b_n - b_yes]])[1]


METRICS = [  # (key, label, runs it is taken over)
    ("duration_s", "mission duration (s)", "completed"),
    ("inspection_points_reached", "inspection points reached", "all"),
    ("leader_speed_moving_m_s", "leader speed moving (m/s)", "all"),
    ("follower_speed_moving_m_s", "follower speed moving (m/s)", "all"),
    ("neighbor_error_mean_m", "formation error (m)", "all"),
    ("cohesion_pct", "cohesion (%)", "all"),
    ("stage1_error_m", "stage 1 formation error (m)", "all"),
    ("stage1_cohesion_pct", "stage 1 cohesion (%)", "all"),
    ("stage1_duration_s", "stage 1 formation time (s)", "all"),
    ("stage1_time_in_contact_s", "stage 1 time in contact (s)", "all"),
    ("contacts_total", "contacts per mission", "all"),
    ("time_in_contact_s", "time in contact (s)", "all"),
    ("longest_contact_s", "longest single contact (s)", "all"),
    ("min_obstacle_clearance_m", "min obstacle clearance (m)", "all"),
    ("min_robot_clearance_m", "min robot clearance (m)", "all"),
    ("regrouping_arrivals_pct", "regrouping moves arrived (%)", "all"),
    ("steps_at_cap_pct", "steps at the iteration cap (%)", "all"),
    ("cross_track_median_m", "cross-track deviation, median (m)", "all"),
    ("cross_track_p90_m", "cross-track deviation, p90 (m)", "all"),
    ("dispersion_pct", "samples with a follower > 1.5 m (%)", "all"),
]


def values(rows, key, which):
    if which == "completed":
        rows = [f for f in rows if f["completed"]]
    return [f[key] for f in rows if f[key] is not None]


def text(xs):
    if not xs:
        return "--"
    if len(xs) == 1:
        return "%.3g (n=1)" % xs[0]
    return "%.3g [%.3g, %.3g]" % (st.median(xs), percentile(xs, 0.25), percentile(xs, 0.75))


def analysis():
    rows = [measure(*c) for c in runs()]
    with open(os.path.join(HERE, "speed_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    groups = {}
    for f in rows:
        groups.setdefault((int(round(10 * f["factor"])), f["scene"]), []).append(f)
        groups.setdefault((int(round(10 * f["factor"])), "all"), []).append(f)

    summary = []
    for scene in SCENES + ("all",):
        print("=" * 112)
        print("SCENE %s" % scene if scene != "all" else "ALL THREE SCENES")
        print("=" * 112)
        ref = groups[(10, scene)]
        print("   %-38s" % "metric" + "".join("%-19s" % ("x%d" % (k // 10)) for k in FACTORS))

        n_c = {k: (sum(f["completed"] for f in groups[(k, scene)]), len(groups[(k, scene)])) for k in FACTORS}
        cells = []
        for k in FACTORS:
            extra = "" if k == 10 else "  p=%.3f" % p_fisher(n_c[10][0], n_c[10][1], *n_c[k])
            cells.append("%-19s" % ("%d/%d%s" % (n_c[k][0], n_c[k][1], extra)))
        print("   %-38s" % "missions completed" + "".join(cells))
        causes = {k: [f["abort_cause"] for f in groups[(k, scene)] if f["abort_cause"]] for k in FACTORS}
        print("   %-38s" % "  aborted by sentinel / blockage" + "".join(
            "%-19s" % ("%d / %d" % (causes[k].count("sentinel"), causes[k].count("blockage"))) for k in FACTORS))
        print("   %-38s" % "runs with a contact > 60 s" + "".join(
            "%-19s" % ("%d" % sum(f["pinned"] for f in groups[(k, scene)])) for k in FACTORS))
        print("   %-38s" % "runs with a planner sentinel" + "".join(
            "%-19s" % ("%d" % sum(f["sentinel"] for f in groups[(k, scene)])) for k in FACTORS))

        for k in FACTORS:
            row = {"factor": k / 10.0, "scene": scene, "runs": n_c[k][1], "completed": n_c[k][0],
                   "p_completed": None if k == 10 else p_fisher(n_c[10][0], n_c[10][1], *n_c[k]),
                   "aborted_sentinel": causes[k].count("sentinel"),
                   "aborted_blockage": causes[k].count("blockage"),
                   "with_sentinel": sum(f["sentinel"] for f in groups[(k, scene)]),
                   "pinned": sum(f["pinned"] for f in groups[(k, scene)]),
                   "p_pinned": None if k == 10 else p_fisher(
                       sum(f["pinned"] for f in ref), len(ref),
                       sum(f["pinned"] for f in groups[(k, scene)]), len(groups[(k, scene)]))}
            for key, _, which in METRICS:
                xs = values(groups[(k, scene)], key, which)
                row[key + "_median"] = st.median(xs) if xs else None
                row[key + "_q1"] = percentile(xs, 0.25)
                row[key + "_q3"] = percentile(xs, 0.75)
                row[key + "_p"] = (None if k == 10 else NOISE.mann_whitney_p(values(ref, key, which), xs))
            summary.append(row)

        for key, label, which in METRICS:
            line = "   %-38s" % label
            a = values(ref, key, which)
            for k in FACTORS:
                xs = values(groups[(k, scene)], key, which)
                t = text(xs)
                if k != 10 and xs and a:
                    p = NOISE.mann_whitney_p(a, xs)
                    t = "%.3g%s" % (st.median(xs), "*" if p is not None and p < 0.05 else "")
                elif xs:
                    t = "%.3g" % st.median(xs)
                line += "%-19s" % t
            print(line)
        print("   (medians; * two-sided Mann-Whitney p < 0.05 against x1; duration over completed missions)")
        print()

    with open(os.path.join(HERE, "speed_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print("Planner sentinel, robot position when it first appeared:")
    for f in rows:
        if f["sentinel"]:
            print("   x%-4g scene %d rep %-3s %-9s stage %d %s  clearance %.2f m (centre to object), %.2f m from the leader"
                  % (f["factor"], f["scene"], f["repetition"], f["abort_cause"] or "complete",
                     f["sentinel_stage"], f["sentinel_robot"], f["sentinel_clearance_m"],
                     f["sentinel_distance_to_leader_m"]))
    print("\nAborted missions:")
    for f in rows:
        if not f["completed"]:
            print("   x%-4g scene %d rep %-3s %-9s %d/4  %s" % (f["factor"], f["scene"], f["repetition"],
                                                            f["abort_cause"], f["stages_completed"], f["failure"][:90]))


### ------------------------------------------------------------------------------- ###
###  Figure                                                                           ###
### ------------------------------------------------------------------------------- ###

def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import pandas as pd

    scenes = [(1, "Test scenario 1", "#257de0", "o", -0.22),
              (9, "Test scenario 2", "#f47230", "s", 0.0),
              (6, "Test scenario 3", "#00b894", "^", 0.22)]
    factors = [1.0, 2.0, 3.0, 4.0]
    ink, ink_2, size, d_safe, floor_contact = "#1f1f1f", "#6b6b6b", 8.5, 0.08, 1.0

    def axes(ax, title, ylabel, labels):
        ax.set_title(title, fontsize=size + 0.5, loc="left")
        ax.set_ylabel(ylabel, fontsize=size)
        ax.set_xticks(range(len(factors)))
        ax.set_xticklabels(labels, fontsize=size - 1.5)
        ax.set_xlim(-0.55, len(factors) - 0.45)
        ax.tick_params(labelsize=size - 1.5, colors=ink)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    def points(ax, d, column, floor=None):
        for scene, _, color, marker, dx in scenes:
            for i, f in enumerate(factors):
                s = d[(d.scene == scene) & (d.factor == f)]
                ys = s[column].clip(lower=floor) if floor else s[column]
                n = len(s)
                xs = [i + dx + (k - (n - 1) / 2.0) * 0.035 for k in range(n)]
                for x, y, done in zip(xs, ys, s.completed):
                    ax.scatter([x], [y], s=16, marker=marker, linewidths=0.9, zorder=3,
                               facecolor=color if done else "white", edgecolor=color)
                if n:
                    m = st.median(list(ys))
                    ax.plot([i + dx - 0.09, i + dx + 0.09], [m, m], color=ink, linewidth=1.1, zorder=4)

    d = pd.read_csv(os.path.join(HERE, "speed_runs.csv"))
    speeds = {f: d[d.factor == f].leader_speed_moving_m_s.median() for f in factors}
    labels = ["$\\times$%d\n%.3f m/s" % (f, speeds[f]) for f in factors]

    plt.rcParams.update({"font.family": "serif", "axes.linewidth": 0.7, "xtick.direction": "in",
                         "ytick.direction": "in", "pdf.fonttype": 42})
    fig, ((a, b), (c, e)) = plt.subplots(2, 2, figsize=(7.4, 4.9), constrained_layout=True)

    ### (a) Missions completed ###

    for scene, name, color, marker, dx in scenes:
        heights = [int(d[(d.scene == scene) & (d.factor == f)].completed.sum()) for f in factors]
        a.bar([i + dx for i in range(len(factors))], heights, width=0.2, color=color,
              edgecolor="white", linewidth=0.8, label=name, zorder=2)
        for i, h in enumerate(heights):
            if h == 0:
                a.text(i + dx, 0.08, "0", ha="center", va="bottom", fontsize=size - 1, color=color)
    axes(a, "(a)", "Missions completed (of 5)", labels)
    a.set_ylim(0, 5.6)
    a.set_yticks(range(6))

    ### (b) Neighbor error ###

    points(b, d, "neighbor_error_mean_m")
    axes(b, "(b)", "Mean neighbor error (m)", labels)
    b.set_yscale("log")
    b.set_yticks([0.03, 0.1, 0.3, 1.0, 2.0])
    b.set_yticklabels(["0.03", "0.1", "0.3", "1", "2"])
    b.set_ylim(0.025, 3.0)

    ### (c) Longest contact ###

    points(c, d, "longest_contact_s", floor=floor_contact)
    c.axhline(PINNED_S, color=ink_2, linestyle=":", linewidth=1.1, zorder=1)
    c.text(-0.5, PINNED_S * 1.12, "60 s", fontsize=size - 2, color=ink_2)
    axes(c, "(c)", "Longest single contact (s)", labels)
    c.set_yscale("log")
    c.set_yticks([1, 10, 100, 1000])
    c.set_yticklabels(["$\\leq$1", "10", "100", "1000"])
    c.set_ylim(0.7, 6000)

    ### (d) Cross-track deviation ###

    points(e, d, "cross_track_p90_m")
    e.axhline(d_safe, color=ink_2, linestyle=":", linewidth=1.1, zorder=1)
    e.text(-0.5, d_safe + 0.004, "$d_{\\mathrm{safe}}$", fontsize=size - 1.5, color=ink_2)
    axes(e, "(d)", "Cross-track deviation, 90th pct. (m)", labels)
    e.set_ylim(0.0, 0.2)

    handles = [Line2D([], [], linestyle="none", marker=m, markersize=5, markerfacecolor=col,
                      markeredgecolor=col, label=n) for _, n, col, m, _ in scenes]
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=5, markerfacecolor="white",
                          markeredgecolor=ink_2, label="Aborted mission"))
    handles.append(Line2D([], [], color=ink, linewidth=1.1, label="Median"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
               fontsize=size - 1.5, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "speed.%s" % ext), dpi=400, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--figure-only", action="store_true", help="redraw from the saved results")
    args = parser.parse_args()
    if not args.figure_only:
        analysis()
    figure()
    print("figure written to %s" % HERE)


if __name__ == "__main__":
    main()
