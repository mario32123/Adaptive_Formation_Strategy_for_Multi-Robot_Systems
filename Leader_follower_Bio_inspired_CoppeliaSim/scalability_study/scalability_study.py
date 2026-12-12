"""
scalability_study.py

How the Formation Controller and the Formation Selector scale with the number of robots, from
n = 3 to 12. Written for the tenth comment of reviewer 1 in the IEEE Access review.

1. Replay of the formation loop with the deployed controller. The targets are built by
   targets_of_formation and every follower solves its step with PSO_Controller_2D, both taken
   unchanged from ../Libraries, and anchored on the set points of the robots ahead as the
   controller does. CoppeliaSim is replaced by a kinematic stand-in. A robot drives straight to its
   set point and stops TAU = 0.147 m short, the value measured in the noiseless runs, and in the
   second residual model it also gets an isotropic residual whose difference between consecutive
   robots has the 0.024 m median measured as well. The leader advances DELTA = 0.20 m per waypoint
   on an open floor, with no obstacles, under three plans of formations.
       lateral    route along x, n-gon -> Line-x -> n-gon (lateral changes)
       overtake   route along y, Line-y -> n-gon -> Line-y (the tail must overtake)
       turn       the n-gon through two turns of 90 degrees
   It gives the time of every PSO call, the neighbor error at steady state (last 10 steps of every
   formation, |d_real - d_ideal| per link) and the steps needed to bring every link within the
   20 % tolerance after a change.

2. Cost of one query of the Formation Selector (free-space descriptors and the network) on the
   floor of test scenario 1.

3. Validation of the replay against CoppeliaSim with the same metric, on the noiseless runs
   (3 robots), the adaptability runs (4 robots) and the runs on the environment of Lee (5 robots,
   0.45 m spacing, regular pentagon), each against a replay with the same size, spacing and n-gon.

4. Labels of the selector for n = 3, 5, 8 and 12, the share of the points of the training and test
   layouts whose label changes, and the share where no formation fits.

The geometry of the formations for any n, including the n-gon as a regular polygon, and the
labeling rule for any n are written in this file, because the libraries of this branch build them
for three robots only. They are the same as in the code the experiments were run with.

Before running, extract ../run_records/1_sin_ruido_articulo.zip, ../run_records/2_adaptab.zip and
../run_records/6_lee.zip into ../run_records/, keeping the folder names, which Windows needs short.

Usage, from this folder or from anywhere:

    python scalability_study.py                    # about ten minutes
    python scalability_study.py --figure-only      # redraw from the saved results

Output, in this folder:

    scalability_times.csv            one row per PSO call of the replay
    scalability_steady_state.csv     steady state and recovery per size, plan, seed and formation
    scalability_validation.csv       replay against CoppeliaSim for 3, 4 and 5 robots
    scalability_selector.csv         labels of the selector per size
    scalability_selector_time.csv    cost of one query of the selector
    scalability.pdf                  (a) computation, (b) steady-state error, (c) recovery

The computation times depend on the computer. Everything else is deterministic.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CONTROLLER = os.path.dirname(HERE)
os.chdir(CONTROLLER)
sys.path.insert(0, CONTROLLER)
sys.path.insert(0, os.path.join(CONTROLLER, "Libraries"))

import Libraries.Bioinspired_Algorithm as PA            # noqa: E402
import Libraries.Swarm_controller_coppeliasim as SW     # noqa: E402
import Libraries.Formation_Metrics as FM                # noqa: E402
import Free_Space as FS                                 # noqa: E402
import build_selector_dataset as BSD                    # noqa: E402
import run_paths                                        # noqa: E402

SIZES = list(range(3, 13))
SEEDS = 5
STEPS_FORMATION = 25
STEADY = 10                        # last steps of a formation taken as its steady state
DELTA = 0.20
TAU = 0.147
SIGMA_RESIDUAL = 0.0144            # per axis; median difference of two residuals = 0.024 m
S_MAX = PA.STEP_MAX_FOLLOWER_M
RADIUS_ARRIVAL = SW.EVA_Class_bioinspired.RADIUS_ARRIVAL_M
MARGIN_ARRIVAL = 0.02
TOLERANCE = FM.TOLERANCE_RELATIVE
SPACING = FM.DISTANCE_FORMATION_M

### Each plan is a list of (direction of the route, formation) held for STEPS_FORMATION waypoints.
### 'turn' keeps the n-gon through two turns of 90 degrees, as in the rooms of Lee. The offsets
### are fixed in the world frame, so after a turn the followers must gain ground along the new
### direction of travel ###

PLANS = {"lateral": [((1.0, 0.0), "n-gone"), ((1.0, 0.0), "Line_x"), ((1.0, 0.0), "n-gone")],
         "overtake": [((0.0, 1.0), "Line_y"), ((0.0, 1.0), "n-gone"), ((0.0, 1.0), "Line_y")],
         "turn": [((1.0, 0.0), "n-gone"), ((0.0, 1.0), "n-gone"), ((1.0, 0.0), "n-gone")]}

### The residual of the robot controller is modelled two ways, which bound the replay ###

RESIDUALS = {"no_residual": 0.0, "isotropic_residual": SIGMA_RESIDUAL}


### ------------------------------------------------------------------------------- ###
###  Geometry and labeling rule for any number of robots                             ###
### ------------------------------------------------------------------------------- ###

def offsets(formation, n, spacing, polygon=False):
    """
    Offset of every robot from the robot ahead of it, for n robots, with the last entry (0, 0) for
    the leader. The n-gon is a zigzag, as deployed, or a regular polygon of side 'spacing', as on
    the environment of Lee.
    """
    ox, oy = [], []
    if formation == "n-gone" and polygon:
        radius = spacing / (2.0 * math.sin(math.pi / n))
        vertices = [(radius * math.cos(2.0 * math.pi * (i - (n - 1)) / n),
                     radius * math.sin(2.0 * math.pi * (i - (n - 1)) / n)) for i in range(n)]
        for i in range(n - 1):
            ox.append(vertices[i + 1][0] - vertices[i][0])
            oy.append(vertices[i + 1][1] - vertices[i][1])
    elif formation == "n-gone":
        invert = 1
        for _ in range(n - 1):
            ox.append(spacing)
            oy.append(-spacing if invert == 1 else spacing)
            invert = -invert
    elif formation == "Line_x":
        ox, oy = [spacing] * (n - 1), [0] * (n - 1)
    elif formation == "Line_y":
        ox, oy = [0] * (n - 1), [spacing] * (n - 1)
    else:
        ox, oy = [0] * (n - 1), [0] * (n - 1)
    return ox + [0], oy + [0]


def footprint(formation, n, spacing=SPACING):
    """Extent of the formation along x and along y."""
    ox, oy = offsets(formation, n, spacing)
    rx, ry = [0.0] * n, [0.0] * n
    for i in range(n - 2, -1, -1):
        rx[i] = rx[i + 1] - ox[i]
        ry[i] = ry[i + 1] - oy[i]
    return max(rx) - min(rx), max(ry) - min(ry)


def thresholds(n, spacing=SPACING):
    """Span each formation needs, its footprint plus the clearance of the labeling rule."""
    return {f: (footprint(f, n, spacing)[0] + BSD.MARGIN_FEASIBILITY_M,
                footprint(f, n, spacing)[1] + BSD.MARGIN_FEASIBILITY_M) for f in BSD.FORMATIONS}


def admissible(span_x, span_y, table):
    return [f for f in BSD.FORMATIONS if span_x >= table[f][0] and span_y >= table[f][1]]


def labels(scenes, n):
    """Label of every free point of the 0.5 m grid of the given layouts, for n robots."""
    table = thresholds(n)
    out = {}
    for scene in scenes:
        rectangles = FS.rectangles_of_scene(scene)
        y = BSD.STEP_GRID_M / 2.0
        while y < 10.5:
            x = BSD.STEP_GRID_M / 2.0
            while x < 10.5:
                if not FS.point_occupied(x, y, rectangles, BSD.DIAMETER_ROBOT_M / 2.0):
                    _, span_x, span_y = FS.descriptors(x, y, rectangles)
                    candidates = admissible(span_x, span_y, table)
                    if candidates:
                        out[(scene, round(x, 3), round(y, 3))] = candidates[0]
                x += BSD.STEP_GRID_M
            y += BSD.STEP_GRID_M
    return out


### ------------------------------------------------------------------------------- ###
###  Replay of the formation loop                                                     ###
### ------------------------------------------------------------------------------- ###

def move(p, goal, rng, sigma):
    """Straight to the set point, stopping TAU short, plus the residual of the robot."""
    d = math.hypot(goal[0] - p[0], goal[1] - p[1])
    if d <= RADIUS_ARRIVAL:
        return p
    x = goal[0] - TAU * (goal[0] - p[0]) / d + (rng.normal(0.0, sigma) if sigma else 0.0)
    y = goal[1] - TAU * (goal[1] - p[1]) / d + (rng.normal(0.0, sigma) if sigma else 0.0)
    return (x, y)


def simulate(n, plan, spacing=None, polygon=False, seed=0, sigma=0.0):
    spacing = SPACING if spacing is None else spacing
    sequence = [(d, f) for d, f in PLANS[plan] for _ in range(STEPS_FORMATION)]
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    leader = (0.0, 0.0)

    ox, oy = offsets(sequence[0][1], n, spacing, polygon)
    rel = [(0.0, 0.0)] * n
    for i in range(n - 2, -1, -1):
        rel[i] = (rel[i + 1][0] - ox[i], rel[i + 1][1] - oy[i])
    pos = [rel[i] for i in range(n)]
    pso = PA.PSO()
    goal_previous = [None] * n
    times, steps = [], []

    for k, (direction, formation) in enumerate(sequence, start=1):
        ox, oy = offsets(formation, n, spacing, polygon)
        goal = [None] * n
        leader = (leader[0] + DELTA * direction[0], leader[1] + DELTA * direction[1])
        goal[n - 1] = leader
        time_step = 0.0
        for m in range(n - 2, -1, -1):
            xs, ys = [p[0] for p in pos], [p[1] for p in pos]
            xa, ya = list(xs), list(ys)
            for j in range(m + 1, n):
                arrived = (goal_previous[j] is not None and
                           math.hypot(xs[j] - goal_previous[j][0], ys[j] - goal_previous[j][1])
                           <= RADIUS_ARRIVAL + MARGIN_ARRIVAL)
                if j == n - 1 or arrived:
                    xa[j] = xs[j] + max(-S_MAX, min(S_MAX, goal[j][0] - xs[j]))
                    ya[j] = ys[j] + max(-S_MAX, min(S_MAX, goal[j][1] - ys[j]))
            targets = SW.targets_of_formation(xa, ya, m, ox, oy, radius=SW.RADIUS_SWARM_M,
                                              only_first_neighbor=not SW.COHESION_GLOBAL)
            t0 = time.perf_counter()
            sx, sy, _ = pso.PSO_Controller_2D(xa, ya, m, targets, weight_cohesion=SW.WEIGHT_COHESION,
                                              weight_collision=SW.WEIGHT_COLLISION,
                                              distance_safety=SW.DISTANCE_SAFETY_M)
            dt = time.perf_counter() - t0
            pso.fitVector_Topology_Controller = []
            times.append({"n": n, "plan": plan, "seed": seed, "step": k, "follower": m,
                          "neighbors": len(targets), "ms": 1000 * dt})
            time_step += dt
            goal[m] = (xs[m] + sx, ys[m] + sy)
        pos = [move(pos[i], goal[i], rng, sigma) for i in range(n)]
        goal_previous = goal
        ideal = [math.hypot(ox[i], oy[i]) for i in range(n - 1)]
        real = [math.hypot(pos[i][0] - pos[i + 1][0], pos[i][1] - pos[i + 1][1]) for i in range(n - 1)]
        errors = [abs(r - d) for r, d in zip(real, ideal)]
        vector = [math.hypot(pos[i][0] - pos[i + 1][0] + ox[i], pos[i][1] - pos[i + 1][1] + oy[i])
                  for i in range(n - 1)]
        steps.append({"n": n, "plan": plan, "seed": seed, "sigma": sigma, "step": k,
                      "formation": formation, "direction": "%+.0f,%+.0f" % direction,
                      "neighbor_error": float(np.mean(errors)),
                      "in_tol": all(e <= TOLERANCE * d for e, d in zip(errors, ideal)),
                      "E": max(vector), "tail_error": vector[0], "time_step_ms": 1000 * time_step})
    return times, steps


def summarize_steps(steps):
    """Steady state of every formation and the steps to recover after every change."""
    df = pd.DataFrame(steps)
    rows = []
    for (n, plan, seed, sigma), g in df.groupby(["n", "plan", "seed", "sigma"]):
        g = g.reset_index(drop=True)
        segment = ((g.formation != g.formation.shift()) | (g.direction != g.direction.shift())).cumsum()
        for t, s in g.groupby(segment):
            s = s.reset_index(drop=True)
            change = t > 1
            k_tol = next((k for k, v in enumerate(s.in_tol) if v), None)
            rows.append({"n": n, "plan": plan, "seed": seed, "sigma": sigma, "segment": int(t),
                         "formation": s.formation[0], "after_change": bool(change),
                         "steady_neighbor_error_m": float(s.neighbor_error.tail(STEADY).mean()),
                         "steady_E_m": float(s.E.tail(STEADY).mean()),
                         "steady_tail_error_m": float(s.tail_error.tail(STEADY).mean()),
                         "peak_E_m": float(s.E.max()),
                         "steps_to_recover": k_tol if change else np.nan,
                         "recovered": (k_tol is not None) if change else np.nan})
    return pd.DataFrame(rows)


### ------------------------------------------------------------------------------- ###
###  Validation against CoppeliaSim, steady-state neighbor error                      ###
### ------------------------------------------------------------------------------- ###

def steady_state_simulator(folders, stages=None, until_event=None, exclude_robot=None, steady=STEADY):
    """Neighbor error at least 'steady' steps after the last change of formation."""
    rows = []
    for c in folders:
        m = pd.read_csv(os.path.join(c, "metricas_formacion.csv"), dtype={"signal": str})
        m = m[m.fase == "formacion"]
        if stages is not None:
            m = m[m.etapa.isin(stages)]
        if exclude_robot:
            m = m[~m.enlace.str.contains(exclude_robot, regex=False)]
        if until_event:
            ev = pd.read_csv(os.path.join(c, "eventos.csv"))
            cut = ev[ev.tipo == until_event]
            if len(cut):
                e0, p0 = int(cut.etapa.iloc[0]), int(cut.paso.iloc[0])
                m = m[(m.etapa < e0) | ((m.etapa == e0) & (m.paso < p0))]
        per_step = m.groupby(["etapa", "paso"]).agg(formation=("formacion", "first"), error=("error", "mean")).reset_index()
        for e, g in per_step.groupby("etapa"):
            g = g.sort_values("paso").reset_index(drop=True)
            since = 0
            for i in range(len(g)):
                since = since + 1 if i and g.formation[i] == g.formation[i - 1] else 0
                if since >= steady:
                    rows.append({"formation": g.formation[i], "error": g.error[i]})
    return pd.DataFrame(rows)


def validate():
    def runs_article(scene):
        with open(os.path.join("final_results", "escenario_%d.json" % scene), encoding="utf-8") as fh:
            return [run_paths.path(c["carpeta"]) for c in json.load(fh)["corridas"]]

    main_runs = [c for e in (1, 9, 6) for c in runs_article(e)]
    adaptability = run_paths.find("*-n4-inc-fall2-*")
    lee = [p for e in (25, 26, 27, 28) for p in run_paths.find("*_scene_%d" % e)
           if not os.path.basename(p).startswith("20260928")]
    if len(adaptability) != 5 or len(lee) != 20:
        raise SystemExit("found %d adaptability runs and %d runs of Lee, expected 5 and 20; extract the zip files "
                         "of ../run_records first" % (len(adaptability), len(lee)))

    ### In stage 2 of the adaptability runs the swarm turns to Line-y at step 6 and the leader fails
    ### at step 16, so no formation is held 10 steps; 5 are used there ###

    cases = [
        ("3 robots, test scenarios", 3, None, False, steady_state_simulator(main_runs)),
        ("4 robots, adaptability, stage 2 before the failure", 4, None, False,
         steady_state_simulator(adaptability, stages=[2], until_event="fallo_lider", steady=5)),
        ("5 robots, environment of Lee", 5, 0.45, True, steady_state_simulator(lee)),
    ]
    rows = []
    for name, n, spacing, polygon, sim in cases:
        rep = []
        for plan in PLANS:
            for seed in range(SEEDS):
                for sigma in RESIDUALS.values():
                    rep += simulate(n, plan, spacing=spacing, polygon=polygon, seed=100 + seed, sigma=sigma)[1]
        rep = summarize_steps(rep)
        rep = rep[rep.plan != "turn"]
        for formation in ("n-gone", "Line_x", "Line_y"):
            s = sim[sim.formation == formation] if len(sim) else sim
            r = rep[rep.formation == formation]
            if not len(s):
                continue
            rows.append({"case": name, "n": n, "formation": formation,
                         "coppeliasim_m": float(s.error.median()), "coppeliasim_samples": len(s),
                         "replay_no_residual_m": float(r[r.sigma == 0].steady_neighbor_error_m.median()),
                         "replay_isotropic_residual_m": float(r[r.sigma > 0].steady_neighbor_error_m.median())})
    return pd.DataFrame(rows)


### ------------------------------------------------------------------------------- ###
###  Selector                                                                         ###
### ------------------------------------------------------------------------------- ###

def cost_selector(queries=200):
    controller = SW.Swarm_Controller()
    weights = SW.weights_of_selector("PSO")
    scene = "scenario_test_factory_1"
    rng = np.random.default_rng(0)
    controller.formation_in_point(weights, scene, 5.0, 5.0)
    t = []
    for _ in range(queries):
        x, y = rng.uniform(0.5, 9.5, 2)
        t0 = time.perf_counter()
        controller.formation_in_point(weights, scene, x, y)
        t.append(1000 * (time.perf_counter() - t0))
    return float(np.median(t)), float(np.percentile(t, 95))


def labels_selector():
    scenes = BSD.COLLECTIONS["entrenamiento"] + BSD.COLLECTIONS["prueba_inspeccion"]
    base = labels(scenes, 3)
    rows = []
    for n in (3, 5, 8, 12):
        current = labels(scenes, n)
        common = [k for k in base if k in current]
        changed = sum(base[k] != current[k] for k in common)
        no_formation = len(base) - len(common)
        share = pd.Series(list(current.values())).value_counts(normalize=True).round(3).to_dict()
        rows.append({"n": n, "threshold_x_ngon_m": round(thresholds(n)["n-gone"][0], 3),
                     "points": len(base), "changed_pct": 100 * changed / len(base),
                     "no_formation_pct": 100 * no_formation / len(base), "share": share})
    return pd.DataFrame(rows)


### ------------------------------------------------------------------------------- ###
###  Figure                                                                           ###
### ------------------------------------------------------------------------------- ###

def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, aqua, ink, ink_2, size = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b", 8.5
    times = pd.read_csv(os.path.join(HERE, "scalability_times.csv"))
    steady = pd.read_csv(os.path.join(HERE, "scalability_steady_state.csv"))
    validation = pd.read_csv(os.path.join(HERE, "scalability_validation.csv"))
    query_ms = float(pd.read_csv(os.path.join(HERE, "scalability_selector_time.csv")).query_median_ms.iloc[0])

    def axes(ax, title, ylabel):
        ax.set_title(title, fontsize=size + 0.5, loc="left")
        ax.set_xlabel("Number of robots $n$", fontsize=size)
        ax.set_ylabel(ylabel, fontsize=size)
        ax.set_xticks(SIZES)
        ax.tick_params(labelsize=size - 1.5, colors=ink)
        ax.grid(alpha=0.25, linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    plt.rcParams.update({"font.family": "serif", "axes.linewidth": 0.7, "xtick.direction": "in",
                         "ytick.direction": "in", "pdf.fonttype": 42})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.55), constrained_layout=True)
    n = np.array(SIZES)

    ### (a) Computation ###

    step = times.groupby(["n", "plan", "seed", "sigma", "step"]).ms.sum().groupby("n")
    follower = times.groupby("n").ms
    queries = np.array([1 + k + math.ceil((k - 1) * SPACING / DELTA) + SW.LOOKAHEAD_SELECTOR_POINTS for k in n])
    a.fill_between(n, step.quantile(0.05).values, step.quantile(0.95).values, color=blue, alpha=0.18, linewidth=0)
    a.plot(n, step.median().values, color=blue, linewidth=2, marker="o", markersize=4,
           label="One computer,\nall followers")
    a.plot(n, follower.median().values, color=orange, linewidth=2, marker="s", markersize=4,
           label="One processor\nper follower")
    a.plot(n, queries * query_ms, color=aqua, linewidth=2, marker="^", markersize=4, label="Selector")
    a.axhline(1000 * 0.05, color=ink_2, linestyle="--", linewidth=1)
    a.text(7.6, 52.0, "control period, 50 ms", fontsize=size - 1, color=ink_2)
    axes(a, "(a)", "Computation per step (ms)")
    a.set_ylim(0, 60)
    a.legend(fontsize=size - 1.5, loc="upper left", frameon=False, bbox_to_anchor=(0.0, 0.83))

    ### (b) Steady-state neighbor error ###

    r = steady[steady.plan != "turn"]
    without = r[r.sigma == 0].groupby("n").steady_neighbor_error_m.median()
    with_res = r[r.sigma > 0].groupby("n").steady_neighbor_error_m.median()
    b.fill_between(n, without.values, with_res.values, color=blue, alpha=0.18, linewidth=0)
    b.plot(n, without.values, color=blue, linewidth=1.5, linestyle="-", label="Replay, no residual")
    b.plot(n, with_res.values, color=blue, linewidth=1.5, linestyle="--", label="Replay, isotropic residual")
    marks = {"n-gone": ("o", "CoppeliaSim, $n$-gon"), "Line_x": ("s", "CoppeliaSim, Line-x"),
             "Line_y": ("^", "CoppeliaSim, Line-y")}
    for formation, (marker, label) in marks.items():
        v = validation[(validation.formation == formation) & (validation.coppeliasim_samples >= 5)]
        b.plot(v.n, v.coppeliasim_m, linestyle="none", marker=marker, markersize=6.5, markerfacecolor=orange,
               markeredgecolor="white", markeredgewidth=1.0, label=label)
    pentagon = validation[(validation.n == 5) & (validation.formation == "n-gone")]
    if len(pentagon):
        b.annotate("pentagon among\nthe walls of Lee", (5, float(pentagon.coppeliasim_m.iloc[0])),
                   textcoords="offset points", xytext=(7, -3), ha="left", va="center",
                   fontsize=size - 1.5, color=ink_2)
    axes(b, "(b)", "Steady-state neighbor error (m)")
    b.set_ylim(0, 0.19)
    b.legend(fontsize=size - 1.5, loc="upper left", frameon=False, bbox_to_anchor=(0.30, 0.76))

    ### (c) Recovery after a change ###

    changes = steady[steady.after_change].copy()
    changes["recovered"] = changes.recovered.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    for plan, color, marker, label in (("lateral", blue, "o", "Lateral change"), ("turn", aqua, "^", "Turn of 90°")):
        v = 100 * changes[changes.plan == plan].groupby("n").recovered.mean()
        c.plot(n, v.values, color=color, linewidth=2, marker=marker, markersize=4, label=label)
    without = 100 * changes[(changes.plan == "overtake") & (changes.sigma == 0)].groupby("n").recovered.mean()
    with_res = 100 * changes[(changes.plan == "overtake") & (changes.sigma > 0)].groupby("n").recovered.mean()
    c.fill_between(n, without.values, with_res.values, color=orange, alpha=0.18, linewidth=0)
    c.plot(n, without.values, color=orange, linewidth=2, marker="s", markersize=4, label="Overtaking, no residual")
    c.plot(n, with_res.values, color=orange, linewidth=2, marker="s", markersize=4, linestyle="--",
           label="Overtaking, isotropic residual")
    axes(c, "(c)", "Changes recovered in 25 steps (%)")
    c.set_ylim(0, 108)
    c.legend(fontsize=size - 1.5, loc="lower left", frameon=False)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "scalability.%s" % ext), dpi=400, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--figure-only", action="store_true", help="redraw from the saved results")
    args = parser.parse_args()
    if args.figure_only:
        figure()
        print("figure written to %s" % HERE)
        return
    out = lambda name: os.path.join(HERE, name)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)

    ### 1. Replay for n = 3 to 12 ###

    times, steps = [], []
    for n in SIZES:
        start = time.time()
        for plan in PLANS:
            for seed in range(SEEDS):
                for sigma in RESIDUALS.values():
                    t, p = simulate(n, plan, seed=seed, sigma=sigma)
                    times += [dict(x, sigma=sigma) for x in t]
                    steps += p
        print("n = %2d replayed in %.0f s" % (n, time.time() - start), flush=True)
    times = pd.DataFrame(times)
    times.to_csv(out("scalability_times.csv"), index=False)
    steady = summarize_steps(steps)
    steady.to_csv(out("scalability_steady_state.csv"), index=False)

    per_step = pd.DataFrame(steps).groupby("n").time_step_ms
    t = times.groupby("n").ms
    print("\ncomputation, %d seeds per plan and residual model" % SEEDS)
    print(pd.DataFrame({"pso_per_follower_ms": t.median(), "pso_per_step_ms": per_step.median(),
                        "pso_per_step_p95_ms": per_step.quantile(0.95),
                        "neighbors_mean": times.groupby("n").neighbors.mean()}).round(3).to_string())

    for name, sigma in RESIDUALS.items():
        r = steady[steady.sigma == sigma]
        changes = r[r.after_change]
        columns = {"steady_neighbor_error_m": r[r.plan != "turn"].groupby("n").steady_neighbor_error_m.median(),
                   "steady_tail_error_m": r[r.plan != "turn"].groupby("n").steady_tail_error_m.median(),
                   "steady_E_m": r[r.plan != "turn"].groupby("n").steady_E_m.median()}
        for plan in PLANS:
            c = changes[changes.plan == plan]
            columns["recovered_%s_pct" % plan] = 100 * c.groupby("n").recovered.mean()
            columns["steps_%s" % plan] = c.groupby("n").steps_to_recover.median()
            columns["peak_E_%s_m" % plan] = c.groupby("n").peak_E_m.median()
        print("\naccuracy of the replay, %s" % name)
        print(pd.DataFrame(columns).round(3).to_string())

    ### 2. Selector ###

    median, p95 = cost_selector()
    pd.DataFrame([{"query_median_ms": median, "query_p95_ms": p95}]).to_csv(out("scalability_selector_time.csv"),
                                                                            index=False)
    print("\nselector query (descriptors + network): median %.3f ms, p95 %.3f ms" % (median, p95))
    for n in (3, 12):
        queries = 1 + n + math.ceil((n - 1) * SPACING / DELTA) + SW.LOOKAHEAD_SELECTOR_POINTS
        print("   n = %2d: at most %d queries in a step with a pending switch to the n-gon, %.2f ms"
              % (n, queries, queries * median))

    ### 3. Validation ###

    validation = validate()
    validation.to_csv(out("scalability_validation.csv"), index=False)
    print("\nvalidation: steady-state neighbor error, CoppeliaSim against the two replays (m)")
    print(validation.round(3).to_string(index=False))

    ### 4. Labels of the selector ###

    selector = labels_selector()
    selector.to_csv(out("scalability_selector.csv"), index=False)
    print("\nlabels of the selector by swarm size (training and test layouts)")
    print(selector.round(1).to_string(index=False))

    figure()
    print("\nfigure written to %s" % HERE)


if __name__ == "__main__":
    main()
