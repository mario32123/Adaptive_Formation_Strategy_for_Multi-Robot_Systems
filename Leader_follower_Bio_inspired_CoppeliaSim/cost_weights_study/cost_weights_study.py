"""
cost_weights_study.py

How the ratio of the obstacle and cohesion weights of the Formation Controller trades formation
accuracy for clearance to obstacles. Written for the twelfth comment of reviewer 1 in the IEEE
Access review, which asked how the weights of the cost function were chosen.

The minimizer of Eq. (13) of the article depends only on rho = w_obs / w_coh, because scaling
both weights scales the whole cost. The deployed values are w_coh = 1.0 and w_obs = 0.5, so
rho = 0.5. The hard constraints do not depend on rho as long as it is positive, because a
violated constraint adds a flat penalty of 1e3 times its weight, which no cohesion term can
outbid. With rho = 0 the infrared term and its constraint disappear, so the sweep starts at 0.05.

1. Recorded problems. The 498 calls to the PSO of the controller, recorded in diagnostic missions
   of the three test scenarios (recorded_problems/registro_pso_escenaN.jsonl), that had an
   obstacle within the infrared threshold. Each one is solved exactly for every rho, on a 1 cm
   grid refined to 1 mm. The cost is evaluated once without the infrared term and once with it
   at unit weight, so that any rho is a linear combination of the two. For each problem and rho
   the script records
       error_m      the cohesion term at the chosen step, the mean distance from the new
                    position to the formation targets
       clearance_m  the smallest predicted clearance c_m(s) over the sensors that detect an
                    obstacle, Eq. (12) of the article
       step_m       the length of the chosen step

2. Synthetic walls, the criterion the weight was tuned with. A follower whose target lies 0.70 m
   ahead faces (a) a wall across its heading at distance D, seen by every sensor that reaches
   it, and (b) a wall along its heading at lateral distance L. The step it takes is recorded for
   every rho.

3. Closed loop. Three missions in test scenario 3 (scene 6), run with the current code and
   rho = 0.5, 0.1 and 2.0, against the five published runs of that scenario with rho = 0.5.
   Extract ../run_records/1_sin_ruido_articulo.zip and ../run_records/prueba_pesos_coste.zip
   into ../run_records/ first, keeping the folder names, which Windows needs short.

Usage, from this folder or from anywhere:

    python cost_weights_study.py                    # one process
    python cost_weights_study.py --processes 6
    python cost_weights_study.py --figure-only      # redraw from the saved results

Output, in this folder:

    cost_weights_steps.csv        one row per recorded problem and rho
    cost_weights_summary.csv      one row per rho
    cost_weights_synthetic.csv    the synthetic walls
    cost_weights_closed_loop.csv  mission metrics per rho
    cost_weights.pdf              (a) trade-off on the recorded problems, (b) and (c) the walls

The names inside the recorded problems and the run folders (objetivos, lecturas_ir, fase,
metricas_formacion.csv...) are those the controller writes, and they are kept as recorded.
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CONTROLLER = os.path.dirname(HERE)
os.chdir(CONTROLLER)
sys.path.insert(0, CONTROLLER)

import Libraries.Bioinspired_Algorithm as PA          # noqa: E402
import Libraries.Swarm_controller_coppeliasim as SW   # noqa: E402
import run_paths                                       # noqa: E402

RECORDED = os.path.join(HERE, "recorded_problems")
RHOS = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
DEPLOYED = 0.5
GRID_COARSE, GRID_FINE = 0.01, 0.001
PENALTY = PA.PENALTY_STEP_INFEASIBLE

_f = None


def cost(d, sx, sy, weight_obstacles):
    """Cost of Eq. (13) for the step (sx, sy), with the given obstacle weight."""
    global _f
    if _f is None:
        _f = PA.functions()
    return _f.function_swarm_controller_2D(
        d["x_robots"], d["y_robots"], d["k"], [sx, sy], [tuple(o) for o in d["objetivos"]],
        d["peso_cohesion"], d["peso_colision"], d["distancia_seguridad"], weight_obstacles,
        d["peso_giro"], d["phi_robot"], d["lecturas_ir"], d["angulos_ir"], d["umbral_ir"],
        d["signo_angulo_ir"])


def clearance(d, sx, sy):
    """Smallest predicted clearance over the sensors that detect an obstacle, Eq. (12)."""
    values = []
    for reading, angle in zip(d["lecturas_ir"], d["angulos_ir"]):
        if reading is None or reading >= d["umbral_ir"]:
            continue
        theta = d["phi_robot"] + d["signo_angulo_ir"] * angle
        values.append(reading - (sx * math.cos(theta) + sy * math.sin(theta)))
    return min(values) if values else np.nan


def solve(d, step_max=PA.STEP_MAX_FOLLOWER_M):
    """Exact minimizer for every rho, from two evaluations of the cost per grid point."""
    axis = np.arange(-step_max, step_max + 1e-9, GRID_COARSE)
    without = np.array([[cost(d, x, y, 0.0) for x in axis] for y in axis])
    with_ir = np.array([[cost(d, x, y, 1.0) for x in axis] for y in axis])
    obstacle = with_ir - without                 # w_obs = 1: quadratic term plus 1e3 if violated
    infeasible = (without >= 0.5 * PENALTY) | (obstacle >= 0.5 * PENALTY)
    rows = []
    for rho in RHOS:
        total = np.where(infeasible, np.inf, without + rho * obstacle)
        iy, ix = np.unravel_index(np.argmin(total), total.shape)
        fx = np.clip(np.arange(axis[ix] - GRID_COARSE, axis[ix] + GRID_COARSE + 1e-9, GRID_FINE), -step_max, step_max)
        fy = np.clip(np.arange(axis[iy] - GRID_COARSE, axis[iy] + GRID_COARSE + 1e-9, GRID_FINE), -step_max, step_max)
        best = min(((cost(d, x, y, rho), x, y) for y in fy for x in fx), key=lambda t: t[0])
        _, sx, sy = best
        rows.append({"rho": rho, "dx": sx, "dy": sy, "error_m": cost(d, sx, sy, 0.0),
                     "clearance_m": clearance(d, sx, sy), "step_m": math.hypot(sx, sy),
                     "feasible": bool(best[0] < 0.5 * PENALTY * min(rho, 1.0))})
    return rows


def recorded_task(args):
    scene, index, d = args
    return [dict(r, scene=scene, call=index) for r in solve(d)]


### ------------------------------------------------------------------------------- ###
###  Synthetic walls                                                                  ###
### ------------------------------------------------------------------------------- ###

ANGLES = [math.radians(a) for a in SW.ANGLES_IR_DEG]


def case(readings):
    """A follower at the origin heading along +x, its target 0.70 m ahead, no teammate near."""
    return {"x_robots": [0.0, 3.0], "y_robots": [0.0, 3.0], "k": 0, "objetivos": [(0.70, 0.0)],
            "peso_cohesion": SW.WEIGHT_COHESION, "peso_colision": SW.WEIGHT_COLLISION,
            "distancia_seguridad": SW.DISTANCE_SAFETY_M, "peso_giro": 0.0, "phi_robot": 0.0,
            "lecturas_ir": readings, "angulos_ir": ANGLES, "umbral_ir": SW.THRESHOLD_IR_M,
            "signo_angulo_ir": SW.SIGN_ANGLE_IR}


def wall_readings(distance, alongside):
    """Free distance each sensor measures to a wall across (alongside=False) or along the heading."""
    out = []
    for angle in ANGLES:
        theta = SW.SIGN_ANGLE_IR * angle
        component = math.sin(theta) if alongside else math.cos(theta)
        if component <= 1e-6:
            out.append(None)
            continue
        r = distance / component
        out.append(r if r < SW.THRESHOLD_IR_M else None)
    return out


def synthetic():
    rows = []
    for kind, distances, alongside in (("ahead", np.arange(0.10, 0.501, 0.02), False),
                                       ("alongside", np.arange(0.10, 0.501, 0.02), True)):
        for dist in distances:
            d = case(wall_readings(float(dist), alongside))
            for r in solve(d):
                rows.append(dict(r, wall=kind, distance_m=float(dist)))
    return pd.DataFrame(rows)


### ------------------------------------------------------------------------------- ###
###  Closed loop                                                                      ###
### ------------------------------------------------------------------------------- ###

def closed_loop():
    with open(os.path.join("final_results", "escenario_6.json"), encoding="utf-8") as fh:
        published = [run_paths.path(c["carpeta"]) for c in json.load(fh)["corridas"]]

    ### The published runs are from September. The diagnostic run of rep70 used rho = 0.5 and
    ### the code of the two new runs, so it separates the effect of the weight from changes
    ### of the code ###

    groups = [(0.5, "published", published),
              (0.5, "current_code", run_paths.find("*-obs-*-et4-rep70_scene_6")),
              (0.1, "current_code", run_paths.find("*-obs010-*_scene_6")),
              (2.0, "current_code", run_paths.find("*-obs200-*_scene_6"))]
    rows = []
    for rho, source, folders in groups:
        if not folders:
            raise SystemExit("no run found for rho = %g (%s); extract the zip files of ../run_records first"
                             % (rho, source))
        for c in folders:
            m = pd.read_csv(os.path.join(c, "metricas_formacion.csv"))
            m = m[m.fase == "formacion"]
            h = pd.read_csv(os.path.join(c, "metricas_formacion_holgura.csv"))
            contacts_csv = os.path.join(c, "contactos.csv")
            contacts = pd.read_csv(contacts_csv) if os.path.exists(contacts_csv) else pd.DataFrame()
            with open(os.path.join(c, "resumen.json"), encoding="utf-8") as fh:
                r = json.load(fh)
            phases = r["por_etapa_y_fase"]
            rows.append({"rho": rho, "source": source, "run": os.path.basename(c)[:15],
                         "neighbor_error_m": float(m.error.mean()),
                         "within_tolerance_pct": 100 * float(m.en_tolerancia.mean()),
                         "ir_clearance_median_m": float(h.holgura_min.median()),
                         "min_obstacle_clearance_m": min((f["holgura_min_obstaculo_m"] for f in phases
                                                          if f.get("holgura_min_obstaculo_m") is not None),
                                                         default=np.nan),
                         "min_robot_clearance_m": min((f["holgura_min_robot_m"] for f in phases
                                                       if f.get("holgura_min_robot_m") is not None), default=np.nan),
                         "contacts": len(contacts),
                         "duration_s": sum(f["duracion_s"] for f in phases)})
    return pd.DataFrame(rows)


### ------------------------------------------------------------------------------- ###
###  Figure                                                                           ###
### ------------------------------------------------------------------------------- ###

def figure(summary, walls):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [(0.1, "#257de0", "o"), (0.5, "#f47230", "s"), (1.0, "#00b894", "^"),
              (2.0, "#f2a600", "D"), (8.0, "#ee7fac", "v")]
    ink, ink_2, size, d_safe = "#1f1f1f", "#6b6b6b", 8.5, 0.08

    def axes(ax, title, xlabel, ylabel):
        ax.set_title(title, fontsize=size + 0.5, loc="left")
        ax.set_xlabel(xlabel, fontsize=size)
        ax.set_ylabel(ylabel, fontsize=size)
        ax.tick_params(labelsize=size - 1.5, colors=ink)
        ax.grid(alpha=0.25, linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    plt.rcParams.update({"font.family": "serif", "axes.linewidth": 0.7, "xtick.direction": "in",
                         "ytick.direction": "in", "pdf.fonttype": 42})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.4, 2.55), constrained_layout=True)

    ### (a) Trade-off on the recorded problems ###

    a.plot(summary.clearance_median_m, summary.error_mean_m, color=ink_2, linewidth=1, zorder=1)
    a.scatter(summary.clearance_median_m, summary.error_mean_m, s=18, color=ink_2, zorder=2)
    dep = summary[summary.rho == DEPLOYED].iloc[0]
    a.scatter([dep.clearance_median_m], [dep.error_mean_m], s=70, marker="*", color="#f47230",
              edgecolor="white", linewidth=0.8, zorder=3)
    a.annotate("$\\rho$ = 0.05 to 0.5\n(deployed 0.5)", (dep.clearance_median_m, dep.error_mean_m),
               textcoords="offset points", xytext=(8, -2), fontsize=size - 1.5, color=ink)
    for rho in (1.0, 2.0, 4.0, 8.0):
        r = summary[summary.rho == rho].iloc[0]
        a.annotate("%g" % rho, (r.clearance_median_m, r.error_mean_m), textcoords="offset points",
                   xytext=(-12, 3), fontsize=size - 1.5, color=ink)
    axes(a, "(a)", "Median predicted clearance (m)", "Mean formation error (m)")
    a.set_xlim(0.19, 0.43)
    a.set_ylim(0.0, 0.23)

    ### (b) and (c) Synthetic walls ###

    for ax, kind, title, xlabel in ((b, "ahead", "(b)", "Distance to a wall ahead (m)"),
                                    (c, "alongside", "(c)", "Distance to a wall alongside (m)")):
        if kind == "ahead":

            ### Largest step along the heading that the infrared constraint admits. No sensor
            ### looks straight ahead, so the limit comes from the sensor closest to the
            ### heading, c_m = d_m - s cos(theta_m) >= d_safe ###

            x = sorted(walls.distance_m.unique())
            limit = []
            for v in x:
                bounds = [(r - d_safe) / math.cos(SW.SIGN_ANGLE_IR * ang)
                          for r, ang in zip(wall_readings(v, False), ANGLES) if r is not None]
                limit.append(max(0.0, min([0.4] + bounds)))
            ax.plot(x, limit, color=ink_2, linestyle=":", linewidth=1.2, label="Constraint limit")
        for rho, color, marker in series:
            s = walls[(walls.wall == kind) & (walls.rho == rho)].sort_values("distance_m")
            ax.plot(s.distance_m, s.dx, color=color, linewidth=2.6 if rho == DEPLOYED else 1.6,
                    marker=marker, markersize=3.5,
                    label="$\\rho$ = %g%s" % (rho, " (deployed)" if rho == DEPLOYED else ""))
        axes(ax, title, xlabel, "Step along the heading (m)")
        ax.set_ylim(-0.01, 0.43)
        ax.set_xlim(0.09, 0.51)
    b.legend(fontsize=size - 2, loc="upper left", frameon=False)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "cost_weights.%s" % ext), dpi=400, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--figure-only", action="store_true", help="redraw from the saved results")
    args = parser.parse_args()
    pd.set_option("display.width", 220)
    out = lambda name: os.path.join(HERE, name)

    if args.figure_only:
        figure(pd.read_csv(out("cost_weights_summary.csv")), pd.read_csv(out("cost_weights_synthetic.csv")))
        print("figure written to %s" % HERE)
        return

    ### 1. Recorded problems with an obstacle in range ###

    tasks = []
    for scene in (1, 6, 9):
        with open(os.path.join(RECORDED, "registro_pso_escena%d.jsonl" % scene), encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                d = json.loads(line)
                if any(x is not None and x < d["umbral_ir"] for x in d["lecturas_ir"]):
                    tasks.append((scene, i, d))
    print("recorded problems with an obstacle within the infrared threshold: %d" % len(tasks), flush=True)
    rows = []
    if args.processes > 1:
        with mp.Pool(args.processes) as pool:
            for r in pool.imap_unordered(recorded_task, tasks, chunksize=8):
                rows += r
    else:
        for t in tasks:
            rows += recorded_task(t)
    steps = pd.DataFrame(rows).sort_values(["scene", "call", "rho"]).reset_index(drop=True)
    steps = steps[["scene", "call", "rho", "dx", "dy", "error_m", "clearance_m", "step_m", "feasible"]]
    steps.to_csv(out("cost_weights_steps.csv"), index=False)

    base = steps[steps.rho == DEPLOYED].set_index(["scene", "call"])
    summary = []
    for rho, g in steps.groupby("rho"):
        g = g.set_index(["scene", "call"])
        summary.append({"rho": rho, "error_median_m": g.error_m.median(), "error_mean_m": g.error_m.mean(),
                        "clearance_median_m": g.clearance_m.median(),
                        "clearance_p10_m": g.clearance_m.quantile(0.10), "step_median_m": g.step_m.median(),
                        "steps_different_from_deployed_pct":
                            100 * float(((g.dx - base.dx).abs() + (g.dy - base.dy).abs() > 0.005).mean()),
                        "infeasible": int((~g.feasible).sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(out("cost_weights_summary.csv"), index=False)
    print("\nrecorded problems, by rho = w_obs / w_coh (deployed %.2f)" % DEPLOYED)
    print(summary.round(4).to_string(index=False))

    ### 2. Synthetic walls ###

    walls = synthetic()
    walls = walls[["wall", "distance_m", "rho", "dx", "dy", "error_m", "clearance_m", "step_m", "feasible"]]
    walls.to_csv(out("cost_weights_synthetic.csv"), index=False)
    for kind in ("ahead", "alongside"):
        s = walls[walls.wall == kind].pivot_table(index="distance_m", columns="rho", values="dx")
        print("\nwall %s: step along the heading (m) by distance to the wall and rho" % kind)
        print(s.iloc[::2].round(3).to_string())

    ### 3. Closed loop ###

    loop = closed_loop()
    loop.to_csv(out("cost_weights_closed_loop.csv"), index=False)
    print("\nclosed loop, test scenario 3")
    print(loop.groupby(["rho", "source"]).agg(
        runs=("run", "size"), neighbor_error_m=("neighbor_error_m", "mean"),
        within_tolerance_pct=("within_tolerance_pct", "mean"), ir_clearance_median_m=("ir_clearance_median_m", "mean"),
        min_obstacle_clearance_m=("min_obstacle_clearance_m", "min"), contacts=("contacts", "mean"),
        duration_s=("duration_s", "mean")).round(3).to_string())

    figure(summary, walls)
    print("\nfigure written to %s" % HERE)


if __name__ == "__main__":
    main()
