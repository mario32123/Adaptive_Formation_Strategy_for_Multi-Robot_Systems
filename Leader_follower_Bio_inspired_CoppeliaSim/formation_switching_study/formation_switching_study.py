"""
formation_switching_study.py

Transient of the formation-tracking error after every change of formation in the 15 noiseless
runs of the article (the runs listed in ../final_results/escenario_N.json). Written for the third
comment of reviewer 1 in the IEEE Access review, which asked for a stability argument for the
formation-tracking error under switching formation commands.

Error. Follower j is measured against the place that the active formation prescribes relative to
its predecessor in the chain,
    e_j = || p_j - (p_{j+1} - delta_j) ||,
on the measured positions, with one sample per step (the last pose logged in the step). The
quantity followed is E = max_j e_j, the error of the worst follower. The geometry of each run
(spacing and chain order) is read from its own configuracion.json.

Events
    stage_start  the first step of a stage. The formation is the one the selector commands for the
                 stage, and the robots come from the regrouping.
    change       a step whose formation differs from that of the previous step of the same stage.

Per event
    nominal_jump_m          largest change of the prescribed offset of a follower, |delta_new - delta_old|
    E_before_m, E_0_m       E at the step before the change (old formation) and at the first step
                            under the new one
    E_peak_m                largest E of the segment
    steps_to_tolerance      steps until every link is within tolerance for the first time, with the
    seconds_to_tolerance    criterion of the article (20 % of the desired distance), and the same in s
    steps_below_spacing_tolerance  steps until E falls below 20 % of the nominal spacing
    held_steps, held_s      steps and seconds the formation is held, until the next event or the end
                            of the stage
    gain_along_route_m      ground a follower must gain on the robot ahead along the route
    decrease_mm_per_step    median decrease of E per step while E is above the tolerance
    within_tolerance_after  share of the steps after the first entry that stay within tolerance

The step of the leader (the distance between consecutive waypoints), the displacement planned
for each robot in a step and the difference of the residuals of consecutive robots are also
measured, because they are the quantities of the per-axis bound of the stability argument.

Before running, extract ../run_records/1_sin_ruido_articulo.zip into ../run_records/, keeping the
folder names, which Windows needs short.

Usage, from this folder or from anywhere:

    python formation_switching_study.py                   # about ten seconds
    python formation_switching_study.py --figure-only     # redraw from the saved results

Output, in this folder:

    formation_switching_events.csv      one row per event
    formation_switching_summary.csv     one row per scenario and event type
    formation_switching_error.csv       E at every step after each event
    formation_switching_bound.csv       the measured quantities of the per-axis bound
    formation_switching.pdf             (a) E after the events, (b) how each event ended

The names inside the run folders (metricas_formacion.csv, fase, etapa, paso...) are those the
controller writes, and they are kept as recorded.
"""

import argparse
import ast
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CONTROLLER = os.path.dirname(HERE)
os.chdir(CONTROLLER)
sys.path.insert(0, CONTROLLER)
sys.path.insert(0, os.path.join(CONTROLLER, "Libraries"))

import run_paths                          # noqa: E402
import Formation_Metrics as FM            # noqa: E402

SCENES = [(1, "Test scenario 1"), (9, "Test scenario 2"), (6, "Test scenario 3")]
CHAIN_DEFAULT = ["EVA_0", "EVA_0#0", "EVA_0#1"]          # tail, middle, leader
STEP_MAX_FOLLOWER_M = 0.4


def runs(scene):
    with open(os.path.join(CONTROLLER, "final_results", "escenario_%d.json" % scene), encoding="utf-8") as fh:
        return [run_paths.path(c["carpeta"]) for c in json.load(fh)["corridas"]]


def geometry(folder):
    """Chain order and spacing the run was made with."""
    with open(os.path.join(folder, "configuracion.json"), encoding="utf-8") as fh:
        v = json.load(fh).get("entorno", {}).get("variables_swarm", {})
    chain = v["SWARM_ORDEN_ROBOTS"].split(",") if "SWARM_ORDEN_ROBOTS" in v else CHAIN_DEFAULT
    spacing = float(v.get("SWARM_SEPARACION_M", 0.3))
    if v.get("SWARM_NGON_POLIGONO", "0").strip().lower() not in ("", "0", "no", "false"):
        raise SystemExit("run %s used the polygonal n-gon, which Formation_Metrics of this branch does not build"
                         % os.path.basename(folder))
    return chain, spacing


def offsets(formation, sign, n, spacing):
    ox, oy = FM.offsets_formation(formation, n, sign, spacing)
    return np.column_stack((ox, oy))


def analyze_run(folder, scene):
    chain, spacing = geometry(folder)
    n = len(chain)
    tolerance = FM.TOLERANCE_RELATIVE * spacing

    m = pd.read_csv(os.path.join(folder, "metricas_formacion.csv"), dtype={"signal": str})
    m = m[m.fase == "formacion"]
    state = {}
    for (e, p), g in m.groupby(["etapa", "paso"]):
        state[(e, p)] = (g.formacion.iloc[0], ast.literal_eval(g.signal.iloc[0]), bool(g.en_tolerancia.all()))

    t = pd.read_csv(os.path.join(folder, "trayectorias.csv"))
    t = t[(t.fase == "formacion") & t.robot.isin(chain)].sort_values("t_s")
    step_start = t.groupby(["etapa", "paso"]).t_s.min()
    last = t.groupby(["etapa", "paso", "robot"]).tail(1).set_index(["etapa", "paso", "robot"])
    first = t.groupby(["etapa", "paso", "robot"]).head(1).set_index(["etapa", "paso", "robot"])

    steps = []
    along, across, residual_difference = [], [], []
    for (e, p) in sorted(state):
        try:
            P = np.array([[last.loc[(e, p, r), "x"], last.loc[(e, p, r), "y"]] for r in chain])
            W = np.array([[last.loc[(e, p, r), "x_meta"], last.loc[(e, p, r), "y_meta"]] for r in chain])
            P0 = np.array([[first.loc[(e, p, r), "x"], first.loc[(e, p, r), "y"]] for r in chain])
        except KeyError:
            continue
        formation, sign, ok = state[(e, p)]
        d = offsets(formation, sign, n, spacing)
        err = [float(np.linalg.norm(P[j] - (P[j + 1] - d[j]))) for j in range(n - 1)]

        ### Displacement planned in the step, u = q - p at its start, along the motion of the
        ### leader and across it, and the residual the inner loop leaves, p - q at its end. What
        ### the formation error sees is the difference of the residuals of two consecutive robots,
        ### not the residual of each one.

        U = W - P0
        length = float(np.linalg.norm(U[-1]))
        direction = U[-1] / length if length >= 0.05 else None
        if direction is not None:
            along += list(U.dot(direction))
            across += list(np.abs(U[:, 0] * direction[1] - U[:, 1] * direction[0]))
        R = P - W
        residual_difference += [float(np.linalg.norm(R[j] - R[j + 1])) for j in range(n - 1)]

        steps.append({"stage": e, "step": p, "t": float(step_start.loc[(e, p)]), "formation": formation,
                      "sign": sign, "in_tol": ok, "E": max(err), "P": P, "W": W, "d": d, "direction": direction})

    ### Time between successive solves of the per-step problem, which happen when the robots reach
    ### their set points (gaps over a minute are pauses between phases) ###

    intervals = []
    for e, g in step_start.groupby(level=0):
        d = np.diff(g.sort_index().values)
        intervals += list(d[d < 60.0])

    ### Step of the leader, between consecutive waypoints of the same stage ###

    leader_steps = [float(np.linalg.norm(b["W"][-1] - a["W"][-1]))
                    for a, b in zip(steps[:-1], steps[1:]) if a["stage"] == b["stage"]]

    ### Events and the segments they open ###

    events = []
    for i, s in enumerate(steps):
        is_first = i == 0 or steps[i - 1]["stage"] != s["stage"]
        is_change = not is_first and steps[i - 1]["formation"] != s["formation"]
        if is_first or is_change:
            events.append((i, "stage_start" if is_first else "change"))

    ### Whether each stage began from a complete regrouping ###

    arrivals = pd.read_csv(os.path.join(folder, "llegadas.csv"))
    arrivals = arrivals[arrivals.fase == "reagrupamiento"]
    regrouping = {}
    for e, g in arrivals.groupby("etapa"):
        regrouping[e] = "complete" if (g.llego.astype(str) == "True").all() else "incomplete"

    rows, series = [], []
    for n_ev, (i, kind) in enumerate(events):
        end = events[n_ev + 1][0] if n_ev + 1 < len(events) else len(steps)
        seg = [s for s in steps[i:end] if s["stage"] == steps[i]["stage"]]
        ends_with_change = end < len(steps) and steps[end]["stage"] == seg[0]["stage"]

        ### Ground a follower must gain on the robot ahead along the route, the change of its
        ### prescribed offset, -(delta_new - delta_old), projected on the motion of the leader ###

        gain = np.nan
        if kind == "change":
            direction = seg[0]["direction"] if seg[0]["direction"] is not None else steps[i - 1]["direction"]
            if direction is not None:
                gain = float(np.max(-(seg[0]["d"] - steps[i - 1]["d"])[:-1].dot(direction)))
        E = np.array([s["E"] for s in seg])
        in_tol = [s["in_tol"] for s in seg]
        k_tol = next((k for k, v in enumerate(in_tol) if v), None)
        k_vec = next((k for k, v in enumerate(E) if v <= tolerance), None)
        last_step = seg[-1]
        end_t = steps[end]["t"] if end < len(steps) and steps[end]["stage"] == seg[0]["stage"] else last_step["t"]
        before = steps[i - 1] if kind == "change" else None
        high = [k for k in range(len(E) - 1) if E[k] > tolerance and (k_vec is None or k < k_vec)]
        run = os.path.basename(folder)[:15]
        rows.append({
            "scene": scene, "run": run, "stage": seg[0]["stage"], "step": seg[0]["step"], "event": kind,
            "from": before["formation"] if before else "", "to": seg[0]["formation"],
            "nominal_jump_m": float(np.max(np.linalg.norm(seg[0]["d"] - before["d"], axis=1))) if before else np.nan,
            "E_before_m": before["E"] if before else np.nan, "E_0_m": float(E[0]), "E_peak_m": float(E.max()),
            "steps_to_tolerance": k_tol,
            "seconds_to_tolerance": seg[k_tol]["t"] - seg[0]["t"] if k_tol is not None else np.nan,
            "steps_below_spacing_tolerance": k_vec,
            "held_steps": len(seg), "held_s": end_t - seg[0]["t"],
            "ended_by": "change" if ends_with_change else "end_of_stage",
            "gain_along_route_m": gain,
            "regrouping": regrouping.get(seg[0]["stage"], "none"),
            "recovered_before_next": k_tol is not None,
            "decrease_mm_per_step": 1000 * float(np.median([E[k] - E[k + 1] for k in high])) if high else np.nan,
            "within_tolerance_after": float(np.mean(in_tol[k_tol:])) if k_tol is not None else np.nan,
            "E_final_m": float(E[-3:].mean()), "tolerance_m": tolerance})
        series += [{"scene": scene, "run": run, "stage": seg[0]["stage"], "step": seg[0]["step"],
                    "steps_after": k, "E_m": float(v)} for k, v in enumerate(E)]
    return rows, series, leader_steps, (along, across, residual_difference, intervals)


def outcome(df):
    """Why each event did or did not reach the tolerance, in the groups of the stability argument."""
    group = pd.Series("recovered", index=df.index)
    nr = ~df.recovered_before_next
    group[nr] = "stage start that never entered the tolerance"
    group[nr & (df.regrouping == "incomplete")] = "incomplete regrouping"
    group[nr & (df.event == "change") & (df["from"] == "Line_y") & (df.to == "n-gone")
          & (df.regrouping != "incomplete")] = "Line-y to n-gon, the tail must overtake"
    group[nr & (df.ended_by == "end_of_stage") & (df.held_steps <= 2)] = "ordered in the last two steps of a stage"
    return group


### ------------------------------------------------------------------------------- ###
###  Figure                                                                           ###
### ------------------------------------------------------------------------------- ###

def figure(events, error):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.7,
                         "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42})
    ink, ink_2 = "#1f1f1f", "#6b6b6b"
    groups = [("Stage starts", "#6b6b6b"),
              ("Changes, gain up to 0.15 m", "#257de0"),
              ("Changes, gain more than 0.15 m", "#f47230")]

    ev = events.copy()
    ev["group"] = np.where(ev.event == "stage_start", groups[0][0],
                           np.where(ev.gain_along_route_m > 0.15, groups[2][0], groups[1][0]))
    key = ["scene", "run", "stage", "step"]
    error = error.merge(ev[key + ["group"]], on=key)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.15, 1.0]},
                               constrained_layout=True)

    ### (a) Error of the worst follower after the event: median and quartiles over the events
    ### still holding their formation at that step ###

    k_max = 12
    for name, color in groups:
        g = error[error.group == name]
        ks, med, q1, q3 = [], [], [], []
        for k in range(k_max + 1):
            v = g[g.steps_after == k].E_m
            if len(v) >= 5:
                ks.append(k)
                med.append(v.median())
                q1.append(v.quantile(0.25))
                q3.append(v.quantile(0.75))
        n_events = int((ev.group == name).sum())
        a.fill_between(ks, q1, q3, color=color, alpha=0.15, linewidth=0)
        a.plot(ks, med, color=color, linewidth=1.6, marker="o", markersize=3,
               label="%s (%d)" % (name, n_events))
    tol = float(events.tolerance_m.iloc[0])
    a.axhline(tol, color=ink_2, linestyle=":", linewidth=1.0, label="20 % of the spacing")
    a.set_xlabel("Steps after the event")
    a.set_ylabel("Error of the worst follower (m)")
    a.set_title("(a) Error after the event", loc="left", fontsize=8.5)
    a.set_xlim(0, k_max)
    a.set_ylim(0, None)
    a.grid(True, linewidth=0.3, alpha=0.5)
    a.legend(fontsize=6.5, frameon=False, loc="upper right", title="gain = ground a follower must gain along the route",
             title_fontsize=6)

    ### (b) How each event ended ###

    ev["outcome"] = outcome(ev)
    ev["bin"] = np.where(~ev.recovered_before_next, "not recovered",
                         np.where(ev.steps_to_tolerance <= 1, "within 1 step",
                                  np.where(ev.steps_to_tolerance <= 5, "2 to 5 steps", "6 or more steps")))
    bins = [("within 1 step", "#00b894"), ("2 to 5 steps", "#7fd6c0"), ("6 or more steps", "#f2a600"),
            ("not recovered", "#c0392b")]
    y = np.arange(len(groups))[::-1]
    for (name, _), yy in zip(groups, y):
        g = ev[ev.group == name]
        left = 0
        for label, color in bins:
            n_bin = int((g.bin == label).sum())
            b.barh(yy, n_bin, left=left, color=color, edgecolor="white", linewidth=0.8, height=0.6,
                   label=label if name == groups[0][0] else None)
            if n_bin >= 3:
                b.text(left + n_bin / 2, yy, str(n_bin), ha="center", va="center", fontsize=6.5, color=ink)
            left += n_bin
    b.set_yticks(y)
    b.set_yticklabels(["Stage starts", "Changes, gain\nup to 0.15 m", "Changes, gain\nmore than 0.15 m"],
                      fontsize=7)
    b.set_xlabel("Number of events")
    b.set_title("(b) Steps until the tolerance is reached", loc="left", fontsize=8.5)
    b.grid(True, axis="x", linewidth=0.3, alpha=0.5)
    b.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=4,
             handlelength=1.2, columnspacing=1.0)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "formation_switching.%s" % ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--figure-only", action="store_true", help="redraw from the saved results")
    args = parser.parse_args()
    out = lambda name: os.path.join(HERE, name)
    if args.figure_only:
        figure(pd.read_csv(out("formation_switching_events.csv")), pd.read_csv(out("formation_switching_error.csv")))
        print("figure written to %s" % HERE)
        return

    rows, series, leader, along, across, residual, intervals = [], [], [], [], [], [], []
    for scene, _ in SCENES:
        for folder in runs(scene):
            r, s, l, (a, b, c, i) = analyze_run(folder, scene)
            rows += r
            series += s
            leader += l
            along += a
            across += b
            residual += c
            intervals += i
    df = pd.DataFrame(rows)
    df.to_csv(out("formation_switching_events.csv"), index=False)
    error = pd.DataFrame(series)
    error.to_csv(out("formation_switching_error.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("events: %d (%s)" % (len(df), df.event.value_counts().to_dict()))
    print("changes: %s" % (df[df.event == "change"]["from"] + " -> " + df[df.event == "change"].to).value_counts().to_dict())

    summary = []
    names = dict(SCENES)
    for (scene, kind), g in df.groupby(["scene", "event"]):
        summary.append({
            "scenario": names[scene], "event": kind, "events": len(g),
            "nominal_jump_max_m": g.nominal_jump_m.max(),
            "E_before_median_m": g.E_before_m.median(), "E_0_median_m": g.E_0_m.median(),
            "E_peak_max_m": g.E_peak_m.max(),
            "recovered": int(g.recovered_before_next.sum()),
            "seconds_to_tolerance_mean": g.seconds_to_tolerance.mean(),
            "seconds_to_tolerance_max": g.seconds_to_tolerance.max(),
            "steps_to_tolerance_median": g.steps_to_tolerance.median(),
            "steps_to_tolerance_max": g.steps_to_tolerance.max(),
            "held_s_mean": g.held_s.mean(), "held_s_min": g.held_s.min(), "held_steps_min": g.held_steps.min(),
            "decrease_mm_per_step_median": g.decrease_mm_per_step.median(),
            "within_tolerance_after_mean": g.within_tolerance_after.mean(),
            "E_final_median_m": g.E_final_m.median()})
    summary = pd.DataFrame(summary)
    summary.to_csv(out("formation_switching_summary.csv"), index=False)
    print(summary.round(3).T.to_string(header=False))

    ### Quantities of the per-axis bound ###

    leader, intervals = np.array(leader), np.array(intervals)
    along, across, residual = np.array(along), np.array(across), np.array(residual)
    bound = [
        ("leader_step_median_m", np.median(leader), "step of the leader between consecutive waypoints, median"),
        ("leader_step_p95_m", np.percentile(leader, 95), "the same, 95th percentile"),
        ("leader_step_max_m", leader.max(), "the same, largest"),
        ("follower_step_bound_m", STEP_MAX_FOLLOWER_M, "bound of the search box of each follower, s_max"),
        ("planned_along_route_median_m", np.median(along), "displacement planned for a robot in a step along the route, median"),
        ("margin_along_route_m", STEP_MAX_FOLLOWER_M - np.median(along), "s_max minus that displacement"),
        ("planned_across_route_median_m", np.median(across), "displacement planned across the route, median"),
        ("residual_difference_median_m", np.median(residual), "difference of the residuals of consecutive robots, eps_r, median"),
        ("residual_difference_p90_m", np.percentile(residual, 90), "the same, 90th percentile"),
        ("solve_interval_median_s", np.median(intervals), "time between solves of the per-step problem, median"),
        ("solve_interval_p10_s", np.percentile(intervals, 10), "the same, 10th percentile"),
        ("solve_interval_p90_s", np.percentile(intervals, 90), "the same, 90th percentile")]
    pd.DataFrame(bound, columns=["quantity", "value", "meaning"]).to_csv(out("formation_switching_bound.csv"), index=False)
    print("\nleader step between waypoints: median %.3f m, p95 %.3f m, max %.3f m; follower step bound %.2f m"
          % (np.median(leader), np.percentile(leader, 95), leader.max(), STEP_MAX_FOLLOWER_M))
    print("per-step problem solved once every %.2f s in the median (p10 %.2f, p90 %.2f), "
          "that is, once every %.0f control periods of 50 ms"
          % (np.median(intervals), np.percentile(intervals, 10), np.percentile(intervals, 90),
             np.median(intervals) / 0.05))
    print("planned displacement per step: along the route median %.3f m (margin %.3f m), across it median %.3f m"
          % (np.median(along), STEP_MAX_FOLLOWER_M - np.median(along), np.median(across)))
    print("difference of the residuals of consecutive robots: median %.3f m, p90 %.3f m"
          % (np.median(residual), np.percentile(residual, 90)))

    ### Recovery against the ground a follower must gain along the route ###

    c = df[df.event == "change"].copy()
    c["overtake"] = c.gain_along_route_m > 0.15
    for value, g in c.groupby("overtake"):
        rec = g[g.recovered_before_next]
        print("changes %s a follower to gain more than 0.15 m: %d, recovered %d, steps median %.0f, max %.0f"
              % ("requiring" if value else "not requiring", len(g), len(rec), rec.steps_to_tolerance.median(),
                 rec.steps_to_tolerance.max()))
    print("ground to gain along the route by change: %s"
          % c.groupby(c["from"] + " -> " + c.to).gain_along_route_m.median().round(2).to_dict())

    ### Dwell, recovery, and why the events that never reach the tolerance do not ###

    cut = df[df.ended_by == "change"]
    rec = df[df.recovered_before_next]
    print("formations ended by another change: %d, held a median of %.0f steps (min %d), recovered before it %d"
          % (len(cut), cut.held_steps.median(), cut.held_steps.min(), int(cut.recovered_before_next.sum())))
    print("recovered events: %d, steps median %.0f, p90 %.0f, max %.0f"
          % (len(rec), rec.steps_to_tolerance.median(), rec.steps_to_tolerance.quantile(0.9),
             rec.steps_to_tolerance.max()))
    groups = outcome(df)
    nr = df[~df.recovered_before_next]
    print("events that never reach the tolerance: %d %s" % (len(nr), groups[nr.index].value_counts().to_dict()))
    print("   final error of the stage starts without entry: %s m"
          % nr[groups[nr.index] == "stage start that never entered the tolerance"].E_final_m.round(2).tolist())
    print("largest error of the worst follower, test scenarios 1 and 2: %.3f m" % df[df.scene != 6].E_peak_m.max())

    figure(df, error)
    print("\nfigure written to %s" % HERE)


if __name__ == "__main__":
    main()
