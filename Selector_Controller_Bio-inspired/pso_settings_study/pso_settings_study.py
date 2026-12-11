"""
pso_settings_study.py

Sensitivity of the Formation Selector to the settings of the PSO that trains it.

Written for the first comment of reviewer 1 in the IEEE Access review, which asks how the
number of particles, the number of iterations and the inertia weight influence the accuracy
and the convergence of the selector.

Every setting is trained 32 times with the seeds of the published training (1000 + run
index), on the same training set, and every resulting network is scored on three sets.

    training         selector_data/entrenamiento.csv, 618 samples
    test_scenarios   selector_data/prueba_inspeccion.csv, the three test scenarios, 582 samples
    test             the test set of the article, which joins the three test scenarios with the
                     50 random and the 43 designed layouts of ../generalization_test,
                     25,411 samples

Two implementations of the update are compared.

    deployed   the loop of Bioinspired_Algorithm.PSO.PSO_Formation_Controller, copied
               literally. The velocity is clamped to vMax = 0.01 AFTER the position
               update, so the clamp only limits the velocity carried to the next
               iteration, and a particle that leaves the box is placed again at a random
               position inside it.
    textbook   the velocity is clamped BEFORE the position update, with vMax = Xmax = 40,
               and a particle that leaves the box is placed on the bound with zero velocity.

The setting "deployed" must reproduce the 32 losses of
../results_bio_inspired_selector_controller/Formation_Selector_PSO.csv. The script stops with
an error if it does not, because then the copy of the loop is not the published one.

Usage, from this folder or from anywhere:

    python pso_settings_study.py                      # all settings, 6 processes
    python pso_settings_study.py --processes 4
    python pso_settings_study.py --figures-only       # redraw from the saved results

Output, in this folder:

    pso_settings_runs.csv           one row per setting and run, with the 17 weights
    pso_settings_summary.csv        one row per setting
    pso_settings_curves.npz         best loss of every iteration, one array per setting
    pso_settings_convergence.pdf    median convergence curve and quartile band per setting
    pso_settings_test_accuracy.pdf  accuracy on the test set of the 32 runs of each setting

The 352 runs take about five minutes with six processes on a notebook CPU.
"""

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SELECTOR = os.path.dirname(HERE)
os.chdir(SELECTOR)
sys.path.insert(0, SELECTOR)

import Bioinspired_Algorithm as bio  # noqa: E402
import Selector_Data as DS  # noqa: E402

SEED_BASE = 1000
RUNS = 32
PUBLISHED = os.path.join(SELECTOR, "results_bio_inspired_selector_controller", "Formation_Selector_PSO.csv")
GENERALIZATION = os.path.join(SELECTOR, "generalization_test")
SETS = ("training", "test_scenarios", "test")
UNIFORM_CEL = float(np.log(3.0))

XMIN = bio.CONFIG["limite_inferior"]
XMAX = bio.CONFIG["limite_superior"]
N = bio.CONFIG["dimensiones"]

### name, particles, iterations, w0, wf, c1 = c2, vMax, implementation ###

SETTINGS = [
    ("deployed",          20, 1000, 0.9,    0.1,    2.05,    0.01, "deployed"),
    ("particles_10",      10, 1000, 0.9,    0.1,    2.05,    0.01, "deployed"),
    ("particles_40",      40, 1000, 0.9,    0.1,    2.05,    0.01, "deployed"),
    ("iterations_250",    20,  250, 0.9,    0.1,    2.05,    0.01, "deployed"),
    ("iterations_500",    20,  500, 0.9,    0.1,    2.05,    0.01, "deployed"),
    ("iterations_2000",   20, 2000, 0.9,    0.1,    2.05,    0.01, "deployed"),
    ("inertia_0.9_0.4",   20, 1000, 0.9,    0.4,    2.05,    0.01, "deployed"),
    ("inertia_0.7298",    20, 1000, 0.7298, 0.7298, 2.05,    0.01, "deployed"),
    ("inertia_0",         20, 1000, 0.0,    0.0,    2.05,    0.01, "deployed"),
    ("textbook_0.9_0.1",  20, 1000, 0.9,    0.1,    2.05,    XMAX, "textbook"),
    ("constriction",      20, 1000, 0.7298, 0.7298, 1.49618, XMAX, "textbook"),
]

_fitness = None
_data = None


def generalization_samples():
    """Inputs and labels of the 50 random and the 43 designed layouts."""
    entries, labels = [], []
    for name in ("random_layouts_samples.csv", "designed_layouts_samples.csv"):
        with open(os.path.join(GENERALIZATION, name), newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                entries.append([float(row["area"]) / DS.AREA_MAX_M2,
                                float(row["x_max"]) / DS.OPENING_MAX_M,
                                float(row["y_max"]) / DS.OPENING_MAX_M])
                labels.append(int(row["label"]))
    return np.array(entries, dtype=float), np.array(labels, dtype=int)


def prepare():
    """Fitness and datasets, loaded once per process."""
    global _fitness, _data
    if _fitness is None:
        _fitness = bio.functions("entrenamiento")
        training = DS.load("entrenamiento")
        scenarios = DS.load("prueba_inspeccion")
        layouts = generalization_samples()
        _data = {"training": training,
                 "test_scenarios": scenarios,
                 "test": (np.vstack([scenarios[0], layouts[0]]), np.concatenate([scenarios[1], layouts[1]]))}


def kappa(true_labels, predicted, classes=3):
    """Cohen's kappa."""
    po = np.mean(true_labels == predicted)
    pe = sum(np.mean(true_labels == k) * np.mean(predicted == k) for k in range(classes))
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def pso(S, IT, w0, wf, c, vMax, implementation):
    """One training run. Returns the best weights and the best loss of every iteration."""
    f = _fitness.function_neural_network_TC
    w, dw = w0, (wf - w0) / IT
    x = XMIN + (XMAX - XMIN) * np.random.rand(S, N)
    curve = []

    if implementation == "deployed":

        ### Literal copy of PSO_Formation_Controller ###

        vIni = vMax / 10
        y, v = 1e10 * np.ones((S, N)), vIni * np.ones((S, N))
        fInd, k = 1e10 * np.ones(S), 1
        while k <= IT:
            for i in range(S):
                fx = f(x[i, :])
                if fx < fInd[i]:
                    y[i, :] = x[i, :]
                    fInd[i] = fx
            best = min(fInd)
            curve.append(best)
            ys = y[np.where(fInd == best)[0][0], :]
            for j in range(N):
                for i in range(S):
                    u1, u2 = np.random.rand(), np.random.rand()
                    v[i, j] = w * v[i, j] + c * u1 * (y[i, j] - x[i, j]) + c * u2 * (ys[j] - x[i, j])
                    x[i, j] += v[i, j]
                    if x[i, j] > XMAX: x[i, j] = XMAX - (np.random.rand() * (XMAX - XMIN))
                    if x[i, j] < XMIN: x[i, j] = XMIN + (np.random.rand() * (XMAX - XMIN))
                    if v[i, j] > vMax: v[i, j] = vMax - (np.random.rand() * vMax)
                    if v[i, j] < -vMax: v[i, j] = -vMax + (np.random.rand() * vMax)
            k += 1
            w += dw
        return np.array(ys, dtype=float), curve

    ### Textbook order: clamp the velocity, then move ###

    v = np.zeros((S, N))
    y, fInd = x.copy(), np.full(S, np.inf)
    ys = x[0].copy()
    for _ in range(IT):
        for i in range(S):
            fx = f(x[i, :])
            if fx < fInd[i]:
                y[i, :] = x[i, :]
                fInd[i] = fx
        b = int(np.argmin(fInd))
        curve.append(fInd[b])
        ys = y[b].copy()
        u1, u2 = np.random.rand(S, N), np.random.rand(S, N)
        v = w * v + c * u1 * (y - x) + c * u2 * (ys - x)
        v = np.clip(v, -vMax, vMax)
        x = x + v
        outside = (x < XMIN) | (x > XMAX)
        x = np.clip(x, XMIN, XMAX)
        v[outside] = 0.0
        w += dw
    return ys, curve


def run(task):
    """One setting and run, scored on the three sets."""
    prepare()
    name, S, IT, w0, wf, c, vMax, implementation = SETTINGS[task[0]]
    index = task[1]
    np.random.seed(SEED_BASE + index)
    start = time.time()
    weights, curve = pso(S, IT, w0, wf, c, vMax, implementation)
    row = {"setting": name, "run": index, "seed": SEED_BASE + index, "particles": S, "iterations": IT,
           "w_initial": w0, "w_final": wf, "c": c, "v_max": vMax, "implementation": implementation,
           "evaluations": S * IT, "final_loss": float(curve[-1]), "time_s": time.time() - start}
    final = float(curve[-1])
    row["iteration_within_5pct"] = next(k + 1 for k, p in enumerate(curve) if p <= 1.05 * final)
    for name_set, (entries, labels) in _data.items():
        predicted = DS.predecir(weights, entries)
        row["accuracy_" + name_set] = float(np.mean(predicted == labels))
        row["kappa_" + name_set] = float(kappa(labels, predicted))
    row["weights"] = [float(p) for p in weights]
    return row, np.array(curve, dtype=float)


def summarize(df):
    rows = []
    for name, *_ in SETTINGS:
        g = df[df.setting == name]
        best = g.loc[g.final_loss.idxmin()]
        q1, q3 = np.percentile(g.final_loss, [25, 75])
        row = {"setting": name, "particles": int(g.particles.iloc[0]), "iterations": int(g.iterations.iloc[0]),
               "implementation": g.implementation.iloc[0], "evaluations": int(g.evaluations.iloc[0]),
               "runs": len(g), "loss_median": g.final_loss.median(), "loss_q1": q1, "loss_q3": q3,
               "loss_min": g.final_loss.min(), "loss_max": g.final_loss.max(),
               "runs_below_uniform": int((g.final_loss < UNIFORM_CEL).sum()),
               "iteration_within_5pct_median": g.iteration_within_5pct.median(), "best_run": int(best.run)}
        for name_set in SETS:
            a = g["accuracy_" + name_set]
            row["accuracy_median_" + name_set] = a.median()
            row["accuracy_q1_" + name_set] = float(np.percentile(a, 25))
            row["accuracy_q3_" + name_set] = float(np.percentile(a, 75))
            row["accuracy_min_" + name_set] = a.min()
            row["accuracy_best_run_" + name_set] = best["accuracy_" + name_set]
            row["kappa_best_run_" + name_set] = best["kappa_" + name_set]
        rows.append(row)
    return pd.DataFrame(rows)


### Figures ###

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.7,
                         "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42})
    return plt


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "%s.%s" % (name, ext)), dpi=220, bbox_inches="tight")


def figure_convergence(curves):
    plt = style()
    from matplotlib.transforms import blended_transform_factory

    reference, colors = "#222222", ["#257de0", "#f47230", "#00b894"]
    particles = {s[0]: s[1] for s in SETTINGS}
    panels = [
        ("(a) Number of particles", [("particles_10", "10 particles"), ("particles_40", "40 particles")]),
        ("(b) Number of iterations", [("iterations_250", "250 iterations"), ("iterations_500", "500 iterations"),
                                      ("iterations_2000", "2000 iterations")]),
        ("(c) Inertia weight", [("inertia_0.9_0.4", r"$w$: 0.9 $\rightarrow$ 0.4"), ("inertia_0.7298", r"$w$ = 0.7298"),
                                ("inertia_0", r"$w$ = 0")]),
        ("(d) Implementation", [("textbook_0.9_0.1", "Textbook, deployed settings"),
                                ("constriction", "Textbook, constriction")]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharey=True)
    for ax, (title, others) in zip(axes.flat, panels):
        series = [("deployed", "Deployed (20 particles, 1000 it.)", reference)]
        series += [(n, label, colors[k]) for k, (n, label) in enumerate(others)]
        for name, label, color in series:
            m = curves[name]
            evaluations = particles[name] * np.arange(1, m.shape[1] + 1)
            q1, med, q3 = np.percentile(m, [25, 50, 75], axis=0)
            ax.fill_between(evaluations, q1, q3, color=color, alpha=0.15, linewidth=0)
            ax.plot(evaluations, med, color=color, linewidth=1.6 if name == "deployed" else 1.3,
                    label=label, zorder=3 if name == "deployed" else 2)
        ax.axhline(UNIFORM_CEL, color="#777777", linewidth=0.8, linestyle=":")
        ax.text(0.98, UNIFORM_CEL * 1.12, r"equal probabilities, ln 3 $\approx$ 1.10", fontsize=6.5,
                color="#555555", ha="right", transform=blended_transform_factory(ax.transAxes, ax.transData))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(20, 45000)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(True, which="major", linewidth=0.3, alpha=0.5)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    for ax in axes[1]:
        ax.set_xlabel("Evaluations of the cost")
    for ax in axes[:, 0]:
        ax.set_ylabel("Best cross-entropy loss")
    fig.tight_layout()
    save(fig, "pso_settings_convergence")
    plt.close(fig)


def figure_test_accuracy(df):
    plt = style()
    names = [s[0] for s in SETTINGS]
    data = [df[df.setting == n].accuracy_test.to_numpy() for n in names]
    best = [df[df.setting == n].sort_values("final_loss").accuracy_test.iloc[0] for n in names]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    positions = np.arange(len(names))[::-1]
    box = ax.boxplot(data, positions=positions, vert=False, widths=0.55, patch_artist=True,
                     showfliers=True, flierprops={"marker": ".", "markersize": 3, "markeredgecolor": "#888888"},
                     medianprops={"color": "#222222", "linewidth": 1.2})
    for k, patch in enumerate(box["boxes"]):
        patch.set_facecolor("#257de0" if names[k] == "deployed" else "#d9d9d9")
        patch.set_alpha(0.55 if names[k] == "deployed" else 1.0)
        patch.set_edgecolor("#444444")
    ax.scatter(best, positions, marker="D", s=16, color="#f47230", zorder=4,
               label="run with the lowest training loss")
    labels = ["%s (%d particles, %d it.)" % (s[0], s[1], s[2]) for s in SETTINGS]
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Accuracy on the test set (25,411 samples), 32 runs per setting")
    ax.grid(True, axis="x", linewidth=0.3, alpha=0.5)
    ax.legend(fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "pso_settings_test_accuracy")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--figures-only", action="store_true", help="redraw from the saved results")
    args = parser.parse_args()

    runs_csv = os.path.join(HERE, "pso_settings_runs.csv")
    curves_npz = os.path.join(HERE, "pso_settings_curves.npz")

    if args.figures_only:
        df = pd.read_csv(runs_csv)
        saved = np.load(curves_npz)
        curves = {k: saved[k] for k in saved.files}
        figure_convergence(curves)
        figure_test_accuracy(df)
        print("figures written to %s" % HERE)
        return

    tasks = [(i, r) for i in range(len(SETTINGS)) for r in range(RUNS)]
    tasks.sort(key=lambda t: -SETTINGS[t[0]][1] * SETTINGS[t[0]][2])
    print("settings: %d   runs: %d   processes: %d" % (len(SETTINGS), len(tasks), args.processes))
    start = time.time()
    rows, curves_run = [], {}
    with mp.Pool(args.processes) as pool:
        for n, (row, curve) in enumerate(pool.imap_unordered(run, tasks), 1):
            rows.append(row)
            curves_run[(row["setting"], row["run"])] = curve
            if n % 32 == 0:
                print("  %3d/%d runs   %.0f s" % (n, len(tasks), time.time() - start), flush=True)

    order = {s[0]: i for i, s in enumerate(SETTINGS)}
    df = pd.DataFrame(rows)
    df = df.sort_values(by=["setting", "run"], key=lambda s: s.map(order) if s.name == "setting" else s)

    ### The copy of the loop must reproduce the published training ###

    published = pd.read_csv(PUBLISHED)["Min_value_exp_PSO"].to_numpy()
    own = df[df.setting == "deployed"].sort_values("run").final_loss.to_numpy()
    difference = float(np.max(np.abs(published[:RUNS] - own)))
    print("max difference with the published losses: %.3e" % difference)
    if difference > 1e-9:
        raise SystemExit("ERROR: the copy of the loop does not reproduce the published training")

    df.to_csv(runs_csv, index=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(HERE, "pso_settings_summary.csv"), index=False)
    curves = {name: np.vstack([curves_run[(name, r)] for r in range(RUNS)]) for name, *_ in SETTINGS}
    np.savez_compressed(curves_npz, **curves)
    figure_convergence(curves)
    figure_test_accuracy(df)

    pd.set_option("display.width", 220)
    print(summary[["setting", "evaluations", "loss_median", "loss_q1", "loss_q3", "loss_min",
                   "accuracy_median_test_scenarios", "accuracy_median_test", "accuracy_best_run_test",
                   "iteration_within_5pct_median"]].to_string(index=False))
    print("total time: %.0f s" % (time.time() - start))


if __name__ == "__main__":
    main()
