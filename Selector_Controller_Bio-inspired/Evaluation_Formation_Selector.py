"""
Evaluation_Formation_Selector.py

Evaluation and statistical-analysis companion for Bioinspired_Algorithm.py.

This module does NOT modify or re-implement the optimizers. It imports the classes
from Bioinspired_Algorithm.py and reuses them as-is, so every number reported here
comes from exactly the same search procedure used for training.

It produces the publication material that the convergence curve alone cannot give:

    Mode "confusion" : confusion matrices + per-class metrics (accuracy, precision,
                       recall, F1, Cohen's kappa, MCC) for the best weight vector of
                       each algorithm, evaluated on the training set (resubstitution).
    Mode "stats"     : comparative statistical analysis over the 32 independent runs
                       stored in the training CSVs -- descriptive table, Shapiro-Wilk
                       normality, Kruskal-Wallis omnibus test, pairwise Mann-Whitney U
                       with Holm correction, Cliff's delta effect size, box plot and
                       median convergence curves with interquartile band.
    Mode "loocv"     : Leave-One-Out Cross-Validation. Retrains the network 10 times
                       per algorithm (one fold per sample), so every sample is
                       predicted out-of-sample. This is the honest generalisation
                       estimate and the confusion matrix that belongs in a paper.
    Mode "all"       : the three above, in order.

Why LOOCV instead of a 70/30 hold-out split:
    The dataset has 10 samples distributed 6 / 2 / 2 over the three formations.
    A 70/30 split leaves 3 test samples, and stratification cannot place more than
    one sample of each minority class in the test fold -- so the recall of those
    classes could only ever be 0 % or 100 %, and the whole result would hinge on the
    random seed. LOOCV keeps every sample as an out-of-sample prediction exactly
    once, trains on 90 % of the data, and is deterministic in its partition.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)

Version:
    0.0.1 (beta)
"""

import ast
import itertools
import json
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.metrics import (cohen_kappa_score, confusion_matrix,
                             matthews_corrcoef, precision_recall_fscore_support)

import Bioinspired_Algorithm as bio
import Datos_Selector as DS

# --------------------------------------------------------------------------- #
#  CONFIGURATION                                                              #
# --------------------------------------------------------------------------- #

SELECT_MODE = "all"          # "confusion" | "stats" | "timing" | "loocv" | "all"

ALGORITHMS = ["PSO", "MFO", "CPO", "MESSI"]
DISPLAY_NAME = {"PSO": "PSO", "MFO": "MFO", "CPO": "CPO", "MESSI": "GOAT"}

CLASS_NAMES = ["n-gon", "Line_x", "Line_y"]    # matches type_formation_base_data

IN_FOLDER = "results_bio_inspired_selector_controller"
OUT_FOLDER = "results_evaluation_selector_controller"
CSV_PREFIX = "Formation_Selector"

TIMING_REPS = 32             # timed runs per algorithm; matches the training protocol
TIMING_SEED = 20260805

LOOCV_REPS = 10              # independent restarts per fold; total runs = 10 * REPS
LOOCV_SEED = 20260804

SAVE_PDF = True              # vector copy of every figure, for the manuscript
FIG_DPI = 300

# --------------------------------------------------------------------------- #
#  DESIGN TOKENS                                                              #
# --------------------------------------------------------------------------- #

SERIES = {"PSO": "#2a78d6", "MFO": "#eb6834", "CPO": "#1baf7a", "MESSI": "#eda100"}

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"

SEQUENTIAL_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
                   "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
                   "#0d366b"]
CMAP_BLUE = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE)


def _apply_style():
    """Recessive chrome, hairline grid, no top/right spines."""
    matplotlib.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "text.color": INK_PRIMARY,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "legend.frameon": False,
        "figure.dpi": 110,
    })


def _finish(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig, stem):
    os.makedirs(OUT_FOLDER, exist_ok=True)
    png = os.path.join(OUT_FOLDER, f"{stem}.png")
    fig.savefig(png, dpi=FIG_DPI, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(os.path.join(OUT_FOLDER, f"{stem}.pdf"), bbox_inches="tight")
    print(f"    figure saved -> {png}")


# --------------------------------------------------------------------------- #
#  DATASET                                                                    #
# --------------------------------------------------------------------------- #

DEFAULT_DATASET = "entrenamiento"


def load_dataset(conjunto=DEFAULT_DATASET):
    """
    Read one Formation Selector dataset.

    This function used to carry its own copy of the ten hand-written samples, a
    third copy after the two inside Bioinspired_Algorithm.py. All three now come
    from the CSV that construir_datos_selector.py computes from the scenario
    geometry, so there is a single definition of what a descriptor is.

    Arguments:
        conjunto (str) : 'entrenamiento', 'prueba_inspeccion' or 'prueba_pasillos'

    Return:
        Xn        (ndarray, n x 3) : inputs normalised exactly as during training
        y         (ndarray, n)     : target class of every sample
        scene_id  (ndarray, n)     : scenario each sample belongs to
        raw       (ndarray, n x 3) : un-normalised area / x_max / y_max
    """
    ruta = os.path.join(DS.CARPETA_DATOS, f"{conjunto}.csv")

    if not os.path.isfile(ruta):
        raise SystemExit(
            f"No existe {ruta}. Generalo con construir_datos_selector.py, "
            "en la carpeta Leader_follower_Bio_inspired_CoppeliaSim.")

    datos = pd.read_csv(ruta)

    raw = datos[["area", "x_max", "y_max"]].to_numpy(dtype=float)
    y = datos["etiqueta"].to_numpy(dtype=int)
    scene_id = pd.factorize(datos["escena"])[0]

    ### Arena dimensions, not sample maxima: normalising with the data would   ###
    ### let the test sets influence the scaling.                               ###

    Xn = raw / np.array([DS.AREA_MAX_M2, DS.VANO_MAX_M, DS.VANO_MAX_M])

    return Xn, y, np.asarray(scene_id), raw


def forward(weights, Xn):
    """
    Forward pass of the 3-2-3 network encoded in the 17-parameter vector.

    Return:
        probs (ndarray, n x 3) : softmax output, computed in a numerically stable way
    """
    w = np.asarray(weights, dtype=float)
    a, x, y = Xn[:, 0], Xn[:, 1], Xn[:, 2]

    h1 = 1.0 / (1.0 + np.exp(-np.clip(w[0] * a + w[1] * x + w[2] * y + w[3], -60, 60)))
    h2 = 1.0 / (1.0 + np.exp(-np.clip(w[4] * a + w[5] * x + w[6] * y + w[7], -60, 60)))

    logits = np.column_stack([
        w[8] * h1 + w[9] * h2 + w[10],
        w[11] * h1 + w[12] * h2 + w[13],
        w[14] * h1 + w[15] * h2 + w[16],
    ])
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def predict(weights, Xn):
    return np.argmax(forward(weights, Xn), axis=1)


def hierarchical_loss(weights, Xn, y, scene_id, mask=None):
    """
    Mean categorical cross-entropy -- the exact aggregation used by
    functions.function_neural_network_TC.

    It used to average inside each scenario first and then across scenarios,
    which was how the nested hand-written dataset was shaped. That weighting gave
    a sample from a two-sample scenario five times the pull of one from a
    ten-sample scenario. The dataset is flat now and the training layouts were
    built so the three formations carry a third of the samples each, so the plain
    mean is both simpler and already balanced.

    Arguments:
        scene_id                    : kept for call compatibility, unused
        mask (bool ndarray or None) : samples to include; None means all of them.
    """
    eps = 1e-9
    probs = forward(weights, Xn)
    per_sample = -np.log(probs[np.arange(len(y)), y] + eps)

    if mask is None:
        return float(per_sample.mean())

    if not mask.any():
        return float("nan")

    return float(per_sample[mask].mean())


def verify_against_original(Xn, y, scene_id, n_trials=200, tol=1e-9):
    """
    Guarantee that the vectorised loss reproduces the original implementation.
    Any mismatch would invalidate every LOOCV number, so this runs before use.
    """
    reference = bio.functions()
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(n_trials):
        w = rng.uniform(-40, 40, 17)
        worst = max(worst, abs(hierarchical_loss(w, Xn, y, scene_id)
                               - reference.function_neural_network_TC(w)))
    ok = worst < tol
    print(f"  consistency vs. Bioinspired_Algorithm : max |diff| = {worst:.3e} "
          f"({'OK' if ok else 'MISMATCH'})")
    if not ok:
        raise RuntimeError("Vectorised loss does not match the original objective.")


# --------------------------------------------------------------------------- #
#  RESULT LOADING                                                             #
# --------------------------------------------------------------------------- #

def load_training_csv(alg):
    path = os.path.join(IN_FOLDER, f"{CSV_PREFIX}_{alg}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run Bioinspired_Algorithm.py with select_mode = 0 "
            f"and bio_inspired_algorithm = '{alg}' first.")
    return pd.read_csv(path)


def best_weights(alg):
    """Weight vector of the run that reached the lowest final loss."""
    df = load_training_csv(alg)
    row = df.loc[df[f"Min_value_exp_{alg}"].idxmin()]
    return np.asarray(ast.literal_eval(row[f"Weights_and_biases_{alg}"]), dtype=float)


def final_losses(alg):
    """Final loss of each of the independent runs stored in the CSV."""
    return load_training_csv(alg)[f"Min_value_exp_{alg}"].to_numpy(dtype=float)


def convergence_matrix(alg):
    """(runs x iterations) matrix with every stored convergence curve."""
    df = load_training_csv(alg)
    curves = [ast.literal_eval(c) for c in df[f"convergence_curve{alg}"]]
    n = min(len(c) for c in curves)
    return np.asarray([c[:n] for c in curves], dtype=float)


# --------------------------------------------------------------------------- #
#  CLASSIFICATION METRICS                                                     #
# --------------------------------------------------------------------------- #

def metric_block(y_true, y_pred):
    """Every scalar metric worth reporting for a small, imbalanced 3-class problem."""
    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)

    return {
        "cm": cm,
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)) if support.sum() else 0.0,
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "precision": prec, "recall": rec, "f1": f1, "support": support,
    }


def print_metric_block(title, m):
    print(f"\n  {title}")
    print(f"    {'class':<10}{'precision':>11}{'recall':>9}{'F1':>9}{'support':>9}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name:<10}{m['precision'][i]:>11.3f}{m['recall'][i]:>9.3f}"
              f"{m['f1'][i]:>9.3f}{m['support'][i]:>9d}")
    print(f"    {'-' * 48}")
    print(f"    accuracy {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f} | "
          f"weighted-F1 {m['weighted_f1']:.3f} | kappa {m['kappa']:.3f} | "
          f"MCC {m['mcc']:.3f}")


def plot_confusion_grid(blocks, stem, suptitle):
    """
    2x2 grid of confusion matrices, one per algorithm.
    Cells carry the count and the row-normalised percentage, so the matrix is
    readable without decoding the colour ramp.
    """
    k = len(CLASS_NAMES)
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.6))

    for ax, (alg, m) in zip(axes.ravel(), blocks.items()):
        cm = m["cm"]
        row_sum = cm.sum(axis=1, keepdims=True)
        pct = np.divide(cm, np.where(row_sum == 0, 1, row_sum), dtype=float)

        ax.imshow(pct, cmap=CMAP_BLUE, vmin=0, vmax=1)
        ax.grid(False)

        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{cm[i, j]}\n{pct[i, j] * 100:.0f}%",
                        ha="center", va="center", fontsize=11,
                        color="#ffffff" if pct[i, j] > 0.55 else INK_PRIMARY)

        ax.set_xticks(range(k), CLASS_NAMES, fontsize=9)
        ax.set_yticks(range(k), CLASS_NAMES, fontsize=9, rotation=90, va="center")
        ax.set_xlabel("Predicted formation", fontsize=10)
        ax.set_ylabel("True formation", fontsize=10)
        ax.set_title(f"{DISPLAY_NAME[alg]}   ·   accuracy {m['accuracy'] * 100:.0f} %"
                     f"   ·   macro-F1 {m['macro_f1']:.2f}",
                     fontsize=11, color=INK_PRIMARY, pad=10)
        for s in ax.spines.values():
            s.set_visible(False)

    fig.suptitle(suptitle, fontsize=13, color=INK_PRIMARY, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, stem)
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  MODE: CONFUSION (resubstitution, from the stored best weights)             #
# --------------------------------------------------------------------------- #

def mode_confusion(Xn, y, scene_id, raw):
    print("\n" + "=" * 78)
    print(" CONFUSION MATRIX -- best weight vector per algorithm (training set)")
    print("=" * 78)
    print("  NOTE: these are resubstitution results (the network is scored on the very")
    print("        samples it was trained on). They quantify fitting capacity, not")
    print("        generalisation -- use the LOOCV mode for the latter.")

    blocks, rows = {}, []
    for alg in ALGORITHMS:
        w = best_weights(alg)
        y_pred = predict(w, Xn)
        m = metric_block(y, y_pred)
        blocks[alg] = m
        print_metric_block(f"{DISPLAY_NAME[alg]}  (final loss "
                           f"{final_losses(alg).min():.3e})", m)

        for i, name in enumerate(CLASS_NAMES):
            rows.append({"algorithm": DISPLAY_NAME[alg], "class": name,
                         "precision": m["precision"][i], "recall": m["recall"][i],
                         "f1": m["f1"][i], "support": m["support"][i],
                         "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                         "kappa": m["kappa"], "mcc": m["mcc"]})

    os.makedirs(OUT_FOLDER, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        os.path.join(OUT_FOLDER, "metrics_resubstitution.csv"), index=False)

    # Per-sample prediction table -- the table-view twin of the figure.
    detail = pd.DataFrame({"scenario": scene_id, "area": raw[:, 0],
                           "x_max": raw[:, 1], "y_max": raw[:, 2],
                           "true": [CLASS_NAMES[c] for c in y]})
    for alg in ALGORITHMS:
        detail[DISPLAY_NAME[alg]] = [CLASS_NAMES[c] for c in predict(best_weights(alg), Xn)]
    detail.to_csv(os.path.join(OUT_FOLDER, "predictions_resubstitution.csv"), index=False)

    print("\n  Per-sample predictions:")
    print(detail.to_string(index=False))

    plot_confusion_grid(blocks, "confusion_matrices_resubstitution",
                        "Formation selector — confusion matrix on the training set")
    return blocks


# --------------------------------------------------------------------------- #
#  MODE: STATISTICS                                                           #
# --------------------------------------------------------------------------- #

def cliffs_delta(a, b):
    """
    Non-parametric effect size. Returns (delta, magnitude).
    delta > 0 means the values in `a` tend to be larger than those in `b`;
    because the metric is a loss, a negative delta favours `a`.
    """
    a, b = np.asarray(a), np.asarray(b)
    gt = sum((x > b).sum() for x in a)
    lt = sum((x < b).sum() for x in a)
    d = (gt - lt) / (len(a) * len(b))
    ad = abs(d)
    mag = ("negligible" if ad < 0.147 else "small" if ad < 0.33
           else "medium" if ad < 0.474 else "large")
    return d, mag


def holm_correction(pvals):
    """Holm-Bonferroni step-down adjustment; preserves input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def mode_stats():
    print("\n" + "=" * 78)
    print(f" STATISTICAL COMPARISON -- independent runs stored in {IN_FOLDER}")
    print("=" * 78)

    losses = {alg: final_losses(alg) for alg in ALGORITHMS}
    os.makedirs(OUT_FOLDER, exist_ok=True)

    # ---- descriptive table -------------------------------------------------
    desc = []
    for alg in ALGORITHMS:
        v = losses[alg]
        desc.append({"algorithm": DISPLAY_NAME[alg], "runs": len(v),
                     "best": v.min(), "worst": v.max(), "mean": v.mean(),
                     "std": v.std(ddof=1), "median": np.median(v),
                     "iqr": np.percentile(v, 75) - np.percentile(v, 25)})
    desc = pd.DataFrame(desc).sort_values("median")
    desc.to_csv(os.path.join(OUT_FOLDER, "statistics_descriptive.csv"), index=False)

    print("\n  Final cross-entropy loss over the independent runs "
          "(lower is better, ranked by median):\n")
    print(desc.to_string(index=False, float_format=lambda x: f"{x:.4e}"))

    # ---- normality ---------------------------------------------------------
    print("\n  Shapiro-Wilk normality test (justifies the non-parametric route):")
    for alg in ALGORITHMS:
        w, p = stats.shapiro(losses[alg])
        print(f"    {DISPLAY_NAME[alg]:<6} W = {w:.4f}   p = {p:.4g}"
              f"   {'normal' if p > 0.05 else 'NOT normal'}")

    # ---- omnibus -----------------------------------------------------------
    h, p_kw = stats.kruskal(*[losses[a] for a in ALGORITHMS])
    print(f"\n  Kruskal-Wallis omnibus: H = {h:.4f}, p = {p_kw:.4g} -> "
          f"{'at least one algorithm differs' if p_kw < 0.05 else 'no detectable difference'}")

    # ---- pairwise ----------------------------------------------------------
    pairs = list(itertools.combinations(ALGORITHMS, 2))
    raw_p, recs = [], []
    for a, b in pairs:
        u, p = stats.mannwhitneyu(losses[a], losses[b], alternative="two-sided")
        d, mag = cliffs_delta(losses[a], losses[b])
        raw_p.append(p)
        recs.append({"A": DISPLAY_NAME[a], "B": DISPLAY_NAME[b], "U": u,
                     "p_raw": p, "cliffs_delta": d, "magnitude": mag,
                     "better": DISPLAY_NAME[a] if d < 0 else DISPLAY_NAME[b]})

    adj = holm_correction(np.asarray(raw_p))
    for r, pa in zip(recs, adj):
        r["p_holm"] = pa
        r["significant_005"] = bool(pa < 0.05)

    pw = pd.DataFrame(recs)[["A", "B", "U", "p_raw", "p_holm", "significant_005",
                             "cliffs_delta", "magnitude", "better"]]
    pw.to_csv(os.path.join(OUT_FOLDER, "statistics_pairwise.csv"), index=False)

    print("\n  Pairwise Mann-Whitney U with Holm correction and Cliff's delta:\n")
    print(pw.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\n  (a negative delta means column A obtained lower losses than column B)")

    # ---- box plot ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    data = [losses[a] for a in ALGORITHMS]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK_PRIMARY, linewidth=1.6),
                    whiskerprops=dict(color=BASELINE, linewidth=1.0),
                    capprops=dict(color=BASELINE, linewidth=1.0))
    for patch, alg in zip(bp["boxes"], ALGORITHMS):
        patch.set_facecolor(SERIES[alg])
        patch.set_alpha(0.22)
        patch.set_edgecolor(SERIES[alg])
        patch.set_linewidth(1.4)

    rng = np.random.default_rng(7)
    for i, alg in enumerate(ALGORITHMS, start=1):
        v = losses[alg]
        ax.scatter(i + rng.uniform(-0.11, 0.11, len(v)), v, s=16, zorder=3,
                   color=SERIES[alg], alpha=0.75,
                   edgecolors=SURFACE, linewidths=0.8)
        ax.annotate(f"med {np.median(v):.2f}", (i + 0.28, np.median(v)),
                    textcoords="offset points", xytext=(4, -3),
                    ha="left", fontsize=9, color=INK_SECONDARY)

    ax.set_yscale("log")
    ax.set_xticks(range(1, len(ALGORITHMS) + 1),
                  [DISPLAY_NAME[a] for a in ALGORITHMS], fontsize=11)
    ax.set_ylabel("Final cross-entropy loss  (log scale)", fontsize=11)
    ax.set_title(f"Distribution of the final loss over {len(data[0])} independent runs",
                 fontsize=12, color=INK_PRIMARY, pad=12)
    ax.grid(axis="x", visible=False)
    _finish(ax)
    fig.tight_layout()
    _save(fig, "final_loss_boxplot")
    plt.close(fig)

    # ---- convergence: median + interquartile band --------------------------
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for alg in ALGORITHMS:
        C = convergence_matrix(alg)
        it = np.arange(1, C.shape[1] + 1)
        med = np.median(C, axis=0)
        q1, q3 = np.percentile(C, 25, axis=0), np.percentile(C, 75, axis=0)
        ax.fill_between(it, q1, q3, color=SERIES[alg], alpha=0.16, linewidth=0)
        ax.plot(it, med, color=SERIES[alg], linewidth=2.0, label=DISPLAY_NAME[alg])

    ax.set_yscale("log")
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Cross-entropy loss  (log scale)", fontsize=11)
    ax.set_title("Convergence — median across runs, shaded interquartile range",
                 fontsize=12, color=INK_PRIMARY, pad=12)
    ax.legend(fontsize=10, labelcolor=INK_SECONDARY, ncol=4, loc="upper right")
    _finish(ax)
    fig.tight_layout()
    _save(fig, "convergence_median_iqr")
    plt.close(fig)

    return desc, pw


# --------------------------------------------------------------------------- #
#  MODE: LEAVE-ONE-OUT CROSS-VALIDATION                                       #
# --------------------------------------------------------------------------- #

class _MaskedObjective:
    """
    Drop-in replacement for the `functions` object held by every optimizer.

    The optimizers call self.Object_function.function_neural_network_TC(particles);
    swapping this object in restricts the objective to the training fold without
    touching a single line of the search code.
    """

    def __init__(self, Xn, y, scene_id, mask):
        self.Xn, self.y, self.scene_id, self.mask = Xn, y, scene_id, mask

    def function_neural_network_TC(self, particles):
        return hierarchical_loss(particles, self.Xn, self.y, self.scene_id, self.mask)


ALG_ENTRY = {
    "PSO":   (bio.PSO,   "PSO_Formation_Controller"),
    "MFO":   (bio.MFO,   "MFO_Formation_Controller"),
    "CPO":   (bio.CPO,   "CPO_Formation_Controller"),
    "MESSI": (bio.MESSI, "GOAT_Formation_Controller"),
}


def train_once(alg, objective, seed):
    """Run the untouched optimizer against a restricted objective."""
    np.random.seed(seed)
    cls, method = ALG_ENTRY[alg]
    opt = cls()
    opt.Object_function = objective
    weights, curve = getattr(opt, method)()
    return np.asarray(weights, dtype=float), float(curve[-1])


# --------------------------------------------------------------------------- #
#  MODE: EXECUTION TIME                                                       #
# --------------------------------------------------------------------------- #

class _CountingObjective:
    """
    Wraps the ORIGINAL objective and counts how many times it is evaluated.

    The original (scalar) implementation is used on purpose: the point is to time
    the algorithms exactly as they run inside Bioinspired_Algorithm.py, not against
    the faster vectorised mirror used elsewhere in this module.
    """

    def __init__(self):
        self.reference = bio.functions()
        self.calls = 0

    def function_neural_network_TC(self, particles):
        self.calls += 1
        return self.reference.function_neural_network_TC(particles)


def time_one_run(alg, seed):
    """
    One untouched training run, timed around the same call that
    Bioinspired_Algorithm.py times (perf_counter is used for better resolution).

    Return:
        seconds (float), objective evaluations (int), final loss (float)
    """
    np.random.seed(seed)
    cls, method = ALG_ENTRY[alg]
    counter = _CountingObjective()
    opt = cls()
    opt.Object_function = counter

    t0 = time.perf_counter()
    _, curve = getattr(opt, method)()
    elapsed = time.perf_counter() - t0

    return elapsed, counter.calls, float(curve[-1])


def mode_timing(reps=TIMING_REPS):
    """
    Measure the computational cost of each algorithm.

    Wall-clock time alone conflates the algorithm with the quality of its Python
    implementation, so the number of objective-function evaluations is reported
    alongside it: that count is implementation-independent and is what a reviewer
    can compare against other work.
    """
    print("\n" + "=" * 78)
    print(" EXECUTION TIME -- computational cost per training run")
    print("=" * 78)
    print(f"  {reps} independent runs x {len(ALGORITHMS)} algorithms = "
          f"{reps * len(ALGORITHMS)} trainings")
    print("  The original scalar objective is used, so these times are comparable")
    print("  with those printed by Bioinspired_Algorithm.py during training.\n")

    rows, times = [], {}
    for alg in ALGORITHMS:
        secs, evals, losses = [], [], []
        for r in range(reps):
            t, c, loss = time_one_run(alg, TIMING_SEED + r)
            secs.append(t)
            evals.append(c)
            losses.append(loss)
            rows.append({"algorithm": DISPLAY_NAME[alg], "run": r,
                         "seconds": t, "evaluations": c, "final_loss": loss,
                         "us_per_evaluation": 1e6 * t / c if c else np.nan})
        times[alg] = np.asarray(secs)
        ev = np.asarray(evals, dtype=float)
        print(f"    {DISPLAY_NAME[alg]:<6} {np.mean(secs):6.2f} s  "
              f"+/- {np.std(secs, ddof=1):4.2f}   "
              f"| {ev.mean():8.0f} evaluations "
              f"| {1e6 * np.mean(secs) / ev.mean():5.1f} us/eval")

    os.makedirs(OUT_FOLDER, exist_ok=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(os.path.join(OUT_FOLDER, "timing_runs.csv"), index=False)

    summary = (detail.groupby("algorithm")
               .agg(runs=("seconds", "size"),
                    mean_s=("seconds", "mean"), std_s=("seconds", "std"),
                    median_s=("seconds", "median"),
                    min_s=("seconds", "min"), max_s=("seconds", "max"),
                    evaluations=("evaluations", "mean"),
                    us_per_eval=("us_per_evaluation", "mean"))
               .sort_values("median_s"))
    summary.to_csv(os.path.join(OUT_FOLDER, "timing_summary.csv"))

    print("\n  Cost per training run (ranked by median time):\n")
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    # ---- is the difference in time significant? ---------------------------
    h, p_kw = stats.kruskal(*[times[a] for a in ALGORITHMS])
    print(f"\n  Kruskal-Wallis on run times: H = {h:.4f}, p = {p_kw:.4g}")

    recs, raw_p = [], []
    for a, b in itertools.combinations(ALGORITHMS, 2):
        u, p = stats.mannwhitneyu(times[a], times[b], alternative="two-sided")
        d, mag = cliffs_delta(times[a], times[b])
        raw_p.append(p)
        recs.append({"A": DISPLAY_NAME[a], "B": DISPLAY_NAME[b], "p_raw": p,
                     "cliffs_delta": d, "magnitude": mag,
                     "faster": DISPLAY_NAME[a] if d < 0 else DISPLAY_NAME[b]})
    for r, pa in zip(recs, holm_correction(np.asarray(raw_p))):
        r["p_holm"] = pa
        r["significant_005"] = bool(pa < 0.05)

    pw = pd.DataFrame(recs)[["A", "B", "p_raw", "p_holm", "significant_005",
                             "cliffs_delta", "magnitude", "faster"]]
    pw.to_csv(os.path.join(OUT_FOLDER, "timing_pairwise.csv"), index=False)
    print("\n  Pairwise comparison of run times (Mann-Whitney U, Holm):\n")
    print(pw.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # ---- figure ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    data = [times[a] for a in ALGORITHMS]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK_PRIMARY, linewidth=1.6),
                    whiskerprops=dict(color=BASELINE, linewidth=1.0),
                    capprops=dict(color=BASELINE, linewidth=1.0))
    for patch, alg in zip(bp["boxes"], ALGORITHMS):
        patch.set_facecolor(SERIES[alg])
        patch.set_alpha(0.22)
        patch.set_edgecolor(SERIES[alg])
        patch.set_linewidth(1.4)

    rng = np.random.default_rng(11)
    for i, alg in enumerate(ALGORITHMS, start=1):
        v = times[alg]
        ax.scatter(i + rng.uniform(-0.11, 0.11, len(v)), v, s=16, zorder=3,
                   color=SERIES[alg], alpha=0.75,
                   edgecolors=SURFACE, linewidths=0.8)
        ax.annotate(f"med {np.median(v):.2f} s", (i + 0.30, np.median(v)),
                    ha="left", va="center", fontsize=9, color=INK_SECONDARY)

    ax.set_xticks(range(1, len(ALGORITHMS) + 1),
                  [DISPLAY_NAME[a] for a in ALGORITHMS], fontsize=11)
    ax.set_ylabel("Time per training run (s)", fontsize=11)
    ax.set_title(f"Computational cost over {reps} independent runs",
                 fontsize=12, color=INK_PRIMARY, pad=12)
    ax.grid(axis="x", visible=False)
    _finish(ax)
    fig.tight_layout()
    _save(fig, "execution_time_boxplot")
    plt.close(fig)

    return summary, pw


### Leave-one-out made sense with ten samples. With several hundred it would
### mean one retraining per sample and per restart, and it is no longer needed:
### there are now two held-out sets, prueba_inspeccion and prueba_pasillos, which
### give an out-of-sample estimate without retraining anything.

LOOCV_MAX_MUESTRAS = 50


def mode_loocv(Xn, y, scene_id, raw, reps=LOOCV_REPS):
    n = len(y)

    if n > LOOCV_MAX_MUESTRAS:
        print("\n" + "=" * 78)
        print(" LEAVE-ONE-OUT: omitido")
        print("=" * 78)
        print(f"  El conjunto tiene {n} muestras, lo que exigiria "
              f"{n * reps * len(ALGORITHMS)} entrenamientos.")
        print("  Con datos suficientes la estimacion fuera de muestra sale de los")
        print("  conjuntos reservados. Usa:")
        print("      python evaluar_selector.py --algoritmo PSO")
        print("  que evalua sobre prueba_inspeccion y prueba_pasillos.\n")
        return

    print("\n" + "=" * 78)
    print(" LEAVE-ONE-OUT CROSS-VALIDATION -- out-of-sample confusion matrix")
    print("=" * 78)
    print(f"  {n} folds x {reps} restarts x {len(ALGORITHMS)} algorithms = "
          f"{n * reps * len(ALGORITHMS)} trainings")
    print(f"  Every fold trains on {n - 1} samples and predicts the held-out one.")
    print("  The best restart of each fold (lowest training loss) makes the prediction,")
    print("  mirroring the 'best experiment' rule used during the original training.\n")

    blocks, per_sample_rows, timings = {}, [], {}

    for alg in ALGORITHMS:
        t0 = time.time()
        preds = np.empty(n, dtype=int)
        confid = np.empty(n, dtype=float)

        for fold in range(n):
            mask = np.ones(n, dtype=bool)
            mask[fold] = False
            objective = _MaskedObjective(Xn, y, scene_id, mask)

            best_w, best_loss = None, np.inf
            for r in range(reps):
                w, loss = train_once(alg, objective, LOOCV_SEED + 1000 * fold + r)
                if loss < best_loss:
                    best_w, best_loss = w, loss

            probs = forward(best_w, Xn[fold:fold + 1])[0]
            preds[fold] = int(np.argmax(probs))
            confid[fold] = float(probs[preds[fold]])

            per_sample_rows.append({
                "algorithm": DISPLAY_NAME[alg], "fold": fold,
                "scenario": int(scene_id[fold]), "area": raw[fold, 0],
                "x_max": raw[fold, 1], "y_max": raw[fold, 2],
                "true": CLASS_NAMES[y[fold]], "predicted": CLASS_NAMES[preds[fold]],
                "correct": bool(preds[fold] == y[fold]),
                "confidence": confid[fold], "train_loss": best_loss,
            })
            print(f"    {DISPLAY_NAME[alg]:<6} fold {fold + 1:>2}/{n}  "
                  f"true={CLASS_NAMES[y[fold]]:<7} pred={CLASS_NAMES[preds[fold]]:<7}"
                  f"{'  OK' if preds[fold] == y[fold] else '  MISS'}"
                  f"   p={confid[fold]:.2f}")

        timings[alg] = time.time() - t0
        m = metric_block(y, preds)
        blocks[alg] = m
        print_metric_block(f"{DISPLAY_NAME[alg]} — LOOCV "
                           f"({timings[alg]:.1f} s)", m)

    os.makedirs(OUT_FOLDER, exist_ok=True)
    detail = pd.DataFrame(per_sample_rows)
    detail.to_csv(os.path.join(OUT_FOLDER, "predictions_loocv.csv"), index=False)

    summary = pd.DataFrame([{
        "algorithm": DISPLAY_NAME[a], "accuracy": blocks[a]["accuracy"],
        "macro_f1": blocks[a]["macro_f1"], "weighted_f1": blocks[a]["weighted_f1"],
        "kappa": blocks[a]["kappa"], "mcc": blocks[a]["mcc"],
        "loocv_seconds": timings[a],
    } for a in ALGORITHMS]).sort_values("macro_f1", ascending=False)
    summary.to_csv(os.path.join(OUT_FOLDER, "metrics_loocv.csv"), index=False)

    print("\n  LOOCV summary (ranked by macro-F1):\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    plot_confusion_grid(blocks, "confusion_matrices_loocv",
                        "Formation selector — LOOCV out-of-sample confusion matrix")

    with open(os.path.join(OUT_FOLDER, "loocv_config.json"), "w") as fh:
        json.dump({"folds": n, "restarts_per_fold": reps, "seed": LOOCV_SEED,
                   "algorithms": ALGORITHMS, "class_names": CLASS_NAMES}, fh, indent=2)

    return blocks


# --------------------------------------------------------------------------- #
#  ENTRY POINT                                                                #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":

    _apply_style()
    Xn, y, scene_id, raw = load_dataset()

    print("=" * 78)
    print(" FORMATION SELECTOR -- EVALUATION SUITE")
    print("=" * 78)
    print(f"  samples {len(y)} | classes {CLASS_NAMES} | "
          f"distribution {np.bincount(y, minlength=3).tolist()}")
    verify_against_original(Xn, y, scene_id)

    if SELECT_MODE in ("confusion", "all"):
        mode_confusion(Xn, y, scene_id, raw)

    if SELECT_MODE in ("stats", "all"):
        mode_stats()

    if SELECT_MODE in ("timing", "all"):
        mode_timing()

    if SELECT_MODE in ("loocv", "all"):
        mode_loocv(Xn, y, scene_id, raw)

    print("\n" + "=" * 78)
    print(f" Done. Figures and tables written to '{OUT_FOLDER}'.")
    print("=" * 78)
