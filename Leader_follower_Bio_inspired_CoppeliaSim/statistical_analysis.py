"""
@file statistical_analysis.py
@brief Compares the ablation variants with tests that suit the sample size.

Why these tests
---------------
The unit of independence is the RUN, not the control step: samples inside one run
share a trajectory, so pooling them would inflate n and manufacture significance.
With five runs per variant that leaves n = 5, which rules out anything that leans
on normality. So differences are tested with Mann-Whitney U and reported with the
Cliff delta, an effect size that does not assume a distribution either.

Two kinds of claim, two kinds of test
-------------------------------------
"V1 beats V0" is a claim of DIFFERENCE: Mann-Whitney answers it.

"V2 costs nothing in formation quality against V1" is a claim of EQUIVALENCE, and a
non-significant difference test does NOT establish it: failing to find a difference
is not evidence of absence, especially at n = 5. Equivalence needs its own margin,
stated in advance, and a confidence interval that fits inside it. That is what
MARGIN_EQUIVALENCE_M is for, and the interval is bootstrapped because five points
do not justify a parametric one.

Usage:
    python statistical_analysis.py            every run found
    python statistical_analysis.py --stages 4     only whole-map runs

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
"""

import csv
import glob
import os
import re
import sys

import numpy as np
from scipy import stats


FOLDER = "results_bio_inspired_swarm_robots"
TOLERANCE = 0.20

### Largest formation-error difference that would still count as "no cost", in
### metres. 0.05 m is one sixth of the 0.30 m nominal spacing: below that the
### formation is not meaningfully worse. Stated here, before seeing the results.

MARGIN_EQUIVALENCE_M = 0.05

RESAMPLES = 10000
SEED = 20260910


def base_variant(name):
    """Variant name without its repetition tag."""

    return re.sub(r"-rep\d+", "", name)


def load(path):
    """One run: mean formation error, cohesion, and minimum clearance."""

    errors = []
    inside = 0

    with open(path, newline='') as fh:
        for row in csv.DictReader(fh):
            errors.append(float(row["error"]))
            if float(row["error_relativo"]) <= TOLERANCE:
                inside += 1

    if not errors:
        return None

    root, extension = os.path.splitext(path)
    path_clearance = f"{root}_holgura{extension}"

    clearances = []

    if os.path.exists(path_clearance):
        with open(path_clearance, newline='') as fh:
            for row in csv.DictReader(fh):
                raw = row["holgura_min"]
                if raw not in ("", "None"):
                    clearances.append(float(raw))

    return {
        "error": sum(errors) / len(errors),
        "cohesion": 100.0 * inside / len(errors),
        "holgura": min(clearances) if clearances else None,
    }


def delta_of_cliff(a, b):
    """Non-parametric effect size in [-1, 1], and its usual verbal label."""

    larger = sum(1 for x in a for y in b if x > y)
    smaller = sum(1 for x in a for y in b if x < y)

    delta = (larger - smaller) / float(len(a) * len(b))

    magnitude = abs(delta)

    if magnitude < 0.147:
        label = "despreciable"
    elif magnitude < 0.33:
        label = "pequeno"
    elif magnitude < 0.474:
        label = "mediano"
    else:
        label = "grande"

    return delta, label


def interval_bootstrap(a, b, confidence=0.95):
    """Percentile bootstrap interval for mean(a) - mean(b)."""

    generator = np.random.default_rng(SEED)

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    differences = np.empty(RESAMPLES)

    for i in range(RESAMPLES):
        sample_a = generator.choice(a, size=a.size, replace=True)
        sample_b = generator.choice(b, size=b.size, replace=True)
        differences[i] = sample_a.mean() - sample_b.mean()

    alpha = (1.0 - confidence) / 2.0

    return (float(np.quantile(differences, alpha)),
            float(np.quantile(differences, 1.0 - alpha)))


def compare(name_a, data_a, name_b, data_b, field, unit,
             equivalence=None):
    """Prints one pairwise comparison on a single metric."""

    a = [d[field] for d in data_a if d[field] is not None]
    b = [d[field] for d in data_b if d[field] is not None]

    if len(a) < 2 or len(b) < 2:
        print(f"  {field:<9} datos insuficientes ({len(a)} vs {len(b)})")
        print()
        return

    ### Mann-Whitney is undefined when both samples are the same constant ###

    if len(set(a)) == 1 and len(set(b)) == 1 and a[0] == b[0]:
        print(f"  {field:<9} ambas muestras son constantes e iguales")
        print()
        return

    statistical, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    delta, label = delta_of_cliff(a, b)
    low, height = interval_bootstrap(a, b)

    print(f"  {field:<9} A {np.mean(a):.4f} +- {np.std(a, ddof=1):.4f} | "
          f"B {np.mean(b):.4f} +- {np.std(b, ddof=1):.4f} {unit}")
    print(f"  {'':<9} Mann-Whitney U={statistical:.1f}  p={p:.4f}   "
          f"delta de Cliff={delta:+.2f} ({label})")
    print(f"  {'':<9} 95% CI of the A-B difference: "
          f"[{low:+.4f}, {height:+.4f}] {unit}")

    if equivalence is not None:

        ### Equivalence holds only when the WHOLE interval fits in the margin ###

        fits = (low > -equivalence) and (height < equivalence)

        if fits:
            print(f"  {'':<9} EQUIVALENTES inside de +-{equivalence} {unit}: "
                  f"el intervalo cabe en el margen")
        else:
            print(f"  {'':<9} NO se puede afirmar equivalence a "
                  f"+-{equivalence} {unit}: el intervalo se sale del margen")

            if p > 0.05:
                print(f"  {'':<9} (p={p:.3f} NO demuestra que sean iguales, "
                      f"solo que no se hallo diferencia)")

    print()


if __name__ == "__main__":

    stages = None

    if "--stages" in sys.argv:
        stages = sys.argv[sys.argv.index("--stages") + 1]

    pattern = os.path.join(FOLDER, "formation_metrics_*.csv")
    paths = [r for r in sorted(glob.glob(pattern)) if "_holgura" not in r]

    if stages:

        ### The tag of an unfinished run is "-et4parcial3", which CONTAINS "-et4",
        ### so a substring test silently mixes three-stage and four-stage runs and
        ### averages experiments that are not the same. The boundary is required.

        mark = f"-et{stages}-"
        paths = [r for r in paths if mark in os.path.basename(r)]

    groups = {}

    for path in paths:

        name = os.path.basename(path)
        name = name.replace("formation_metrics_", "").replace(".csv", "")

        data = load(path)

        if data:
            groups.setdefault(base_variant(name), []).append(data)

    if not groups:
        print(f"No hay resultados en {FOLDER}"
              + (f" con -et{stages}" if stages else ""))
        raise SystemExit(1)

    print("STATISTICAL ANALYSIS OF THE ABLATION")
    print("unit of independence, the whole run")

    if stages:
        print(f"filtrado a corridas de {stages} etapas")

    print()

    for name in sorted(groups):
        print(f"  {name}: {len(groups[name])} corridas")

    print()

    enough = {k: v for k, v in groups.items() if len(v) >= 2}

    if len(enough) < 2:
        print("At least two variants with two runs each are needed.")
        print("Lanzar: python run_ablation.py 5 --map V0 V1 V2")
        raise SystemExit(0)

    names = sorted(enough)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            a, b = names[i], names[j]

            print("=" * 78)
            print(f"A = {a}")
            print(f"B = {b}")
            print("=" * 78)

            compare(a, enough[a], b, enough[b],
                     "error", "m", equivalence=MARGIN_EQUIVALENCE_M)
            compare(a, enough[a], b, enough[b], "cohesion", "%")
            compare(a, enough[a], b, enough[b], "holgura", "m")
