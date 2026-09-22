"""
@file analisis_estadistico.py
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
MARGEN_EQUIVALENCIA_M is for, and the interval is bootstrapped because five points
do not justify a parametric one.

Usage:
    python analisis_estadistico.py            every run found
    python analisis_estadistico.py --et 4     only whole-map runs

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


CARPETA = "results_bio_inspired_swarm_robots"
TOLERANCIA = 0.20

### Largest formation-error difference that would still count as "no cost", in
### metres. 0.05 m is one sixth of the 0.30 m nominal spacing: below that the
### formation is not meaningfully worse. Stated here, before seeing the results.

MARGEN_EQUIVALENCIA_M = 0.05

REMUESTREOS = 10000
SEMILLA = 20260910


def base_variante(nombre):
    """Variant name without its repetition tag."""

    return re.sub(r"-rep\d+", "", nombre)


def cargar(ruta):
    """One run: mean formation error, cohesion, and minimum clearance."""

    errores = []
    dentro = 0

    with open(ruta, newline='') as fh:
        for fila in csv.DictReader(fh):
            errores.append(float(fila["error"]))
            if float(fila["error_relativo"]) <= TOLERANCIA:
                dentro += 1

    if not errores:
        return None

    raiz, extension = os.path.splitext(ruta)
    ruta_holgura = f"{raiz}_holgura{extension}"

    holguras = []

    if os.path.exists(ruta_holgura):
        with open(ruta_holgura, newline='') as fh:
            for fila in csv.DictReader(fh):
                bruto = fila["holgura_min"]
                if bruto not in ("", "None"):
                    holguras.append(float(bruto))

    return {
        "error": sum(errores) / len(errores),
        "cohesion": 100.0 * dentro / len(errores),
        "holgura": min(holguras) if holguras else None,
    }


def delta_de_cliff(a, b):
    """Non-parametric effect size in [-1, 1], and its usual verbal label."""

    mayor = sum(1 for x in a for y in b if x > y)
    menor = sum(1 for x in a for y in b if x < y)

    delta = (mayor - menor) / float(len(a) * len(b))

    magnitud = abs(delta)

    if magnitud < 0.147:
        etiqueta = "despreciable"
    elif magnitud < 0.33:
        etiqueta = "pequeno"
    elif magnitud < 0.474:
        etiqueta = "mediano"
    else:
        etiqueta = "grande"

    return delta, etiqueta


def intervalo_bootstrap(a, b, confianza=0.95):
    """Percentile bootstrap interval for mean(a) - mean(b)."""

    generador = np.random.default_rng(SEMILLA)

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    diferencias = np.empty(REMUESTREOS)

    for i in range(REMUESTREOS):
        muestra_a = generador.choice(a, size=a.size, replace=True)
        muestra_b = generador.choice(b, size=b.size, replace=True)
        diferencias[i] = muestra_a.mean() - muestra_b.mean()

    alfa = (1.0 - confianza) / 2.0

    return (float(np.quantile(diferencias, alfa)),
            float(np.quantile(diferencias, 1.0 - alfa)))


def comparar(nombre_a, datos_a, nombre_b, datos_b, campo, unidad,
             equivalencia=None):
    """Prints one pairwise comparison on a single metric."""

    a = [d[campo] for d in datos_a if d[campo] is not None]
    b = [d[campo] for d in datos_b if d[campo] is not None]

    if len(a) < 2 or len(b) < 2:
        print(f"  {campo:<9} datos insuficientes ({len(a)} vs {len(b)})")
        print()
        return

    ### Mann-Whitney is undefined when both samples are the same constant ###

    if len(set(a)) == 1 and len(set(b)) == 1 and a[0] == b[0]:
        print(f"  {campo:<9} ambas muestras son constantes e iguales")
        print()
        return

    estadistico, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    delta, etiqueta = delta_de_cliff(a, b)
    bajo, alto = intervalo_bootstrap(a, b)

    print(f"  {campo:<9} A {np.mean(a):.4f} +- {np.std(a, ddof=1):.4f} | "
          f"B {np.mean(b):.4f} +- {np.std(b, ddof=1):.4f} {unidad}")
    print(f"  {'':<9} Mann-Whitney U={estadistico:.1f}  p={p:.4f}   "
          f"delta de Cliff={delta:+.2f} ({etiqueta})")
    print(f"  {'':<9} IC95% de la diferencia A-B: "
          f"[{bajo:+.4f}, {alto:+.4f}] {unidad}")

    if equivalencia is not None:

        ### Equivalence holds only when the WHOLE interval fits in the margin ###

        cabe = (bajo > -equivalencia) and (alto < equivalencia)

        if cabe:
            print(f"  {'':<9} EQUIVALENTES dentro de +-{equivalencia} {unidad}: "
                  f"el intervalo cabe en el margen")
        else:
            print(f"  {'':<9} NO se puede afirmar equivalencia a "
                  f"+-{equivalencia} {unidad}: el intervalo se sale del margen")

            if p > 0.05:
                print(f"  {'':<9} (p={p:.3f} NO demuestra que sean iguales, "
                      f"solo que no se hallo diferencia)")

    print()


if __name__ == "__main__":

    etapas = None

    if "--et" in sys.argv:
        etapas = sys.argv[sys.argv.index("--et") + 1]

    patron = os.path.join(CARPETA, "formation_metrics_*.csv")
    rutas = [r for r in sorted(glob.glob(patron)) if "_holgura" not in r]

    if etapas:

        ### The tag of an unfinished run is "-et4parcial3", which CONTAINS "-et4",
        ### so a substring test silently mixes three-stage and four-stage runs and
        ### averages experiments that are not the same. The boundary is required.

        marca = f"-et{etapas}-"
        rutas = [r for r in rutas if marca in os.path.basename(r)]

    grupos = {}

    for ruta in rutas:

        nombre = os.path.basename(ruta)
        nombre = nombre.replace("formation_metrics_", "").replace(".csv", "")

        datos = cargar(ruta)

        if datos:
            grupos.setdefault(base_variante(nombre), []).append(datos)

    if not grupos:
        print(f"No hay resultados en {CARPETA}"
              + (f" con -et{etapas}" if etapas else ""))
        raise SystemExit(1)

    print("ANALISIS ESTADISTICO DE LA ABLACION")
    print("unidad de independencia: la corrida completa")

    if etapas:
        print(f"filtrado a corridas de {etapas} etapas")

    print()

    for nombre in sorted(grupos):
        print(f"  {nombre}: {len(grupos[nombre])} corridas")

    print()

    suficientes = {k: v for k, v in grupos.items() if len(v) >= 2}

    if len(suficientes) < 2:
        print("Hacen falta al menos dos variantes con dos corridas cada una.")
        print("Lanzar: python correr_ablacion.py 5 --mapa V0 V1 V2")
        raise SystemExit(0)

    nombres = sorted(suficientes)

    for i in range(len(nombres)):
        for j in range(i + 1, len(nombres)):

            a, b = nombres[i], nombres[j]

            print("=" * 78)
            print(f"A = {a}")
            print(f"B = {b}")
            print("=" * 78)

            comparar(a, suficientes[a], b, suficientes[b],
                     "error", "m", equivalencia=MARGEN_EQUIVALENCIA_M)
            comparar(a, suficientes[a], b, suficientes[b], "cohesion", "%")
            comparar(a, suficientes[a], b, suficientes[b], "holgura", "m")
