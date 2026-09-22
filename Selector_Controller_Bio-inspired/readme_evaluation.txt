Evaluation_Formation_Selector.py
================================

Companion module for Bioinspired_Algorithm.py. It does not modify or re-implement
the optimizers: it imports the PSO / MFO / CPO / MESSI classes and reuses them, so
every number reported here comes from exactly the same search procedure used for
training. A startup self-test compares the vectorised objective against
functions.function_neural_network_TC over 200 random weight vectors and aborts if
they disagree by more than 1e-9.

Requirements: numpy, pandas, matplotlib, scipy, scikit-learn.

HOW TO RUN
----------
Edit SELECT_MODE at the top of the file, then run it from this folder:

    SELECT_MODE = "confusion"   confusion matrix + per-class metrics, from the best
                                weight vector already stored in the training CSVs.
                                Seconds. Resubstitution (train == test).

    SELECT_MODE = "stats"       comparative statistics over the 32 independent runs
                                already stored in the training CSVs. Seconds.

    SELECT_MODE = "loocv"       Leave-One-Out Cross-Validation. RETRAINS the network:
                                10 folds x LOOCV_REPS restarts x 4 algorithms.
                                About 23 minutes with LOOCV_REPS = 10.

    SELECT_MODE = "all"         the three above, in order.

Everything is written to the folder results_evaluation_selector_controller.

Prerequisite: the training CSVs must already exist in
results_bio_inspired_selector_controller. Generate them with Bioinspired_Algorithm.py
in mode 0, once per algorithm.

WHY LOOCV AND NOT A 70/30 SPLIT
-------------------------------
The dataset has 10 samples distributed 6 / 2 / 2 over the three formations
(n-gone, Line_x, Line_y). A 70/30 hold-out split is not defensible on it:

  - The test fold would hold 3 samples, so each one is worth 33 accuracy points.
    A 3/3 result carries a 95 % Wilson interval of roughly [44 %, 100 %].
  - Line_x and Line_y have exactly 2 samples each. A stratified 30 % share of a
    2-sample class is 0.6 samples, i.e. one or none. With a single test sample the
    recall of that class can only be 0 % or 100 % -- the per-class numbers the
    confusion matrix exists to show become coin flips.
  - The training fold would be left with one single exemplar of two of the three
    classes.
  - The result would depend entirely on the random seed of the partition.

Stratified k-fold does not rescue it either: a class with 2 members cannot be split
across more than 2 stratified folds, so k = 2 (a 50/50 split) is the ceiling, which
trains on even less data than the hold-out.

LOOCV avoids all of this. Each of the 10 folds trains on 9 samples -- 90 %, more
training data than a 70/30 split would leave -- and predicts the one sample held
out. Every sample is therefore predicted exactly once while unseen, and the 10
predictions assemble into a complete 3x3 out-of-sample confusion matrix. The
partition is deterministic, so there is no seed to cherry-pick. This is the
standard recommendation for N < 30.

Within each fold the module runs LOOCV_REPS independent restarts and lets the one
with the lowest TRAINING loss make the prediction. That mirrors the "best
experiment" rule already used in Bioinspired_Algorithm.py, and the held-out sample
never influences which restart is chosen.

KNOWN CAVEAT -- DUPLICATED SAMPLE
---------------------------------
Scenario 0 sample 0 and scenario 2 sample 0 are the same input pattern
(area = 12, x_max = 6, y_max = 2) with the same label (n-gone). There are thus 9
distinct patterns, not 10. When either of the two is held out its twin remains in
the training fold, so those two predictions are optimistically biased. Both belong
to the majority class, so the effect on macro-F1 is small, but it should be stated
in the manuscript -- or the pair deduplicated before the LOOCV run.

OUTPUT FILES
------------
  confusion_matrices_resubstitution.png / .pdf   training-set confusion matrices
  confusion_matrices_loocv.png / .pdf            out-of-sample confusion matrices
  final_loss_boxplot.png / .pdf                  loss distribution over the runs
  convergence_median_iqr.png / .pdf              median convergence + IQR band

  metrics_resubstitution.csv      per-class precision / recall / F1 + accuracy,
                                  macro-F1, Cohen's kappa, MCC
  predictions_resubstitution.csv  per-sample prediction of every algorithm
  metrics_loocv.csv               same metrics, out-of-sample, plus runtime
  predictions_loocv.csv           per-fold prediction, confidence, training loss
  statistics_descriptive.csv      best / worst / mean / std / median / IQR per run
  statistics_pairwise.csv         Mann-Whitney U, Holm-adjusted p, Cliff's delta
  loocv_config.json               folds, restarts and seed, for reproducibility

STATISTICAL PROTOCOL
--------------------
The 32 runs per algorithm are independent restarts on a single problem, so the
tests are unpaired. Shapiro-Wilk is reported first and rejects normality for PSO
and CPO, which is what justifies the non-parametric route. Kruskal-Wallis is the
omnibus test; pairwise Mann-Whitney U follows, with Holm-Bonferroni correction over
the 6 comparisons. Cliff's delta reports the effect size, with the usual
negligible / small / medium / large thresholds (0.147 / 0.33 / 0.474), because a
significant p-value on 32 runs says nothing about how large the difference is.

A NOTE ON THE AXIS LABEL
------------------------
Mode 2 of Bioinspired_Algorithm.py labels the convergence axis "MSE". The objective
in functions.function_neural_network_TC is the categorical cross-entropy of a
softmax output, not a mean squared error. This module labels it "cross-entropy
loss"; the manuscript should use that name as well.

Author:
    Mario Andres Pastrana Triana (mario.pastrana@ieee.org)
    EVA/MARIA PROJECT - University of Brasilia-(FGA)
