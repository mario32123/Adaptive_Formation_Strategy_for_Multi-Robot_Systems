# Settings of the PSO that trains the Formation Selector

This folder holds the study of how the settings of the particle swarm optimization (PSO)
influence the training of the Formation Selector. It answers the first comment of reviewer 1
in the IEEE Access review, which asked how the number of particles, the number of iterations
and the inertia weight affect the accuracy and the convergence of the selector.

| File | Content |
| --- | --- |
| [pso_settings_study.py](pso_settings_study.py) | Trains the 11 settings, 32 runs each, scores every network and draws the figures |
| [pso_settings_runs.csv](pso_settings_runs.csv) | One row per setting and run, with its 17 weights and biases |
| [pso_settings_summary.csv](pso_settings_summary.csv) | One row per setting |
| [pso_settings_curves.npz](pso_settings_curves.npz) | Best loss of every iteration, one array of 32 runs per setting |
| [pso_settings_convergence.pdf](pso_settings_convergence.pdf) | Median convergence curve and quartile band of each setting |
| [pso_settings_test_accuracy.pdf](pso_settings_test_accuracy.pdf) | Accuracy on the test set of the 32 runs of each setting |

The figures are vector PDFs, and the PNG files are previews of them.

## The settings

Each setting was trained 32 times with the seeds of the published training, 1000 plus the
index of the run, on the training set of the article. The setting `deployed` is the one used
for the network of the article, and each of the others changes one thing from it.

| Setting | Particles | Iterations | Inertia weight | c1 = c2 | vMax | Update |
| --- | --- | --- | --- | --- | --- | --- |
| deployed | 20 | 1000 | 0.9 to 0.1 | 2.05 | 0.01 | deployed |
| particles_10 | 10 | 1000 | 0.9 to 0.1 | 2.05 | 0.01 | deployed |
| particles_40 | 40 | 1000 | 0.9 to 0.1 | 2.05 | 0.01 | deployed |
| iterations_250 | 20 | 250 | 0.9 to 0.1 | 2.05 | 0.01 | deployed |
| iterations_500 | 20 | 500 | 0.9 to 0.1 | 2.05 | 0.01 | deployed |
| iterations_2000 | 20 | 2000 | 0.9 to 0.1 | 2.05 | 0.01 | deployed |
| inertia_0.9_0.4 | 20 | 1000 | 0.9 to 0.4 | 2.05 | 0.01 | deployed |
| inertia_0.7298 | 20 | 1000 | 0.7298 | 2.05 | 0.01 | deployed |
| inertia_0 | 20 | 1000 | 0 | 2.05 | 0.01 | deployed |
| textbook_0.9_0.1 | 20 | 1000 | 0.9 to 0.1 | 2.05 | 40 | textbook |
| constriction | 20 | 1000 | 0.7298 | 1.49618 | 40 | textbook |

The search space of every weight is [-40, 40]. Two implementations of the update are
compared.

- **deployed** is a literal copy of the loop of `PSO.PSO_Formation_Controller` in
  [../Bioinspired_Algorithm.py](../Bioinspired_Algorithm.py). The velocity is limited to
  vMax = 0.01 after the position is updated, so the limit applies to the velocity carried to
  the next iteration and not to the current step. A particle that leaves the search space is
  placed again at a random position inside it.
- **textbook** limits the velocity before the position is updated, with vMax equal to the
  bound of the search space, and a particle that leaves the search space is placed on the
  bound with zero velocity.

## The sets

Every network is scored on three sets.

| Set | Samples | Content |
| --- | --- | --- |
| training | 618 | `../selector_data/entrenamiento.csv` |
| test_scenarios | 582 | `../selector_data/prueba_inspeccion.csv`, the three test scenarios of the article |
| test | 25,411 | The test set of the article, which joins the three test scenarios with the 50 random and the 43 designed layouts of [../generalization_test](../generalization_test) |

## How to run it

```bash
python pso_settings_study.py                    # all settings, 6 processes
python pso_settings_study.py --processes 4
python pso_settings_study.py --figures-only     # redraw the figures from the saved results
```

The 352 runs take about five minutes with six processes on a notebook CPU. The script checks
that the 32 runs of the setting `deployed` reproduce the losses of
[../results_bio_inspired_selector_controller/Formation_Selector_PSO.csv](../results_bio_inspired_selector_controller/Formation_Selector_PSO.csv),
and stops with an error if they do not.

## Results

The final loss is the cross-entropy of the best particle after the last iteration. The
accuracy is the share of samples of the test set classified as the geometric rule labels
them, first as the median of the 32 runs and then for the run with the lowest final loss,
which is the one that would be deployed.

| Setting | Evaluations | Median final loss (IQR) | Lowest final loss | Median accuracy on the test set | Accuracy of the lowest-loss run |
| --- | --- | --- | --- | --- | --- |
| deployed | 20,000 | 0.253 (0.149 to 0.337) | 0.054 | 0.922 | 0.961 |
| particles_10 | 10,000 | 0.325 (0.243 to 0.433) | 0.066 | 0.896 | 0.978 |
| particles_40 | 40,000 | 0.177 (0.076 to 0.282) | 0.034 | 0.965 | 0.986 |
| iterations_250 | 5,000 | 0.427 (0.334 to 0.535) | 0.175 | 0.895 | 0.972 |
| iterations_500 | 10,000 | 0.457 (0.348 to 0.499) | 0.209 | 0.842 | 0.892 |
| iterations_2000 | 40,000 | 0.163 (0.110 to 0.215) | 0.038 | 0.959 | 0.977 |
| inertia_0.9_0.4 | 20,000 | 0.292 (0.137 to 0.324) | 0.057 | 0.936 | 0.977 |
| inertia_0.7298 | 20,000 | 0.246 (0.146 to 0.339) | 0.057 | 0.921 | 0.975 |
| inertia_0 | 20,000 | 0.258 (0.164 to 0.395) | 0.054 | 0.919 | 0.977 |
| textbook_0.9_0.1 | 20,000 | 0.372 (0.150 to 0.435) | 0.001 | 0.954 | 0.977 |
| constriction | 20,000 | 0.331 (0.009 to 0.461) | 0.001 | 0.946 | 0.965 |

The inertia weight has no measurable effect, with median final losses between 0.246 and
0.292. The search budget does matter. With 250 or 500 iterations the median accuracy on the
test set falls from 0.922 to 0.895 and 0.842, and with 40,000 evaluations, from 40 particles
or 2000 iterations, it rises to 0.965 and 0.959. A larger budget would therefore give a better
median run, although the deployed network, the one with the lowest loss of its 32 runs, already
reaches 0.961.

![Convergence of each setting](pso_settings_convergence.png)

![Accuracy on the test set](pso_settings_test_accuracy.png)

## Columns of the CSV files

`pso_settings_runs.csv` has one row per setting and run.

| Column | Meaning |
| --- | --- |
| setting, run, seed | Name of the setting, index of the run and its random seed |
| particles, iterations, evaluations | Size of the swarm, number of iterations and their product |
| w_initial, w_final | Inertia weight at the first and the last iteration, with a linear change between them |
| c, v_max, implementation | Acceleration coefficients, velocity limit and update, as described above |
| final_loss | Cross-entropy of the best particle after the last iteration |
| time_s | Duration of the run, in seconds |
| iteration_within_5pct | First iteration at which the best loss is within 5 % of the final loss |
| accuracy_training, kappa_training | Accuracy and Cohen's kappa on the training set |
| accuracy_test_scenarios, kappa_test_scenarios | Accuracy and Cohen's kappa on the three test scenarios |
| accuracy_test, kappa_test | Accuracy and Cohen's kappa on the test set of the article |
| weights | The 17 weights and biases of the best particle, in the order of [../deployed_networks](../deployed_networks) |

`pso_settings_summary.csv` gives, for each setting, the median, quartiles, minimum and maximum
of the final loss, the number of runs whose final loss is below ln 3, the loss of a network
that gives equal probabilities to the three formations, and, for each set, the median,
quartiles and minimum of the accuracy together with the accuracy and Cohen's kappa of the run
with the lowest final loss (`best_run`).
