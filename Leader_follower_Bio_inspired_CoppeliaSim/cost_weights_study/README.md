# Weights of the cost function of the Formation Controller

This folder holds the study of how the ratio of the obstacle and cohesion weights of the
Formation Controller trades formation accuracy for clearance to obstacles. It answers the
twelfth comment of reviewer 1 in the IEEE Access review, which asked how the weights of the
cost function were chosen.

| File | Content |
| --- | --- |
| [cost_weights_study.py](cost_weights_study.py) | Solves the recorded problems and the synthetic walls for every ratio, reads the closed-loop missions and draws the figure |
| [recorded_problems/](recorded_problems) | The calls to the PSO of the controller recorded in the three test scenarios, one JSON object per line |
| [cost_weights_steps.csv](cost_weights_steps.csv) | One row per recorded problem and ratio |
| [cost_weights_summary.csv](cost_weights_summary.csv) | One row per ratio |
| [cost_weights_synthetic.csv](cost_weights_synthetic.csv) | The step chosen in front of a wall ahead and a wall alongside |
| [cost_weights_closed_loop.csv](cost_weights_closed_loop.csv) | Metrics of the missions in test scenario 3 |
| [cost_weights.pdf](cost_weights.pdf) | (a) Trade-off on the recorded problems, (b) a wall ahead and (c) a wall alongside |
| [../run_records/prueba_pesos_coste.zip](../run_records/prueba_pesos_coste.zip) | The three closed-loop missions run for this study |

The figure is a vector PDF, and the PNG file is a preview of it.

## Only the ratio matters

The step chosen by each follower minimizes Eq. (13) of the article, the sum of a cohesion term
weighted by w_coh and an infrared obstacle term weighted by w_obs. Scaling both weights scales
the whole cost and leaves its minimizer unchanged, so the step depends only on
rho = w_obs / w_coh. The deployed values are w_coh = 1.0 and w_obs = 0.5, so rho = 0.5. The hard
constraints do not depend on rho as long as it is positive, because a violated constraint adds a
flat penalty of 1e3 times its weight, which no cohesion term can outbid. With rho = 0 the
infrared term and its constraint disappear, so the sweep covers rho = 0.05, 0.1, 0.25, 0.5, 1,
2, 4 and 8.

## The three parts

1. **Recorded problems.** Diagnostic missions in the three test scenarios recorded every call to
   the PSO of the controller. The 498 calls with an obstacle within the infrared threshold of
   0.50 m are solved again for every ratio by an exhaustive search, on a 1 cm grid of the steps
   refined to 1 mm around its best point, so the result does not depend on the PSO.
2. **Synthetic walls.** This is the criterion the weight was tuned with. A follower whose target
   lies 0.70 m ahead faces a wall across its heading, or a wall along its heading, at distances
   of 0.10 to 0.50 m. The step it takes is recorded for every ratio.
3. **Closed loop.** Three missions in test scenario 3 were run in CoppeliaSim with the current
   code and rho = 0.5, 0.1 and 2.0. They are compared with the five published runs of that
   scenario, which used rho = 0.5. The mission with rho = 0.5 separates the effect of the ratio
   from the changes of the code since the published runs.

## How to run it

The closed loop needs the run folders. Extract the published runs and the three missions of this
study into `../run_records/`, keeping their folder names. Windows needs the paths short, so do
not extract them deeper.

```bash
cd ../run_records
unzip 1_sin_ruido_articulo.zip
unzip prueba_pesos_coste.zip
cd ../cost_weights_study
python cost_weights_study.py --processes 6
python cost_weights_study.py --figure-only     # redraw the figure from the saved results
```

It takes about half a minute with six processes on a notebook CPU.

## Results

**Recorded problems.** The error is the cohesion term at the chosen step, the mean distance from
the new position to the formation targets. The clearance is the smallest predicted distance to an
obstacle over the sensors that detect one, Eq. (12) of the article.

| rho | Mean error (m) | Median clearance (m) | 10th percentile of the clearance (m) | Steps that differ from rho = 0.5 | Infeasible steps |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.0671 | 0.2078 | 0.0802 | 9.8 % | 0 |
| 0.1 | 0.0671 | 0.2080 | 0.0802 | 9.4 % | 0 |
| 0.25 | 0.0672 | 0.2080 | 0.0802 | 8.0 % | 0 |
| 0.5 (deployed) | 0.0675 | 0.2085 | 0.0803 | 0 % | 0 |
| 1 | 0.0735 | 0.2175 | 0.0882 | 13.1 % | 0 |
| 2 | 0.1287 | 0.2511 | 0.2495 | 59.6 % | 0 |
| 4 | 0.1868 | 0.3749 | 0.2954 | 63.9 % | 0 |
| 8 | 0.2053 | 0.4056 | 0.2954 | 64.7 % | 0 |

Ratios up to 0.5 barely change the chosen steps. From rho = 2 the followers keep farther from the
obstacles, but the formation error almost doubles.

**Synthetic walls.** With a wall ahead and rho up to 0.25, the follower keeps moving forward at the
limit of the infrared constraint down to the shortest distance tested, 0.10 m. With the deployed 0.5 it slows
down from about 0.30 m and stops when the wall is 0.14 m away. With rho = 2 to 8 it stops 0.34 to
0.44 m from the wall. A wall alongside only shortens the step when it is closer than 0.18 m.

**Closed loop, test scenario 3.** The neighbor error and the share of steps within tolerance are
computed over the formation phases. The clearances are the smallest of the mission, and a
negative value means that two bodies overlapped. The contacts count every contact between robots
or with an obstacle recorded in `contactos.csv`.

| rho | Runs | Neighbor error (m) | Within tolerance | Median infrared clearance (m) | Smallest clearance to an obstacle (m) | Contacts per run |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5, published runs | 5 | 0.099 | 73.5 % | 0.244 | -0.045 | 1.8 |
| 0.5, current code | 1 | 0.109 | 65.7 % | 0.246 | 0.027 | 5 |
| 0.1, current code | 1 | 0.258 | 48.4 % | 0.225 | 0.035 | 4 |
| 2.0, current code | 1 | 0.137 | 60.8 % | 0.318 | 0.030 | 1 |

With rho = 0.1 the followers stayed against a machine in the fourth stage, and the neighbor error
rose to 0.258 m. With rho = 2 the error of the first and third stages doubled. The smallest
clearance to an obstacle was 0.027 to 0.035 m with every ratio, because it is set by the
constraint and not by the weight. The negative value of the published runs comes from a single
contact with an obstacle during an inspection, in the run of 15 September 2026 at 18:53. Each
ratio was run only once, so these missions show the direction of the effect and not its size.

![Cost weights](cost_weights.png)

## Columns of the CSV files

| File | Column | Meaning |
| --- | --- | --- |
| steps | scene, call | Scene of the recording (1, 9 and 6 are test scenarios 1, 2 and 3) and index of the call in its file |
| steps, synthetic | rho | Ratio w_obs / w_coh |
| steps, synthetic | dx, dy | Chosen step, in m, in the frame of the arena |
| steps, synthetic | error_m, clearance_m, step_m | Cohesion term, smallest predicted clearance and length of the chosen step, in m |
| steps, synthetic | feasible | True when the chosen step satisfies every hard constraint |
| synthetic | wall, distance_m | Wall ahead or alongside, and its distance from the follower |
| summary | error_median_m, error_mean_m | Median and mean of error_m over the 498 problems |
| summary | clearance_median_m, clearance_p10_m | Median and 10th percentile of clearance_m |
| summary | step_median_m | Median of step_m |
| summary | steps_different_from_deployed_pct | Share of problems whose step moves more than 5 mm from the one chosen with rho = 0.5 |
| summary | infeasible | Problems without a feasible step |
| closed loop | source, run | Published runs or the missions of this study, and the date and time of the run |
| closed loop | neighbor_error_m, within_tolerance_pct | Mean neighbor error and share of steps within tolerance in the formation phases |
| closed loop | ir_clearance_median_m | Median of the smallest infrared clearance of each step |
| closed loop | min_obstacle_clearance_m, min_robot_clearance_m | Smallest clearance to an obstacle and to another robot over the mission |
| closed loop | contacts, duration_s | Contacts recorded and duration of the mission |

The recorded problems and the run folders keep the Spanish names that the controller writes
(`objetivos`, `lecturas_ir`, `metricas_formacion.csv`, `fase`...), because the other scripts of
this repository read them with those names.
