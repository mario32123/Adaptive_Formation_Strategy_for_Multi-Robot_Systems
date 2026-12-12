# Scalability with the number of robots

This folder holds the study of how the Formation Controller and the Formation Selector scale from
3 to 12 robots. It answers the tenth comment of reviewer 1 in the IEEE Access review, which asked
how the method scales with the size of the swarm.

| File | Content |
| --- | --- |
| [scalability_study.py](scalability_study.py) | Replays the formation loop for 3 to 12 robots, validates the replay against CoppeliaSim, measures the selector and draws the figure |
| [scalability_times.csv](scalability_times.csv) | One row per call to the PSO of the controller in the replay |
| [scalability_steady_state.csv](scalability_steady_state.csv) | Steady state and recovery of every formation held in the replay |
| [scalability_validation.csv](scalability_validation.csv) | The replay against CoppeliaSim with 3, 4 and 5 robots |
| [scalability_selector.csv](scalability_selector.csv) | Labels of the selector for 3, 5, 8 and 12 robots |
| [scalability_selector_time.csv](scalability_selector_time.csv) | Cost of one query of the selector |
| [scalability.pdf](scalability.pdf) | (a) Computation, (b) steady-state neighbor error, (c) recovery after a change |
| [../run_records/6_lee.zip](../run_records/6_lee.zip) | The 20 runs with five robots on the environment of Lee, used to validate the replay |

The figure is a vector PDF, and the PNG file is a preview of it.

## How the study works

Running missions in CoppeliaSim with up to twelve robots was not possible within the review, so the
formation loop is replayed offline with the deployed controller.

1. **Replay.** The targets of each follower are built by `targets_of_formation` and its step is
   solved by `PSO_Controller_2D`, both taken unchanged from `../Libraries`, with the anchoring on the
   set points of the robots ahead that the controller uses. CoppeliaSim is replaced by a kinematic
   stand-in. A robot drives straight to its set point and stops 0.147 m short, the value measured in
   the noiseless runs. The residual left by the robot controller is modelled in two ways that bound
   the result, without it and with an isotropic residual whose difference between consecutive robots
   has the 0.024 m median measured as well. The leader advances 0.20 m per waypoint on an open floor
   under three plans, each holding every formation for 25 waypoints.
   - **lateral**, along x, n-gon, Line-x and n-gon, so the formation changes sideways.
   - **overtake**, along y, Line-y, n-gon and Line-y, so the followers must overtake each other.
   - **turn**, the n-gon through two turns of 90 degrees.
   Each plan runs with five seeds and both residual models, for 3 to 12 robots.
2. **Selector.** The cost of one query, which computes the three free-space descriptors and
   evaluates the network, on the floor of test scenario 1.
3. **Validation.** The steady-state neighbor error of the replay is compared with the same quantity
   in CoppeliaSim, for the 15 noiseless runs with 3 robots, the 5 adaptability runs with 4 robots and
   the 20 runs on the environment of Lee with 5 robots, a spacing of 0.45 m and the n-gon as a
   regular pentagon.
4. **Labels.** The labeling rule depends on the footprint of each formation, which grows with the
   number of robots. The training and test layouts are relabeled for 5, 8 and 12 robots.

The geometry of the formations for any number of robots, including the n-gon as a regular polygon,
and the labeling rule for any number of robots are written in the script itself, because the
libraries of this branch build them for three robots only. They are the same as in the code the
experiments were run with.

## How to run it

Extract the three groups of runs used by the validation into `../run_records/`, keeping their
folder names, because Windows needs the paths short.

```bash
cd ../run_records
unzip 1_sin_ruido_articulo.zip
unzip 2_adaptab.zip
unzip 6_lee.zip
cd ../scalability_study
python scalability_study.py                  # about ten minutes
python scalability_study.py --figure-only    # redraw the figure from the saved results
```

The computation times depend on the computer and its load. Everything else is deterministic and is
reproduced exactly.

## Results

**Computation.** Medians per step of the controller.

| Robots | 3 | 5 | 8 | 10 | 12 |
| --- | --- | --- | --- | --- | --- |
| PSO, one follower | 2.7 ms | 3.1 ms | 3.6 ms | 4.0 ms | 4.4 ms |
| PSO, all followers on one computer | 5.3 ms | 12.2 ms | 25.3 ms | 36.1 ms | 48.2 ms |

Each follower solves its own problem, so with one processor per follower the cost grows only with
the neighbors it sees, from 2.7 to 4.4 ms. On one computer, as in CoppeliaSim, it stays below the
control period of 50 ms up to twelve robots. A query of the selector took 0.18 ms here, and even a
step with a pending switch to the n-gon, which queries every robot, stays below 6 ms with twelve.

**Steady-state neighbor error.** It stays between 0.001 and 0.007 m without the residual and between
0.026 and 0.037 m with it, with no trend in the number of robots. In CoppeliaSim the lines of three to
five robots and the n-gon of three robots fall within that band. The n-gon of four robots has a
single steady-state sample before the failure of the leader, so it is not compared. The pentagon of five robots on the environment
of Lee, 0.168 m, falls outside it, because its rooms confine the formation, so the replay is
optimistic for the n-gon in confined spaces.

**Recovery after a change.** Lateral changes and turns were recovered in every run and for every
size, in a median of at most two steps. Changes in which the followers must overtake were always
recovered up to five robots. For ten to twelve robots, only 70 to 90 % of them without the residual
and 40 to 50 % with it were recovered within the 25 steps that a formation was held, and recovery
took 9 to 17 steps. The distance a follower must gain along the route grows with its position in
the chain, while its margin per step does not.

**Selector.** It cannot be reused as trained. Relabeling the training and test layouts changes 7.8,
8.0 and 13.8 % of the labels for 5, 8 and 12 robots, and for twelve robots no formation fits at
6.4 % of the points. A larger swarm therefore needs a selector retrained with the labels of its own
size, which the labeling rule produces automatically.

![Scalability with the number of robots](scalability.png)

## Columns of the CSV files

| File | Column | Meaning |
| --- | --- | --- |
| times | n, plan, seed, sigma, step, follower | Number of robots, plan, seed, residual (0 or 0.0144 m per axis), waypoint and follower |
| times | neighbors, ms | Neighbors that give the follower a target, and duration of its PSO call |
| steady state | segment, formation, after_change | Formation held in that segment, and whether it follows a change |
| steady state | steady_neighbor_error_m, steady_tail_error_m, steady_E_m | Over the last 10 steps of the segment, mean neighbor error, error of the tail and error of the worst follower |
| steady state | peak_E_m | Largest error of the worst follower in the segment |
| steady state | steps_to_recover, recovered | Steps until every link is within the 20 % tolerance after a change, and whether it happened within the segment |
| validation | case, n, formation | Group of CoppeliaSim runs, robots and formation |
| validation | coppeliasim_m, coppeliasim_samples | Median steady-state neighbor error in CoppeliaSim and its number of samples |
| validation | replay_no_residual_m, replay_isotropic_residual_m | The same in the replay with the same size, spacing and n-gon |
| selector | threshold_x_ngon_m, points | Span the n-gon needs along x, and points of the layouts |
| selector | changed_pct, no_formation_pct, share | Labels that change against three robots, points where no formation fits, and share of each formation |
| selector time | query_median_ms, query_p95_ms | Cost of one query of the selector |

The plans are `lateral`, `overtake` and `turn`, and the formations keep the names of the code
(`n-gone`, `Line_x`, `Line_y`). The run folders keep the Spanish names that the controller writes
(`metricas_formacion.csv`, `eventos.csv`, `fase`...), because the other scripts of this repository
read them with those names.
