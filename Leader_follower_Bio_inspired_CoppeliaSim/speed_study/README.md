# The swarm at higher speed

This folder holds the experiment in which the forward speed of every robot was multiplied by two,
three and four. It answers the thirteenth comment of reviewer 1 in the IEEE Access review, which
asked how the method behaves when the swarm moves significantly faster.

| File | Content |
| --- | --- |
| [speed_study.py](speed_study.py) | Measures every mission of the experiment and of the reference, compares them and draws the figure |
| [speed_runs.csv](speed_runs.csv) | One row per mission |
| [speed_summary.csv](speed_summary.csv) | One row per speed factor and test scenario, and per factor over the three scenarios |
| [speed.pdf](speed.pdf) | (a) Missions completed, (b) neighbor error, (c) longest contact, (d) cross-track deviation |
| [../run_records/5_vel.zip](../run_records/5_vel.zip) | The 45 missions of the experiment, as recorded by CoppeliaSim |

The figure is a vector PDF, and the PNG file is a preview of it.

## The experiment

Each of the three test scenarios was run five times with the forward speed of every robot
multiplied by 2, 3 and 4, which gives 45 complete missions of four stages. The reference at x1 is
the 15 noiseless runs of the article, in `../run_records/1_sin_ruido_articulo.zip`. Only the
forward speed was scaled. The heading controller, the arrival radius of 0.15 m, the cap of 300
iterations per waypoint and the infrared constraint with d_safe = 0.08 m are those of the article.
In the run folders, the speed factor appears in tenths in the tag `-velNN-`, from `-vel20-` to
`-vel40-`.

The controller of this branch does not include the speed factor, so the missions cannot be run
again from it. The analysis can be repeated from the recorded missions.

## How to run it

Extract the reference runs and the missions of the experiment into `../run_records/`, keeping their
folder names, because Windows needs the paths short.

```bash
cd ../run_records
unzip 1_sin_ruido_articulo.zip
unzip 5_vel.zip
cd ../speed_study
python speed_study.py
python speed_study.py --figure-only     # redraw the figure from the saved results
```

It takes about fifteen seconds. The statistics are two-sided Mann-Whitney tests against x1, with the
function of `../analyze_noise.py`, and a two-sided Fisher exact test for the share of completed
missions.

## Results

Medians over the 15 missions of each factor, five per test scenario.

| | x1 | x2 | x3 | x4 |
| --- | --- | --- | --- | --- |
| Speed of the leader while moving | 0.030 m/s | 0.063 m/s | 0.096 m/s | 0.121 m/s |
| Missions completed | 15 of 15 | 15 of 15 | 15 of 15 | 6 of 15 (p < 0.001) |
| Inspection points reached, of 12 | 12 | 12 | 12 | 4 |
| Duration of the completed missions | 2273 s | 1392 s | 1768 s | 1551 s |
| Mean neighbor error | 0.052 m | 0.042 m (p = 0.85) | 0.133 m (p = 0.008) | 0.333 m (p < 0.001) |
| Contacts per mission | 1 | 4 (p < 0.001) | 9 (p < 0.001) | 11 (p < 0.001) |
| Missions with a contact longer than 60 s | 1 | 0 | 9 | 15 |
| Formation steps that hit the iteration cap | 6.5 % | 3.1 % | 7.1 % | 62.3 % |
| Cross-track deviation, 90th percentile | 0.050 m | 0.059 m | 0.084 m | 0.134 m |
| Samples with a follower more than 1.5 m from the leader | 0 % | 0 % | 7.5 % | 36.6 % |

- **At twice the speed** every mission was completed, the missions were 39 % shorter, and the
  neighbor error did not degrade. There were more contacts, but none lasted more than 21 s.
- **At three times the speed** every mission was still completed, but the neighbor error rose to
  0.133 m, and in 9 of the 15 missions a robot stayed in contact for more than a minute.
- **At four times the speed** only 6 of the 15 missions were completed, none of them in test
  scenario 3. Six missions were aborted because the path planner returned its sentinel goal with a
  robot inside the obstacle margin, and three because the swarm was blocked at the first machine.

**Why it fails.** The robots turn while they move forward. At a higher speed the same turn sweeps a
wider arc, so the executed path deviates more from the straight line to the set point. The 90th
percentile of that deviation grew from 0.050 m to 0.059, 0.084 and 0.134 m, so it reached the
clearance d_safe = 0.08 m that the constraints keep at the set point at three times the speed and
clearly exceeded it at four times. A robot that touches a machine can then only take steps away
from it, so it stays pinned while the leader goes on when the cap of 300 iterations is reached. The
method as tuned is therefore suited to speeds up to about twice the nominal one, about 0.06 m/s.

![The swarm at higher speed](speed.png)

Each point is one mission, hollow when the mission was aborted, and the black bar is the median.

## Columns of the CSV files

`speed_runs.csv`, one row per mission.

| Column | Meaning |
| --- | --- |
| factor, scene, repetition, run | Speed factor, scene (1, 9 and 6 are test scenarios 1, 2 and 3), repetition and run folder |
| stages_completed, completed, failure | Stages completed of four, 1 when all were, and the reason recorded when a mission stopped |
| duration_s | Duration of the mission |
| neighbor_error_mean_m, cohesion_pct | Mean neighbor error and share of samples within tolerance, from `resumen.json` |
| contacts_total, contacts_obstacle, contacts_robot, time_in_contact_s | Contacts and their total duration |
| min_obstacle_clearance_m, min_robot_clearance_m | Smallest clearance to an obstacle and to another robot |
| failed_arrivals, inspection_points_reached, regrouping_arrivals_pct | Arrivals that failed, inspection points reached of 12, and regrouping moves that arrived |
| stage1_* | The same quantities over the formation phase of stage 1, which every mission completed |
| longest_contact_s, pinned | Longest single contact, and 1 when it lasted more than 60 s |
| formation_steps, steps_at_cap_pct | Formation steps, and the share that hit the cap of 300 iterations |
| leader_speed_moving_m_s, follower_speed_moving_m_s | Median speed while moving |
| cross_track_median_m, cross_track_p90_m | Largest distance of the path of each step from the straight line to its goal, median and 90th percentile |
| dispersion_pct, max_follower_leader_distance_m | Share of samples with a follower more than 1.5 m from the leader, and the largest such distance |
| sentinel, sentinel_* | 1 when the path planner returned its sentinel goal, and where the robot was when it first did |
| abort_cause | `sentinel` or `blockage` for an aborted mission |

`speed_summary.csv` gives, for each factor and scene (`all` for the three together), the missions
completed and aborted, the missions with a contact longer than 60 s, and the median, quartiles and
p value against x1 of every quantity above (columns ending in `_median`, `_q1`, `_q3` and `_p`).
The run folders keep the Spanish names that the controller writes (`resumen.json`,
`trayectorias.csv`, `fase`...), because the other scripts of this repository read them with those
names.
