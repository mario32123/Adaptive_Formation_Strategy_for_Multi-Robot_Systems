# Formation error under switching formations

This folder holds the check of the stability argument for the formation-tracking error when the
Formation Selector switches formations during a mission. It answers the third comment of
reviewer 1 in the IEEE Access review, which asked for a stability argument for the
formation-tracking error under switching formation commands.

| File | Content |
| --- | --- |
| [formation_switching_study.py](formation_switching_study.py) | Finds every change of formation in the 15 noiseless runs, follows the error after it and measures the quantities of the bound |
| [formation_switching_events.csv](formation_switching_events.csv) | One row per event |
| [formation_switching_summary.csv](formation_switching_summary.csv) | One row per test scenario and type of event |
| [formation_switching_error.csv](formation_switching_error.csv) | Error of the worst follower at every step after each event |
| [formation_switching_bound.csv](formation_switching_bound.csv) | The measured quantities of the per-axis bound |
| [formation_switching.pdf](formation_switching.pdf) | (a) Error after the events, (b) steps until the tolerance is reached |

The figure is a vector PDF, and the PNG file is a preview of it.

## The argument that is checked

The selector changes the formation during the mission, so the formation error behaves as a
switched system whose mode is the active formation. At each step every robot receives a set point,
and the step ends when every robot is within eps = 0.15 m of its set point. When no obstacle or
teammate limits its step, the best step of a follower is its target clipped to its search box of
s_max = 0.40 m per axis, and the error of the follower with respect to the robot ahead satisfies,
on each axis a,

```
|e_a(t+1)| <= max(|e_a(t) - u_a| - s_max, 0) + eps_r
```

where u is the displacement planned for the robot ahead in that step and eps_r bounds the
difference between the distances at which two consecutive robots stop short of their set points.

- **Across the route** the robot ahead barely moves, so a follower can correct up to 0.40 m per step.
- **Along the route** the robot ahead advances the waypoint spacing v plus the arrival tolerance,
  so a follower that is behind gains only s_max - u per step. The error does not grow between
  changes as long as s_max >= v + eps + eps_r.
- **After a change**, the error returns to eps_r within a number of steps set by the distance the
  follower must gain along the route. If each formation is held at least that long, the error
  stays bounded under any sequence of formations, which is the dwell-time condition of switched
  systems. With several followers, the errors add along the chain.

This is practical stability, an error that stays within a band, and not convergence to zero. It
does not hold while a constraint limits the step, because safety then has priority over the
formation.

## What the script measures

The error of follower j is measured against the place that the active formation prescribes
relative to the robot ahead of it, on the measured positions, at the end of each step. The script
follows E, the error of the worst follower, after two kinds of events.

- **Stage starts**, the first step of each of the four stages of a mission, after the regrouping.
- **Changes**, every step whose formation differs from that of the previous step of the same stage.

An event is recovered when every link is within the tolerance of the article, 20 % of the desired
distance, before the next event. The changes are split by the ground a follower must gain on the
robot ahead along the route, because the argument predicts a slow recovery only in that case.

## How to run it

The script reads the 15 published runs. Extract them into `../run_records/`, keeping their folder
names, because Windows needs the paths short.

```bash
cd ../run_records
unzip 1_sin_ruido_articulo.zip
cd ../formation_switching_study
python formation_switching_study.py
python formation_switching_study.py --figure-only     # redraw the figure from the saved results
```

It takes about ten seconds.

## Results

**Events.** The 15 runs hold 152 events, 60 stage starts and 92 changes. The changes are
n-gon to Line-y (26), Line-y to n-gon (21), Line-x to n-gon (20), n-gon to Line-x (16) and Line-y
to Line-x (9).

**Recovery.** 123 of the 152 events reached the tolerance before the next event, in a median of
1 step (90th percentile 5, largest 13).

| Events | Number | Recovered | Steps to the tolerance, median and largest |
| --- | --- | --- | --- |
| Stage starts | 60 | 51 (85 %) | 2 and 9 |
| Changes with a gain along the route up to 0.15 m | 42 | 37 (88 %) | 1 and 3 |
| Changes with a gain along the route above 0.15 m | 50 | 35 (70 %) | 2 and 13 |

As the argument predicts, the changes that barely move the followers along the route recover in
one to three steps, and those in which a follower must gain ground along the route take longer.
The change from Line-y to n-gon, in which the tail must overtake the middle robot by 0.60 m, is the
slowest. Only 6 of its 21 occurrences reached the tolerance, in a median of 3.5 steps. The formations ended by another change were held a median of 12 steps, at least 2, and
84 of the 92 reached the tolerance before that change.

**The 29 events that were not recovered.**
- 10 were ordered in the last two steps of a stage, so there was no time to recover.
- 8 began from an incomplete regrouping.
- 7 are changes from Line-y to n-gon in which the tail did not finish overtaking before the end of
  the stage.
- 4 are stage starts that never entered the tolerance, with a final error of 0.22 to 0.32 m.

**Quantities of the bound** (`formation_switching_bound.csv`).

| Quantity | Value |
| --- | --- |
| Step of the leader between waypoints, v | median 0.200 m, 95th percentile 0.270 m, largest 0.698 m |
| Bound of the step of each follower, s_max | 0.40 m |
| Displacement planned for a robot in a step along the route, u | median 0.342 m, which leaves a margin of 0.058 m |
| Displacement planned across the route | median 0.019 m |
| Difference of the residuals of consecutive robots, eps_r | median 0.024 m, 90th percentile 0.116 m |
| Time between solves of the per-step problem | median 9.28 s, 186 control periods of 50 ms |

With the median eps_r the condition s_max >= v + eps + eps_r holds, 0.40 >= 0.374 m. With the 90th
percentile it does not, 0.40 < 0.466 m, so the margin along the route is not guaranteed in the
worst steps.

![Formation error under switching](formation_switching.png)

In panel (a), each curve is the median over the events still holding their formation at that
step, and the band spans the first and third quartiles. The curves end where fewer than five
events remain. The rise of the stage starts after step 8 comes from the few long stages that are
still running there, not from a growing error.

## Columns of the CSV files

`formation_switching_events.csv`, one row per event.

| Column | Meaning |
| --- | --- |
| scene, run, stage, step | Scene of the run (1, 9 and 6 are test scenarios 1, 2 and 3), date and time of the run, stage and step of the event |
| event | `stage_start` or `change` |
| from, to | Formation before and after a change |
| nominal_jump_m | Largest change of the prescribed offset of a follower |
| E_before_m, E_0_m, E_peak_m | Error of the worst follower at the step before the change, at the first step after it and at its largest |
| steps_to_tolerance, seconds_to_tolerance | Steps and seconds until every link is within the tolerance of the article |
| steps_below_spacing_tolerance | Steps until E falls below 20 % of the nominal spacing |
| held_steps, held_s | Steps and seconds the formation was held |
| ended_by | `change` or `end_of_stage` |
| gain_along_route_m | Ground a follower must gain on the robot ahead along the route |
| regrouping | Whether the stage began from a `complete` or an `incomplete` regrouping |
| recovered_before_next | True when the tolerance was reached before the next event |
| decrease_mm_per_step | Median decrease of E per step while it was above the tolerance |
| within_tolerance_after | Share of the steps after the first entry that stayed within tolerance |
| E_final_m | Mean E over the last three steps of the segment |
| tolerance_m | 20 % of the nominal spacing |

`formation_switching_summary.csv` gives the same quantities per test scenario and type of event,
and `formation_switching_error.csv` gives E (`E_m`) at every step after each event
(`steps_after`), with the keys of the event. The run folders keep the Spanish names that the
controller writes (`metricas_formacion.csv`, `trayectorias.csv`, `fase`...), because the other
scripts of this repository read them with those names.
