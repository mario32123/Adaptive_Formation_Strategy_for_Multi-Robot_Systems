# 8. Analysis

Everything in this document runs offline, on the recorded `.csv` files, without
ROS and without robots. `sample_data/` holds one run of each reported
experiment to try it on:

| File | Experiment |
| --- | --- |
| `tour_23.*` | Nominal tour, from the reported campaign of five tours |
| `join_4.*` | Admission of a new follower |
| `loss_leader_2.*` | Failure of the leader |

Each run comes with its sample log (`.csv`), its console log (`.log`) and the
metrics computed during the campaign (`_metrics.csv`).

## Metrics

```bash
python3 pioneer_aria_slam/scripts/compute_metrics.py formation_data/tour_22.csv
python3 pioneer_aria_slam/scripts/compute_metrics.py formation_data/tour_2*.csv -o formation_data/campaign_metrics.csv
```

With one run, the metrics are written beside it as `<run>_metrics.csv`. With
several, one row per run is written to the `-o` file. The launchers call this
automatically at the end of every run.

The metrics are those of the evaluation protocol of the study: mission duration,
distance travelled per robot, arrival distance per inspection point, tour
completion, robot arrival rate, neighbor formation error and formation
tolerance, formation usage, inter-robot separation, obstacle overlap,
convergence time, the formation distortion rate of Chang *et al.* and the
tracking error of Lee.

| Option | Default | Meaning |
| --- | --- | --- |
| `-s` | `1.162` | Nominal spacing, against which formation tolerance and separation are scored. |
| `-t` | `0.12` | Arrival tolerance used to score arrivals. The campaign launchers accepted arrivals at `0.15 m`; pass `-t 0.15` to score against that. |
| `-c` | the spacing | Distance under which two robots count as close. |
| `-m`, `-p` | campaign map and stations | Map for the obstacle overlap, stations to name each arrival. |

### A limitation for runs that change the team

`compute_metrics.py` identifies the leader and its position in the chain **once
per run**. That is correct for the nominal tour. In a run whose leader is
replaced, the links of the chain after the promotion cannot be matched and are
left out of the neighbor error and the formation tolerance; in the reported
leader-failure runs those two figures describe only the interval before the
failure. Read them with that in mind, or resolve the head of the chain at every
control step: the head is the robot whose own pose equals the `leader_x`,
`leader_y` columns of its row, and its index is one more than the largest
`chain_index` of that step. Every other metric is unaffected.

### Reading the sample logs yourself

Two properties of the `.csv` files matter for any custom analysis:

* During a station, the mission writes a row only for the robot it is driving.
  A robot standing on its point writes nothing, sometimes for minutes; hold its
  last pose rather than treating the gap as a loss.
* The leader writes rows of its own only when it is driven to a point. Its live
  pose is in the `leader_x`, `leader_y`, `leader_yaw` columns of every row. A
  test of the kind "the first row of this robot arrives late, so it joined late"
  therefore fires for the leader too; name the robot you are looking for.

## Figures

| Command | Figure |
| --- | --- |
| `python3 pioneer_aria_slam/scripts/plot_stations.py -o figures/stations.png` | The building and the fifteen surveyed poses. |
| `python3 pioneer_aria_slam/scripts/plot_routes.py` | The planned legs over the map. |
| `python3 pioneer_aria_slam/scripts/figure_formation_along_route.py formation_data/tour_*.csv -o figures/` | The formation held along the route in each run, with the selector inputs and thresholds. |
| `python3 pioneer_aria_slam/scripts/plot_join_point.py -o figures/join_point.png` | The parking pose of the reserve robot and the tail slot it is admitted to (document 7). |
| `python3 pioneer_aria_slam/scripts/plot_comms_architecture.py` | Draft diagram of the communication between the computer and the robots. |

## Top-down videos

The robots carry cameras that see forward. `render_run_video.py` replays a run
from above, from its sample log: the map, one dot per robot with its heading and
a short trail, a ring on the head of the chain, and a panel with the mission
clock, phase, formation, chain size and the distance between each pair of robots.
A second view follows the swarm at its own scale. A robot that has not joined yet
is drawn hollow, and a lost robot is crossed out where it stopped. Events (a robot
joining, a robot lost, the head changing) are captioned as they happen.

```bash
python3 pioneer_aria_slam/scripts/render_run_video.py sample_data/join_4.csv
python3 pioneer_aria_slam/scripts/render_run_video.py formation_data/tour_23.csv --speed 25 --label "nominal tour 23"
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--speed` | `20` | Seconds of mission per second of video. |
| `--fps`, `--width`, `--height` | `25`, `1280`, `720` | Video format. |
| `--follow` | `4.2` | Half-width of the follow view, in metres. |
| `--label` | the file name | Title shown on the video. |
| `-o`, `--out` | `../videos/<run>.mp4` | Output file. |

The video is MPEG-4 written by OpenCV. VLC and presentation software play it;
web browsers need H.264, so convert it with `ffmpeg` before publishing it online.

## Calibration and test tools

These ROS 2 nodes were used to characterize the robots before the campaign.
Each one drives a single robot and records what it measures.

| Node | Purpose |
| --- | --- |
| `straight_line_test.py` | Drives a straight line and records the drift. |
| `rotation_test.py` | Turns in place for a number of turns and records the heading error. |
| `odometry_characterization.py` | Records odometry against a known motion. |
| `stopping_distance_test.py` | Measures how far a robot travels after a stop command. |
| `stationary_drift_check.py` | Records the odometry of a robot that is not moving. |

Run them with `ros2 run pioneer_aria_slam <node> --ros-args -p robot:=<name> ...`;
each file documents its parameters in its header. `campaign_report.py` and
`formation_campaign_a.py` belong to the earlier pilot campaigns with a
teleoperated leader, and are kept for reference.
