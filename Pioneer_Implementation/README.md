# Pioneer Implementation

Physical implementation of the adaptive leader-follower formation strategy on a
swarm of three Pioneer 3-AT robots. The same **Formation Selector** and
**Formation Controller** that the rest of this repository evaluates in
simulation run here on real robots that localize themselves against a map of a
building, with no external positioning system in the control loop.

The robots carry out an inspection tour over three laboratories: they travel in
formation, disperse to surveyed inspection points, dwell there, regroup, and
move on to the next laboratory. The implementation also covers two changes of
team composition while the mission is running: a robot that joins the swarm,
and a leader that fails.

| Robot | Role | Network address (example) |
| --- | --- | --- |
| LEIA | Leader | `192.168.31.100` |
| LABROVIS | First follower | `192.168.31.248` |
| CIC | Second follower, tail of the chain | `192.168.31.247` |

The addresses are the defaults of the launch files and can be overridden on the
command line.

## What this folder contains

| Path | Content |
| --- | --- |
| `pioneer_aria_slam/` | The ROS 2 Humble package: the C++ bridge between ROS 2 and the robot firmware, the launch files, the per-robot configuration, the map, the surveyed inspection poses, the planned routes and every Python node and analysis script. |
| `pioneer_aria_slam/src/` | `pioneer_aria_ros2_slam_bridge.cpp`, which talks to the ARCOS firmware through the ARIA library and publishes odometry, sonar and transforms. |
| `pioneer_aria_slam/scripts/` | The mission (`inspection_mission.py`), the formation pilot it builds on (`formation_pilot.py`), calibration tests, route planning, metrics, figures and video rendering. |
| `pioneer_aria_slam/config/` | `inspection_points.yaml` (the fifteen surveyed poses), `tour_routes.yaml` (the three planned legs), AMCL and calibration files per robot under `robots/`. |
| `pioneer_aria_slam/maps/` | The occupancy grid of the building used by the campaign, raw and edited. |
| `inspection_params.sh` | The settings shared by every experiment launcher. |
| `launch_inspection_*.sh` | One launcher per experiment: nominal tour, admission of a follower, failure of the leader, loss of a follower. |
| `sample_data/` | One recorded run of each reported experiment, to test the analysis tools without robots. |
| `docs/` | The detailed documentation listed below. |

The shared libraries the robots execute are not duplicated here. They are the
ones of `../Leader_follower_Bio_inspired_CoppeliaSim/Libraries` and the trained
networks of `../Selector_Controller_Bio-inspired`, both in this same repository.

## Documentation

Read the documents in order the first time.

1. [Hardware and network](docs/01_hardware_and_network.md): robots, sensors, robot-side services and network layout.
2. [Installation](docs/02_installation.md): ROS 2, ARIA, Python dependencies and building the package.
3. [Mapping the building](docs/03_mapping.md): building the occupancy grid with SLAM and preparing it for the mission.
4. [Bring-up and localization](docs/04_bring_up_and_localization.md): starting the three robots, setting the initial poses and checking the system.
5. [Formation Selector for the Pioneer](docs/05_formation_selector.md): datasets, training of the networks for two and three robots, and their evaluation.
6. [Stations and routes](docs/06_stations_and_routes.md): surveying inspection poses and planning the leader's route.
7. [Running the experiments](docs/07_running_the_experiments.md): the nominal tour, the admission of a follower and the failure of the leader.
8. [Analysis](docs/08_analysis.md): metrics, figures and top-down videos from the recorded runs.
9. [Troubleshooting](docs/09_troubleshooting.md): known failure modes and how to recognize them.

## Quick start

Assuming the robots are prepared as in documents 1 and 2:

```bash
cd Pioneer_Implementation
source /opt/ros/humble/setup.bash
export ARIA_ROOT=/path/to/ARIA          # contains include/Aria.h and lib/libAria.so
colcon build --symlink-install --packages-select pioneer_aria_slam
source install/setup.bash

# terminal 1: the three robots, their lidars, their localization and RViz
ros2 launch pioneer_aria_slam pioneer_swarm.launch.py

# set the three initial poses in RViz, then in terminal 2:
./launch_inspection_tour.sh
```

The run is written to `formation_data/tour_<N>.csv` when the mission ends or is
stopped with `Ctrl+C`, and scored immediately afterwards.

To try the analysis tools without robots:

```bash
python3 pioneer_aria_slam/scripts/compute_metrics.py sample_data/tour_23.csv -o /tmp/tour_23_metrics.csv
python3 pioneer_aria_slam/scripts/render_run_video.py sample_data/loss_leader_2.csv --out /tmp/loss_leader_2.mp4
```

## Relation to the rest of this branch

This branch carries the shared libraries in the configuration the physical
campaign used. Three files of the simulation study are set for the Pioneer on
this branch:

* `Selector_Controller_Bio-inspired/Selector_Data.py` and
  `Leader_follower_Bio_inspired_CoppeliaSim/Libraries/Swarm_controller_coppeliasim.py`
  normalize the selector inputs by the dimensions of the building
  (`625.5 m²`, `26.45 m`) instead of the simulated floor (`100 m²`, `10 m`).
* `Selector_Controller_Bio-inspired/results_bio_inspired_selector_controller/Formation_Selector_PSO.csv`
  holds the Pioneer campaign. The published simulation weights are kept beside it as
  `Formation_Selector_PSO_simulacion_EVA_backup.csv`.

**To reproduce the simulation results, use the `main` branch.**

## Provenance

The code in this folder is the code that ran the reported campaign, with one
class of change: paths. The original workspace kept the package beside this
repository, so a few defaults pointed at that layout. In this copy they are
resolved relative to the repository, and nothing that decides how a robot moves
was changed. The changed lines are:

| File | Change |
| --- | --- |
| `inspection_params.sh` | Works from its own directory instead of a fixed path; finds the selector networks in `../Selector_Controller_Bio-inspired`; creates `formation_data/`. |
| `launch_inspection_*.sh` | Source `inspection_params.sh` from their own directory. |
| `pioneer_aria_slam/CMakeLists.txt` | `ARIA_ROOT` defaults to the `ARIA_ROOT` environment variable, then `/usr/local/Aria`. |
| `scripts/formation_pilot.py`, `scan_map_match.py`, `formation_campaign_a.py` | The default location of the shared libraries is the repository (or `ADAPTIVE_FORMATION_LIBRARIES`); the occupancy map of the shared modules is set from the `map_yaml` parameter of the node. |
| `scripts/compute_metrics.py`, `plan_routes.py` | Find the shared libraries in the repository. |
| `../Leader_follower_Bio_inspired_CoppeliaSim/build_selector_dataset_pioneer.py` | Default map is the one shipped in this folder. |

Recomputing the metrics of `sample_data/tour_23.csv` with this copy reproduces
all 83 columns of `sample_data/tour_23_metrics.csv`, which were produced by the
original code during the campaign.

## Author

Mario Andres Pastrana Triana, EVA/MARIA project, University of Brasilia (FGA).
Contact mario.pastrana@ieee.org.
