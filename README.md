# Adaptive Formation Strategy for Multi-Robot Systems

Leader-follower formation control for multi-robot industrial inspection. A neural **Formation Selector** trained with Particle Swarm Optimization (PSO) picks the formation from three descriptors of the free space around the swarm, and a **Formation Controller**, solved with PSO at every control step, keeps that formation while each robot avoids obstacles and teammates. The swarm is evaluated in CoppeliaSim with the EVA differential-drive robot on industrial layouts with corridors, open areas and machines to inspect. This branch adds the physical implementation on three Pioneer 3-AT robots inspecting a building, in `Pioneer_Implementation/`.

The three candidate formations are `n-gon`, `Line-x` and `Line-y`. A change of formation only changes the displacements that each follower keeps with respect to the robots ahead of it in the chain, so no control law has to be redesigned.

## Repository layout

| Folder | What it holds |
| --- | --- |
| `Leader_follower_Bio_inspired_CoppeliaSim/` | The **Formation Controller** and everything that runs a mission. Simulation driver, control libraries, CoppeliaSim scenes, campaign runner, analysis and figure scripts. |
| `Selector_Controller_Bio-inspired/` | The **Formation Selector**. Training of the network with PSO, its evaluation as a classifier, and the training datasets and results. |
| `Path_Planning_Bio-inspired/` | The bio-inspired path planner that produces the route of the leader, with its own libraries, scenes and results. |
| `Pioneer_Implementation/` | The **physical implementation** on a swarm of three Pioneer 3-AT robots under ROS 2 Humble: the ROS 2 package, the experiment launchers, a sample run of each experiment and the full documentation. Start at `Pioneer_Implementation/README.md`. |

Inside the controller folder, `Libraries/` holds the pieces of the system. `Swarm_controller_coppeliasim.py` runs the control loop and reads the trained weights of the selector, `EVA_Class_bioinspired.py` is the robot, `Bioinspired_Algorithm.py` is the PSO used at every step, `Free_Space.py` computes the free-space descriptors, `Formation_Metrics.py` measures the formation, `Run_Record.py` records each run and `sensor_noise.py` injects the sensing, localization and actuation noise.

## Requirements

- **Python 3.14.** The control loop is timed, and older interpreters have been measured to stretch a 50 ms step to 62.5 ms, which changes the results.
- **CoppeliaSim EDU 4.x**, started before any simulation script. The legacy remote API (`sim.py`, `simConst.py`, `remoteApi.dll` / `remoteApi.so`) ships inside `Libraries/`.
- `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`.

## Getting started

Train the Formation Selector and evaluate it as a classifier.

```
cd Selector_Controller_Bio-inspired
python train_selector.py                 # PSO, 32 independent runs
python evaluate_selector.py --algorithm PSO  # confusion matrices and metrics
```

Training writes the weights that the controller reads later, so this step comes first. Run one mission with CoppeliaSim already open on a scene of `Leader_follower_Bio_inspired_CoppeliaSim/scenarios/`.

```
cd Leader_follower_Bio_inspired_CoppeliaSim
python main_coppeliasim.py
```

Run a whole campaign unattended. Each repetition reloads the scene, so every run starts from the pose saved in the `.ttt` file.

```
python run_campaign.py --scene 1 --repetitions 5
```

Every run records itself under `run_records/` and adds a row to `run_records/resumen_campana.csv`.

## Campaigns

| Campaign | Command | What it measures |
| --- | --- | --- |
| Nominal | `python run_campaign.py --scene 1 --repetitions 5` | Formation error, clearances, contacts and arrivals at the inspection points. |
| Sensing and actuation noise | `set SWARM_NOISE=1` before the same command | How much the control degrades when it perceives and acts with error. Metrics are always computed on the true poses. |
| Ablation | `python run_ablation.py 5` | What choosing the formation contributes, by holding a single formation everywhere. |
| Adaptability | `python test_add_new_agent.py` | A fourth robot joining an active swarm and the failure of the leader. |

Analysis and figures are produced by `paper_results_noiseless.py`, `compare_noise.py`, `analyze_noise.py`, `compare_ablation.py`, `analyze_adaptability.py`, `chang_distortion.py` and the `figure_*.py` scripts.

## Recorded runs

The records of every reported run are published as one zip per campaign, in `Leader_follower_Bio_inspired_CoppeliaSim/run_records/`.

| File | Content |
| --- | --- |
| `1_sin_ruido_articulo.zip` | Nominal campaign, five runs on each of the three test layouts. |
| `2_adaptab.zip` | New agent joining the swarm and leader failure. |
| `3_ablacion.zip` | Ablation, with a single formation held everywhere. |
| `4_ruido.zip` | Campaign under sensing, localization and actuation noise. |
| `resumen_campana.csv` | One row per run, with the metrics of all campaigns. |

Each run folder holds the trajectory and the formation metrics of every robot, the clearances, the contacts and a `resumen.json` with the configuration it was produced with. They are shipped compressed because the run names are long, and on Windows the full paths would exceed the 260-character limit. Unzip them near the root of a drive, or enable long paths with `git config --system core.longpaths true`.

The recorded data keeps the names the campaigns were written with, which are in Spanish. The zip files, the run folders, the CSV columns (`etapa`, `paso`, `error_formacion_medio_m`…), the keys of `resumen.json` and the columns of the selector datasets read as they were published, and the code cites them exactly as they are, so a reader of this repository measures the same runs the article reports. Everything else, including the code, the comments and what the scripts print, is in English.

## Author

Mario Andres Pastrana Triana, EVA/MARIA project, University of Brasilia (FGA). Contact mario.pastrana@ieee.org.
