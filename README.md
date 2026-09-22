# Adaptive Formation Strategy for Multi-Robot Systems

Leader-follower formation control for multi-robot industrial inspection. A neural **Formation Selector** trained with Particle Swarm Optimization (PSO) picks the formation from three descriptors of the free space around the swarm, and a **Formation Controller**, solved with PSO at every control step, keeps that formation while each robot avoids obstacles and teammates. The swarm is evaluated in CoppeliaSim with the EVA differential-drive robot on industrial layouts with corridors, open areas and machines to inspect.

The three candidate formations are `n-gon`, `Line-x` and `Line-y`. A change of formation only changes the displacements that each follower keeps with respect to the robots ahead of it in the chain, so no control law has to be redesigned.

## Repository layout

| Folder | What it holds |
| --- | --- |
| `Leader_follower_Bio_inspired_CoppeliaSim/` | The **Formation Controller** and everything that runs a mission. Simulation driver, control libraries, CoppeliaSim scenes, campaign runner, analysis and figure scripts. |
| `Selector_Controller_Bio-inspired/` | The **Formation Selector**. Training of the network with PSO, its evaluation as a classifier, and the training datasets and results. |
| `Path_Planning_Bio-inspired/` | The bio-inspired path planner that produces the route of the leader, with its own libraries, scenes and results. |

Inside the controller folder, `Libraries/` holds the pieces of the system. `Swarm_controller_coppeliasim.py` runs the control loop and reads the trained weights of the selector, `EVA_Class_bioinspired.py` is the robot, `Bioinspired_Algorithm.py` is the PSO used at every step, `Espacio_Libre.py` computes the free-space descriptors, `Metricas_Formacion.py` measures the formation, `Registro_Corrida.py` records each run and `ruido_sensores.py` injects the sensing, localization and actuation noise.

## Requirements

- **Python 3.14.** The control loop is timed, and older interpreters have been measured to stretch a 50 ms step to 62.5 ms, which changes the results.
- **CoppeliaSim EDU 4.x**, started before any simulation script. The legacy remote API (`sim.py`, `simConst.py`, `remoteApi.dll` / `remoteApi.so`) ships inside `Libraries/`.
- `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`.

## Getting started

Train the Formation Selector and evaluate it as a classifier.

```
cd Selector_Controller_Bio-inspired
python entrenar_selector.py                 # PSO, 32 independent runs
python evaluar_selector.py --algoritmo PSO  # confusion matrices and metrics
```

Training writes the weights that the controller reads later, so this step comes first. Run one mission with CoppeliaSim already open on a scene of `Leader_follower_Bio_inspired_CoppeliaSim/scenerios/`.

```
cd Leader_follower_Bio_inspired_CoppeliaSim
python main_coppeliasim.py
```

Run a whole campaign unattended. Each repetition reloads the scene, so every run starts from the pose saved in the `.ttt` file.

```
python correr_campana.py --escena 1 --repeticiones 5
```

Every run records itself under `resultados_corridas/` and adds a row to `resultados_corridas/resumen_campana.csv`.

## Campaigns

| Campaign | Command | What it measures |
| --- | --- | --- |
| Nominal | `python correr_campana.py --escena 1 --repeticiones 5` | Formation error, clearances, contacts and arrivals at the inspection points. |
| Sensing and actuation noise | `set SWARM_RUIDO=1` before the same command | How much the control degrades when it perceives and acts with error. Metrics are always computed on the true poses. |
| Ablation | `python correr_ablacion.py 5` | What choosing the formation contributes, by holding a single formation everywhere. |
| Adaptability | `python test_add_new_agent.py` | A fourth robot joining an active swarm and the failure of the leader. |

Analysis and figures are produced by `resultados_articulo_sin_ruido.py`, `comparar_ruido.py`, `analizar_ruido_global.py`, `comparar_ablacion.py`, `analizar_adaptabilidad.py`, `distorsion_chang.py` and the `figura_*.py` scripts.

## Recorded runs

The records of every reported run are published as one zip per campaign, in `Leader_follower_Bio_inspired_CoppeliaSim/resultados_corridas/`.

| File | Content |
| --- | --- |
| `1_sin_ruido_articulo.zip` | Nominal campaign, five runs on each of the three test layouts. |
| `2_adaptab.zip` | New agent joining the swarm and leader failure. |
| `3_ablacion.zip` | Ablation, with a single formation held everywhere. |
| `4_ruido.zip` | Campaign under sensing, localization and actuation noise. |
| `resumen_campana.csv` | One row per run, with the metrics of all campaigns. |

Each run folder holds the trajectory and the formation metrics of every robot, the clearances, the contacts and a `resumen.json` with the configuration it was produced with. They are shipped compressed because the run names are long, and on Windows the full paths would exceed the 260-character limit. Unzip them near the root of a drive, or enable long paths with `git config --system core.longpaths true`.

## Author

Mario Andres Pastrana Triana, EVA/MARIA project, University of Brasilia (FGA). Contact mario.pastrana@ieee.org.
