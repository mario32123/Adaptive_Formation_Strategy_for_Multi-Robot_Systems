# 5. Formation Selector for the Pioneer

The selector is the multilayer perceptron of the repository README, trained with
particle swarm optimization. What changes on the Pioneer is the body, the
spacing and the environment, and those change the labels the network learns.

| Quantity | EVA (simulation) | Pioneer |
| --- | --- | --- |
| Enclosing diameter | `0.22 m` | `0.850 m` |
| Nominal spacing | `0.30 m` | `1.162 m` |
| Safety allowance `c` | 2 diameters | 1.5 diameters, `1.275 m` |
| Free span needed by a chain of three | `1.038 m` | `3.599 m` |
| Free span needed by a pair | – | `2.437 m` |
| Input normalization (area, spans) | `100 m²`, `10 m` | `625.5 m²`, `26.45 m` |

Because the span a formation needs grows with the number of robots, **each team
size has its own network**. The mission loads the three-robot network while the
chain has three robots and the two-robot network while it has two, and switches
when a robot joins or is lost.

The trained networks used by the campaign are already in the repository:

```
Selector_Controller_Bio-inspired/results_bio_inspired_selector_controller/Formation_Selector_PSO_3robots.csv
Selector_Controller_Bio-inspired/results_bio_inspired_selector_controller/Formation_Selector_PSO_2robots.csv
```

The rest of this document explains how they were produced.

## Datasets

The team size is read from the environment variable `SWARM_N_ROBOTS` (default
`3`) by every script below, so that the datasets, the training and the
evaluation cannot disagree. Run them from `Leader_follower_Bio_inspired_CoppeliaSim/`.

**Test set: the real map.** The building is sampled on a `0.5 m` grid and each
point where the body fits is labelled by the admissibility rule:

```bash
cd Leader_follower_Bio_inspired_CoppeliaSim
SWARM_N_ROBOTS=3 python3 build_selector_dataset_pioneer.py
SWARM_N_ROBOTS=2 python3 build_selector_dataset_pioneer.py
```

Use `--map <file.yaml>` for another building and `--step` for another grid. For
three robots, the campaign map yields `319` samples: `188` *n-gon*, `118`
*Line-y* and only `13` *Line-x*.

**Training set: synthetic and balanced.** A network cannot learn a class from
thirteen examples, and the shortage is a property of the building. The training
set is therefore drawn directly in descriptor space, balanced across the three
formations, with part of each class placed near a decision threshold. The free
area of each sample is the product of its spans and a fill ratio drawn from the
real map:

```bash
SWARM_N_ROBOTS=3 python3 build_selector_dataset_synthetic.py --per-class 400 --seed 0
SWARM_N_ROBOTS=2 python3 build_selector_dataset_synthetic.py --per-class 400 --seed 0
```

The datasets are written to `Selector_Controller_Bio-inspired/selector_data/`
with the team size in their names.

## Training

Training follows the procedure of the repository README: 32 independent PSO
runs, and the run with the lowest cross-entropy loss supplies the deployed
network.

```bash
cd Selector_Controller_Bio-inspired
python3 train_selector.py --dataset entrenamiento_sintetico_pioneer_3robots --tag 3robots
python3 train_selector.py --dataset entrenamiento_sintetico_pioneer_2robots --tag 2robots
```

`--dataset` names a file of `selector_data/`; the team size is already in it.
`--tag` is appended to the algorithm name, so these two runs write
`results_bio_inspired_selector_controller/Formation_Selector_PSO_3robots.csv`
and `..._PSO_2robots.csv`, with columns named after the same key. That key is
what the mission asks for with `weights_key:=PSO_3robots` and
`weights_key_pair:=PSO_2robots`. Training overwrites a file of the same name,
so copy the shipped networks aside before retraining.

## Evaluation

```bash
python3 evaluate_selector_pioneer.py                              # three robots
python3 evaluate_selector_pioneer.py --key PSO_2robots --robots 2
```

reports accuracy, macro-averaged F1, Cohen's kappa, the Matthews correlation
coefficient and the confusion matrix on the synthetic training set and on the
real map, next to the majority-class rate. The forward pass it uses is a copy of
the one the mission runs.

```bash
python3 evaluate_selector_pioneer_noise.py
python3 evaluate_selector_pioneer_noise.py --key PSO_2robots --robots 2
```

compares the network with the admissibility rule applied directly, first on
exact descriptors and then with zero-mean Gaussian noise added to both spans.
For the deployed three-robot network the rule is better on exact descriptors and
the network is better from a noise of `0.10 m` upwards.

For reference, the deployed three-robot network reaches an accuracy of `0.993`
on the synthetic set and `0.981` on the held-out map, with a Cohen's kappa of
`0.990` and `0.964`.
