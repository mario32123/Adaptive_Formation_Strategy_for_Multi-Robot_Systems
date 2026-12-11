# Deployed networks of the Formation Selector

This folder holds the two Formation Selectors used in the article, with their 17 weights and
biases. One network was deployed on the EVA robots in CoppeliaSim, and the other on the three
Pioneer 3-AT robots of the physical experiment.

| File | Content |
| --- | --- |
| [deployed_networks.csv](deployed_networks.csv) | The 17 weights and biases of each network in full precision, with its normalization and its origin |
| [deployed_network.py](deployed_network.py) | Evaluates either network, prints its equations and checks the accuracy of the EVA network |

## The network

Each network is a multilayer perceptron with three inputs, two hidden neurons and three
outputs. The inputs are the free area and the two free spans around the leader, each divided
by a constant of the robot.

```
a = Area / area_divisor_m2      x = x_max / span_divisor_m      y = y_max / span_divisor_m

u1 = w0 a + w1 x + w2 y + w3        h1 = 1 / (1 + exp(-u1))
u2 = w4 a + w5 x + w6 y + w7        h2 = 1 / (1 + exp(-u2))

z1 = w8  h1 + w9  h2 + w10          n-gon
z2 = w11 h1 + w12 h2 + w13          Line-x
z3 = w14 h1 + w15 h2 + w16          Line-y
```

The chosen formation is the output with the largest value. A softmax of the three outputs
gives their probabilities.

Each network was trained with PSO in 32 independent runs, and the run with the lowest final
cross-entropy loss was deployed.

| | EVA | Pioneer 3-AT |
| --- | --- | --- |
| Robots in the formation | 3 | 3 |
| Nominal spacing | 0.30 m | 1.162 m |
| Divisor of the area | 100 m² | 625.5 m² |
| Divisor of the spans | 10 m | 26.45 m |
| Deployed run | 27 of 32 | 9 of 32 |
| Final cross-entropy loss | 0.054 | 0.048 |

## The equations with three decimals

These are the values printed in the article. `python deployed_network.py --equations` prints
them from the CSV file.

**EVA**, with a = Area / 100 m², x = x_max / 10 m and y = y_max / 10 m.

```
u1 = -33.802 a - 14.245 x +  0.582 y + 3.017
u2 =  -7.792 a +  1.640 x - 36.522 y + 2.552
z1 = -15.139 h1 -  9.209 h2 -  3.467     n-gon
z2 =  23.572 h1 + 35.252 h2 - 33.478     Line-x
z3 =  39.380 h1 - 23.857 h2 - 17.729     Line-y
```

**Pioneer 3-AT**, with a = Area / 625.5 m², x = x_max / 26.45 m and y = y_max / 26.45 m.

```
u1 =   0.794 a +  0.079 x - 29.244 y + 0.637
u2 =  -8.325 a - 26.180 x +  1.190 y + 2.100
z1 = -36.650 h1 -  4.660 h2 -  6.821     n-gon
z2 =  36.987 h1 + 14.189 h2 - 15.756     Line-x
z3 = -36.299 h1 + 37.371 h2 - 14.424     Line-y
```

## How to use it

```bash
python deployed_network.py --network eva --area 40 --x-max 1.2 --y-max 3.0
python deployed_network.py --network pioneer_3robots --area 8 --x-max 4.0 --y-max 2.0
python deployed_network.py --equations
python deployed_network.py --check
```

The area is given in m² and the spans in m. The `--check` option classifies the samples of the
EVA network and compares its accuracy with the article.

| Set | Samples | Accuracy |
| --- | --- | --- |
| Training set | 618 | 0.971 |
| Three test scenarios | 582 | 0.978 |
| Test set of the article | 25,411 | 0.961 |

The test set of the article joins the three test scenarios with the 50 random and the 43
designed layouts of [../generalization_test](../generalization_test). The test set of the
Pioneer network is the map of the laboratory, which is kept in the branch
`Pioneer_implementation` together with the code of that experiment. There its accuracy is
0.981.

## Where the weights come from

- **EVA.** Run 27 of
  [../results_bio_inspired_selector_controller/Formation_Selector_PSO.csv](../results_bio_inspired_selector_controller/Formation_Selector_PSO.csv),
  which is the file the controller reads in CoppeliaSim.
- **Pioneer 3-AT.** Run 9 of
  `Selector_Controller_Bio-inspired/results_bio_inspired_selector_controller/Formation_Selector_PSO_3robots.csv`
  in the branch `Pioneer_implementation`, which is the file the robots load at launch. That
  branch also holds a second network for a team of two robots, which the article does not use.
