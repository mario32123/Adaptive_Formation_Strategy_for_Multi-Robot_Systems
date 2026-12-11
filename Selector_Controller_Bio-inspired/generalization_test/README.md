# Generalization test of the Formation Selector

This folder shows the layouts on which the deployed Formation Selector was evaluated beyond
its training layouts. In the article, the test set joins the three test scenarios with the 50
random and the 43 designed layouts of this folder. The grid of the descriptor plane was a
further check, and it is not part of the test set of the article. None of these samples was
used for training, and the network was not retrained. It is the network whose weights are
stored in `../results_bio_inspired_selector_controller/Formation_Selector_PSO.csv` and
explained in [../deployed_networks](../deployed_networks).

Each figure is a vector PDF, so it can be zoomed without losing resolution. The PNG files
are previews of the same figures.

| File | Content |
| --- | --- |
| [random_layouts_50.pdf](random_layouts_50.pdf) | The 50 random layouts |
| [designed_layouts_43.pdf](designed_layouts_43.pdf) | The 43 designed layouts, in six families |
| [descriptor_plane_grid.pdf](descriptor_plane_grid.pdf) | The dense grid of the descriptor plane |
| [random_layouts_samples.csv](random_layouts_samples.csv) | Every sample of the random layouts, with its label and the decision of the network |
| [designed_layouts_samples.csv](designed_layouts_samples.csv) | Every sample of the designed layouts, with its label and the decision of the network |

In the two CSV files, `area` is in m² and `x_max` and `y_max` are in m. `formation` and
`label` give the formation of the geometric rule, as a name and as an index (0 n-gon, 1 Line-x,
2 Line-y), `prediction` is the formation chosen by the network and `correct` is 1 when the two
agree. `x` and `y` are the position of the sample on the floor.

## How the samples were built

Every layout is a floor of 10 x 10 m closed by walls. The samples are taken in the same way
as those of the training and test sets of the article. A grid of 0.5 m covers the floor, and
the points where the body of a robot does not fit are discarded. At each remaining point the
three descriptors (free area, `x_max` and `y_max`) are computed, with the spans bounded at
12 m. The label is the formation given by the geometric rule for three robots spaced 0.30 m
apart, with thresholds at 0.438, 0.738 and 1.038 m, and points where no formation fits are
discarded.

- **Random layouts.** Each floor holds 4 to 12 obstacles placed at random with a fixed seed.
  An obstacle is a machine of 0.5 to 3.0 m per side or, with probability 0.3, a rack 0.3 to
  0.6 m thick and 2 to 6 m long. Obstacles may overlap, which produces irregular shapes.
- **Designed layouts.** Six families of an industrial floor.
  - (a) Rows of machines in a brick pattern, with aisles of 0.90 to 2.00 m and blocks of
    1.0 to 3.0 m.
  - (b) Corridors closed at their ends, whose widths bracket a threshold of the rule and whose
    lengths range from 2 to 8 m.
  - (c) X, T and L-T junctions of corridors of different widths. In the panel titles, v and h
    are the widths of the vertical and horizontal corridors.
  - (d) Four rooms joined by doors of 0.8 to 2.0 m, with machines inside.
  - (e) Fields of pillars of 0.3 m at pitches of 1.0 to 2.0 m.
  - (f) Obstacles that are not rectangles, namely L and U machines, round tanks and diagonal
    conveyors.
- **Grid of the descriptor plane.** It is not a layout. The two spans range from 0.44 to
  10 m, more densely around the thresholds, and the free area is set to 100, 70 and 40 % of
  the rectangle of the spans.

## How to read the figures

In the layouts, obstacles are grey and each sample is a dot in the color of its label, blue
for the n-gon, orange for Line-x and green for Line-y. A black cross marks a sample that the
network classified differently from the rule. The title of each panel gives the accuracy of
the network on that layout and its number of errors. In the grid, each panel is the plane of
the two spans at one share of free area, with the same marks.

## Results

The metrics are computed over all the samples of each set.

| Set | Samples | Distinct pairs of spans | Accuracy | Majority baseline | Macro F1 | Cohen's kappa |
| --- | --- | --- | --- | --- | --- | --- |
| 50 random layouts | 13,933 | 1,604 | 0.980 | 0.971 | 0.859 | 0.736 |
| 43 designed layouts | 10,896 | 666 | 0.936 | 0.872 | 0.874 | 0.759 |
| Grid of the descriptor plane | 12,423 | 4,141 | 0.755 | 0.554 | 0.783 | 0.622 |
| Test set of the article, the three test scenarios with the random and designed layouts | 25,411 | 2,168 | 0.961 | 0.923 | 0.880 | 0.773 |

The accuracy on the random layouts is misleading, because 97 % of their samples are labeled
n-gon, so the macro F1 and Cohen's kappa are the measures to compare. Most errors are n-gon
samples assigned to Line-y when both spans are moderate, between about 1 and 5 m, a
combination missing from the training set. When both spans exceed 1.038 m all three
formations fit, so in most of these errors the network chooses a single file that also fits
instead of the preferred formation. A formation that does not fit was chosen in 9 of the
13,933 random samples and in 108 of the 10,896 designed samples, always with a span 0.04 to
0.09 m short of a threshold.

![Random layouts](random_layouts_50.png)

![Designed layouts](designed_layouts_43.png)

![Grid of the descriptor plane](descriptor_plane_grid.png)
