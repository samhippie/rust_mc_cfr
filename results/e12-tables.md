# E12 tables

## Big games, longer (Q2)

E11's six games of 0.3 to 8.4 million nodes, 2.5 to 25 times longer than E11's 2,000 iterations (checks counted as iterations). log10 NashConv, the better of the average (or restart point) and the last iterate. "Quarter" and "half" scale the prediction (`/guess:cur:1:0.25`, `:0.5`).

| Game | Rule | 2,000 | 5,000 | 10,000 | 20,000 | 50,000 | Restarts | Hours |
|---|---|---|---|---|---|---|---|---|
| `goofspiel:6:order=fixed` | pdcfr+ | -5.33 | -9.95 |  |  |  |  | 0.31 |
| `goofspiel:6:order=fixed` | R | -4.38 | -5.89 |  |  |  | 14 | 0.33 |
| `goofspiel:6:order=fixed` | R/sparse | -5.76 | -14.90 |  |  |  | 23 | 0.33 |
| `goofspiel:6:order=fixed` | R/sparse, quarter | -4.81 | -5.76 |  |  |  | 11 | 0.32 |
| `goofspiel:6:order=fixed` | R/sparse, half | -5.48 | -5.48 |  |  |  | 6 | 0.32 |
| `goofspiel:6:order=fixed` | pdcfr+, half | -5.32 | -7.05 |  |  |  |  | 0.30 |
| `liars-dice:sides=8` | pdcfr+ | -3.42 | -4.18 | -5.16 |  |  |  | 0.66 |
| `liars-dice:sides=8` | R | -3.34 | -3.96 | -5.88 |  |  | 14 | 0.68 |
| `liars-dice:sides=8` | R/sparse | -3.32 | -4.40 | -4.97 |  |  | 12 | 0.70 |
| `liars-dice:sides=8` | R/sparse, quarter | -3.78 | -4.55 | -6.98 |  |  | 15 | 0.75 |
| `liars-dice:sides=8` | R/sparse, half | -4.17 | -5.05 | -11.07 |  |  | 24 | 0.78 |
| `liars-dice:sides=8` | pdcfr+, half | -4.54 | -5.21 | -6.09 |  |  |  | 0.66 |
| `leduc:ranks=13` | pdcfr+ | -3.63 | -4.19 | -5.19 | -5.77 |  |  | 0.12 |
| `leduc:ranks=13` | R | -3.41 | -3.88 | -4.66 | -6.00 |  | 15 | 0.13 |
| `leduc:ranks=13` | R/sparse | -3.73 | -4.18 | -5.12 | -5.97 |  | 11 | 0.12 |
| `leduc:ranks=13` | R/sparse, quarter | -4.49 | -4.69 | -5.77 | -6.03 |  | 9 | 0.13 |
| `leduc:ranks=13` | R/sparse, half | -3.94 | -4.60 | -5.60 | -6.10 |  | 9 | 0.13 |
| `leduc:ranks=13` | pdcfr+, half | -3.93 | -4.35 | -5.39 | -5.96 |  |  | 0.12 |
| `liars-dice:sides=7` | pdcfr+ | -3.08 | -4.51 | -5.47 | -6.03 |  |  | 0.24 |
| `liars-dice:sides=7` | R | -3.12 | -3.75 | -8.78 | -15.00 |  | 34 | 0.28 |
| `liars-dice:sides=7` | R/sparse | -3.39 | -3.71 | -6.91 | -14.46 |  | 32 | 0.28 |
| `liars-dice:sides=7` | R/sparse, quarter | -4.03 | -5.74 | -7.07 | -7.39 |  | 15 | 0.29 |
| `liars-dice:sides=7` | R/sparse, half | -3.93 | -4.56 | -5.98 | -6.93 |  | 12 | 0.27 |
| `liars-dice:sides=7` | pdcfr+, half | -3.70 | -4.50 | -5.65 | -6.45 |  |  | 0.26 |
| `leduc:ranks=10` | pdcfr+ | -3.52 | -4.05 | -4.92 | -5.37 | -6.05 |  | 0.14 |
| `leduc:ranks=10` | R | -3.28 | -3.73 | -4.57 | -5.07 | -5.82 | 18 | 0.14 |
| `leduc:ranks=10` | R/sparse | -3.61 | -3.83 | -4.72 | -5.13 | -6.04 | 8 | 0.14 |
| `leduc:ranks=10` | R/sparse, quarter | -3.80 | -4.18 | -5.19 | -5.52 | -8.62 | 15 | 0.14 |
| `leduc:ranks=10` | R/sparse, half | -3.80 | -4.26 | -5.28 | -5.44 | -7.39 | 12 | 0.14 |
| `leduc:ranks=10` | pdcfr+, half | -3.91 | -4.18 | -5.30 | -5.40 | -7.26 |  | 0.14 |
| `liars-dice:dice=2-1:sides=4` | pdcfr+ | -4.45 | -5.37 | -8.49 | -11.91 | -15.00 |  | 0.14 |
| `liars-dice:dice=2-1:sides=4` | R | -4.01 | -4.75 | -8.14 | -8.14 | -15.00 | 12 | 0.14 |
| `liars-dice:dice=2-1:sides=4` | R/sparse | -4.72 | -5.92 | -7.00 | -7.00 | -15.00 | 17 | 0.13 |
| `liars-dice:dice=2-1:sides=4` | R/sparse, quarter | -4.29 | -9.94 | -15.00 | -15.00 | -15.00 | 26 | 0.14 |
| `liars-dice:dice=2-1:sides=4` | R/sparse, half | -5.47 | -5.80 | -6.00 | -6.28 | -8.45 | 11 | 0.14 |
| `liars-dice:dice=2-1:sides=4` | pdcfr+, half | -4.47 | -5.47 | -8.46 | -11.80 | -15.00 |  | 0.14 |

**At each game's budget**, the ratio of NashConv as a geometric mean over the games both rules ran (in brackets: games ahead by 10 times or more, behind by 10 times or more)

| Rule | Against | Ratio | Ahead | Behind |
|---|---|---|---|---|
| R/sparse, quarter | R/sparse | 85 | 2 | 2 |
| R/sparse, quarter | pdcfr+ | 0.501 | 3 | 1 |
| R/sparse, half | R/sparse | 452 | 2 | 3 |
| R/sparse, quarter | R/sparse, half | 0.188 | 2 | 1 |
| pdcfr+, half | pdcfr+ | 1.06 | 1 | 1 |
| R/sparse | pdcfr+ | 0.00589 | 2 | 0 |

**When the restarts came** (iteration of each restart, R/sparse)

- `goofspiel:6:order=fixed`: 23 restarts, at 19, 28, 47, 66, 108, 723, 1,286, 1,380, 1,422, 1,633, 1,696, 1,738 ...
- `liars-dice:sides=8`: 12 restarts, at 9, 18, 81, 397, 416, 1,482, 1,491, 1,702, 2,018, 3,084, 3,400, 5,798
- `leduc:ranks=13`: 11 restarts, at 6, 9, 22, 85, 113, 326, 642, 853, 12,993, 13,204, 14,812
- `liars-dice:sides=7`: 32 restarts, at 9, 15, 57, 268, 331, 1,932, 2,248, 7,643, 7,959, 8,433, 8,907, 9,223 ...
- `leduc:ranks=10`: 8 restarts, at 8, 21, 63, 69, 210, 238, 5,727, 5,938
- `liars-dice:dice=2-1:sides=4`: 17 restarts, at 9, 28, 56, 687, 784, 878, 1,589, 1,593, 3,877, 7,474, 9,073, 36,383 ...

**When the restarts came** (iteration of each restart, R/sparse, quarter)

- `goofspiel:6:order=fixed`: 11 restarts, at 13, 22, 28, 56, 98, 126, 600, 741, 952, 1,046, 2,112
- `liars-dice:sides=8`: 15 restarts, at 9, 18, 60, 79, 395, 399, 873, 1,014, 1,725, 1,936, 3,002, 3,713 ...
- `leduc:ranks=13`: 9 restarts, at 4, 44, 642, 1,353, 1,447, 1,921, 4,319, 5,385, 17,523
- `liars-dice:sides=7`: 15 restarts, at 9, 22, 64, 73, 784, 787, 1,197, 1,908, 2,119, 2,529, 2,670, 3,144 ...
- `leduc:ranks=10`: 15 restarts, at 4, 33, 169, 380, 399, 3,996, 4,207, 4,418, 31,728, 31,733, 31,736, 31,877 ...
- `liars-dice:dice=2-1:sides=4`: 26 restarts, at 9, 22, 41, 104, 113, 176, 387, 429, 492, 633, 2,567, 2,609 ...

## How far a tiny perturbation moves a run (Q1)

Each rule run five times per game: as is, and with its regrets scaled by 1 - k 10^-12 (k = 1 to 4) after the first iteration (`/initial:F`). Per game, the spread of log10 NashConv at 5,000 iterations over the five.

| Rule | Games | Spread above 0.1 | Above 1 | Above 3 | Median spread | Largest |
|---|---|---|---|---|---|---|
| pdcfr+ | 192 | 10% | 1% | 1% | 0.00 | 11.6 |
| R/sparse | 192 | 12% | 1% | 0% | 0.00 | 1.4 |

**The unperturbed runs where R/sparse ended 10 times or more behind `pdcfr+`** (3 games): over the 25 pairings of the five runs of each, how often R/sparse is still 10 times behind, and the medians

| Game | Unperturbed gap | Pairings still behind | R/sparse median | `pdcfr+` median | R/sparse spread | `pdcfr+` spread |
|---|---|---|---|---|---|---|
| `liars-dice:sides=5:dice=1-1:wild=1` | 7.9 | 100% | -5.6 | -13.5 | 0.8 | 0.0 |
| `signal:seed=4` | 10.2 | 100% | -4.7 | -15.0 | 0.0 | 0.1 |
| `signal:seed=43` | 2.3 | 100% | -4.7 | -6.7 | 0.0 | 0.5 |

Medians over the five runs: R/sparse behind `pdcfr+` by 10 times or more on 3 of 192 games (unperturbed: 3), ahead by 10 times or more on 34 (unperturbed: 34).

## Each restart's own effect (Q1)

R/sparse capped at K restarts against capped at K - 1, at 5,000 iterations: the change in log10 NashConv that restart K brings when it is the last (negative is better).

2542 restarts on 191 games.

| Effect | Restarts | Share |
|---|---|---|
| better by 1,000 times or more | 16 | 1% |
| better by 10 to 1,000 times | 63 | 2% |
| better by 1.26 to 10 times | 316 | 12% |
| within 1.26 times | 1988 | 78% |
| worse by 1.26 to 10 times | 131 | 5% |
| worse by 10 to 1,000 times | 20 | 1% |
| worse by 1,000 times or more | 8 | 0% |

**Telling a restart's effect beforehand**

Harmful: 10 times worse or more at 5,000 iterations (28 of 2542); helpful: 10 times better or more (79). In games whose five perturbed runs spread over more than a factor of 10, 12% of restarts are harmful and 4% helpful (25 restarts); elsewhere 1% and 3% (2517).

Each feature's AUC for harmful against the rest (0.5 is chance; below 0.5 means the feature runs the other way):

| Feature | Half A | Half B |
|---|---|---|
| `gain` | 0.56 | 0.43 |
| `edge` | 0.43 | 0.52 |
| `level` | 0.74 | 0.49 |
| `extrapolated_kind` | 0.42 | 0.49 |
| `log_spread` | 0.50 | 0.22 |
| `log_count` | 0.47 | 0.48 |
| `log_step` | 0.41 | 0.47 |
| `k` | 0.35 | 0.56 |
| `distance` | 0.74 | 0.49 |
| `added` | 0.50 | 0.50 |
| `dropped` | 0.59 | 0.47 |
| `flips` | 0.76 | 0.45 |

A depth-2 tree fit on half A: AUC on half B 0.48; it flags 19% of half B's restarts, of which 1% are harmful (base rate 1%) and 1% helpful.

## Restarts without exact checks (Q3)

Full passes, 192 mixed games, 5,000 iterations (exact checks counted as iterations; the cheap triggers make none). Ratios are of NashConv to `pdcfr+`'s, on half B.

| Rule | Mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |
|---|---|---|---|---|---|---|
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | -12.79 | 0.0659 | 26% | 14% | 190 | 67 |
| `pdcfr+/restart-avg:0.5:1.5/sparse` | -12.10 | 0.326 | 22% | 21% | 182 | 61 |
| `pdcfr+/restart-avg:0.5:1.5/sparse/trigger:bound` | -11.88 | 0.53 | 28% | 20% | 1.19e+10 | 57 |
| `pdcfr+/restart-avg:0.5:1.5/sparse/trigger:double` | -11.68 | 0.847 | 22% | 23% | 7.73e+05 | 55 |
| `pdcfr+/restart-avg:0.5:1.5/trigger:bound` | -11.47 | 1.37 | 22% | 29% | 1.17e+07 | 52 |
| `pdcfr+` | -11.61 | 1 | 0% | 0% | 1 | 55 |

## Scaling the regrets down at a restart (`/rescale`)

R/sparse with `/rescale` on the 192 mixed games at 5,000 iterations: NashConv ratios as geometric means.

| Half | Against R/sparse | Ahead of it | Behind it | Against `pdcfr+` | At the floor (R/sparse) |
|---|---|---|---|---|---|
| A | 15.9 | 4% | 32% | 3.29 | 61 (66) |
| B | 74.5 | 3% | 47% | 4.91 | 48 (67) |

On `liars-dice:dice=2-1:sides=4` (NashConv, the better of the average's and the last iterate's):

| Iterations | `pdcfr+` | R/sparse | R/sparse with `/rescale` |
|---|---|---|---|
| 1,000 | 1.2e-04 | 1.6e-04 | 8.5e-04 |
| 3,162 | 4.3e-06 | 1.2e-06 | 1.2e-04 |
| 5,623 | 2.9e-07 | 7.9e-07 | 5.9e-06 |
| 10,000 | 3.2e-09 | 1.0e-07 | 5.9e-06 |
| 17,783 | 1.2e-12 | 1.0e-07 | 6.3e-08 |
| 20,000 | 1.2e-12 | 1.0e-07 | 2.4e-08 |

## Restarts under sampling (Q3)

`dcfr:2:0.5:1/predict`, outcome sampling with the predictive baseline, batch 1,000; E5's 16-game panel, seeds 1-5, 10^8 nodes (exact checks cost two passes over the tree each, in the budget). Ratios are of NashConv to the rule without restarts, over games and seeds; the interval is a 95% bootstrap over games, the test a Wilcoxon signed-rank test over the 80 pairs.

| Rule | Mean log10 | Geo. mean ratio | 95% interval | Wilcoxon p | Games ahead | Runs ahead | Behind | Worst | Best |
|---|---|---|---|---|---|---|---|---|---|
| `dcfr:2:0.5:1/predict` | -3.10 | 1 | | | | | | | |
| `dcfr:2:0.5:1/predict/restart-avg:0.5:1.5` | -3.20 | 0.805 | 0.651 to 0.957 | 0.04 | 11 of 16 | 52% | 36% | 2.8 | 0.121 |
| `dcfr:2:0.5:1/predict/restart-avg:0.5:1.5/trigger:double` | -3.14 | 0.923 | 0.798 to 1.03 | 0.12 | 12 of 16 | 55% | 35% | 11.2 | 0.036 |

Restarts per run (the panel rerun for seed 1 with every check logged, which repeats the runs above exactly): `dcfr:2:0.5:1/predict/restart-avg:0.5:1.5` median 6 (from 4 to 8), exact checks median 84; `dcfr:2:0.5:1/predict/restart-avg:0.5:1.5/trigger:double` median 9 (from 8 to 10), no exact checks

## Why some stalled games resist restarts (Q4)

E11's 69 stalled games, scored by NashConv over the payoff range at 50,000 iterations; 1e-13 or less counts as solved (the solver's own floor is 1e-15 of the range). 14 games are short of it under both restart rules ("hard").

| Rule | Solved at 50,000, of 69 |
|---|---|
| R/sparse | 54 |
| R | 53 |
| pdcfr+ | 31 |
| pcfr+ | 28 |

**What sets the hard games apart.** Each measure over the payoff range; the last column counts the solved games at or below the hardest game's value (fewer is a cleaner split).

| Measure | Games | Hard: median, largest | Solved: median | Solved at or below the hard games' largest |
|---|---|---|---|---|
| Smallest margin (LP equilibrium; this round) | 53 (14 hard) | 8.2e-07, 5.3e-06 | 2.1e-05 | 12 of 39 |
| Sharpness at the points PDCFR+ visits (this round) | 58 (14 hard) | 1.3e-05, 3.0e-05 | 3.6e-05 | 20 of 44 |
| Sharpness from the LP's near-optimal ranges (E9) | 39 (7 hard) | 2.5e-05, 8.9e-05 | 5.4e-05 | 22 of 32 |
| Sharpness stand-in from a 1,000-iteration trace (E10) | 69 (14 hard) | 5.6e-04, 1.1e-03 | 1.6e-03 | 21 of 55 |

The margin is how far the closest unplayed action falls short of the best, in counterfactual value with a best response below it, at the LP's equilibrium (exact there: the LP solutions' NashConv is at most 6e-16 of the range); actions within 1e-11 count as ties, not margins. At 50,000 iterations R/sparse is at 0.03 to 2.5 times the margin on the hard games (median 0.16).

**They converge in the end.** The 14 hard games run to a million iterations: log10 NashConv over the payoff range, and the first checkpoint at 1e-13 or less (checkpoints are a factor 1.78 apart).

| Game | Margin | Rule | 50,000 | 100,000 | 200,000 | 500,000 | 1,000,000 | Solved by |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=53` | 6.9e-08 | pdcfr+ | -7.1 | -7.1 | -7.5 | -7.6 | -17.0 | 1,000,000 |
| `duel:seed=53` |  | R/sparse | -7.1 | -7.1 | -7.5 | -7.6 | -17.0 | 1,000,000 |
| `leduc:cap=1` | 5.3e-06 | pdcfr+ | -6.7 | -7.1 | -7.5 | -7.8 | -16.4 | 1,000,000 |
| `leduc:cap=1` |  | R/sparse | -6.7 | -7.1 | -7.5 | -7.9 | -16.3 | 562,341 |
| `leduc+skew:2:883+drop:0.25:838` | 3.9e-07 | pdcfr+ | -6.9 | -16.9 | -16.8 | -16.7 | -16.6 | 100,000 |
| `leduc+skew:2:883+drop:0.25:838` |  | R/sparse | -6.8 | -16.9 | -16.8 | -17.0 | -17.0 | 100,000 |
| `signal:seed=30` | 6.9e-07 | pdcfr+ | -6.5 | -6.9 | -7.0 | -7.6 | -8.5 | not yet |
| `signal:seed=30` |  | R/sparse | -6.4 | -6.9 | -7.0 | -7.5 | -14.9 | 1,000,000 |
| `leduc:bets=2-2` | 9.5e-07 | pdcfr+ | -6.8 | -7.5 | -8.0 | -8.3 | -8.9 | not yet |
| `leduc:bets=2-2` |  | R/sparse | -6.6 | -7.4 | -8.2 | -8.2 | -8.8 | not yet |
| `leduc+noise:0.1:953+skew:2:122` | 2.9e-08 | pdcfr+ | -6.8 | -7.4 | -7.7 | -8.0 | -8.3 | not yet |
| `leduc+noise:0.1:953+skew:2:122` |  | R/sparse | -6.8 | -7.3 | -7.5 | -7.9 | -8.3 | not yet |
| `signal:seed=34` | 2.3e-06 | pdcfr+ | -6.9 | -6.9 | -9.1 | -15.3 | -16.6 | 316,228 |
| `signal:seed=34` |  | R/sparse | -7.0 | -7.0 | -7.7 | -16.4 | -16.6 | 316,228 |
| `signal:seed=63` | 1.2e-06 | pdcfr+ | -6.8 | -7.7 | -9.1 | -10.2 | -11.3 | not yet |
| `signal:seed=63` |  | R/sparse | -7.0 | -7.6 | -8.4 | -8.8 | -9.5 | not yet |
| `duel:seed=27` | 1.6e-08 | pdcfr+ | -6.7 | -7.4 | -7.8 | -8.3 | -8.6 | not yet |
| `duel:seed=27` |  | R/sparse | -6.7 | -7.7 | -13.1 | -14.2 | -14.2 | 177,828 |
| `signal:seed=19` | 2.0e-06 | pdcfr+ | -6.3 | -6.6 | -6.8 | -7.2 | -7.8 | not yet |
| `signal:seed=19` |  | R/sparse | -6.2 | -6.6 | -6.8 | -7.3 | -7.8 | not yet |
| `signal:seed=890+skew:1:891` | 1.3e-06 | pdcfr+ | -6.3 | -8.0 | -9.6 | -11.2 | -16.6 | 562,341 |
| `signal:seed=890+skew:1:891` |  | R/sparse | -6.6 | -16.1 | -16.4 | -16.4 | -16.2 | 100,000 |
| `signal:seed=5` | 1.8e-06 | pdcfr+ | -7.1 | -14.3 | -16.7 | -16.0 | -15.7 | 100,000 |
| `signal:seed=5` |  | R/sparse | -7.1 | -16.1 | -16.9 | -15.9 | -15.9 | 100,000 |
| `signal:seed=9` | 3.7e-07 | pdcfr+ | -6.6 | -8.7 | -9.0 | -9.2 | -9.5 | not yet |
| `signal:seed=9` |  | R/sparse | -6.6 | -8.8 | -9.3 | -9.3 | -9.6 | not yet |
| `duel:seed=51` | 1.0e-07 | pdcfr+ | -6.9 | -7.0 | -16.5 | -16.4 | -16.2 | 177,828 |
| `duel:seed=51` |  | R/sparse | -6.9 | -7.0 | -16.4 | -16.6 | -16.6 | 177,828 |

Where both have converged (7 games), R/sparse gets there at 0.18 to 1.00 times `pdcfr+`'s iterations (median 1.00). Solved by a million iterations: 7 games under `pdcfr+`, 9 under R/sparse.

Within the hard games, nothing measured predicts how long the plateau lasts: Kendall's tau of the first iteration either rule reaches 1e-13 (not yet counts as last) with

- smallest margin (LP equilibrium; this round): -0.05 (p 0.82, 14 games)
- sharpness at the points PDCFR+ visits (this round): +0.10 (p 0.65, 14 games)
- sharpness from the LP's near-optimal ranges (E9): +0.05 (p 0.88, 7 games)
- sharpness stand-in from a 1,000-iteration trace (E10): +0.24 (p 0.26, 14 games)
- sequences per player: -0.09 (p 0.69, 14 games)

**The plateau ends when the support settles.** PDCFR+ in the prototype until its last iterate is at 1e-13 of the range: at 16 checkpoints a decade, the sequences it plays (behaviour probability above 1e-9) where its final iterate doesn't, or the reverse, at infosets the final iterate reaches, and its L1 distance to the final plans.

| Game | Collapse | Support last changes | Wrong sequences at 1,000, at half the collapse | Distance at 1,000, at half the collapse | Last iterate's NashConv at half the collapse |
|---|---|---|---|---|---|
| `duel:seed=53` | 700,211 | 700,211 | 2, 1 | 2.06, 0.93 | 2.4e-08 |
| `leduc+skew:2:883+drop:0.25:838` | 62,555 | 62,555 | 5, 1 | 0.48, 0.04 | 2.5e-04 |
| `leduc:cap=1` | 795,011 | 543,178 | 7, 0 | 2.42, 0.02 | 6.2e-05 |
| `signal:seed=5` | 95,660 | 72,069 | 8, 0 | 1.44, 0.08 | 6.7e-05 |
| `signal:seed=34` | 296,932 | 168,537 | 5, 2 | 1.64, 0.08 | 1.2e-04 |

**Given the support, PDCFR+ needs no plateau, where that can be tested.** PDCFR+ on the game cut down to the actions the LP's equilibrium plays or ties (at the infosets it reaches), and on that game with the equilibrium's play fixed where the other player's equilibrium play doesn't reach; NashConv in the full game, 20,000 iterations at most:

| Game | Full game | Cut down | Cut down, unreached play fixed |
|---|---|---|---|
| `duel:seed=53` | 8.8e-08 at 20,000 | 1.6e-14 at 207 | 1.6e-14 at 207 |
| `leduc:cap=1` | 9.3e-07 at 20,000 | 6.4e-03 at 20,000 | 3.9e-03 at 20,000 |
| `leduc+skew:2:883+drop:0.25:838` | 7.6e-07 at 20,000 | 3.2e-03 at 20,000 | 1.5e-02 at 20,000 |

Where the cut-down runs stall, the cut-down game has equilibria the full game doesn't: these games' equilibria aren't unique (by the LP's ranges), and without the actions taken out the other player's strategy is free to move where those actions would have punished it. Only where taking actions out leaves the equilibrium in place does the test say anything.

At 5,000 iterations (prototype, 34 games of up to 337 sequences) the midpoint of the last two iterates beats the last iterate by 10 times or more on 2 of 5 hard games and 4 of 29 solved ones: early on, cycling isn't confined to them.

## The plateau: a cycle or a drift (Q4)

PDCFR+ in the prototype for 20,000 iterations, then NashConv over the range of the iterates at T and T+1, of their midpoint and of the average up to T (weighted by iteration), and how far the realisation plans move (L1) from T in one iteration and in two. A cycle of period two moves far in one and comes back in two.

| Game | Last iterate (T, T+1) | Midpoint | Average | Moves in one, in two | Kind |
|---|---|---|---|---|---|
| `duel:seed=53` | 8.9e-08, 8.9e-08 | 8.9e-08 | 8.8e-08 | 6.4e-06, 1.3e-05 | drift |
| `leduc:cap=1` | 1.3e-04, 2.0e-04 | 6.0e-07 | 9.3e-07 | 1.4e-01, 5.5e-05 | cycle |
| `leduc+skew:2:883+drop:0.25:838` | 2.7e-04, 2.9e-04 | 3.3e-07 | 7.6e-07 | 1.3e-01, 2.7e-06 | cycle |
| `signal:seed=30` | 6.7e-04, 7.2e-04 | 6.8e-05 | 1.7e-06 | 9.7e-01, 6.7e-02 | cycle |
| `leduc:bets=2-2` | 2.6e-06, 2.5e-06 | 2.5e-06 | 2.8e-07 | 4.5e-04, 9.1e-04 | drift |
| `leduc+noise:0.1:953+skew:2:122` | 1.9e-04, 1.1e-04 | 1.5e-05 | 3.6e-06 | 7.6e-02, 8.9e-03 | cycle |
| `signal:seed=34` | 2.5e-04, 1.9e-04 | 5.7e-07 | 5.2e-07 | 2.6e-01, 3.5e-04 | cycle |
| `signal:seed=63` | 1.1e-04, 7.3e-05 | 1.2e-05 | 6.7e-07 | 1.0e-01, 4.4e-03 | cycle |
| `duel:seed=27` | 3.9e-06, 3.9e-06 | 3.9e-06 | 4.1e-07 | 1.3e-03, 2.7e-03 | drift |
| `signal:seed=19` | 5.2e-04, 4.2e-04 | 1.3e-04 | 1.1e-06 | 6.4e-01, 4.3e-02 | cycle |
| `signal:seed=890+skew:1:891` | 1.3e-04, 1.2e-04 | 1.2e-05 | 6.2e-07 | 3.3e-01, 4.6e-03 | cycle |
| `signal:seed=5` | 2.8e-04, 2.9e-04 | 1.8e-07 | 6.3e-07 | 7.3e-01, 1.8e-04 | cycle |
| `signal:seed=9` | 6.6e-05, 1.5e-04 | 6.2e-07 | 1.2e-06 | 3.3e-01, 5.2e-04 | cycle |
| `duel:seed=51` | 1.3e-07, 1.3e-07 | 1.3e-07 | 7.7e-07 | 3.8e-05, 7.5e-05 | drift |

10 of 14 cycle: the midpoint beats the better of the two iterates by 3 to 1555 times.

The same check with other predictions (`MODE=... check`): the model of one infoset says half the prediction still cycles where the regret's sensitivity over the regret sum is above 1, and no prediction only above 2.

| Game | Prediction | Last iterate (T, T+1) | Midpoint | Moves in one, in two | Kind |
|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | as published | 2.7e-04, 2.9e-04 | 3.3e-07 | 1.3e-01, 2.7e-06 | cycle |
| `leduc+skew:2:883+drop:0.25:838` | none | 2.1e-04, 2.9e-04 | 1.8e-04 | 9.0e-02, 1.5e-01 | drift |
| `leduc+skew:2:883+drop:0.25:838` | half | 2.8e-04, 2.5e-04 | 4.0e-07 | 6.8e-02, 4.0e-04 | cycle |
| `leduc:cap=1` | as published | 1.3e-04, 2.0e-04 | 6.0e-07 | 1.4e-01, 5.5e-05 | cycle |
| `leduc:cap=1` | none | 2.0e-04, 1.6e-04 | 1.6e-04 | 4.6e-02, 7.5e-02 | drift |
| `leduc:cap=1` | half | 6.0e-05, 1.1e-04 | 1.2e-05 | 5.8e-02, 1.1e-03 | cycle |
| `signal:seed=30` | as published | 6.7e-04, 7.2e-04 | 6.8e-05 | 9.7e-01, 6.7e-02 | cycle |
| `signal:seed=30` | none | 2.7e-05, 2.4e-05 | 2.5e-05 | 1.3e-02, 2.8e-02 | drift |
| `signal:seed=30` | half | 5.3e-04, 4.8e-04 | 4.6e-05 | 6.8e-01, 4.4e-02 | cycle |

The last iterate lags the average far more often on the hard games (E11's runs of `pdcfr+` on the 69 stalled games; games already within 1e-11 of the range left out):

| Iterations | Hard: median last / average, at least 100 times | Solved: median, at least 100 times |
|---|---|---|
| 1,000 | 45, 0 of 14 | 7, 4 of 55 |
| 3,162 | 91, 5 of 14 | 14, 10 of 51 |
| 10,000 | 155, 9 of 14 | 10, 6 of 38 |

**A restart doesn't break the cycle; a larger regret sum at the restart can.** PDCFR+ to 20,000 iterations, then a restart as the restart rule makes it (each infoset's regret sum shared out in the target's proportions, prediction dropped), from the average since the start or from the midpoint of the last two iterates, the regret sum times K: the last iterate's NashConv over the range that many iterations later.

| Game | From | +0 | +1 | +3 | +10 | +100 | +1,000 | +3,000 |
|---|---|---|---|---|---|---|---|---|
| `leduc+skew:2:883+drop:0.25:838` | carry on | 2.7e-04 | 2.9e-04 | 2.9e-04 | 2.7e-04 | 2.7e-04 | 2.7e-04 | 2.5e-04 |
| `leduc+skew:2:883+drop:0.25:838` | average | 5.6e-06 | 2.5e-04 | 2.6e-04 | 2.5e-04 | 2.9e-04 | 2.9e-04 | 2.8e-04 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint | 3.3e-07 | 1.8e-04 | 2.5e-04 | 3.1e-04 | 2.8e-04 | 2.9e-04 | 2.8e-04 |
| `leduc:cap=1` | carry on | 1.3e-04 | 2.0e-04 | 2.0e-04 | 1.3e-04 | 1.3e-04 | 1.3e-04 | 1.3e-04 |
| `leduc:cap=1` | average | 2.7e-05 | 1.9e-04 | 1.3e-04 | 9.0e-05 | 1.4e-04 | 1.3e-04 | 1.3e-04 |
| `leduc:cap=1` | midpoint | 6.0e-07 | 1.9e-05 | 3.0e-05 | 1.7e-04 | 2.0e-04 | 2.0e-04 | 1.9e-04 |
| `leduc+skew:2:883+drop:0.25:838` | average x3 | 5.6e-06 | 1.2e-04 | 1.7e-04 | 1.2e-04 | 3.4e-06 | 1.9e-06 | 8.4e-07 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x3 | 3.3e-07 | 5.8e-05 | 6.7e-05 | 3.8e-05 | 3.0e-07 | 1.3e-09 | 2.8e-14 |
| `leduc+skew:2:883+drop:0.25:838` | average x10 | 5.6e-06 | 3.5e-06 | 3.1e-05 | 1.7e-04 | 1.2e-04 | 6.2e-06 | 2.6e-06 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x10 | 3.3e-07 | 1.7e-05 | 3.3e-05 | 7.3e-05 | 3.9e-05 | 4.5e-07 | 5.0e-08 |
| `leduc+skew:2:883+drop:0.25:838` | average x100 | 5.6e-06 | 3.1e-06 | 3.1e-06 | 3.3e-06 | 1.6e-04 | 2.5e-04 | 1.9e-04 |
| `leduc+skew:2:883+drop:0.25:838` | midpoint x100 | 3.3e-07 | 1.0e-06 | 2.8e-06 | 8.9e-06 | 7.4e-05 | 8.8e-05 | 6.8e-05 |
| `leduc:cap=1` | average x3 | 2.7e-05 | 7.6e-05 | 8.6e-05 | 1.4e-04 | 7.7e-05 | 4.0e-05 | 3.7e-05 |
| `leduc:cap=1` | midpoint x3 | 6.0e-07 | 1.1e-05 | 9.9e-06 | 2.6e-05 | 8.7e-06 | 4.0e-06 | 6.2e-06 |
| `leduc:cap=1` | average x10 | 2.7e-05 | 5.2e-05 | 4.3e-05 | 6.5e-05 | 1.4e-04 | 1.2e-04 | 1.0e-04 |
| `leduc:cap=1` | midpoint x10 | 6.0e-07 | 4.8e-06 | 8.2e-06 | 9.9e-06 | 2.8e-05 | 1.4e-05 | 9.1e-06 |
| `leduc:cap=1` | average x100 | 2.7e-05 | 2.3e-05 | 2.4e-05 | 2.9e-05 | 5.7e-05 | 1.4e-04 | 1.2e-04 |
| `leduc:cap=1` | midpoint x100 | 6.0e-07 | 9.2e-07 | 1.4e-06 | 3.1e-06 | 1.0e-05 | 3.0e-05 | 2.0e-05 |

**The prediction's part.** PDCFR+ in the prototype with other predictions, to 100,000 iterations: the iteration the better of the last iterate and the average reaches 1e-13 of the range, or the last iterate's and the average's NashConv at the end.

| Game | as published | half | mean of the last two | none |
|---|---|---|---|---|
| `duel:seed=53` | 9e-08, 9e-08 | 9e-08, 9e-08 | 9e-08, 9e-08 | 8e-08, 4e-08 |
| `leduc:cap=1` | 9e-05, 1e-07 | 7e-07, 5e-08 | 7e-05, 1e-07 | 2e-04, 1e-07 |
| `leduc+skew:2:883+drop:0.25:838` | at 74,989 | at 42,170 | at 74,989 | 2e-04, 3e-08 |
| `signal:seed=30` | 2e-04, 2e-07 | 2e-04, 2e-07 | 1e-04, 2e-07 | 1e-05, 2e-08 |
| `signal:seed=34` | 1e-04, 1e-07 | 1e-04, 1e-07 | 2e-04, 9e-08 | 8e-05, 3e-08 |

**In the lab, to 100,000 iterations.** log10 NashConv over the range at 100,000 (the better of the average or restart point and the last iterate), on the 14 hard games:

| Game | `pdcfr+` | R/sparse | no floor (β none) | no floor (β 0) | half prediction | R/sparse, half prediction | R/sparse `/mass:1.5` | R/sparse `/mass:3` | R/sparse `/mass:3:100` | R/sparse `/mass:10:100` | R/sparse `/mass:3:30` | R/sparse, half prediction, `/mass:3:100` | R/sparse, quarter prediction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=53` | -7.1 | -7.1 | -7.1 | -7.1 | -7.1 | -7.1 | -7.1 | -7.0 | -7.0 | -7.0 | -7.0 | -7.0 | -7.5 |
| `leduc:cap=1` | -7.1 | -7.1 | -4.7 | -7.1 | -8.2 | -15.9 | -5.6 | -4.7 | -6.7 | -6.1 | -7.2 | -6.9 | -15.3 |
| `leduc+skew:2:883+drop:0.25:838` | -16.9 | -16.9 | -17.0 | -17.0 | -17.0 | -17.0 | -13.6 | -5.3 | -16.9 | -16.8 | -17.0 | -16.9 | -16.3 |
| `signal:seed=30` | -6.9 | -6.9 | -3.8 | -6.2 | -7.0 | -7.0 | -5.6 | -4.2 | -6.9 | -6.9 | -6.9 | -7.0 | -7.3 |
| `leduc:bets=2-2` | -7.5 | -7.4 | -6.1 | -7.3 | -7.9 | -8.2 | -7.1 | -3.8 | -7.4 | -7.4 | -7.4 | -8.2 | -9.5 |
| `leduc+noise:0.1:953+skew:2:122` | -7.4 | -7.3 | -3.9 | -6.2 | -7.6 | -7.9 | -6.0 | -4.9 | -8.3 | -7.8 | -6.8 | -8.4 | -7.6 |
| `signal:seed=34` | -6.9 | -7.0 | -4.3 | -6.9 | -7.0 | -7.0 | -7.8 | -4.9 | -15.8 | -12.6 | -16.4 | -16.4 | -15.2 |
| `signal:seed=63` | -7.7 | -7.6 | -7.5 | -7.7 | -8.4 | -15.7 | -5.6 | -3.9 | -14.6 | -15.0 | -15.4 | -15.8 | -15.9 |
| `duel:seed=27` | -7.4 | -7.7 | -5.0 | -7.6 | -7.3 | -7.5 | -5.4 | -3.9 | -7.7 | -7.7 | -6.7 | -7.5 | -8.0 |
| `signal:seed=19` | -6.6 | -6.6 | -6.7 | -6.6 | -6.8 | -6.8 | -6.8 | -3.7 | -16.3 | -15.3 | -6.9 | -16.5 | -7.1 |
| `signal:seed=890+skew:1:891` | -8.0 | -16.1 | -4.8 | -7.9 | -8.8 | -15.9 | -5.9 | -3.9 | -14.9 | -12.1 | -15.6 | -15.3 | -16.1 |
| `signal:seed=5` | -14.3 | -16.1 | -16.4 | -13.5 | -16.2 | -15.7 | -11.1 | -4.8 | -16.6 | -15.1 | -16.8 | -16.5 | -16.7 |
| `signal:seed=9` | -8.7 | -8.8 | -4.5 | -8.6 | -9.0 | -9.0 | -5.9 | -4.3 | -8.8 | -8.8 | -15.6 | -9.0 | -8.5 |
| `duel:seed=51` | -7.0 | -7.0 | -6.7 | -7.0 | -7.0 | -7.0 | -5.3 | -4.1 | -7.0 | -7.0 | -7.0 | -7.0 | -7.1 |
| Solved (1e-13) | 2 | 3 | 2 | 2 | 2 | 5 | 1 | 0 | 6 | 4 | 6 | 6 | 6 |

On the 192 mixed games at 5,000 iterations (NashConv ratios as geometric means):

| Rule | Half | Against R/sparse | Ahead of it | Behind it | Against `pdcfr+` | At the floor (R/sparse) |
|---|---|---|---|---|---|---|
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3` | A | 9.45e+06 | 0% | 93% | 1.95e+06 | 7 (66) |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3` | B | 2.23e+07 | 0% | 94% | 1.47e+06 | 5 (67) |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:100` | A | 1.07 | 4% | 5% | 0.222 | 66 (66) |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:100` | B | 1.21 | 4% | 10% | 0.08 | 61 (67) |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:30` | A | 0.879 | 6% | 18% | 0.182 | 55 (66) |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:30` | B | 2 | 4% | 22% | 0.132 | 55 (67) |
| `pdcfr+/guess:cur:1:0.5` | A | 3.07 | 20% | 17% | 0.636 | 65 (66) |
| `pdcfr+/guess:cur:1:0.5` | B | 9.65 | 19% | 23% | 0.636 | 57 (67) |
| `pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | A | 0.559 | 27% | 6% | 0.116 | 69 (66) |
| `pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | B | 0.454 | 26% | 9% | 0.0299 | 70 (67) |
| `pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:100` | A | 0.468 | 28% | 7% | 0.0968 | 67 (66) |
| `pdcfr+/guess:cur:1:0.5/restart-avg:0.5:1.5/extrapolate:10:10/sparse/mass:3:100` | B | 0.616 | 25% | 15% | 0.0406 | 63 (67) |

## Half the prediction (Q4, continued)

**Which scale.** The restart rule with PDCFR+'s prediction (the last iteration's regrets) times a scale, on the 192 mixed games at 5,000 iterations; half A chooses, half B reports. NashConv ratios are geometric means.

| Scale | Half | Mean log10 | Against R/sparse | Ahead of it | Behind it | Against `pdcfr+` | At the floor |
|---|---|---|---|---|---|---|---|
| 1 (R/sparse) | A | -12.84 | 1 | 0% | 0% | 0.207 | 66 |
| 1 (R/sparse) | B | -12.79 | 1 | 0% | 0% | 0.0659 | 67 |
| 0.75 | A | -12.96 | 0.768 | 26% | 6% | 0.159 | 68 |
| 0.75 | B | -12.98 | 0.638 | 21% | 12% | 0.0421 | 68 |
| 0.5 | A | -13.10 | 0.559 | 27% | 6% | 0.116 | 69 |
| 0.5 | B | -13.13 | 0.454 | 26% | 9% | 0.0299 | 70 |
| 0.25 | A | -13.64 | 0.161 | 26% | 6% | 0.0333 | 72 |
| 0.25 | B | -13.36 | 0.266 | 26% | 7% | 0.0175 | 69 |
| 0.125 | A | -13.63 | 0.163 | 25% | 7% | 0.0337 | 70 |
| 0.125 | B | -13.36 | 0.271 | 23% | 12% | 0.0179 | 66 |
| 0 | A | -13.42 | 0.265 | 19% | 40% | 0.0549 | 41 |
| 0 | B | -13.11 | 0.475 | 21% | 50% | 0.0313 | 29 |

Half A chooses 0.25; on half B it has 0.266 times R/sparse's NashConv. Its largest losses there (log10 NashConv, rule then R/sparse): `duel:seed=49` -6.1 against -12.4, `signal:seed=18` -13.9 against -15.0, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -4.6 against -5.6, `goofspiel:4:info=winners+mistake:100:1:166` -14.7 against -15.0.

**Without restarts.** `pdcfr+` with its prediction scaled the same way:

| Scale | Half | Mean log10 | Against `pdcfr+` | Ahead of it | Behind it | At the floor |
|---|---|---|---|---|---|---|
| 1 (`pdcfr+`) | A | -12.16 | 1 | 0% | 0% | 63 |
| 1 (`pdcfr+`) | B | -11.61 | 1 | 0% | 0% | 55 |
| 0.5 | A | -12.36 | 0.636 | 26% | 10% | 65 |
| 0.5 | B | -11.80 | 0.636 | 30% | 12% | 57 |
| 0.25 | A | -12.07 | 1.22 | 25% | 14% | 60 |
| 0.25 | B | -11.50 | 1.28 | 28% | 18% | 55 |
| 0 | A | -4.71 | 2.82e+07 | 10% | 88% | 2 |
| 0 | B | -4.58 | 1.06e+07 | 10% | 89% | 1 |

**At 50,000 iterations.** E11's 69 stalled games (where `pdcfr+` stops short of the floor at 5,000): games at the floor, and the NashConv ratio against `pdcfr+` and against R/sparse at the same budget (geometric means; half B only in brackets).

| Rule | At the floor, 5,000 | At the floor, 10,000 | At the floor, 17,783 | At the floor, 31,623 | At the floor, 50,000 | Against `pdcfr+`, 50,000 | Against R/sparse, 50,000 |
|---|---|---|---|---|---|---|---|
| `pdcfr+` | 0 | 11 | 14 | 17 | 22 | 1 (1) | 263 (313) |
| R/sparse | 14 | 28 | 32 | 36 | 34 | 0.0038 (0.00319) | 1 (1) |
| half prediction | 3 | 13 | 16 | 19 | 26 | 0.507 (0.392) | 134 (123) |
| R/sparse, half prediction | 16 | 29 | 32 | 33 | 41 | 0.00153 (0.00136) | 0.403 (0.425) |
| R/sparse, quarter prediction | 18 | 28 | 32 | 38 | 38 | 0.00084 (0.000737) | 0.221 (0.231) |

R/sparse, half prediction against R/sparse at 50,000: ahead on 25, behind on 10; its largest losses (log10 NashConv, rule then R/sparse): `goofspiel:5:order=fixed:info=bids:payoff=points` -13.1 against -14.6, `duel:seed=27` -6.6 against -7.1, `signal:seed=44` -14.3 against -14.8, `signal:seed=54` -14.5 against -14.9.

R/sparse, quarter prediction against R/sparse at 50,000: ahead on 27, behind on 11; its largest losses (log10 NashConv, rule then R/sparse): `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -9.3 against -15.0, `goofspiel:5:order=fixed:info=bids:payoff=points` -13.3 against -14.6, `leduc` -13.7 against -14.7, `leduc+reveal:0.1+dup:2:0.5:930` -14.4 against -14.8.
