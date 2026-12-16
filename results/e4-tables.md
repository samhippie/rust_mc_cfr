# E4 tables

Written by analysis/e4.py. NashConv is divided by the game's payoff range (max less min payoff), so games compare; below 1e-15 counts as solved.

## The corpus

| family | games | min nodes | median | max |
|---|---|---|---|---|
| classic | 12 | 55 | 3160 | 55351 |
| dice | 14 | 125 | 4600 | 51176 |
| duel | 70 | 20 | 509 | 92620 |
| goofspiel | 20 | 185 | 2966 | 74157 |
| matrix | 20 | 21 | 31 | 43 |
| signal | 70 | 37 | 1981 | 75601 |
| transformed | 70 | 41 | 1929 | 77491 |

## Full passes (5000 iterations)

A game counts as degenerate when plain CFR's last iterate reaches relative NashConv 1e-12 (a pure equilibrium, as E1c and E3 found). Degenerate games per family: classic 0 of 12, dice 9 of 14, duel 35 of 70, goofspiel 11 of 20, matrix 1 of 20, signal 14 of 70, transformed 14 of 70.

Games (of 276, and of the 192 not degenerate) where a rule's last iterate reaches relative NashConv 1e-12:

| rule | last iterate | last iterate, mixed games |
|---|---|---|
| cfr | 84 | 0 |
| dcfr | 87 | 3 |
| dcfr:3:0.5:4/predict | 203 | 119 |
| linear | 79 | 1 |
| pcfr+ | 211 | 127 |
| pdcfr+ | 212 | 128 |
| plus | 87 | 3 |

Median log10 relative NashConv per family (the average strategy; -15 is the floor):

| family | games | cfr | plus | linear | dcfr | pcfr+ | pdcfr+ | dcfr:3:0.5:4/predict |
|---|---|---|---|---|---|---|---|---|
| classic | 12 | -3.9 | -5.5 | -4.5 | -5.8 | -7.8 | -10.7 | -9.4 |
| dice | 14 | -3.6 | -6.4 | -5.0 | -9.1 | -9.3 | -15.0 | -14.6 |
| duel | 70 | -4.4 | -7.0 | -6.8 | -8.6 | -10.4 | -15.0 | -15.0 |
| goofspiel | 20 | -3.6 | -6.6 | -4.6 | -9.3 | -9.3 | -15.0 | -14.0 |
| matrix | 20 | -3.7 | -4.7 | -4.5 | -4.8 | -8.7 | -14.7 | -12.7 |
| signal | 70 | -4.0 | -6.0 | -5.0 | -6.0 | -9.1 | -13.8 | -11.4 |
| transformed | 70 | -4.0 | -5.7 | -5.2 | -6.0 | -9.0 | -14.4 | -13.0 |

Best rule per game (ties at the floor go to the first rule listed):

| family | dcfr | dcfr:3:0.5:4/predict | linear | pcfr+ | pdcfr+ | plus |
|---|---|---|---|---|---|---|
| classic | 1 | 2 | 0 | 0 | 9 | 0 |
| dice | 0 | 2 | 0 | 0 | 12 | 0 |
| duel | 7 | 13 | 0 | 6 | 42 | 2 |
| goofspiel | 0 | 10 | 0 | 1 | 9 | 0 |
| matrix | 0 | 2 | 0 | 0 | 18 | 0 |
| signal | 6 | 9 | 0 | 1 | 50 | 4 |
| transformed | 6 | 7 | 1 | 2 | 54 | 0 |

## Sampling (5 seeds, 1e8 nodes)

Median over each family's games of a configuration's ratio to `cfr es/predict` on the same game (median NashConv over seeds), and how often it is the best of the twelve:

| config | classic | dice | duel | goofspiel | matrix | signal | transformed | all |
|---|---|---|---|---|---|---|---|---|
| cfr es | 1.30 (1) | 1.02 (0) | 7.95 (0) | 1.22 (0) | 1.51 (0) | 1.34 (1) | 1.25 (3) | 1.50 (5) |
| cfr es/predict | 1.00 (2) | 1.00 (0) | 1.00 (1) | 1.00 (0) | 1.00 (1) | 1.00 (7) | 1.00 (3) | 1.00 (14) |
| cfr os:0.6 | 3.08 (0) | 2.25 (0) | 14.52 (0) | 1.62 (0) | 2.23 (0) | 3.52 (0) | 2.81 (0) | 3.63 (0) |
| cfr os:0.6/predict | 1.04 (4) | 1.38 (0) | 1.76 (7) | 1.21 (0) | 0.59 (8) | 1.17 (10) | 1.14 (5) | 1.18 (34) |
| dcfr es/predict @1000 | 1.37 (0) | 1.07 (1) | 0.18 (12) | 0.0008 (0) | 1.30 (0) | 1.34 (7) | 1.03 (6) | 1.08 (26) |
| dcfr os:0.6/predict @1000 | 1.37 (0) | 0.51 (3) | 0.23 (24) | 9e-06 (12) | 1.02 (1) | 1.17 (4) | 0.91 (13) | 0.88 (57) |
| dcfr:2:0.5:1 es/predict @1000 | 1.00 (3) | 0.91 (0) | 0.16 (1) | 0.03 (0) | 1.11 (0) | 0.98 (7) | 0.87 (8) | 0.87 (19) |
| dcfr:2:0.5:1 os:0.6/predict @1000 | 1.01 (2) | 0.41 (5) | 0.40 (12) | 0.003 (8) | 0.88 (3) | 0.85 (19) | 0.71 (13) | 0.67 (62) |
| linear es/predict | 1.05 (0) | 0.82 (0) | 0.18 (0) | 0.24 (0) | 1.08 (1) | 1.00 (3) | 0.91 (3) | 0.95 (7) |
| linear os:0.6/predict | 1.19 (0) | 0.40 (4) | 0.23 (6) | 0.15 (0) | 0.78 (3) | 0.92 (12) | 0.69 (13) | 0.72 (38) |
| plus es/predict | 1.87 (0) | 2.59 (0) | 0.20 (2) | 0.003 (0) | 1.71 (0) | 2.51 (0) | 1.40 (2) | 1.51 (4) |
| plus os:0.6/predict | 1.81 (0) | 1.66 (1) | 0.45 (5) | 0.19 (0) | 0.96 (3) | 2.01 (0) | 1.26 (1) | 1.16 (10) |

Picking one configuration for every game (all games, 276 games): its NashConv over the best configuration's, per game:

| config | median regret | within 1.5x of best | worst |
|---|---|---|---|
| dcfr:2:0.5:1 os:0.6/predict @1000 | 1.33 | 54% | 2.49e+04 |
| dcfr os:0.6/predict @1000 | 1.47 | 52% | 7.41e+04 |
| linear os:0.6/predict | 1.51 | 49% | 2.68e+04 |
| cfr os:0.6/predict | 1.80 | 40% | 1.39e+08 |
| dcfr es/predict @1000 | 1.86 | 33% | 1.23e+05 |
| cfr es/predict | 1.88 | 38% | 2.88e+08 |
| dcfr:2:0.5:1 es/predict @1000 | 1.94 | 33% | 1.21e+05 |
| linear es/predict | 1.96 | 32% | 6.08e+04 |
| plus os:0.6/predict | 2.64 | 21% | 9.77e+09 |
| cfr es | 3.21 | 13% | 3.28e+08 |
| plus es/predict | 3.35 | 7% | 1.18e+10 |
| cfr os:0.6 | 7.59 | 0% | 2.47e+09 |

Picking one configuration for every game (games not degenerate, 192 games): its NashConv over the best configuration's, per game:

| config | median regret | within 1.5x of best | worst |
|---|---|---|---|
| dcfr:2:0.5:1 os:0.6/predict @1000 | 1.12 | 75% | 35.8 |
| linear os:0.6/predict | 1.30 | 66% | 4.71 |
| cfr os:0.6/predict | 1.38 | 57% | 142 |
| cfr es/predict | 1.47 | 54% | 13.4 |
| dcfr:2:0.5:1 es/predict @1000 | 1.52 | 48% | 4.96 |
| dcfr os:0.6/predict @1000 | 1.56 | 46% | 122 |
| linear es/predict | 1.60 | 44% | 4.66 |
| dcfr es/predict @1000 | 1.87 | 29% | 5.48 |
| plus os:0.6/predict | 1.88 | 30% | 203 |
| cfr es | 2.29 | 19% | 109 |
| plus es/predict | 2.48 | 9% | 46.1 |
| cfr os:0.6 | 4.69 | 1% | 157 |
