# Topic 31, P2 to P5

`duel` seeds 9201 to 9250 at one to four stages, win, loss or tie. Medians over the 50 games, 95% bootstrap intervals over games (10,000 resamples, a game keeps all its lengths).

## P2 and P2a: NashConv of the average after 1,000 iterations, raw

| Game | Rule | Copy | 1 stage | 2 | 3 | 4 | 4 over 1 | 95% interval | Each game's own ratio, median | 4 over 1, over the payoff range |
|---|---|---|---|---|---|---|---|---|---|---|
| ordinary, choices seen | dcfr | 1 | 1.18e-09 | 1.70e-09 | 2.94e-09 | 1.22e-08 | **10.27** | 2.18 to 36.50 | 3.89 | 10.27 |
| ordinary, choices seen | dcfr | 2 | 1.18e-09 | 1.70e-09 | 2.94e-09 | 1.22e-08 | **10.27** | 2.18 to 36.50 | 3.89 | 10.27 |
| ordinary, choices not seen | dcfr | 1 | 1.18e-09 | 1.42e-09 | 1.74e-09 | 1.90e-09 | **1.60** | 1.49 to 1.69 | 1.63 | 1.60 |
| ordinary, choices not seen | dcfr | 2 | 1.18e-09 | 1.42e-09 | 1.74e-09 | 1.90e-09 | **1.60** | 1.49 to 1.69 | 1.63 | 1.60 |
| same tree, paid by the final level | dcfr | 1 | 1.18e-09 | 2.84e-09 | 9.67e-09 | 2.91e-08 | **24.59** | 4.79 to 99.90 | 8.97 | 6.15 |
| same tree, paid by the final level | dcfr | 2 | 1.18e-09 | 2.84e-09 | 9.67e-09 | 2.91e-08 | **24.59** | 4.79 to 99.90 | 8.97 | 6.15 |
| separated stages | dcfr | 1 | 1.18e-09 | 2.84e-09 | 9.67e-09 | 2.89e-08 | **24.37** | 4.63 to 98.24 | 6.35 | 6.09 |
| separated stages | dcfr | 2 | 1.18e-09 | 2.84e-09 | 9.67e-09 | 2.89e-08 | **24.37** | 4.63 to 98.24 | 6.35 | 6.09 |
| ordinary, choices seen | cfr | 1 | 3.30e-04 | 4.44e-04 | 6.48e-04 | 7.39e-04 | **2.24** | 1.74 to 3.22 | 2.67 | 2.24 |
| ordinary, choices not seen | cfr | 1 | 3.30e-04 | 4.06e-04 | 5.15e-04 | 5.89e-04 | **1.78** | 1.59 to 2.14 | 1.68 | 1.78 |
| same tree, paid by the final level | cfr | 1 | 3.30e-04 | 7.39e-04 | 1.30e-03 | 1.79e-03 | **5.41** | 4.26 to 7.58 | 6.65 | 1.35 |
| separated stages | cfr | 1 | 3.30e-04 | 7.29e-04 | 1.28e-03 | 1.79e-03 | **5.41** | 4.28 to 6.91 | 6.23 | 1.35 |
| ordinary, choices seen | pdcfr+ | 1 | 2.45e-18 | 4.45e-17 | 6.12e-16 | 2.28e-15 | **930.74** | 46.66 to 10583.29 | 115.58 | 930.74 |
| ordinary, choices not seen | pdcfr+ | 1 | 2.45e-18 | 2.95e-18 | 9.63e-18 | 1.36e-17 | **5.53** | 4.25 to 7.85 | 7.43 | 5.53 |
| same tree, paid by the final level | pdcfr+ | 1 | 2.45e-18 | 7.41e-17 | 1.32e-15 | 6.13e-15 | **2495.83** | 52.18 to 28175.39 | 209.21 | 623.96 |

**Changes from length and from `see` (P2: length at least 3, `see` under 2 either way).**

| Rule | Copy | Length, 4 over 1 (seen) | 95% interval | Seen over not seen at 4 | 95% interval | Each game's own, median | Length, 4 over 1 (not seen) |
|---|---|---|---|---|---|---|---|
| dcfr | 1 | 10.27 | 2.18 to 36.50 | 6.42 | 1.34 to 22.44 | 2.65 | 1.60 |
| dcfr | 2 | 10.27 | 2.18 to 36.50 | 6.42 | 1.34 to 22.44 | 2.65 | 1.60 |
| cfr | 1 | 2.24 | 1.74 to 3.22 | 1.25 | 1.02 to 1.79 | 1.55 | 1.78 |
| pdcfr+ | 1 | 930.74 | 46.66 to 10583.29 | 168.42 | 8.19 to 1543.54 | 2.46 | 5.53 |

**P2a: growth of the ordinary duel over growth of a control (at least 1.5 for, within 1.2 against).**

| Rule | Copy | Control | Ordinary, 4 over 1 | Control, 4 over 1 | Ratio | 95% interval | Each game's own, median | 95% interval |
|---|---|---|---|---|---|---|---|---|
| dcfr | 1 | separated stages | 10.27 | 24.37 | **0.42** | 0.32 to 0.82 | 0.42 | 0.42 to 0.44 |
| dcfr | 1 | same tree, paid by the final level | 10.27 | 24.59 | **0.42** | 0.35 to 0.75 | 0.41 | 0.40 to 0.42 |
| dcfr | 2 | separated stages | 10.27 | 24.37 | **0.42** | 0.32 to 0.82 | 0.42 | 0.42 to 0.44 |
| dcfr | 2 | same tree, paid by the final level | 10.27 | 24.59 | **0.42** | 0.35 to 0.75 | 0.41 | 0.40 to 0.42 |
| cfr | 1 | separated stages | 2.24 | 5.41 | **0.41** | 0.36 to 0.49 | 0.42 | 0.41 to 0.43 |
| cfr | 1 | same tree, paid by the final level | 2.24 | 5.41 | **0.41** | 0.36 to 0.44 | 0.42 | 0.41 to 0.43 |

**The same split by whether the shared table has a saddle point** (36 games with a pure equilibrium at every length, 14 where players must mix; read after the fact, as in P1). First copy.

| Rule | Games | Game | 1 stage | 2 | 3 | 4 | 4 over 1 | 95% interval | Ordinary growth over this one | 95% interval |
|---|---|---|---|---|---|---|---|---|---|---|
| dcfr | must mix | ordinary, choices seen | 1.11e-05 | 3.77e-05 | 5.87e-05 | 1.14e-04 | **10.30** | 2.41 to 22.56 |  |  |
| dcfr | must mix | ordinary, choices not seen | 1.11e-05 | 2.06e-05 | 2.34e-05 | 2.76e-05 | **2.50** | 0.79 to 4.93 | 4.13 | 2.45 to 5.70 |
| dcfr | must mix | same tree, paid by the final level | 1.11e-05 | 7.48e-05 | 1.50e-04 | 2.56e-04 | **23.15** | 5.73 to 65.09 | 0.44 | 0.33 to 0.48 |
| dcfr | must mix | separated stages | 1.11e-05 | 3.43e-05 | 7.25e-05 | 9.54e-05 | **8.63** | 3.58 to 15.73 | 1.19 | 0.53 to 3.51 |
| dcfr | pure | ordinary, choices seen | 9.73e-10 | 1.30e-09 | 2.02e-09 | 2.36e-09 | **2.42** | 1.87 to 9.13 |  |  |
| dcfr | pure | ordinary, choices not seen | 9.73e-10 | 1.17e-09 | 1.47e-09 | 1.64e-09 | **1.68** | 1.58 to 1.70 | 1.44 | 1.12 to 5.51 |
| dcfr | pure | same tree, paid by the final level | 9.73e-10 | 2.16e-09 | 4.02e-09 | 5.49e-09 | **5.65** | 4.56 to 20.79 | 0.43 | 0.39 to 0.75 |
| dcfr | pure | separated stages | 9.73e-10 | 2.16e-09 | 4.02e-09 | 5.55e-09 | **5.71** | 4.57 to 21.17 | 0.42 | 0.33 to 0.83 |
| cfr | must mix | ordinary, choices seen | 4.46e-04 | 8.91e-04 | 1.50e-03 | 2.10e-03 | **4.71** | 3.04 to 5.85 |  |  |
| cfr | must mix | ordinary, choices not seen | 4.46e-04 | 6.39e-04 | 1.06e-03 | 1.15e-03 | **2.58** | 1.81 to 3.25 | 1.82 | 1.31 to 2.06 |
| cfr | must mix | same tree, paid by the final level | 4.46e-04 | 1.47e-03 | 2.93e-03 | 4.93e-03 | **11.05** | 7.34 to 13.42 | 0.43 | 0.36 to 0.47 |
| cfr | must mix | separated stages | 4.46e-04 | 1.23e-03 | 2.49e-03 | 3.89e-03 | **8.72** | 6.13 to 10.71 | 0.54 | 0.43 to 0.67 |
| cfr | pure | ordinary, choices seen | 3.17e-04 | 3.87e-04 | 4.85e-04 | 5.64e-04 | **1.78** | 1.68 to 2.96 |  |  |
| cfr | pure | ordinary, choices not seen | 3.17e-04 | 3.81e-04 | 4.71e-04 | 5.19e-04 | **1.64** | 1.58 to 1.70 | 1.09 | 1.02 to 1.76 |
| cfr | pure | same tree, paid by the final level | 3.17e-04 | 6.45e-04 | 9.69e-04 | 1.34e-03 | **4.24** | 4.07 to 7.21 | 0.42 | 0.37 to 0.43 |
| cfr | pure | separated stages | 3.17e-04 | 6.45e-04 | 9.69e-04 | 1.35e-03 | **4.24** | 4.07 to 7.26 | 0.42 | 0.37 to 0.43 |

Largest relative difference at one stage between the ordinary duel in the lab and the separated one in my solver (the same game there), DCFR: 1.2e-06.

## P4: variance of one traversal's regrets over the signal, exact

| Infosets | Profile | Sampling | 1 stage | 2 | 3 | 4 | Factor per stage | 95% interval | Each game's own, median | Outcome's factor over external's |
|---|---|---|---|---|---|---|---|---|---|---|
| all infosets | uniform | outcome | 73.4 | 615 | 3.78e+03 | 2.13e+04 | **6.62** | 6.43 to 6.88 | 6.61 |  |
| all infosets | uniform | external | 36.1 | 107 | 275 | 643 | **2.61** | 2.56 to 2.67 | 2.63 | 2.54 |
| all infosets | uniform | outcome, perfect baseline | 1.64 | 9.5 | 49.4 | 214 | **5.08** | 4.93 to 5.25 | 5.10 |  |
| all infosets | cfr100 | outcome | 184 | 745 | 2.25e+03 | 7.44e+03 | **3.43** | 2.82 to 4.05 | 3.81 |  |
| all infosets | cfr100 | external | 72.4 | 110 | 151 | 219 | **1.45** | 1.16 to 1.66 | 1.63 | 2.37 |
| all infosets | cfr100 | outcome, perfect baseline | 1.03 | 3.95 | 14.9 | 44.8 | **3.52** | 2.98 to 4.05 | 3.04 |  |
| all infosets | cfr100_cur | outcome | 160 | 1.65e+03 | 7.82e+03 | 5.63e+04 | **7.07** | 6.59 to 8.30 | 7.38 |  |
| all infosets | cfr100_cur | external | 64.5 | 199 | 362 | 1e+03 | **2.50** | 2.29 to 2.90 | 2.59 | 2.83 |
| all infosets | cfr100_cur | outcome, perfect baseline | 1.01 | 8.06 | 59.8 | 262 | **6.38** | 5.51 to 7.81 | 5.44 |  |
| first decisions only | uniform | outcome | 73.4 | 167 | 292 | 407 | **1.77** | 1.75 to 1.84 | 1.78 |  |
| first decisions only | uniform | external | 36.1 | 57 | 68.7 | 72 | **1.26** | 1.24 to 1.27 | 1.26 | 1.41 |
| first decisions only | uniform | outcome, perfect baseline | 1.64 | 1.64 | 1.64 | 1.64 | **1.00** | 1.00 to 1.00 | 1.00 |  |
| first decisions only | cfr100 | outcome | 184 | 261 | 293 | 323 | **1.21** | 0.99 to 1.42 | 1.38 |  |
| first decisions only | cfr100 | external | 72.4 | 71.8 | 59.9 | 49.7 | **0.88** | 0.71 to 1.00 | 0.99 | 1.37 |
| first decisions only | cfr100 | outcome, perfect baseline | 1.03 | 1.03 | 1.04 | 1.05 | **1.00** | 0.97 to 1.01 | 1.00 |  |
| first decisions only | cfr100_cur | outcome | 160 | 713 | 2.14e+03 | 4.14e+03 | **2.96** | 2.71 to 4.56 | 3.40 |  |
| first decisions only | cfr100_cur | external | 64.5 | 196 | 345 | 497 | **1.97** | 1.78 to 3.00 | 2.12 | 1.50 |
| first decisions only | cfr100_cur | outcome, perfect baseline | 1.01 | 1.02 | 1.03 | 1.04 | **1.01** | 1.00 to 1.03 | 1.01 |  |

**The two halves of the ratio, uniform play:** median variance and signal by length.

| Infosets |  | 1 stage | 2 | 3 | 4 | Factor per stage |
|---|---|---|---|---|---|---|
| all | signal | 4.32e-02 | 2.13e-02 | 1.80e-02 | 1.26e-02 | 0.66 |
| all | variance, outcome | 3.16e+00 | 1.31e+01 | 6.81e+01 | 2.68e+02 | 4.40 |
| all | variance, external | 1.52e+00 | 2.23e+00 | 4.96e+00 | 8.09e+00 | 1.75 |
| first | signal | 4.32e-02 | 1.55e-02 | 1.11e-02 | 7.75e-03 | 0.56 |
| first | variance, outcome | 3.16e+00 | 2.60e+00 | 3.22e+00 | 3.14e+00 | 1.00 |
| first | variance, external | 1.52e+00 | 8.67e-01 | 7.41e-01 | 5.43e-01 | 0.71 |

Second copy, 5 games: largest relative difference of a ratio at uniform play 6.8e-14, at CFR's profiles 4.3e-02.

## P5: what seeing the other's type from the start is worth, over the payoff range

| Strength | Copy | 1 stage | 2 | 3 | 4 | 4 over 1 | 95% interval | Each game's own, median (Δv at one stage > 1e-6) | Games with Δv ≥ 0.01 at one stage: their ratio | Games worth less at 4 than at 1 | Marked games by length |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 1 | 0.0029 | 0.0030 | 0.0031 | 0.0032 | **1.08** | 0.13 to 4.76 | 1.13 | 15: 1.36 | 15 | 18/17/20/20 |
| 1.0 | 1 | 0.0101 | 0.0104 | 0.0104 | 0.0087 | **0.86** | 0.60 to 2.58 | 0.97 | 25: 0.92 | 24 | 9/7/11/10 |
| 1.0 | 2 | 0.0101 | 0.0104 | 0.0104 | 0.0087 | **0.86** | 0.60 to 2.58 | 0.97 | 25: 0.92 | 23 | 9/7/11/10 |
| 2.0 | 1 | 0.0193 | 0.0190 | 0.0195 | 0.0180 | **0.93** | 0.62 to 1.69 | 0.87 | 30: 0.77 | 27 | 7/5/6/6 |

Largest solver error (both NashConvs, over the range): 7.6e-06. Largest difference between the two copies of Δv: 3.7e-08.

Exact linear programs on 10 games at one to three stages, 60 values: largest difference from UCF's value 6.1e-08, from each other 1.1e-16.

## P3: one temperature (0.05) against a scaled one with the same average entropy

Growth of the median ratio, 2 actions, 4 stages over 2: 1.07 (95% interval 0.90 to 1.29).

Growth of the median ratio, 3 actions, 3 stages over 1: 0.98 (95% interval 0.93 to 1.06).

| Actions | Stages | Average entropy | NashConv, one temperature | NashConv, scaled | Median of one / scaled | 95% interval | Ratio of medians | Games where scaled is better | of them, without cost | Largest mismatch in entropy |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 0.313 | 0.0134 | 0.0372 | **0.41** | 0.26 to 0.63 | 0.36 | 6 | 0 | 0.3% |
| 2 | 2 | 0.385 | 0.0292 | 0.0722 | **0.49** | 0.35 to 0.66 | 0.40 | 4 | 0 | 0.3% |
| 2 | 3 | 0.400 | 0.0401 | 0.0946 | **0.51** | 0.37 to 0.65 | 0.42 | 2 | 0 | 0.3% |
| 2 | 4 | 0.452 | 0.0612 | 0.1200 | **0.53** | 0.41 to 0.63 | 0.51 | 1 | 0 | 0.2% |
| 3 | 1 | 0.640 | 0.0229 | 0.0266 | **0.88** | 0.80 to 0.95 | 0.86 | 10 | 0 | 0.3% |
| 3 | 2 | 0.724 | 0.0539 | 0.0645 | **0.88** | 0.83 to 0.95 | 0.84 | 12 | 0 | 0.3% |
| 3 | 3 | 0.747 | 0.0738 | 0.0876 | **0.86** | 0.81 to 0.90 | 0.84 | 9 | 0 | 0.3% |

**Don't quote the 0.41 at one stage (two actions).** On seed 9244 the grid of strengths steps over the weakest match (1/c about 1.48, NashConv 0.0125) and returns a stronger one (1.21, 0.0705), against the rule. With the weak one the median is 0.45 and the scaled pull wins 7 games. The analysis session found this; the same could happen at more stages, always in the scaled pull's favour, but too rarely to change the verdict.

With positions whose winner is already certain counted in the entropy (the first run; one and two stages have none), the medians were 0.39 (interval 0.32 to 0.50) with 2 actions at 3 stages, 0.47 (interval 0.39 to 0.56) with 2 actions at 4 stages, 0.70 (interval 0.65 to 0.77) with 3 actions at 3 stages.

Two actions, split by the shared table (read after the fact): players must mix 0.26, 0.39, 0.42, 0.48; pure equilibrium 0.54, 0.56, 0.56, 0.55 at one to four stages.

Second copy, 30 runs at one and two stages: the ratio differs by at most 7.5e-13.

Two actions at one and two stages, the scaled softmax itself against the least-probability game: median relative difference in NashConv 1.2e-03, over 1% on 2 of 100 runs, largest 3.6e-01.

Three actions, how far the scaled softmax still moved in its last pass, median and largest: 9.9e-04 and 4.8e-02 at 1, 1.0e-03 and 1.3e-02 at 2, 7.8e-02 and 9.9e-02 at 3 stages.
