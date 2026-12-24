# Topic 44, part 1: tables

Made by `python experiments/t44_length.py tables`; the words are explained in that script. Verdicts use random seed 1; seed 2 is the control.

## Longest over shortest at work 30

Chain: 8 over 4 stages, 40 draws. Duels: 5 over 2 stages, 20 seeds. In brackets the 90% band.

| | Random seed | Ratio of medians | Verdict | Ratio of geometric means | Over uniform play: medians | Over uniform play: geometric means | Games that grow by more than 3 | Smallest, median, largest growth |
|---|---|---|---|---|---|---|---|---|
| P1 | 1 | **1.22** (0.93 to 1.50) | confirmed | **1.00** (0.81 to 1.19) | **0.98** (0.76 to 1.26) | **0.79** (0.65 to 0.95) | 0 of 40 | 0.079, 1.3, 2.7 |
| P1 | 2 | **1.26** (0.96 to 1.48) | (control: confirmed) | **0.97** (0.81 to 1.13) | **0.95** (0.70 to 1.23) | **0.77** (0.64 to 0.90) | 0 of 40 | 0.14, 1.3, 2 |
| P1b | 1 | **1.80** (1.37 to 2.01) | confirmed | **1.71** (1.53 to 1.93) | **1.28** (0.98 to 1.80) | **1.36** (1.22 to 1.54) | 3 of 40 | 0.62, 1.8, 7.9 |
| P1b | 2 | **1.81** (1.39 to 2.08) | (control: confirmed) | **1.64** (1.51 to 1.78) | **1.26** (1.08 to 1.64) | **1.30** (1.19 to 1.42) | 2 of 40 | 0.77, 1.7, 3.3 |
| P2 | - | **3.89** (3.31 to 5.66) | confirmed | **4.83** (4.09 to 5.78) | **3.52** (2.96 to 4.42) | **3.84** (3.26 to 4.60) | 30 of 40 | 1.2, 3.9, 29 |
| P3 | 1 | **1.26** (0.96 to 1.44) | confirmed | **0.96** (0.75 to 1.21) | **0.96** (0.77 to 1.13) | **0.65** (0.50 to 0.83) | 0 of 20 | 0.23, 1.2, 1.9 |
| P3 | 2 | **1.35** (1.01 to 1.63) | (control: confirmed) | **1.09** (0.85 to 1.37) | **1.06** (0.81 to 1.34) | **0.74** (0.57 to 0.93) | 0 of 20 | 0.2, 1.3, 2.4 |
| P3b | 1 | **1.08** (0.79 to 1.84) | confirmed | **1.28** (1.09 to 1.51) | **0.75** (0.51 to 1.36) | **0.87** (0.74 to 1.02) | 1 of 20 | 0.53, 1.3, 3 |
| P3b | 2 | **1.19** (0.85 to 2.08) | (control: confirmed) | **1.27** (1.04 to 1.54) | **0.81** (0.54 to 1.48) | **0.86** (0.70 to 1.05) | 0 of 20 | 0.5, 1.5, 2.7 |

## Added after the results: as many batches in the longest games as in the shortest

P1c at the longest length over P1b at the shortest, work 30; beside it P1b over P1b, as above. No verdict.

| | Random seed | Batches, shortest and longest | Median NashConv, shortest and longest | Ratio of medians | Ratio of geometric means | Over uniform play: medians | Over uniform play: geometric means |
|---|---|---|---|---|---|---|---|
| chain, P1b | 1 | 19.8, 11.1 | 0.0377, 0.0677 | **1.80** (1.37 to 2.01) | **1.71** (1.53 to 1.93) | **1.28** (0.98 to 1.80) | **1.36** (1.22 to 1.54) |
| chain, P1b | 2 | 19.8, 11.1 | 0.0365, 0.0661 | **1.81** (1.39 to 2.08) | **1.64** (1.51 to 1.78) | **1.26** (1.08 to 1.64) | **1.30** (1.19 to 1.42) |
| chain, P1c | 1 | 19.8, 19.8 | 0.0377, 0.0631 | **1.67** (1.29 to 1.91) | **1.48** (1.29 to 1.69) | **1.16** (0.88 to 1.68) | **1.18** (1.02 to 1.34) |
| chain, P1c | 2 | 19.8, 19.8 | 0.0365, 0.061 | **1.67** (1.26 to 1.87) | **1.40** (1.28 to 1.53) | **1.21** (0.97 to 1.53) | **1.12** (1.02 to 1.22) |
| duel, P1b | 1 | 25.2, 11.8 | 0.0252, 0.0272 | **1.08** (0.79 to 1.84) | **1.28** (1.09 to 1.51) | **0.75** (0.51 to 1.36) | **0.87** (0.74 to 1.02) |
| duel, P1b | 2 | 25.2, 11.8 | 0.0256, 0.0304 | **1.19** (0.85 to 2.08) | **1.27** (1.04 to 1.54) | **0.81** (0.54 to 1.48) | **0.86** (0.70 to 1.05) |
| duel, P1c | 1 | 25.2, 25.2 | 0.0252, 0.0225 | **0.89** (0.64 to 1.59) | **1.02** (0.84 to 1.24) | **0.62** (0.45 to 1.19) | **0.69** (0.57 to 0.84) |
| duel, P1c | 2 | 25.2, 25.2 | 0.0256, 0.0248 | **0.97** (0.66 to 1.88) | **1.04** (0.82 to 1.31) | **0.67** (0.42 to 1.25) | **0.71** (0.55 to 0.89) |

## Chain games, draws 101 to 140

Median NashConv of the average strategy.

| Arm | Work | Random seed | 4 stages | 5 stages | 6 stages | 7 stages | 8 stages |
|---|---|---|---|---|---|---|---|
| DCFR | 10 | - | 0.153 | 0.212 | 0.265 | 0.324 | 0.357 |
| DCFR | 30 | - | 0.0359 | 0.0499 | 0.0734 | 0.109 | 0.14 |
| P1 | 10 | 1 | 0.161 | 0.137 | 0.134 | 0.154 | 0.156 |
| P1 | 10 | 2 | 0.155 | 0.139 | 0.131 | 0.137 | 0.143 |
| P1 | 30 | 1 | 0.0496 | 0.0494 | 0.0466 | 0.0552 | 0.0605 |
| P1 | 30 | 2 | 0.0513 | 0.0396 | 0.048 | 0.0562 | 0.0646 |
| P1b | 10 | 1 | 0.135 | 0.143 | 0.155 | 0.157 | 0.166 |
| P1b | 10 | 2 | 0.117 | 0.146 | 0.147 | 0.158 | 0.173 |
| P1b | 30 | 1 | 0.0377 | 0.0438 | 0.0482 | 0.0626 | 0.0677 |
| P1b | 30 | 2 | 0.0365 | 0.0463 | 0.0509 | 0.0587 | 0.0661 |
| *Uniform play* | | | 0.365 | 0.401 | 0.425 | 0.444 | 0.463 |

The same as a share of the game's own uniform play (median over the games).

| Arm | Work | Random seed | 4 stages | 5 stages | 6 stages | 7 stages | 8 stages |
|---|---|---|---|---|---|---|---|
| DCFR | 10 | - | 40.8% | 55.7% | 59.5% | 64.6% | 71.2% |
| DCFR | 30 | - | 10.0% | 13.5% | 19.6% | 27.3% | 35.2% |
| P1 | 10 | 1 | 42.9% | 31.8% | 31.7% | 32.3% | 32.6% |
| P1 | 10 | 2 | 38.1% | 30.7% | 28.9% | 29.4% | 29.2% |
| P1 | 30 | 1 | 12.1% | 11.9% | 11.1% | 11.4% | 11.9% |
| P1 | 30 | 2 | 13.3% | 9.9% | 11.6% | 11.0% | 12.6% |
| P1b | 10 | 1 | 33.2% | 34.9% | 33.8% | 34.8% | 30.8% |
| P1b | 10 | 2 | 33.3% | 30.8% | 34.4% | 37.7% | 33.0% |
| P1b | 30 | 1 | 10.4% | 11.3% | 12.6% | 12.8% | 13.4% |
| P1b | 30 | 2 | 10.0% | 10.6% | 11.9% | 13.4% | 12.6% |

How long the runs are. Batches as the plan counts them (steps / batch); the discount clock has made half as many iterations.

| | 4 stages | 5 stages | 6 stages | 7 stages | 8 stages |
|---|---|---|---|---|---|
| Nodes | 2,045 | 8,189 | 32,765 | 131,069 | 524,285 |
| Nodes a traversal | 10.0 | 12.0 | 14.0 | 16.0 | 18.0 |
| P1: batch | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| P1: batches at work 10 | 2.0 | 6.8 | 23.4 | 81.9 | 291.3 |
| P1: batches at work 30 | 6.1 | 20.5 | 70.2 | 245.8 | 873.8 |
| P1b: batch | 310 | 1,230 | 4,910 | 19,660 | 78,640 |
| P1b: batches at work 10 | 6.6 | 5.5 | 4.8 | 4.2 | 3.7 |
| P1b: batches at work 30 | 19.8 | 16.6 | 14.3 | 12.5 | 11.1 |

From one random seed to the other: the median and the 90th percentile over the games of the larger over the smaller NashConv, at work 30.

| Arm | 4 stages | 5 stages | 6 stages | 7 stages | 8 stages |
|---|---|---|---|---|---|
| P1 | 1.20, 1.97 | 1.15, 1.54 | 1.14, 1.47 | 1.10, 1.35 | 1.06, 1.24 |
| P1b | 1.18, 1.83 | 1.17, 1.65 | 1.11, 1.38 | 1.11, 1.40 | 1.10, 1.49 |

## Duels with chance moves, 20 seeds

Median NashConv of the average strategy.

| Arm | Work | Random seed | 2 stages | 3 stages | 4 stages | 5 stages |
|---|---|---|---|---|---|---|
| P1 | 10 | 1 | 0.125 | 0.0969 | 0.123 | 0.129 |
| P1 | 10 | 2 | 0.12 | 0.0895 | 0.124 | 0.13 |
| P1 | 30 | 1 | 0.0393 | 0.0297 | 0.0398 | 0.0495 |
| P1 | 30 | 2 | 0.0403 | 0.0275 | 0.043 | 0.0546 |
| P1b | 10 | 1 | 0.107 | 0.117 | 0.111 | 0.123 |
| P1b | 10 | 2 | 0.107 | 0.116 | 0.115 | 0.131 |
| P1b | 30 | 1 | 0.0252 | 0.0387 | 0.0243 | 0.0272 |
| P1b | 30 | 2 | 0.0256 | 0.0276 | 0.0272 | 0.0304 |
| *Uniform play* | | | 0.254 | 0.308 | 0.338 | 0.354 |

The same as a share of the game's own uniform play (median over the games).

| Arm | Work | Random seed | 2 stages | 3 stages | 4 stages | 5 stages |
|---|---|---|---|---|---|---|
| P1 | 10 | 1 | 47.1% | 32.0% | 41.4% | 37.6% |
| P1 | 10 | 2 | 48.9% | 24.7% | 40.6% | 39.4% |
| P1 | 30 | 1 | 14.1% | 8.8% | 11.6% | 13.5% |
| P1 | 30 | 2 | 14.0% | 9.6% | 12.2% | 14.9% |
| P1b | 10 | 1 | 43.0% | 41.9% | 33.6% | 34.6% |
| P1b | 10 | 2 | 36.6% | 34.5% | 37.1% | 37.5% |
| P1b | 30 | 1 | 10.5% | 14.6% | 7.4% | 7.9% |
| P1b | 30 | 2 | 10.8% | 7.1% | 8.3% | 8.7% |

How long the runs are. Batches as the plan counts them (steps / batch); the discount clock has made half as many iterations.

| | 2 stages | 3 stages | 4 stages | 5 stages |
|---|---|---|---|---|
| Nodes | 941 | 11,309 | 135,725 | 1,628,717 |
| Nodes a traversal | 8.0 | 11.0 | 14.0 | 17.0 |
| P1: batch | 1,000 | 1,000 | 1,000 | 1,000 |
| P1: batches at work 10 | 1.2 | 10.3 | 96.9 | 958.1 |
| P1: batches at work 30 | 3.5 | 30.8 | 290.8 | 2874.2 |
| P1b: batch | 140 | 1,700 | 20,360 | 244,310 |
| P1b: batches at work 10 | 8.4 | 6.0 | 4.8 | 3.9 |
| P1b: batches at work 30 | 25.2 | 18.1 | 14.3 | 11.8 |

From one random seed to the other: the median and the 90th percentile over the games of the larger over the smaller NashConv, at work 30.

| Arm | 2 stages | 3 stages | 4 stages | 5 stages |
|---|---|---|---|---|
| P1 | 1.21, 1.57 | 1.27, 1.73 | 1.20, 1.61 | 1.09, 1.23 |
| P1b | 1.27, 2.64 | 1.28, 2.16 | 1.22, 1.63 | 1.09, 1.30 |

## Work and price

Work reached: from +0.000% to +0.064% of the target over 2,880 readings. 14.3 core-minutes of the lab's processes, checks included.
