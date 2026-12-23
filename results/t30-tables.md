# Topic 30: tables

Built by `analysis/t30_tables.py` from `results/t30-*.csv.gz`. Copy 2 is the game with its payoffs times 1.0000000001, copies 3 to 5 times 0.9999999999, 1.0000000002 and 0.9999999998. The best sums are an oracle: they are computed from the equilibrium, which no rule knows.

## Step 1: how far κ can fall

κ = h_max / h_min of plain `pdcfr+` at the end of topic 18's settled runs, copy 1. Infosets: those that mix and are reached by the opponent, P1 + P2. Certified: the reduced K is square and invertible, and the column gives the proven lower bound; otherwise the number of starts that end within 1% of the best. c = own / best. Equal norms: the pilot's 300 half steps, then 10 half steps. Core: c without actions the player's own play gives less than 0.001. In the summaries the four pilot games and the two games that are not settled are left out.

| Game | Infosets | Rank | Certificate | κ own | κ best | c | c, copy 2 | Equal norms, 300 | 10 | Equal sums | ∝ reach | c, core |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `matrix:seed=27` | 1 + 1 | 2 | bound 8.25 | 8.25 | 8.25 | 1.00 | 1.00 | 8.25 | 8.25 | 8.25 | 8.25 | – |
| `duel:seed=11` | 2 + 2 | 2 | bound 38 | 38.1 | 38 | 1.00 | 1.00 | 38 | 38 | 38.1 | 38.1 | – |
| `duel:seed=383+depth:5` | 2 + 2 | 2 | bound 21.6 | 22.5 | 21.6 | 1.04 | 1.04 | 21.6 | 21.6 | 21.9 | 21.9 | – |
| `duel:seed=31` | 7 + 7 | 6 | 11 of 11 starts | 12 | 11.2 | 1.07 | 1.07 | 11.2 | 11.2 | 50.9 | 24 | – |
| `duel:seed=9` (pilot) | 3 + 3 | 3 | bound 156 | 170 | 156 | 1.09 | 1.09 | 174 | 174 | 167 | 167 | – |
| `duel:seed=35` | 3 + 3 | 3 | bound 109 | 119 | 109 | 1.09 | 1.09 | 121 | 121 | 116 | 116 | – |
| `duel:seed=64` (pilot) | 3 + 3 | 3 | bound 283 | 313 | 283 | 1.10 | 1.10 | 317 | 317 | 307 | 307 | – |
| `duel:seed=56` | 3 + 3 | 3 | bound 321 | 367 | 321 | 1.14 | 1.14 | 360 | 360 | 356 | 356 | – |
| `duel:seed=24` | 2 + 2 | 2 | bound 122 | 141 | 122 | 1.15 | 1.15 | 122 | 122 | 132 | 132 | – |
| `duel:seed=932+reveal:0.7` | 14 + 14 | 12 | 11 of 11 starts | 539 | 440 | 1.22 | 1.22 | 446 | 449 | 1,994 | 893 | – |
| `duel:seed=4` | 26 + 26 | 26 | bound 9.77 | 13.9 | 9.8 | 1.42 | 1.42 | 9.84 | 9.87 | 215 | 45.7 | – |
| `duel:seed=38` | 26 + 26 | 26 | bound 19.2 | 27.2 | 19.2 | 1.42 | 1.42 | 19.8 | 21.7 | 285 | 109 | – |
| `goofspiel:4:info=winners+mistake:100:1:166` | 3 + 3 | 2 | 11 of 11 starts | 1.56 | 1 | 1.56 | 1.56 | 1 | 1 | 1.52 | 1.14 | – |
| `duel:seed=62` | 7 + 7 | 6 | 11 of 11 starts | 10.2 | 6.51 | 1.56 | 1.56 | 6.58 | 6.58 | 22.4 | 8.63 | – |
| `signal:seed=7` | 12 + 16 | 12 | 11 of 11 starts | 2.88 | 1.74 | 1.65 | 1.65 | 2.71 | 2.47 | 6.23 | 6.23 | 1.65 |
| `duel:seed=10` (pilot) | 35 + 35 | 27 | 11 of 11 starts | 238 | 135 | 1.76 | 1.76 | 136 | 136 | 436 | 137 | – |
| `signal:seed=43` | 13 + 12 | 12 | 11 of 11 starts | 7.93 | 4.46 | 1.78 | 1.78 | 7.98 | 5.56 | 31.1 | 21.2 | – |
| `duel:seed=68` | 471 + 471 | 471 | bound 128 | 247 | 129 | 1.92 | 1.92 | 144 | 144 | 25,987 | 5,426 | – |
| `signal:seed=1` | 18 + 17 | 16 | 11 of 11 starts | 26.6 | 13.8 | 1.93 | 1.93 | 88.4 | 20.8 | 74 | 59.3 | 1.65 |
| `goofspiel:4:info=winners+drop:0.25:997` (left out) | 5 + 5 | 7 | 11 of 11 starts | 8.95 | 4.53 | 1.98 | 1.98 | 19.3 | 6.59 | 25.9 | 8.45 | – |
| `signal:seed=22` | 38 + 41 | 42 | 11 of 11 starts | 21.6 | 10.6 | 2.04 | 2.04 | 16,176 | 23 | 68.4 | 45.6 | 2.04 |
| `signal:seed=31` | 4 + 5 | 3 | 11 of 11 starts | 3.57 | 1.66 | 2.16 | 2.16 | 2e+07 | 6.15 | 3.01 | 3.01 | – |
| `duel:seed=65` | 39 + 39 | 29 | 11 of 11 starts | 74.8 | 33.7 | 2.22 | 2.22 | 34.8 | 34.8 | 257 | 43.9 | – |
| `duel:seed=51` | 73 + 73 | 73 | bound 3.79 | 8.71 | 3.8 | 2.29 | 2.29 | 4.25 | 5.17 | 155 | 22.1 | 2.29 |
| `signal:seed=554+mistake:30:1:257` | 71 + 79 | 74 | 11 of 11 starts | 94.6 | 37 | 2.55 | 2.54 | 4e+11 | 110 | 431 | 198 | 12.75 |
| `duel:seed=55` (pilot) | 35 + 35 | 27 | 11 of 11 starts | 433 | 167 | 2.59 | 2.59 | 168 | 168 | 1,205 | 224 | – |
| `signal:seed=13` | 17 + 17 | 17 | bound 3.43 | 9.56 | 3.44 | 2.78 | 2.78 | 3.94 | 4.5 | 33.7 | 22.9 | 2.86 |
| `signal:seed=20` | 19 + 18 | 17 | 11 of 11 starts | 18.7 | 6.62 | 2.82 | 2.82 | 68.9 | 10.6 | 34.8 | 15 | – |
| `signal:seed=37` | 35 + 32 | 29 | 11 of 11 starts | 33.2 | 11.3 | 2.93 | 2.93 | 91.4 | 20.6 | 261 | 132 | – |
| `signal:seed=14` | 27 + 27 | 25 | 11 of 11 starts | 19.8 | 6.5 | 3.04 | 3.04 | 156 | 14 | 95.3 | 37.9 | – |
| `duel:seed=57` | 13 + 13 | 13 | bound 1.46 | 5.03 | 1.46 | 3.45 | 3.45 | 1.49 | 1.8 | 53.9 | 16.4 | – |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (left out) | 17 + 17 | 17 | bound 4.18 | 14.6 | 4.19 | 3.50 | 692,013,773,076.01 | 5.14 | 7.55 | 19.4 | 19.2 | 3.50 |
| `signal:seed=34` | 35 + 31 | 35 | 11 of 11 starts | 64.5 | 18.1 | 3.57 | 3.57 | 141 | 41.3 | 187 | 192 | 4.55 |
| `leduc:suits=3` | 44 + 45 | 47 | bound 21.5 | 79.1 | 21.5 | 3.67 | 3.67 | 602 | 63.6 | 71.8 | 91.4 | – |
| `duel:seed=32` | 141 + 141 | 141 | bound 1 | 3.69 | 1 | 3.69 | 3.69 | 1 | 1 | 588 | 15.9 | 2.85 |
| `signal:seed=6` | 30 + 26 | 32 | bound 15.8 | 60 | 15.8 | 3.79 | 3.79 | 77.5 | 29.4 | 229 | 64.8 | 3.79 |
| `leduc:ranks=5` | 75 + 75 | 66 | 11 of 11 starts | 33.5 | 8.75 | 3.83 | 3.83 | 3e+11 | 21.5 | 173 | 127 | 3.83 |
| `signal:seed=49` | 41 + 41 | 35 | 11 of 11 starts | 27.2 | 6.72 | 4.04 | 4.04 | 207,268 | 32.9 | 132 | 91.3 | 4.04 |
| `signal:seed=48` | 25 + 23 | 23 | 11 of 11 starts | 28.5 | 6.24 | 4.56 | 4.72 | 314 | 10.9 | 43.7 | 51.9 | 4.56 |
| `leduc` | 43 + 41 | 46 | bound 8.53 | 39.3 | 8.56 | 4.59 | 4.59 | 7,123 | 20.4 | 70.9 | 81.7 | 4.82 |
| `signal:seed=54` | 40 + 41 | 41 | 11 of 11 starts | 87.6 | 18.4 | 4.76 | 4.76 | 1,107 | 42.6 | 158 | 102 | 4.76 |
| `signal:seed=5` | 36 + 31 | 36 | 11 of 11 starts | 32.3 | 5.32 | 6.07 | 6.05 | 34,568 | 7.63 | 232 | 75 | 2.54 |
| `signal:seed=29` | 9 + 9 | 9 | bound 3.14 | 22.1 | 3.14 | 7.02 | 7.02 | 3.92 | 3.9 | 91.1 | 22.1 | 9.99 |
| `kuhn:6+mistake:15:1:308` | 5 + 5 | 3 | 11 of 11 starts | 8.73 | 1 | 8.73 | 8.73 | 26 | 4.47 | 4.52 | 4.52 | – |
| `signal:seed=890+skew:1:891` | 88 + 92 | 98 | bound 13 | 115 | 13 | 8.81 | 8.84 | 4,708 | 35.2 | 450 | 370 | 66.69 |
| `leduc+skew:2:883+drop:0.25:838` | 8 + 8 | 8 | bound 1.11 | 10.2 | 1.11 | 9.18 | 9.13 | 1.15 | 1.65 | 159 | 157 | 9.18 |
| `leduc:ranks=4` | 47 + 44 | 45 | 11 of 11 starts | 74.3 | 7.41 | 10.02 | 10.04 | 4e+09 | 20.2 | 620 | 72.8 | 10.77 |
| `signal:seed=533+noise:0.3:898` | 35 + 35 | 35 | bound 9.35 | 114 | 9.38 | 12.17 | 12.17 | 11 | 12 | 2,179 | 334 | 12.17 |
| `leduc:cap=1` | 22 + 22 | 22 | bound 5.48 | 106 | 5.5 | 19.28 | 19.28 | 6.86 | 6.26 | 331 | 26.6 | 3.63 |

### P1 and P2, counted

| Copy | Games | c at most 3 (P1: 80%) | c above 3 (against: over 40%) | Median c | Largest c |
|---|---|---|---|---|---|
| 1 | all test games | 24 of 43 (56%) | 19 of 43 (44%) | 2.78 | 19.28 |
| 1 | with freedom and κ own of 3 or more | 21 of 40 (52%) | 19 of 40 (48%) | 2.88 | 19.28 |
| 1 | certified games | 11 of 21 (52%) | 10 of 21 (48%) | 2.78 | 19.28 |
| 1 | core κ | 25 of 43 (58%) | 18 of 43 (42%) | 2.82 | 66.69 |
| 2 | all test games | 24 of 43 (56%) | 19 of 43 (44%) | 2.78 | 19.28 |
| 2 | with freedom and κ own of 3 or more | 21 of 40 (52%) | 19 of 40 (48%) | 2.88 | 19.28 |
| 2 | certified games | 11 of 21 (52%) | 10 of 21 (48%) | 2.78 | 19.28 |
| 2 | core κ | 25 of 43 (58%) | 18 of 43 (42%) | 2.82 | 67.42 |

| Copy | Recipe, games with c of 1.3 or more | Gets ¾ of the log gain (P2: 80%, against: under half) | Median share | Better than own |
|---|---|---|---|---|
| 1 | equal norms, 300 half steps (the pilot's) | 14 of 35 (40%) | -0.50 | 15 of 35 (43%) |
| 1 | equal norms, 10 half steps | 12 of 35 (34%) | 0.56 | 31 of 35 (89%) |
| 1 | equal norms, converged | 7 of 35 (20%) | -19.83 | 9 of 35 (26%) |
| 1 | equal sums (null) | 0 of 35 (0%) | -1.23 | 4 of 35 (11%) |
| 1 | sums ∝ reach (null) | 0 of 35 (0%) | -0.59 | 8 of 35 (23%) |
| 2 | equal norms, 300 half steps (the pilot's) | 14 of 35 (40%) | -0.50 | 15 of 35 (43%) |
| 2 | equal norms, 10 half steps | 12 of 35 (34%) | 0.56 | 31 of 35 (89%) |
| 2 | equal norms, converged | 7 of 35 (20%) | -19.91 | 9 of 35 (26%) |
| 2 | equal sums (null) | 0 of 35 (0%) | -1.23 | 4 of 35 (11%) |
| 2 | sums ∝ reach (null) | 0 of 35 (0%) | -0.59 | 8 of 35 (23%) |

By family, test games:

| Copy | Family | Games | Median c | Least | Most |
|---|---|---|---|---|---|
| 1 | duel | 15 | 1.42 | 1.00 | 3.69 |
| 1 | goofspiel | 1 | 1.56 | 1.56 | 1.56 |
| 1 | kuhn | 1 | 8.73 | 8.73 | 8.73 |
| 1 | leduc | 6 | 6.88 | 3.67 | 19.28 |
| 1 | matrix | 1 | 1.00 | 1.00 | 1.00 |
| 1 | signal | 19 | 3.04 | 1.65 | 12.17 |
| 2 | duel | 15 | 1.42 | 1.00 | 3.69 |
| 2 | goofspiel | 1 | 1.56 | 1.56 | 1.56 |
| 2 | kuhn | 1 | 8.73 | 8.73 | 8.73 |
| 2 | leduc | 6 | 6.86 | 3.67 | 19.28 |
| 2 | matrix | 1 | 1.00 | 1.00 | 1.00 |
| 2 | signal | 19 | 3.04 | 1.65 | 12.17 |

Gate: c is 1.3 or more on 37 of 47 games (copy 1) and 37 (copy 2).

P6 (a check): the rank from the game (played actions less played infosets less the moves inside the equilibrium set, for either player) equals the numerical rank on 98 of 98 runs. Largest singular value dropped: 4.4e-16, least kept: 3.8e-13.

Certified on 23 of 47 settled games; best κ over its proven lower bound at most 1.0055. On the others all starts end within 0.23% of the best. Flickering actions in the last passes: 1 of 98 runs.

### How far the best sums are from the run's own

Root mean square change of log(sum), and the largest factor, a common factor per player left out. Best: the optimiser's end. Near: the nearest sums with κ within 5% of the best. Test games, copy 1.

|  | Median rms | Largest rms | Median largest factor | Largest factor |
|---|---|---|---|---|
| Best | 2.06 | 49.08 | 637 | 1e+45 |
| Near | 0.80 | 2.96 | 20.1 | 1,039 |

### The infoset that carries h_min

The infoset with the largest weight in the slowest mode at the run's own sums, its weight there (both players' weights add up to 1), its least played share, the opponent's and chance's reach of it, and the weight at the best sums. Copy 1.

| Game | Own sums | Weight | Least share | Reach | Best sums | Weight |
|---|---|---|---|---|---|---|
| `matrix:seed=27` | P1I0 | 0.50 | 0.15 | 1 | P1I0 | 0.50 |
| `duel:seed=11` | P2I2 | 0.26 | 0.259 | 1 | P1I0 | 0.25 |
| `duel:seed=383+depth:5` | P2I1 | 0.32 | 0.424 | 1 | P2I1 | 0.25 |
| `duel:seed=31` | P1I4 | 0.34 | 0.341 | 0.341 | P2I8 | 0.25 |
| `duel:seed=9` (pilot) | P1I4 | 0.32 | 0.0155 | 1 | P1I4 | 0.25 |
| `duel:seed=35` | P2I2 | 0.32 | 0.354 | 1 | P2I2 | 0.25 |
| `duel:seed=64` (pilot) | P2I2 | 0.33 | 0.481 | 1 | P2I2 | 0.25 |
| `duel:seed=56` | P2I2 | 0.34 | 0.166 | 1 | P1I4 | 0.25 |
| `duel:seed=24` | P2I2 | 0.35 | 0.384 | 1 | P1I3 | 0.25 |
| `duel:seed=932+reveal:0.7` | P2I22 | 0.19 | 0.161 | 0.231 | P2I28 | 0.14 |
| `duel:seed=4` | P1I45 | 0.28 | 0.459 | 0.466 | P1I0 | 0.13 |
| `duel:seed=38` | P2I56 | 0.23 | 0.291 | 1 | P2I56 | 0.17 |
| `goofspiel:4:info=winners+mistake:100:1:166` | P1I74 | 0.50 | 0.5 | 0.0995 | P2I200 | 0.50 |
| `duel:seed=62` | P2I11 | 0.38 | 0.224 | 0.224 | P2I3 | 0.25 |
| `signal:seed=7` | P1I178 | 0.39 | 0.394 | 1 | P1I202 | 0.24 |
| `duel:seed=10` (pilot) | P1I56 | 0.28 | 0.244 | 0.0597 | P1I4 | 0.13 |
| `signal:seed=43` | P1I2 | 0.28 | 0.374 | 0.551 | P1I74 | 0.18 |
| `duel:seed=68` | P1I739 | 0.32 | 0.434 | 0.246 | P1I628 | 0.09 |
| `signal:seed=1` | P2I53 | 0.37 | 0.0947 | 1 | P2I40 | 0.17 |
| `signal:seed=22` | P2I212 | 0.24 | 0.0938 | 1 | P2I212 | 0.17 |
| `signal:seed=31` | P1I36 | 0.36 | 0.167 | 1 | P1I32 | 0.24 |
| `duel:seed=65` | P2I70 | 0.35 | 0.145 | 0.0211 | P1I153 | 0.12 |
| `duel:seed=51` | P1I0 | 0.22 | 0.369 | 1 | P1I1201 | 0.16 |
| `signal:seed=554+mistake:30:1:257` | P1I643 | 0.16 | 0.156 | 0.0783 | P1I640 | 0.25 |
| `duel:seed=55` (pilot) | P1I109 | 0.39 | 0.121 | 0.0145 | P2I25 | 0.13 |
| `signal:seed=13` | P2I120 | 0.21 | 0.118 | 1 | P2I11 | 0.23 |
| `signal:seed=20` | P1I33 | 0.26 | 0.3 | 0.111 | P1I0 | 0.19 |
| `signal:seed=37` | P1I240 | 0.23 | 0.471 | 0.209 | P2I1 | 0.16 |
| `signal:seed=14` | P2I3 | 0.14 | 0.474 | 0.148 | P2I78 | 0.13 |
| `duel:seed=57` | P1I14 | 0.47 | 0.235 | 0.812 | P2I26 | 0.25 |
| `signal:seed=34` | P2I58 | 0.24 | 0.45 | 1 | P2I173 | 0.25 |
| `leduc:suits=3` | P1I20 | 0.40 | 0.0491 | 0.891 | P1I20 | 0.30 |
| `duel:seed=32` | P2I61 | 0.50 | 0.0859 | 0.00739 | P1I464 | 0.14 |
| `signal:seed=6` | P2I51 | 0.28 | 0.372 | 0.0457 | P2I283 | 0.17 |
| `leduc:ranks=5` | P1I674 | 0.22 | 0.0494 | 0.208 | P1I702 | 0.10 |
| `signal:seed=49` | P2I209 | 0.22 | 0.269 | 0.477 | P2I51 | 0.22 |
| `signal:seed=48` | P2I40 | 0.19 | 0.421 | 1 | P1I276 | 0.10 |
| `leduc` | P2I104 | 0.18 | 0.371 | 1 | P2I104 | 0.12 |
| `signal:seed=54` | P2I141 | 0.33 | 0.4 | 0.0602 | P1I192 | 0.14 |
| `signal:seed=5` | P1I775 | 0.44 | 0.158 | 0.287 | P2I15 | 0.22 |
| `signal:seed=29` | P2I28 | 0.45 | 0.268 | 0.0123 | P2I176 | 0.12 |
| `kuhn:6+mistake:15:1:308` | P2I6 | 0.47 | 0.5 | 1 | P1I0 | 0.25 |
| `signal:seed=890+skew:1:891` | P2I81 | 0.34 | 0.1 | 0.28 | P2I266 | 0.13 |
| `leduc+skew:2:883+drop:0.25:838` | P2I23 | 0.49 | 0.102 | 1 | P1I4 | 0.26 |
| `leduc:ranks=4` | P2I282 | 0.37 | 0.319 | 0.00627 | P2I212 | 0.14 |
| `signal:seed=533+noise:0.3:898` | P2I147 | 0.48 | 0.329 | 0.143 | P2I40 | 0.16 |
| `leduc:cap=1` | P1I81 | 0.40 | 0.456 | 0.337 | P1I74 | 0.15 |

## Step 2: the sums set once in plain `pdcfr+`

Twelve test games, two copies, copy 1 shown. Every arm but the first has h_max 0.60. Slope: decades of NashConv per 100,000 passes over the last 60% of the passes above 1e-14. Map: the linear map's own curve over the same passes, from the state at their start. Passes: to 1e-14, cap 300,000.

| Game | Sums | κ set | h_max set | Slowest mode's rate | Map | Slope | R² | Slowest mode's share | h_max at the end | Passes |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=32` | untouched | 3.7 | 0.667 | -61.8 | 34.1 | 36.7 | 0.95 | 0.25 | 0.666 | 28,519 |
| `duel:seed=32` | uniform | 3.7 | 0.600 | 1,159 | 1,231 | 1,232 | 0.93 | 0.37 | 0.600 | 589 |
| `duel:seed=32` | best | 1.02 | 0.600 | 13,857 | 14,034 | 14,022 | 0.98 | 0.20 | 0.600 | 58 |
| `duel:seed=32` | norm10 | 1 | 0.600 | 13,857 | 13,925 | 13,915 | 0.97 | 0.01 | 0.600 | 58 |
| `duel:seed=32` | norm300 | 1 | 0.600 | 13,857 | 13,925 | 13,915 | 0.97 | 0.01 | 0.600 | 58 |
| `duel:seed=32` | random | 10.4 | 0.600 | 145 | 147 | 147 | 0.92 | 0.94 | 0.600 | 4,698 |
| `duel:seed=4` | untouched | 13.9 | 0.659 | 97.9 | 97.9 | 97.9 | 0.99 | 1.00 | 0.659 | 7,630 |
| `duel:seed=4` | uniform | 13.9 | 0.600 | 81.2 | 81.2 | 81.2 | 0.99 | 1.00 | 0.600 | 9,102 |
| `duel:seed=4` | best | 9.91 | 0.600 | 159 | 162 | 162 | 0.99 | 0.21 | 0.600 | 4,839 |
| `duel:seed=4` | norm10 | 9.87 | 0.600 | 161 | 163 | 163 | 1.00 | 0.08 | 0.600 | 4,815 |
| `duel:seed=4` | norm300 | 9.84 | 0.600 | 162 | 164 | 164 | 1.00 | 0.08 | 0.600 | 4,803 |
| `duel:seed=4` | random | 14.4 | 0.600 | 75.6 | 75.4 | 75.5 | 0.99 | 1.00 | 0.600 | 9,960 |
| `duel:seed=51` | untouched | 8.71 | 0.621 | 221 | 221 | 221 | 0.98 | 1.00 | 0.621 | 2,714 |
| `duel:seed=51` | uniform | 8.71 | 0.600 | 207 | 207 | 207 | 0.98 | 1.00 | 0.600 | 2,899 |
| `duel:seed=51` | best | 3.99 | 0.600 | 994 | 996 | 996 | 0.99 | 1.00 | 0.600 | 621 |
| `duel:seed=51` | norm10 | 5.17 | 0.600 | 589 | 586 | 586 | 0.98 | 1.00 | 0.600 | 1,020 |
| `duel:seed=51` | norm300 | 4.25 | 0.600 | 875 | 869 | 869 | 0.99 | 1.00 | 0.600 | 705 |
| `duel:seed=51` | random | 48.2 | 0.600 | 6.72 | 6.72 | 6.72 | 0.95 | 1.00 | 0.600 | 87,232 |
| `duel:seed=62` | untouched | 10.2 | 0.636 | 170 | 171 | 171 | 0.98 | 0.99 | 0.636 | 4,506 |
| `duel:seed=62` | uniform | 10.2 | 0.600 | 151 | 152 | 153 | 0.98 | 0.99 | 0.600 | 5,097 |
| `duel:seed=62` | best | 6.81 | 0.600 | 338 | 338 | 338 | 1.00 | 0.91 | 0.600 | 2,397 |
| `duel:seed=62` | norm10 | 6.58 | 0.600 | 362 | 363 | 363 | 1.00 | 0.92 | 0.600 | 2,230 |
| `duel:seed=62` | norm300 | 6.58 | 0.600 | 362 | 363 | 363 | 1.00 | 0.92 | 0.600 | 2,230 |
| `duel:seed=62` | random | 18.8 | 0.600 | 44.1 | 46.3 | 46.4 | 0.99 | 0.36 | 0.600 | 17,072 |
| `kuhn:6+mistake:15:1:308` | untouched | 8.73 | 0.617 | 218 | 218 | 218 | 0.99 | 1.00 | 0.617 | 3,698 |
| `kuhn:6+mistake:15:1:308` | uniform | 8.73 | 0.600 | 206 | 206 | 206 | 0.99 | 1.00 | 0.600 | 3,938 |
| `kuhn:6+mistake:15:1:308` | best | 1.05 | 0.600 | 13,857 | 13,911 | 13,911 | 0.98 | 0.18 | 0.600 | 65 |
| `kuhn:6+mistake:15:1:308` | norm10 | 4.47 | 0.600 | 790 | 788 | 788 | 0.99 | 1.00 | 0.600 | 1,036 |
| `kuhn:6+mistake:15:1:308` | random | 1,100 | 0.600 | 0.0129 | 0.0132 | 0.0129 | 0.01 | 1.00 | 0.600 | 300,000 (cap) |
| `leduc` | untouched | 39.3 | 0.665 | 12.4 | 12.4 | 12.4 | 1.00 | 1.00 | 0.665 | 64,801 |
| `leduc` | uniform | 39.3 | 0.600 | 10.1 | 10.1 | 10.1 | 1.00 | 1.00 | 0.600 | 79,404 |
| `leduc` | best | 8.96 | 0.600 | 195 | 195 | 195 | 1.00 | 0.99 | 0.600 | 4,232 |
| `leduc` | norm10 | 20.4 | 0.600 | 37.5 | 37.5 | 37.5 | 0.99 | 1.00 | 0.600 | 21,196 |
| `leduc` | random | 247 | 0.600 | 0.255 | 0.274 | 0.273 | 0.28 | 0.98 | 0.600 | 300,000 (cap) |
| `leduc:cap=1` | untouched | 106 | 0.667 | 1.72 | 1.7 | 1.7 | 0.74 | 1.00 | 0.667 | 191,389 |
| `leduc:cap=1` | uniform | 106 | 0.600 | 1.39 | 1.46 | 1.39 | 0.73 | 1.00 | 0.600 | 226,500 |
| `leduc:cap=1` | best | 5.77 | 0.600 | 472 | 507 | 507 | 0.99 | 0.29 | 0.600 | 1,244 |
| `leduc:cap=1` | norm10 | 6.26 | 0.600 | 401 | 407 | 407 | 1.00 | 0.88 | 0.600 | 1,250 |
| `leduc:cap=1` | norm300 | 6.86 | 0.600 | 334 | 333 | 333 | 1.00 | 1.00 | 0.600 | 1,690 |
| `leduc:cap=1` | random | 591 | 0.600 | 0.0448 | 0.0958 | 0.0973 | 0.02 | 0.97 | 0.600 | 300,000 (cap) |
| `leduc:suits=3` | untouched | 79.1 | 0.666 | 3.08 | 3.08 | 3.07 | 1.00 | 1.00 | 0.666 | 264,000 |
| `leduc:suits=3` | uniform | 79.1 | 0.600 | 2.5 | 2.5 | 2.5 | 1.00 | 1.00 | 0.600 | 300,000 (cap) |
| `leduc:suits=3` | best | 22.5 | 0.600 | 30.8 | 30.8 | 30.8 | 0.99 | 1.00 | 0.600 | 26,741 |
| `leduc:suits=3` | norm10 | 63.6 | 0.600 | 3.87 | 3.86 | 3.87 | 1.00 | 1.00 | 0.600 | 209,056 |
| `leduc:suits=3` | random | 216 | 0.600 | 0.334 | 0.375 | 0.372 | 0.71 | 0.05 | 0.600 | 300,000 (cap) |
| `signal:seed=20` | untouched | 18.7 | 0.623 | 48.2 | 48.3 | 48.2 | 0.99 | 1.00 | 0.623 | 16,797 |
| `signal:seed=20` | uniform | 18.7 | 0.600 | 44.7 | 44.7 | 44.7 | 0.99 | 1.00 | 0.600 | 18,228 |
| `signal:seed=20` | best | 6.94 | 0.600 | 326 | 327 | 327 | 1.00 | 0.76 | 0.600 | 2,642 |
| `signal:seed=20` | norm10 | 10.6 | 0.600 | 139 | 139 | 139 | 1.00 | 1.00 | 0.600 | 6,040 |
| `signal:seed=20` | random | 64.8 | 0.600 | 3.73 | 3.72 | 3.73 | 0.99 | 1.00 | 0.600 | 217,008 |
| `signal:seed=43` | untouched | 7.93 | 0.664 | 305 | 328 | 327 | 0.98 | 0.99 | 0.664 | 1,819 |
| `signal:seed=43` | uniform | 7.93 | 0.600 | 249 | 248 | 248 | 0.98 | 1.00 | 0.600 | 2,242 |
| `signal:seed=43` | best | 4.68 | 0.600 | 720 | 719 | 719 | 0.99 | 0.99 | 0.600 | 807 |
| `signal:seed=43` | norm10 | 5.56 | 0.600 | 508 | 505 | 505 | 0.99 | 1.00 | 0.600 | 1,187 |
| `signal:seed=43` | random | 13.7 | 0.600 | 83.7 | 84.3 | 83.8 | 0.97 | 1.00 | 0.600 | 6,320 |
| `signal:seed=49` | untouched | 27.2 | 0.627 | 23.2 | 23.2 | 23.2 | 1.00 | 1.00 | 0.627 | 32,928 |
| `signal:seed=49` | uniform | 27.2 | 0.600 | 21.2 | 21.3 | 21.2 | 1.00 | 1.00 | 0.600 | 36,696 |
| `signal:seed=49` | best | 7.03 | 0.600 | 318 | 323 | 323 | 1.00 | 0.40 | 0.600 | 2,532 |
| `signal:seed=49` | norm10 | 32.9 | 0.600 | 14.5 | 14.5 | 14.5 | 0.99 | 1.00 | 0.600 | 54,756 |
| `signal:seed=49` | random | 226 | 0.600 | 0.305 | 0.317 | 0.31 | 0.32 | 1.00 | 0.600 | 300,000 (cap) |
| `signal:seed=533+noise:0.3:898` | untouched | 114 | 0.664 | 1.47 | 1.48 | 1.47 | 0.96 | 1.00 | 0.664 | 300,000 (cap) |
| `signal:seed=533+noise:0.3:898` | uniform | 114 | 0.600 | 1.2 | 1.22 | 1.2 | 0.94 | 1.00 | 0.600 | 300,000 (cap) |
| `signal:seed=533+noise:0.3:898` | best | 9.83 | 0.600 | 162 | 162 | 162 | 1.00 | 0.63 | 0.600 | 5,463 |
| `signal:seed=533+noise:0.3:898` | norm10 | 12 | 0.600 | 109 | 109 | 109 | 0.98 | 0.97 | 0.600 | 7,665 |
| `signal:seed=533+noise:0.3:898` | norm300 | 11 | 0.600 | 129 | 135 | 135 | 0.99 | 0.31 | 0.600 | 6,276 |
| `signal:seed=533+noise:0.3:898` | random | 708 | 0.600 | 0.0312 | 0.0408 | 0.0381 | 0.02 | 0.99 | 0.600 | 300,000 (cap) |

P3: the best sums against the run's own relative sums, both at h_max 0.60.

| Game | c | c² | Map's factor | Measured | Measured, copy 2 | Measured / map | Copy 2 | Lowest R² |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=32` | 3.64 | 13.2 | 11.4 | 11.4 | 11.4 | 0.999 | 0.999 | 0.93 |
| `duel:seed=4` | 1.40 | 1.96 | 1.99 | 1.99 | 1.99 | 1.000 | 1.000 | 0.99 |
| `duel:seed=51` | 2.18 | 4.77 | 4.82 | 4.82 | 4.82 | 1.000 | 1.000 | 0.98 |
| `duel:seed=62` | 1.49 | 2.23 | 2.22 | 2.22 | 2.22 | 0.999 | 0.999 | 0.98 |
| `kuhn:6+mistake:15:1:308` | 8.33 | 69.4 | 67.6 | 67.6 | 67.6 | 1.001 | 1.001 | 0.98 |
| `leduc` | 4.38 | 19.2 | 19.3 | 19.3 | 19.3 | 1.001 | 1.000 | 1.00 |
| `leduc:cap=1` | 18.36 | 337 | 348 | 365 | 365 | 1.049 | 1.049 | 0.73 |
| `leduc:suits=3` | 3.51 | 12.3 | 12.3 | 12.3 | 12.3 | 1.002 | 1.003 | 0.99 |
| `signal:seed=20` | 2.70 | 7.27 | 7.31 | 7.31 | 7.31 | 1.000 | 1.000 | 0.99 |
| `signal:seed=43` | 1.70 | 2.88 | 2.9 | 2.9 | 2.91 | 1.000 | 1.000 | 0.98 |
| `signal:seed=49` | 3.86 | 14.9 | 15.2 | 15.2 | 15.2 | 1.003 | 1.003 | 1.00 |
| `signal:seed=533+noise:0.3:898` | 11.61 | 135 | 133 | 136 | 136 | 1.017 | 1.017 | 0.94 |

Measured within 30% of the map's factor in both copies: 12 of 12 (100%).

| Sums | Slope / map, least | Median | Most |
|---|---|---|---|
| best | 0.999 | 1.000 | 1.002 |
| norm10 | 0.999 | 1.000 | 1.002 |
| norm300 | 0.999 | 1.000 | 1.001 |
| random | 0.930 | 1.000 | 1.016 |
| uniform | 0.954 | 1.000 | 1.001 |
| untouched | 0.997 | 1.000 | 1.077 |

Support unchanged at the fit's start in 132 of 132 runs; alternation at the end in 0; largest change of h_max from the moment the sums were set to the end 7.7e-04.

## Step 3: UCF with and without its pace

Five copies, medians. Iterations to 1e-12 of the range (a run that never arrives counts at 50,000; how many copies did not). Gain: pace off over pace on, per copy, then the median, with the least and the most. Turn = 2π/h_min in passes, κ and h_max at the same iterations, in the last factor of 3 before the first of the two runs is solved, on the support and equilibrium of each run's own end. κ best: step 1.

| Game | Pace off | Pace on | Gain | Least to most | Turn off | on | Ratio | κ off | on | Ratio | h_max off | on | κ best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:cap=1` | 50,000 (3 never) | 3,124 | 14.14 | 12.83 to 17.59 | 524 | 122 | 4.81 | 159 | 38.3 | 4.18 | 1.90 | 1.97 | 5.5 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (left out) | 43,820 (2 never) | 1,941 | 10.73 | 1.57 to 32.34 | 83.5 | 69.9 | 1.20 | 20.5 | 16.1 | 1.27 | 1.54 | 1.42 | 4.19 |
| `signal:seed=7` | 1,617 | 298 | 4.76 | 1.14 to 5.63 | 15.7 | 15.6 | 1.01 | 4.41 | 4.28 | 1.05 | 1.76 | 1.70 | 1.74 |
| `duel:seed=57` | 4,004 | 926 | 4.32 | 3.84 to 4.51 | 53.7 | 18.5 | 2.90 | 6.54 | 3.94 | 1.67 | 0.77 | 1.32 | 1.46 |
| `signal:seed=533+noise:0.3:898` | 4,408 | 1,602 | 2.73 | 2.44 to 3.26 | 552 | 111 | 5.25 | 154 | 31.8 | 5.12 | 1.75 | 1.80 | 9.38 |
| `duel:seed=51` | 50,000 (5 never) | 19,658 | 2.54 | 2.49 to 2.54 | 43.5 | 42.4 | 1.03 | 10.5 | 9.74 | 1.07 | 1.51 | 1.61 | 3.8 |
| `signal:seed=29` | 2,250 | 990 | 2.27 | 1.28 to 2.37 | 89.6 | 49.4 | 1.82 | 15.4 | 10.6 | 1.45 | 1.08 | 1.21 | 3.14 |
| `duel:seed=55` (pilot) | 30,674 | 15,063 | 2.23 | 1.77 to 2.45 | 3,491 | 1,552 | 2.26 | 538 | 313 | 1.72 | 0.97 | 1.15 | 167 |
| `leduc:ranks=4` | 5,397 | 2,447 | 2.21 | 2.04 to 2.48 | 473 | 174 | 2.69 | 120 | 45.8 | 2.59 | 1.59 | 1.63 | 7.41 |
| `signal:seed=54` | 5,610 | 2,687 | 2.13 | 1.65 to 2.19 | 605 | 214 | 2.83 | 138 | 54.5 | 2.53 | 1.44 | 1.58 | 18.4 |
| `duel:seed=68` | 15,981 | 7,733 | 2.05 | 1.91 to 2.32 | 2,778 | 1,321 | 2.10 | 651 | 310 | 2.10 | 1.47 | 1.47 | 129 |
| `signal:seed=13` | 1,518 | 750 | 2.04 | 1.75 to 2.14 | 62.1 | 50.8 | 1.22 | 12.9 | 10.8 | 1.19 | 1.31 | 1.28 | 3.44 |
| `signal:seed=34` | 10,169 | 5,449 | 1.87 | 1.42 to 2.44 | 276 | 284 | 0.97 | 89 | 90.3 | 0.99 | 2.02 | 2.00 | 18.1 |
| `signal:seed=20` | 2,148 | 1,238 | 1.80 | 1.48 to 1.94 | 126 | 72.6 | 2.25 | 24.2 | 12.8 | 1.84 | 1.22 | 1.34 | 6.62 |
| `signal:seed=49` | 2,424 | 1,588 | 1.54 | 1.28 to 1.58 | 223 | 135 | 1.65 | 48.6 | 37.4 | 1.30 | 1.37 | 1.71 | 6.72 |
| `leduc:ranks=5` | 2,816 | 1,692 | 1.53 | 0.48 to 1.78 | 266 | 117 | 2.28 | 74.8 | 31.3 | 2.39 | 1.76 | 1.70 | 8.75 |
| `signal:seed=1` | 2,516 | 1,723 | 1.46 | 1.42 to 1.88 | 159 | 133 | 1.22 | 34.5 | 27.6 | 1.25 | 1.36 | 1.30 | 13.8 |
| `duel:seed=10` (pilot) | 11,105 | 6,682 | 1.41 | 1.26 to 1.71 | 1,239 | 782 | 1.60 | 259 | 164 | 1.60 | 1.32 | 1.41 | 135 |
| `signal:seed=890+skew:1:891` | 7,153 | 4,901 (1 never) | 1.41 | 0.14 to 1.58 | 629 | 372 | 2.20 | 191 | 110 | 2.22 | 1.91 | 1.89 | 13 |
| `signal:seed=37` | 2,250 | 1,426 | 1.39 | 1.37 to 1.87 | 263 | 112 | 2.34 | 50.2 | 23.3 | 2.16 | 1.20 | 1.30 | 11.3 |
| `duel:seed=32` | 566 | 409 | 1.38 | 1.35 to 1.38 | 34.5 | 35.1 | 0.98 | 8.4 | 8.44 | 0.99 | 1.53 | 1.51 | 1 |
| `signal:seed=43` | 1,042 | 804 | 1.26 | 1.19 to 1.65 | 54.1 | 49.7 | 1.09 | 17.2 | 15.6 | 1.11 | 2.00 | 1.97 | 4.46 |
| `duel:seed=65` | 5,720 | 4,625 | 1.24 | 1.12 to 1.39 | 647 | 520 | 1.24 | 140 | 112 | 1.24 | 1.36 | 1.36 | 33.7 |
| `leduc:suits=3` | 4,451 | 3,674 | 1.17 | 1.07 to 1.35 | 323 | 264 | 1.22 | 88.1 | 73 | 1.21 | 1.73 | 1.74 | 21.5 |
| `signal:seed=14` | 1,340 | 1,125 | 1.16 | 1.00 to 1.36 | 141 | 87.5 | 1.63 | 38 | 24.5 | 1.55 | 1.69 | 1.78 | 6.5 |
| `duel:seed=56` | 16,788 | 14,199 | 1.14 | 0.96 to 1.60 | 2,023 | 1,765 | 1.15 | 362 | 351 | 1.03 | 1.13 | 1.24 | 321 |
| `signal:seed=6` | 5,946 | 5,045 | 1.11 | 1.08 to 1.31 | 333 | 275 | 1.22 | 105 | 88.3 | 1.24 | 2.01 | 1.99 | 15.8 |
| `duel:seed=35` | 4,161 | 3,781 | 1.10 | 0.89 to 1.17 | 561 | 561 | 1.00 | 117 | 117 | 1.00 | 1.31 | 1.32 | 109 |
| `goofspiel:4:info=winners+drop:0.25:997` (left out) | 708 | 637 | 1.09 | 1.02 to 1.19 | 53.3 | 43.1 | 1.24 | 11.7 | 9.56 | 1.22 | 1.37 | 1.39 | 4.53 |
| `signal:seed=31` | 418 | 394 | 1.06 | 1.06 to 1.06 | 30.2 | 29.4 | 1.03 | 4.07 | 3.99 | 1.02 | 0.85 | 0.85 | 1.66 |
| `leduc` | 4,121 | 3,928 | 1.06 | 0.72 to 1.39 | 238 | 211 | 1.13 | 73.4 | 64.6 | 1.11 | 1.93 | 1.93 | 8.56 |
| `duel:seed=38` | 3,008 | 2,764 | 1.06 | 0.88 to 1.40 | 135 | 138 | 0.98 | 24.2 | 36.6 | 0.68 | 1.13 | 1.72 | 19.2 |
| `duel:seed=4` | 786 | 744 | 1.06 | 1.01 to 1.16 | 91 | 83.1 | 1.10 | 22.6 | 20.6 | 1.10 | 1.56 | 1.56 | 9.8 |
| `signal:seed=22` | 1,271 | 1,227 | 1.01 | 0.97 to 1.11 | 138 | 113 | 1.22 | 39.2 | 30.4 | 1.29 | 1.78 | 1.69 | 10.6 |
| `matrix:seed=27` | 538 | 538 | 1.00 | 1.00 to 1.00 | 36.4 | 36.4 | 1.00 | 8.25 | 8.25 | 1.00 | 1.43 | 1.43 | 8.25 |
| `kuhn:6+mistake:15:1:308` | 454 | 454 | 1.00 | 1.00 to 1.00 | 89 | 89 | 1.00 | 7.74 | 7.74 | 1.00 | 0.55 | 0.55 | 1 |
| `goofspiel:4:info=winners+mistake:100:1:166` | 617 | 617 | 1.00 | 1.00 to 1.00 | 94.6 | 94.6 | 1.00 | 1.71 | 1.71 | 1.00 | 0.11 | 0.11 | 1 |
| `duel:seed=11` | 697 | 697 | 1.00 | 1.00 to 1.00 | 192 | 192 | 1.00 | 38.2 | 38.2 | 1.00 | 1.25 | 1.25 | 38 |
| `duel:seed=62` | 372 | 374 | 1.00 | 0.95 to 1.00 | 41.9 | 41.9 | 1.00 | 9.01 | 9.01 | 1.00 | 1.35 | 1.35 | 6.51 |
| `leduc+skew:2:883+drop:0.25:838` | 7,809 | 8,444 | 1.00 | 0.78 to 1.08 | 59.6 | 59.4 | 1.00 | 20.2 | 20 | 1.00 | 2.15 | 2.15 | 1.11 |
| `duel:seed=932+reveal:0.7` | 26,971 | 26,442 | 1.00 | 0.91 to 1.11 | 3,280 | 3,291 | 1.00 | 703 | 707 | 1.00 | 1.35 | 1.35 | 440 |
| `signal:seed=5` | 5,143 | 5,243 | 0.97 | 0.72 to 2.83 | 132 | 130 | 1.04 | 43.3 | 41.1 | 1.07 | 2.04 | 2.02 | 5.32 |
| `signal:seed=554+mistake:30:1:257` | 23,952 (1 never) | 50,000 (3 never) | 0.93 | 0.19 to 1.19 | 687 | 620 | 1.10 | 213 | 193 | 1.08 | 1.94 | 1.96 | 37 |
| `duel:seed=64` (pilot) | 8,281 | 8,781 | 0.93 | 0.79 to 1.11 | 1,869 | 1,482 | 1.26 | 313 | 305 | 1.02 | 1.05 | 1.29 | 283 |
| `duel:seed=383+depth:5` | 818 | 818 | 0.87 | 0.80 to 1.51 | 126 | 132 | 0.95 | 22.5 | 22.8 | 0.99 | 1.12 | 1.09 | 21.6 |
| `signal:seed=48` | 1,249 | 1,413 | 0.85 | 0.46 to 1.06 | 168 | 141 | 1.20 | 50.4 | 42.7 | 1.16 | 1.89 | 1.95 | 6.24 |
| `duel:seed=9` (pilot) | 4,494 | 4,715 | 0.83 | 0.67 to 1.31 | 731 | 725 | 1.00 | 172 | 171 | 1.00 | 1.48 | 1.48 | 156 |
| `duel:seed=31` | 475 | 672 | 0.71 | 0.64 to 1.20 | 97.7 | 97.8 | 1.00 | 19.6 | 19.6 | 1.00 | 1.26 | 1.26 | 11.2 |
| `duel:seed=24` | 3,928 | 50,000 (3 never) | 0.10 | 0.07 to 0.77 | 591 | 510 | 1.17 | 146 | 134 | 1.08 | 1.55 | 1.68 | 122 |

P5, P5a and P8. Ratios are off over on for the turn and κ, on over off for h_max. The turn on UCF's support reads both runs at UCF's end.

| Games | Count | Median gain | Turn ratio (P5a: 1.5) | κ ratio (P5: at most 1.2, against 1.5) | h_max ratio | Turn ratio, UCF's support | Spearman turn, gain (P8: 0.6, against 0.3) | Spearman κ, gain |
|---|---|---|---|---|---|---|---|---|
| test games, pace helps by 1.5 or more | 14 | 2.17 | 2.18 | 1.75 | 1.03 | 2.18 | 0.301 | 0.165 |
| the same with the pilot games | 15 | 2.21 | 2.25 | 1.72 | 1.04 | 2.25 | 0.296 | 0.121 |
| test games, gain 1.5 or more in every copy | 8 | 2.37 | 2.76 | 2.32 | 1.03 | 2.75 | 0.667 | 0.405 |
| all test games | 43 | 1.16 | 1.15 | 1.11 | 1.00 | 1.15 | 0.613 | 0.607 |

Post hoc. κ of UCF with the pace off is 4.90 times the best at the median of 36 test games where it is 1.3 or more; plain `pdcfr+`'s own κ on the same games 3.24 times. The pace gets a median of 12% of that gain on a log scale, and 34% on the 14 it helps.

## Step 4: regret sums held inside UCF

### Start 5,000, restart checks a factor 1.5 apart

Passes from the start to 1e-12 of the range, medians over the copies with room. In brackets: copies solved, where not all were; the others count at their cap.

| Game | Copies | NashConv at the start | κ own | c | h_max own | off | pace | own | best | random | best at UCF's h_max | own at 0.60 | best at 0.60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=10` (pilot) | 5 | 5e-08 | 259 | 1.83 | 1.32 | 6,022 | 3,717 | 5,093 | 2,995 | 6,203 | 3,574 | 10,475 [3/5] | 3,828 |
| `duel:seed=51` | 5 | 1e-07 | 10.7 | 2.69 | 1.51 | 45,000 [0/5] | 24,330 | 45,000 [0/5] | 45,000 [0/5] | 45,000 [0/5] | 45,000 [0/5] | 45,000 [0/5] | 45,000 [0/5] |
| `duel:seed=55` (pilot) | 5 | 2e-06 | 543 | 3.10 | 0.97 | 25,824 | 14,381 | 27,684 | 7,633 | 38,806 | 7,410 | 35,136 | 9,970 |
| `duel:seed=56` | 5 | 7e-07 | 363 | 1.08 | 1.13 | 11,796 | 9,775 | 11,796 | 7,558 | 12,395 | 9,679 | 517 | 527 |
| `duel:seed=68` | 5 | 3e-08 | 651 | 4.85 | 1.47 | 11,005 | 22,010 [0/5] | 11,796 | 3,369 | 15,569 | 3,369 | 22,010 [0/5] | 5,297 |
| `duel:seed=932+reveal:0.7` | 5 | 4e-07 | 702 | 1.52 | 1.35 | 21,813 | 21,813 | 22,923 | 16,199 | 21,174 | 16,039 | 39,980 [3/5] | 23,616 |
| `leduc+skew:2:883+drop:0.25:838` | 5 | 6e-07 | 19.9 | 17.09 | 2.10 | 2,770 | 2,770 | 5,540 [0/5] | 5,540 [0/5] | 5,540 [0/5] | 5,540 [0/5] | 577 | 156 |
| `leduc:cap=1` | 5 | 1e-06 | 181 | 31.49 | 1.90 | 45,000 [2/5] | 4,224 | 45,000 [2/5] | 45,000 [0/5] | 45,000 [0/5] | 45,000 [0/5] | 45,000 [0/5] | 1,228 |
| `signal:seed=34` | 5 | 2e-07 | 88.3 | 4.66 | 2.01 | 5,093 | 5,789 [4/5] | 9,414 [1/5] | 10,186 [0/5] | 10,186 [0/5] | 10,186 [0/5] | 7,410 [4/5] | 2,664 |
| `signal:seed=554+mistake:30:1:257` | 3 | 4e-08 | 215 | 5.51 | 1.94 | 18,985 | 37,970 [0/3] | 37,970 [1/3] | 37,970 [0/3] | 37,970 [0/3] | 37,970 [0/3] | 13,154 [2/3] | 5,732 |
| `signal:seed=890+skew:1:891` | 3 | 4e-09 | 189 | 13.83 | 1.91 | 2,440 | 1,592 | 2,324 | 4,300 [1/3] | 4,880 [0/3] | 4,300 [1/3] | 4,880 [0/3] | 638 |

| Comparison, test games | Games | Count | Median ratio of passes | Range | Median exponent of c | Second better in every copy | First better | Undecided |
|---|---|---|---|---|---|---|---|---|
| P4: own / best, at the own h_max | c of 1.5 or more | 8 | 1.00 | 0.54 to 3.50 | 0.00 | 2 | 0 | 6 |
| P4: own / best, at the own h_max | c of 1.5 or more, own h_max of 1.6 or more (post hoc) | 5 | 1.00 | 0.54 to 1.00 | 0.00 | 0 | 0 | 5 |
| P4: own / best, at the own h_max | c of 1.5 or more, own h_max under 1.6 (post hoc) | 3 | 1.42 | 1.00 to 3.50 | 0.79 | 2 | 0 | 1 |
| P4: own / best, at the own h_max | all | 9 | 1.00 | 0.54 to 3.50 | – | 3 | 0 | 6 |
| own / best, both at 0.60 (added) | c of 1.5 or more | 8 | 3.24 | 1.00 to 36.64 | 0.72 | 6 | 0 | 2 |
| own / best, both at 0.60 (added) | all | 9 | 2.78 | 0.98 to 36.64 | – | 6 | 0 | 3 |
| off / own (does the hold hurt?) | all | 9 | 0.95 | 0.50 to 1.05 | – | 0 | 1 | 8 |
| off / pace | all | 9 | 1.00 | 0.50 to 10.65 | – | 3 | 1 | 5 |
| off / best | all | 9 | 1.00 | 0.50 to 3.27 | – | 2 | 1 | 6 |
| off / best at UCF's h_max | all | 9 | 1.00 | 0.50 to 3.27 | – | 2 | 1 | 6 |
| off / best at 0.60 (P4 as first written) | c of 1.5 or more | 8 | 2.69 | 0.92 to 36.64 | 0.49 | 4 | 0 | 4 |
| off / best at 0.60 (P4 as first written) | all | 9 | 3.31 | 0.92 to 36.64 | – | 5 | 0 | 4 |
| pace / best at 0.60 | c of 1.5 or more | 8 | 2.97 | 0.54 to 17.76 | – | 5 | 1 | 2 |
| pace / best at 0.60 | all | 9 | 3.44 | 0.54 to 18.55 | – | 6 | 1 | 2 |
| own / own at 0.60 | all | 9 | 1.00 | 0.48 to 22.82 | – | 2 | 3 | 4 |
| own / random | all | 9 | 1.00 | 0.48 to 1.08 | – | 1 | 3 | 5 |

All iterations from the first: UCF as recommended (step 3) over the run with the pace off and the best sums at 0.60 from 5,000 on: median 0.87, 0.39 to 4.66, on 9 test games; the oracle run is the shorter one on 3.

Per game, for the two comparisons of best against own (`≥`: the own sums did not get there in most copies, so the ratio is a lower bound; `≤`: the best ones did not; `cap`: neither):

| Game | c | Own h_max: ratio | Exponent | Copies apart | h_max 0.60: ratio | Exponent | Copies apart |
|---|---|---|---|---|---|---|---|
| `duel:seed=10` (pilot) | 1.83 | 1.70 | 0.88 | yes | 2.74 | 1.66 | yes |
| `duel:seed=51` | 2.69 | cap 1.00 | 0.00 | undecided | cap 1.00 | 0.00 | undecided |
| `duel:seed=55` (pilot) | 3.10 | 3.63 | 1.14 | yes | 3.52 | 1.11 | yes |
| `duel:seed=56` | 1.08 | 1.56 | 5.83 | yes | 0.98 | -0.25 | undecided |
| `duel:seed=68` | 4.85 | 3.50 | 0.79 | yes | ≥ 4.16 | 0.90 | yes |
| `duel:seed=932+reveal:0.7` | 1.52 | 1.42 | 0.83 | yes | 1.69 | 1.26 | yes |
| `leduc+skew:2:883+drop:0.25:838` | 17.09 | cap 1.00 | 0.00 | undecided | 3.70 | 0.46 | yes |
| `leduc:cap=1` | 31.49 | cap 1.00 | 0.00 | undecided | ≥ 36.64 | 1.04 | yes |
| `signal:seed=34` | 4.66 | cap 0.92 | -0.05 | undecided | 2.78 | 0.67 | yes |
| `signal:seed=554+mistake:30:1:257` | 5.51 | cap 1.00 | 0.00 | undecided | 2.29 | 0.49 | undecided |
| `signal:seed=890+skew:1:891` | 13.83 | ≤ 0.54 | -0.23 | undecided | ≥ 7.65 | 0.77 | yes |

### Start 2,000, restart checks a factor 1.5 apart

Passes from the start to 1e-12 of the range, medians over the copies with room. In brackets: copies solved, where not all were; the others count at their cap.

| Game | Copies | NashConv at the start | κ own | c | h_max own | off | pace | own | best | random | best at UCF's h_max | own at 0.60 | best at 0.60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | 5 | 8e-07 | 146 | 1.14 | 1.55 | 1,932 | 2,537 [4/5] | 3,336 [4/5] | 1,065 | – | – | 438 | 327 |
| `duel:seed=35` | 5 | 4e-08 | 117 | 1.02 | 1.31 | 2,150 | 1,895 | 1,895 | 2,171 | – | – | 282 | 282 |
| `duel:seed=38` | 5 | 3e-06 | 24.2 | 1.20 | 1.13 | 987 | 2,000 [2/5] | 1,127 | 802 | – | – | 1,313 | 960 |
| `duel:seed=56` | 5 | 1e-05 | 360 | 1.07 | 1.14 | 14,815 | 10,579 | 13,822 | 12,152 | – | – | 1,045 | 1,182 |
| `duel:seed=57` | 5 | 8e-07 | 6.77 | 4.42 | 0.83 | 1,989 | 1,035 | 1,989 | 1,532 | – | – | 2,192 | 1,970 |
| `duel:seed=65` | 5 | 3e-06 | 146 | 4.16 | 1.36 | 3,717 | 7,218 [1/5] | 3,369 | 2,908 | – | – | 7,434 [0/5] | 1,895 |
| `duel:seed=68` | 5 | 1e-06 | 651 | 4.97 | 1.47 | 13,960 | 27,920 [0/5] | 15,112 | 3,943 | – | – | 27,920 [0/5] | 8,344 |
| `duel:seed=932+reveal:0.7` | 5 | 4e-06 | 718 | 1.56 | 1.35 | 24,818 | 24,818 | 26,605 | 20,149 | – | – | 47,811 [1/5] | 29,384 |
| `leduc` | 5 | 1e-05 | 73.4 | 8.20 | 1.93 | 2,108 | 1,754 | 2,048 | 4,216 [0/5] | – | – | 4,216 [0/5] | 1,240 |
| `leduc+skew:2:883+drop:0.25:838` | 5 | 3e-06 | 25.1 | 21.46 | 2.64 | 5,789 | 5,789 | 11,578 [0/5] | 11,578 [0/5] | – | – | 746 | 174 |
| `leduc:cap=1` | 5 | 7e-06 | 168 | 29.11 | 1.90 | 48,000 [2/5] | 2,129 | 25,316 [4/5] | 11,796 [3/5] | – | – | 48,000 [0/5] | 1,252 |
| `leduc:ranks=4` | 5 | 2e-06 | 118 | 14.78 | 1.59 | 3,369 | 2,690 [4/5] | 3,436 | 1,788 [3/5] | – | – | 6,738 [0/5] | 674 |
| `leduc:ranks=5` | 4 | 3e-09 | 74.9 | 7.95 | 1.77 | 862 | 547 | 822 | 2,000 [1/4] | – | – | 2,000 [0/4] | 358 |
| `leduc:suits=3` | 5 | 2e-06 | 88 | 3.89 | 1.73 | 2,440 | 3,054 | 2,664 | 1,859 | – | – | 4,880 [0/5] | 1,895 |
| `signal:seed=34` | 5 | 1e-06 | 89.6 | 4.72 | 2.04 | 8,181 | 8,100 | 16,362 [0/5] | 16,362 [0/5] | – | – | 5,402 | 2,129 |
| `signal:seed=5` | 5 | 3e-07 | 43.1 | 7.74 | 2.06 | 3,145 | 3,271 | 6,290 [0/5] | 6,290 [0/5] | – | – | 2,347 | 410 |
| `signal:seed=533+noise:0.3:898` | 5 | 1e-08 | 155 | 15.78 | 1.75 | 2,393 | 1,065 | 2,488 | 668 | – | – | 4,786 [2/5] | 572 |
| `signal:seed=54` | 5 | 7e-07 | 138 | 7.14 | 1.44 | 3,609 | 1,895 [4/5] | 3,645 | 680 | – | – | 7,218 [0/5] | 1,228 |
| `signal:seed=6` | 5 | 3e-06 | 109 | 6.55 | 2.07 | 3,904 | 3,982 [4/5] | 7,808 [0/5] | 7,808 [0/5] | – | – | 7,808 [0/5] | 1,432 |
| `signal:seed=890+skew:1:891` | 5 | 2e-06 | 192 | 14.05 | 1.91 | 5,194 | 2,664 | 5,565 | 10,388 [1/5] | – | – | 10,388 [0/5] | 1,065 |

| Comparison, test games | Games | Count | Median ratio of passes | Range | Median exponent of c | Second better in every copy | First better | Undecided |
|---|---|---|---|---|---|---|---|---|
| P4: own / best, at the own h_max | c of 1.5 or more | 16 | 1.23 | 0.41 to 5.36 | 0.14 | 6 | 1 | 9 |
| P4: own / best, at the own h_max | c of 1.5 or more, own h_max of 1.6 or more (post hoc) | 10 | 1.00 | 0.41 to 3.72 | 0.00 | 2 | 1 | 7 |
| P4: own / best, at the own h_max | c of 1.5 or more, own h_max under 1.6 (post hoc) | 6 | 1.62 | 1.16 to 5.36 | 0.44 | 4 | 0 | 2 |
| P4: own / best, at the own h_max | all | 20 | 1.23 | 0.41 to 5.36 | – | 7 | 1 | 12 |
| own / best, both at 0.60 (added) | c of 1.5 or more | 16 | 4.87 | 1.11 to 38.34 | 0.84 | 16 | 0 | 0 |
| own / best, both at 0.60 (added) | all | 20 | 3.66 | 0.88 to 38.34 | – | 16 | 0 | 4 |
| off / own (does the hold hurt?) | all | 20 | 0.95 | 0.50 to 1.90 | – | 0 | 4 | 16 |
| off / pace | all | 20 | 1.07 | 0.49 to 22.55 | – | 5 | 3 | 12 |
| off / best | all | 20 | 1.23 | 0.43 to 5.31 | – | 6 | 5 | 9 |
| off / best at 0.60 (P4 as first written) | c of 1.5 or more | 16 | 2.83 | 0.84 to 38.34 | 0.53 | 14 | 0 | 2 |
| off / best at 0.60 (P4 as first written) | all | 20 | 3.39 | 0.84 to 38.34 | – | 17 | 0 | 3 |
| pace / best at 0.60 | c of 1.5 or more | 16 | 2.18 | 0.53 to 33.27 | – | 13 | 1 | 2 |
| pace / best at 0.60 | all | 20 | 2.64 | 0.53 to 33.27 | – | 16 | 1 | 3 |
| own / own at 0.60 | all | 20 | 0.55 | 0.41 to 15.52 | – | 6 | 11 | 3 |

All iterations from the first: UCF as recommended (step 3) over the run with the pace off and the best sums at 0.60 from 2,000 on: median 1.07, 0.23 to 21.49, on 20 test games; the oracle run is the shorter one on 10.

Per game, for the two comparisons of best against own (`≥`: the own sums did not get there in most copies, so the ratio is a lower bound; `≤`: the best ones did not; `cap`: neither):

| Game | c | Own h_max: ratio | Exponent | Copies apart | h_max 0.60: ratio | Exponent | Copies apart |
|---|---|---|---|---|---|---|---|
| `duel:seed=24` | 1.14 | 3.13 | 8.87 | undecided | 1.34 | 2.27 | undecided |
| `duel:seed=35` | 1.02 | 0.87 | -6.08 | undecided | 1.00 | 0.00 | undecided |
| `duel:seed=38` | 1.20 | 1.41 | 1.85 | undecided | 1.37 | 1.70 | undecided |
| `duel:seed=56` | 1.07 | 1.14 | 1.87 | yes | 0.88 | -1.79 | undecided |
| `duel:seed=57` | 4.42 | 1.30 | 0.18 | yes | 1.11 | 0.07 | yes |
| `duel:seed=65` | 4.16 | 1.16 | 0.10 | undecided | ≥ 3.92 | 0.96 | yes |
| `duel:seed=68` | 4.97 | 3.83 | 0.84 | yes | ≥ 3.35 | 0.75 | yes |
| `duel:seed=932+reveal:0.7` | 1.56 | 1.32 | 0.63 | yes | ≥ 1.63 | 1.10 | yes |
| `leduc` | 8.20 | ≤ 0.49 | -0.34 | yes | ≥ 3.40 | 0.58 | yes |
| `leduc+skew:2:883+drop:0.25:838` | 21.46 | cap 1.00 | 0.00 | undecided | 4.29 | 0.47 | yes |
| `leduc:cap=1` | 29.11 | 2.15 | 0.23 | undecided | ≥ 38.34 | 1.08 | yes |
| `leduc:ranks=4` | 14.78 | 1.92 | 0.24 | undecided | ≥ 10.00 | 0.85 | yes |
| `leduc:ranks=5` | 7.95 | ≤ 0.41 | -0.43 | undecided | ≥ 5.58 | 0.83 | yes |
| `leduc:suits=3` | 3.89 | 1.43 | 0.26 | yes | ≥ 2.58 | 0.70 | yes |
| `signal:seed=34` | 4.72 | cap 1.00 | 0.00 | undecided | 2.54 | 0.60 | yes |
| `signal:seed=5` | 7.74 | cap 1.00 | 0.00 | undecided | 5.72 | 0.85 | yes |
| `signal:seed=533+noise:0.3:898` | 15.78 | 3.72 | 0.48 | yes | ≥ 8.37 | 0.77 | yes |
| `signal:seed=54` | 7.14 | 5.36 | 0.85 | yes | ≥ 5.88 | 0.90 | yes |
| `signal:seed=6` | 6.55 | cap 1.00 | 0.00 | undecided | ≥ 5.45 | 0.90 | yes |
| `signal:seed=890+skew:1:891` | 14.05 | ≤ 0.54 | -0.24 | undecided | ≥ 9.75 | 0.86 | yes |

### Start 5,000, restart checks a factor 1.1 apart

Passes from the start to 1e-12 of the range, medians over the copies with room. In brackets: copies solved, where not all were; the others count at their cap.

| Game | Copies | NashConv at the start | κ own | c | h_max own | off | pace | own | best | random | best at UCF's h_max | own at 0.60 | best at 0.60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=56` | 3 | 1e-06 | 349 | 1.04 | 1.06 | 13,960 | 11,226 | 14,099 | 13,024 | – | – | 567 | 818 |
| `duel:seed=68` | 3 | 1e-08 | 461 | 3.53 | 0.93 | 12,643 | 25,286 [0/3] | 12,643 | 7,053 | – | – | 18,798 | 5,143 |
| `duel:seed=932+reveal:0.7` | 3 | 4e-07 | 704 | 1.53 | 1.42 | 26,871 | 28,806 | 28,239 | 18,612 | – | – | 45,000 [1/3] | 26,605 |
| `leduc+skew:2:883+drop:0.25:838` | 3 | 7e-07 | 20 | 17.17 | 2.10 | 2,129 | 2,129 | 4,258 [0/3] | 4,258 [0/3] | – | – | 507 | 175 |
| `leduc:cap=1` | 3 | 1e-06 | 130 | 22.51 | 1.47 | 45,000 [0/3] | 3,681 | 43,720 [2/3] | 592 | – | – | 45,000 [0/3] | 1,182 |
| `signal:seed=34` | 3 | 3e-07 | 80.7 | 4.21 | 2.00 | 2,995 | 2,937 | 3,574 [2/3] | 5,990 [1/3] | – | – | 5,990 [2/3] | 2,393 |
| `signal:seed=890+skew:1:891` | 1 | 6e-09 | 179 | 13.12 | 1.82 | 2,852 | 2,512 | 2,664 | 826 | – | – | 5,704 [0/1] | 650 |

| Comparison, test games | Games | Count | Median ratio of passes | Range | Median exponent of c | Second better in every copy | First better | Undecided |
|---|---|---|---|---|---|---|---|---|
| P4: own / best, at the own h_max | c of 1.5 or more | 6 | 1.65 | 0.60 to 73.85 | 0.46 | 4 | 0 | 2 |
| P4: own / best, at the own h_max | c of 1.5 or more, own h_max of 1.6 or more (post hoc) | 3 | 1.00 | 0.60 to 3.23 | 0.00 | 1 | 0 | 2 |
| P4: own / best, at the own h_max | c of 1.5 or more, own h_max under 1.6 (post hoc) | 3 | 1.79 | 1.52 to 73.85 | 0.98 | 3 | 0 | 0 |
| P4: own / best, at the own h_max | all | 7 | 1.52 | 0.60 to 73.85 | – | 5 | 0 | 2 |
| own / best, both at 0.60 (added) | c of 1.5 or more | 6 | 3.28 | 1.69 to 38.07 | 0.94 | 5 | 0 | 1 |
| own / best, both at 0.60 (added) | all | 7 | 2.90 | 0.69 to 38.07 | – | 5 | 1 | 1 |
| off / own (does the hold hurt?) | all | 7 | 0.99 | 0.50 to 1.07 | – | 1 | 1 | 5 |
| off / pace | all | 7 | 1.02 | 0.50 to 12.22 | – | 2 | 1 | 4 |
| off / best | all | 7 | 1.44 | 0.50 to 76.01 | – | 4 | 1 | 2 |
| off / best at 0.60 (P4 as first written) | c of 1.5 or more | 6 | 3.42 | 1.01 to 38.07 | 0.64 | 4 | 0 | 2 |
| off / best at 0.60 (P4 as first written) | all | 7 | 4.39 | 1.01 to 38.07 | – | 5 | 0 | 2 |
| pace / best at 0.60 | c of 1.5 or more | 6 | 3.49 | 1.08 to 12.17 | – | 4 | 0 | 2 |
| pace / best at 0.60 | all | 7 | 3.86 | 1.08 to 13.72 | – | 5 | 0 | 2 |
| own / own at 0.60 | all | 7 | 0.67 | 0.47 to 24.87 | – | 2 | 3 | 2 |

Per game, for the two comparisons of best against own (`≥`: the own sums did not get there in most copies, so the ratio is a lower bound; `≤`: the best ones did not; `cap`: neither):

| Game | c | Own h_max: ratio | Exponent | Copies apart | h_max 0.60: ratio | Exponent | Copies apart |
|---|---|---|---|---|---|---|---|
| `duel:seed=56` | 1.04 | 1.08 | 2.23 | yes | 0.69 | -10.32 | yes |
| `duel:seed=68` | 3.53 | 1.79 | 0.46 | yes | 3.66 | 1.03 | yes |
| `duel:seed=932+reveal:0.7` | 1.53 | 1.52 | 0.98 | yes | ≥ 1.69 | 1.24 | yes |
| `leduc+skew:2:883+drop:0.25:838` | 17.17 | cap 1.00 | 0.00 | undecided | 2.90 | 0.37 | yes |
| `leduc:cap=1` | 22.51 | 73.85 | 1.38 | yes | ≥ 38.07 | 1.17 | yes |
| `signal:seed=34` | 4.21 | ≤ 0.60 | -0.36 | undecided | 2.50 | 0.64 | undecided |
| `signal:seed=890+skew:1:891` | 13.12 | 3.23 | 0.45 | yes | ≥ 8.78 | 0.84 | yes |

### What happens after the sums are set

Start 5,000, checks a factor 1.5 apart, test games: medians over games of the medians over copies and kept states on the way to 1e-12. θ: the prediction weight at the held infosets. Alternating: the share of held infosets whose strategy returns after two passes. h_max drift: largest change of h_max from the first kept state to any other.

| Arm | h_max | h_min | Mean θ | Share with θ = 0 | Alternating | States on the end's support | h_max drift | Restarts |
|---|---|---|---|---|---|---|---|---|
| off | 1.90 | 0.0100 | 0.35 | 0.50 | 0.068 | 0.90 | 1.0e-04 | 11 |
| pace | 1.91 | 0.0218 | 0.26 | 0.48 | 0.072 | 0.69 | 1.2e-01 | 11 |
| own | 1.90 | 0.0100 | 0.34 | 0.50 | 0.083 | 0.82 | 0.0e+00 | 4 |
| best | 1.90 | 0.1059 | 0.12 | 0.83 | 0.152 | 0.04 | 3.2e-05 | 0 |
| random | 1.90 | 0.0020 | 0.58 | 0.27 | 0.013 | 0.45 | 7.4e-06 | 1 |
| best_ucf | 1.89 | 0.1053 | 0.11 | 0.84 | 0.152 | 0.03 | 5.5e-05 | 0 |
| own_low | 0.60 | 0.0032 | 0.95 | 0.03 | 0.000 | 1.00 | 0.0e+00 | 8 |
| best_low | 0.60 | 0.0316 | 0.92 | 0.05 | 0.000 | 1.00 | 3.3e-06 | 10 |

### The same relative sums at other levels (post hoc)

Passes from 5,000 to 1e-12 with the sums held at a given h_max, medians over the copies (two for the first three games, one for the others). "cap": not solved within it. In brackets: the median share of held infosets with prediction weight 0.

| Game | Sums | Cap | h_max 0.4 | h_max 0.6 | h_max 0.8 | h_max 1.0 | h_max 1.2 | h_max 1.4 | h_max 1.6 | h_max 1.8 |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=56` | best | 23,592 | 856 (0.04) | 523 (0.21) | 10,579 (0.00) | 12,769 (0.17) | 7,124 (0.33) | 9,258 (0.50) | 8,854 (0.75) | cap (1.00) |
| `duel:seed=56` | own | 23,592 | 854 (0.08) | 500 (0.12) | 15,338 (0.00) | 11,451 (0.17) | 9,775 (0.42) | 10,220 (0.50) | 10,070 (0.67) | 1,788 / cap (1.00) |
| `duel:seed=68` | best | 20,540 | 6,984 (0.00) | 4,661 (0.00) | 7,786 (0.02) | 4,707 (0.07) | 5,143 (0.17) | 3,271 (0.26) | 2,937 (0.42) | cap (0.79) |
| `leduc:cap=1` | best | 45,000 | 2,226 (0.01) | 1,184 (0.01) | 1,076 (0.09) | 836 (0.24) | 805 (0.39) | 829 (0.55) | 822 (0.73) | 2,110 (0.92) |
| `leduc:cap=1` | own | 45,000 | cap (0.00) | cap (0.00) | cap (0.02) | cap (0.08) | cap (0.15) | cap (0.24) | 42,436 / cap (0.34) | 40,379 / cap (0.47) |
| `leduc+skew:2:883+drop:0.25:838` | best | 4,321 | 194 (0.23) | 179 (0.25) | 182 (0.44) | 238 (0.47) | 554 (0.69) | 504 (0.66) | 622 (0.84) | cap (0.94) |
| `leduc+skew:2:883+drop:0.25:838` | own | 4,321 | 586 (0.12) | 510 (0.06) | 414 (0.19) | 321 (0.20) | 506 (0.30) | 421 (0.47) | 524 (0.58) | 549 (0.66) |
| `signal:seed=34` | best | 10,186 | 5,143 (0.03) | 2,690 (0.03) | 2,235 (0.11) | 2,068 (0.20) | 1,035 (0.27) | 2,028 (0.39) | 2,028 (0.53) | cap (0.86) |
| `signal:seed=890+skew:1:891` | best | 5,328 | 1,138 (0.12) | 638 (0.17) | 517 (0.24) | 482 (0.29) | 482 (0.36) | 333 (0.42) | 384 (0.56) | 348 (0.73) |

Copy 1 at h_max 0.60, with and without `/extrapolate`:

| Game | Sums | With | Without |
|---|---|---|---|
| `duel:seed=56` | own | 474 | 21,598 |
| `duel:seed=56` | best | 474 | 16,688 |
| `duel:seed=68` | best | 4,661 | 9,490 |
| `leduc:cap=1` | own | – | cap |
| `leduc:cap=1` | best | 1,105 | 1,989 |
| `leduc+skew:2:883+drop:0.25:838` | own | 454 | 1,138 |
| `leduc+skew:2:883+drop:0.25:838` | best | 206 | 178 |
| `signal:seed=34` | best | 2,690 | cap |

### P7: passes per decade against the turn

| Runs | Count | Points (medians over copies) | Games | Log-log slope (P7: 0.7 to 1.3) | R² | Median turns per decade |
|---|---|---|---|---|---|---|
| settled runs, test games | 549 | 145 | 19 | 0.68 | 0.52 | 1.13 |
| settled runs, with the pilot games | 627 | 161 | 21 | 0.70 | 0.55 | 1.12 |
| settled, start 5,000 | 153 | 39 | 8 | 0.57 | 0.44 | 1.23 |
| settled, start 2,000 | 330 | 78 | 17 | 0.64 | 0.49 | 1.08 |
| settled, h_max held at 0.60 | 190 | 49 | 18 | 0.59 | 0.38 | 0.99 |
| settled, the other arms | 359 | 96 | 17 | 0.76 | 0.80 | 1.16 |
| all solved runs, test games | 735 | 181 | 22 | 0.54 | 0.41 | 1.26 |

## Recorded run times

| Part | Core-hours |
|---|---|
| Step 1, κ (Python) | 0.30 |
| Step 2, plain `pdcfr+` (Python) | 0.30 |
| Step 3, UCF (lab) | 0.57 |
| Step 4, held sums (lab) | 2.19 |
| Step 4, levels (lab) | 0.08 |
| Sum | 3.44 |
