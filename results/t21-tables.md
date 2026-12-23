# Topic 21: the two games no rule reliably solves

Levels are log10 of NashConv: raw in the tables of runs by `lab run` (copies, P3, P4), over the payoff range in P1, P2 and the motion.

## Copies and P3: five tie-breaking copies at 50,000 (raw)

`signal:seed=9`

|  | copy 1 | copy 2 | copy 3 | copy 4 | copy 5 | median |
|---|---|---|---|---|---|---|
| UCF | -5.82 | -5.56 | -6.11 | -5.87 | -6.29 | **-5.87** |
| GTPOOL | -8.79 | -7.02 | -9.54 | -9.40 | -7.94 | **-8.79** |
| KEEP | -9.07 | -9.71 | -8.98 | -9.07 | -10.42 | **-9.07** |
| KEEP factor 2 | -8.70 | -9.84 | -8.69 | -7.52 | -8.92 | **-8.70** |
| KEEP wait 10 | -10.35 | -9.93 | -10.91 | -10.75 | -9.97 | **-10.35** |

`leduc+noise:0.1:953+skew:2:122`

|  | copy 1 | copy 2 | copy 3 | copy 4 | copy 5 | median |
|---|---|---|---|---|---|---|
| UCF | -6.13 | -6.24 | -6.25 | -5.88 | -6.14 | **-6.14** |
| GTPOOL | -10.54 | -5.58 | -6.58 | -7.74 | -9.06 | **-7.74** |
| KEEP | -8.85 | -7.50 | -7.67 | -9.10 | -10.43 | **-8.85** |
| KEEP factor 2 | -8.88 | -12.03 | -6.07 | -10.26 | -11.17 | **-10.26** |
| KEEP wait 10 | -9.16 | -8.50 | -10.69 | -10.32 | -11.48 | **-10.32** |

| Game | Rule | Lead over UCF, orders | Of KEEP's lead lost | Below UCF | Below KEEP |
|---|---|---|---|---|---|
| `signal:seed=9` | GTPOOL | 2.92 | 9% | 5 of 5 | 2 of 5 |
| `signal:seed=9` | KEEP | 3.21 | 0% | 5 of 5 |  |
| `signal:seed=9` | KEEP factor 2 | 2.83 | 12% | 5 of 5 | 1 of 5 |
| `signal:seed=9` | KEEP wait 10 | 4.49 | -40% | 5 of 5 | 4 of 5 |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 1.60 | 41% | 4 of 5 | 1 of 5 |
| `leduc+noise:0.1:953+skew:2:122` | KEEP | 2.71 | 0% | 5 of 5 |  |
| `leduc+noise:0.1:953+skew:2:122` | KEEP factor 2 | 4.12 | -52% | 4 of 5 | 4 of 5 |
| `leduc+noise:0.1:953+skew:2:122` | KEEP wait 10 | 4.18 | -54% | 5 of 5 | 5 of 5 |

## P1: where the error is (NashConv over the range; the run's answer)

LPs solved again on their basis: 100%. Swapping everything removes at least 100.0000% where NashConv is above 1e-12.

| Game | Rule | Iterations | Reference | Share removed by the worst 10%, per copy | median | by the worst 50% | random, same number: 95th percentile | random, same reach: 95th percentile | forward | backward set for 80% | infosets that differ at all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=9` | UCF | 10,000 | nearest | 0.45, 0.23, 0.11, 0.25, 0.12 | **0.23** | 0.25 | -2.24 | -6.55 | 0.46 | 97 of 928 | 261 |
| `signal:seed=9` | UCF | 10,000 | interior | 0.45, 0.23, 0.11, 0.28, 0.18 | **0.23** | -289.79 | -24.45 | -24.03 | 0.46 | 106 of 928 | 340 |
| `signal:seed=9` | UCF | 50,000 | nearest | -0.03, 0.14, 0.24, 0.07, 0.11 | **0.11** | 0.11 | -4.50 | -7.71 | 0.43 | 96 of 928 | 291 |
| `signal:seed=9` | UCF | 50,000 | interior | -0.03, 0.14, 0.24, 0.07, 0.30 | **0.14** | -168.43 | -72.36 | -17.07 | 0.43 | 105 of 928 | 368 |
| `signal:seed=9` | UCF | 200,000 | nearest, 4 copies unsolved | 0.08, 0.18, 0.15, 0.25 | **0.16** | 0.12 | -6.89 | -12.83 | 0.40 | 94 of 928 | 249 |
| `signal:seed=9` | UCF | 200,000 | interior, 4 copies unsolved | 0.08, 0.17, 0.15, 0.25 | **0.16** | -3615.99 | -61.51 | -51.14 | 0.40 | 100 of 928 | 330 |
| `signal:seed=9` | GTPOOL | 10,000 | nearest | 0.02, 0.13, 0.37, 0.45, 0.16 | **0.16** | 0.15 | -1.56 | -2.24 | 0.37 | 123 of 928 | 309 |
| `signal:seed=9` | GTPOOL | 50,000 | nearest | 0.15, 0.45, 0.56, 0.51, 0.48 | **0.48** | 0.44 | 0.05 | -0.13 | 0.66 | 70 of 928 | 134 |
| `signal:seed=9` | GTPOOL | 200,000 | nearest, 1 copies unsolved | 0.06 | **0.06** | -0.14 | -0.95 | -0.82 | 0.35 | 110 of 928 | 153 |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 10,000 | nearest | 0.22, 0.26, 0.39, 0.07, 0.06 | **0.22** | 0.23 | -0.07 | -1.76 | 0.24 | 35 of 288 | 66 |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 10,000 | interior | 0.22, 0.26, 0.39, 0.07, 0.06 | **0.22** | -5067.24 | -13.52 | -512.92 | 0.24 | 56 of 288 | 136 |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 50,000 | nearest | 0.20, 0.12, 0.09, 0.23, 0.11 | **0.12** | 0.12 | -0.06 | -1.92 | 0.17 | 35 of 288 | 57 |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 50,000 | interior | 0.20, 0.12, 0.09, 0.23, 0.11 | **0.12** | -14110.77 | -33.43 | -371.65 | 0.17 | 56 of 288 | 133 |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 200,000 | nearest | 0.10, 0.10, 0.08, 0.40, 0.18 | **0.10** | 0.10 | -0.04 | -6.23 | 0.11 | 34 of 288 | 54 |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 200,000 | interior | 0.10, 0.10, 0.08, 0.40, 0.18 | **0.10** | -26055.74 | -92.87 | -990.04 | 0.11 | 55 of 288 | 131 |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 10,000 | nearest | 0.92, 0.08, 0.84, 0.15, 0.15 | **0.15** | 0.15 | 0.05 | -0.70 | 0.68 | 31 of 288 | 59 |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 50,000 | nearest | 0.00, 0.05, 0.84, 0.42, 0.38 | **0.38** | 0.38 | 0.16 | 0.74 | 0.87 | 9 of 288 | 17 |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 200,000 | nearest | solved in every copy |  |  |  |  |  |  |  |

## How the strategies still move (medians over five copies)

| Game | Rule | Iterations | Infosets still moving | their step per pass | Last iterate | Answer | Restarts | Alternating | Flipping (growth's trigger) | Not touched by the pace |
|---|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=9` | UCF | 10,000 | 176 | 1.6e-04 | 3.7e-05 | 1.2e-07 | 13 | 8 | 8 | 87% |
| `signal:seed=9` | UCF | 50,000 | 178 | 2.2e-04 | 2.2e-05 | 6.8e-08 | 13 | 0 | 0 | 66% |
| `signal:seed=9` | UCF | 200,000 | 176 | 6.8e-05 | 3.4e-06 | 4.1e-09 | 14 | 0 | 0 | 64% |
| `signal:seed=9` | GTPOOL | 10,000 | 176 | 1.2e-05 | 1.6e-06 | 3.0e-07 | 12 | 5 | 4 | 54% |
| `signal:seed=9` | GTPOOL | 50,000 | 176 | 1.2e-07 | 1.3e-08 | 8.2e-11 | 16 | 10 | 9 | 57% |
| `signal:seed=9` | GTPOOL | 200,000 | 114 | 4.5e-12 | 3.6e-12 | 4.0e-15 | 18 | 0 | 0 | 62% |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 10,000 | 49 | 1.5e-04 | 7.8e-05 | 6.1e-08 | 12 | 6 | 6 | 94% |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 50,000 | 49 | 1.8e-04 | 5.9e-05 | 2.7e-08 | 13 | 5 | 5 | 84% |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 200,000 | 49 | 2.2e-04 | 6.1e-05 | 1.5e-08 | 13 | 0 | 0 | 84% |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 10,000 | 47 | 1.5e-07 | 1.4e-06 | 3.9e-08 | 10 | 0 | 0 | 45% |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 50,000 | 44 | 4.9e-10 | 4.9e-09 | 6.9e-10 | 12 | 3 | 2 | 52% |
| `leduc+noise:0.1:953+skew:2:122` | GTPOOL | 200,000 | 0 | 2.2e-12 | 3.7e-16 | 4.8e-16 | 14 | 0 | 0 | 0% |

## P2: the sums multiplied by 10 once, after 10,000 iterations (over the range, at 50,000)

Infosets in the target (worst 10% and alternating): `signal:seed=9` 6, 0, 0, 1, 0; `leduc+noise:0.1:953+skew:2:122` 1, 1, 1, 0, 0.

`signal:seed=9`

|  | copy 1 | copy 2 | copy 3 | copy 4 | copy 5 | median |
|---|---|---|---|---|---|---|
| none | -7.12 | -6.87 | -7.41 | -7.17 | -7.59 | **-7.17** |
| target | -7.41 |  |  |  |  | **-7.41** |
| moving | -7.26 |  |  |  |  | **-7.26** |
| fault | -15.28 |  |  |  |  | **-15.28** |
| joint | -15.06 | -15.22 | -15.45 | -15.28 | -15.23 | **-15.23** |
| all | -15.20 | -15.17 | -15.14 | -15.43 | -15.37 | **-15.20** |
| shuffled | -6.96 | -7.29 | -7.27 | -7.30 | -7.88 | **-7.29** |
| rest | -7.53 | -7.77 | -7.48 | -8.32 | -7.45 | **-7.53** |
| still | -15.50 | -6.18 | -15.14 | -15.16 | -15.19 | **-15.16** |
| all x0.3 | -7.49 | -6.91 | -7.98 | -8.01 | -8.27 | **-7.98** |
| all x3 | -15.16 | -8.28 | -8.22 | -8.10 | -8.25 | **-8.25** |
| all x30 | -14.83 | -15.26 | -15.08 | -14.70 | -14.89 | **-14.89** |

`leduc+noise:0.1:953+skew:2:122`

|  | copy 1 | copy 2 | copy 3 | copy 4 | copy 5 | median |
|---|---|---|---|---|---|---|
| none | -7.55 | -7.66 | -7.67 | -7.31 | -7.56 | **-7.56** |
| target |  |  |  |  |  |  |
| moving |  |  |  |  |  |  |
| fault |  |  |  |  |  |  |
| joint | -15.18 | -15.11 | -15.28 | -14.84 | -14.76 | **-15.11** |
| all | -12.44 | -12.98 | -10.79 | -12.58 | -11.99 | **-12.44** |
| shuffled | -12.94 | -8.11 | -11.65 | -7.99 | -10.20 | **-10.20** |
| rest | -7.60 | -7.43 | -8.29 | -7.50 | -7.69 | **-7.60** |
| still | -7.52 | -7.64 | -7.67 | -7.50 | -7.62 | **-7.62** |
| all x0.3 | -7.74 | -6.81 | -7.41 | -6.83 | -7.26 | **-7.26** |
| all x3 | -13.34 | -15.17 | -14.66 | -15.34 | -14.71 | **-14.71** |
| all x30 | -11.01 | -10.67 | -13.66 | -13.08 | -12.88 | **-12.88** |

GTPOOL's and KEEP's medians there over the range: `signal:seed=9` GTPOOL -10.09, KEEP -10.37; `leduc+noise:0.1:953+skew:2:122` GTPOOL -9.16, KEEP -10.27.

| Game | Kick | Infosets | Level at 20,000 | at 50,000 | Last iterate at 50,000 | Restarts |
|---|---|---|---|---|---|---|
| `signal:seed=9` | none | 0 | -6.45 | -7.17 | 2.2e-05 | 13 |
| `signal:seed=9` | target | 6 | -6.24 | -7.41 | 4.4e-06 | 14 |
| `signal:seed=9` | moving | 6 | -6.35 | -7.26 | 3.6e-06 | 14 |
| `signal:seed=9` | fault | 6 | -15.28 | -15.28 | 2.1e-16 | 32 |
| `signal:seed=9` | joint | 97 | -12.45 | -15.23 | 4.1e-16 | 31 |
| `signal:seed=9` | all | 928 | -12.59 | -15.20 | 2.6e-16 | 30 |
| `signal:seed=9` | shuffled | 97 | -6.43 | -7.29 | 2.8e-06 | 13 |
| `signal:seed=9` | rest | 82 | -6.22 | -7.53 | 6.3e-06 | 13 |
| `signal:seed=9` | still | 752 | -15.16 | -15.16 | 2.1e-16 | 32 |
| `signal:seed=9` | all x0.3 | 928 | -6.07 | -7.98 | 1.5e-05 | 13 |
| `signal:seed=9` | all x3 | 928 | -7.18 | -8.25 | 2.3e-06 | 15 |
| `signal:seed=9` | all x30 | 928 | -11.11 | -14.89 | 1.5e-15 | 30 |
| `leduc+noise:0.1:953+skew:2:122` | none | 0 | -7.33 | -7.56 | 5.9e-05 | 13 |
| `leduc+noise:0.1:953+skew:2:122` | joint | 35 | -8.25 | -15.11 | 5.1e-16 | 22 |
| `leduc+noise:0.1:953+skew:2:122` | all | 288 | -8.11 | -12.44 | 2.2e-11 | 20 |
| `leduc+noise:0.1:953+skew:2:122` | shuffled | 35 | -7.92 | -10.20 | 3.3e-10 | 14 |
| `leduc+noise:0.1:953+skew:2:122` | rest | 14 | -7.26 | -7.60 | 4.2e-05 | 12 |
| `leduc+noise:0.1:953+skew:2:122` | still | 239 | -7.22 | -7.62 | 5.8e-05 | 13 |
| `leduc+noise:0.1:953+skew:2:122` | all x0.3 | 288 | -6.83 | -7.26 | 7.9e-05 | 12 |
| `leduc+noise:0.1:953+skew:2:122` | all x3 | 288 | -8.95 | -14.71 | 1.4e-14 | 25 |
| `leduc+noise:0.1:953+skew:2:122` | all x30 | 288 | -7.85 | -12.88 | 7.0e-12 | 17 |

The kicked infosets' sums over the same run's sums without the kick (medians over copies of the median infoset; in brackets the share at least 2):

| Game | Kick | at once | 100 later | 1,000 later | 10,000 later |
|---|---|---|---|---|---|
| `signal:seed=9` | all | 10.0 (100%) | 10.0 (87%) | 10.0 (80%) | 10.0 (88%) |
| `signal:seed=9` | joint | 10.0 (100%) | 3.7 (73%) | 1.2 (27%) | 9.0 (83%) |
| `signal:seed=9` | target | 10.0 (100%) | 10.0 (100%) | 10.0 (100%) | 7.6 (100%) |
| `signal:seed=9` | moving | 10.0 (100%) | 4.6 (100%) | 3.3 (67%) | 2.0 (50%) |
| `signal:seed=9` | fault | 10.0 (100%) | 10.0 (100%) | 9.9 (83%) | 9.8 (100%) |
| `leduc+noise:0.1:953+skew:2:122` | all | 10.0 (100%) | 10.0 (85%) | 10.0 (77%) | 10.0 (79%) |
| `leduc+noise:0.1:953+skew:2:122` | joint | 10.0 (100%) | 3.6 (73%) | 1.1 (36%) | 1.1 (37%) |
| `signal:seed=9` | shuffled | 10.0 (100%) | 4.7 (70%) | 1.5 (42%) | 1.3 (35%) |
| `signal:seed=9` | rest | 10.0 (100%) | 7.0 (82%) | 3.1 (59%) | 2.3 (54%) |
| `signal:seed=9` | still | 10.0 (100%) | 10.0 (92%) | 10.0 (92%) | 10.0 (92%) |
| `signal:seed=9` | all x3 | 3.0 (100%) | 3.0 (83%) | 3.0 (79%) | 3.0 (79%) |
| `signal:seed=9` | all x30 | 30.0 (100%) | 12.1 (89%) | 10.6 (81%) | 16.8 (89%) |
| `signal:seed=9` | all x0.3 | 0.3 (0%) | 0.8 (18%) | 0.8 (17%) | 0.8 (17%) |
| `leduc+noise:0.1:953+skew:2:122` | shuffled | 10.0 (100%) | 4.4 (72%) | 1.0 (44%) | 1.1 (47%) |
| `leduc+noise:0.1:953+skew:2:122` | rest | 10.0 (100%) | 9.9 (95%) | 8.0 (69%) | 4.4 (64%) |
| `leduc+noise:0.1:953+skew:2:122` | still | 10.0 (100%) | 10.0 (89%) | 10.0 (89%) | 10.0 (89%) |
| `leduc+noise:0.1:953+skew:2:122` | all x3 | 3.0 (100%) | 3.0 (81%) | 3.0 (78%) | 3.0 (84%) |
| `leduc+noise:0.1:953+skew:2:122` | all x30 | 30.0 (100%) | 13.4 (86%) | 10.5 (80%) | 10.4 (78%) |
| `leduc+noise:0.1:953+skew:2:122` | all x0.3 | 0.3 (0%) | 0.5 (9%) | 0.5 (6%) | 0.5 (6%) |

## P4, stage 1: five new copies at 50,000 (raw)

`signal:seed=9`

|  | copy 6 | copy 7 | copy 8 | copy 9 | copy 10 | median |
|---|---|---|---|---|---|---|
| UCF | -6.47 | -6.07 | -5.83 | -5.55 | -6.01 | **-6.01** |
| KEEP | -9.70 | -8.81 | -9.81 | -10.11 | -7.57 | **-9.70** |
| late GTPOOL | -8.89 | -9.81 | -8.15 | -9.55 | -13.90 | **-9.55** |
| late KEEP | -9.25 | -10.78 | -9.99 | -10.74 | -9.91 | **-9.99** |

`leduc+noise:0.1:953+skew:2:122`

|  | copy 6 | copy 7 | copy 8 | copy 9 | copy 10 | median |
|---|---|---|---|---|---|---|
| UCF | -6.07 | -6.22 | -6.10 | -6.09 | -6.07 | **-6.09** |
| KEEP | -10.31 | -11.43 | -9.08 | -10.77 | -10.63 | **-10.63** |
| late GTPOOL | -11.57 | -9.18 | -10.03 | -9.61 | -9.59 | **-9.61** |
| late KEEP | -12.46 | -8.42 | -10.01 | -9.81 | -11.06 | **-10.01** |

## P4, stage 2: half B, two tie-breaking copies

Score: the better of the answer and the last iterate, over the range, not below 2e-15. Ratio of geometric means over the 96 games, 5 to 95% band over draws of one copy per game and rule.

| Iterations | Rules | Games | Ratio of NashConv | 95% with the games drawn again | First better in both copies | worse in both | Games over 10x worse, better (means) |
|---|---|---|---|---|---|---|---|
| 5,000 | late GTPOOL / UCF | 96 | **1.00** (0.74 to 1.38) | 1.00 to 1.00 | 0 | 0 | 0, 0 |
| 5,000 | late KEEP / UCF | 96 | **1.00** (0.74 to 1.37) | 1.00 to 1.00 | 0 | 0 | 0, 0 |
| 5,000 | KEEP / UCF | 96 | **3.32** (2.40 to 4.60) | 1.34 to 8.95 | 5 | 12 | 11, 5 |
| 5,000 | late KEEP / KEEP | 96 | **0.30** (0.22 to 0.41) | 0.11 to 0.75 | 12 | 5 | 5, 11 |
| 10,000 | late GTPOOL / UCF | 96 | **1.11** (0.95 to 1.31) | 0.79 to 1.63 | 2 | 4 | 3, 2 |
| 10,000 | late KEEP / UCF | 96 | **0.93** (0.76 to 1.15) | 0.61 to 1.47 | 3 | 3 | 2, 4 |
| 10,000 | KEEP / UCF | 96 | **2.51** (1.90 to 3.36) | 0.99 to 6.56 | 6 | 11 | 10, 5 |
| 10,000 | late KEEP / KEEP | 96 | **0.37** (0.27 to 0.52) | 0.16 to 0.74 | 12 | 4 | 3, 11 |
| 20,000 | late GTPOOL / UCF | 96 | **1.24** (0.89 to 1.72) | 0.74 to 2.02 | 2 | 2 | 6, 1 |
| 20,000 | late KEEP / UCF | 96 | **1.12** (0.90 to 1.38) | 0.56 to 2.30 | 2 | 4 | 6, 2 |
| 20,000 | KEEP / UCF | 96 | **2.25** (1.67 to 3.03) | 0.97 to 5.47 | 2 | 11 | 10, 3 |
| 20,000 | late KEEP / KEEP | 96 | **0.50** (0.39 to 0.64) | 0.27 to 0.83 | 9 | 1 | 2, 9 |

Runs at 1e-11 of the range or below at 20,000: KEEP 89%, UCF 93%, late GTPOOL 92%, late KEEP 92%.

late GTPOOL against UCF at 20,000, largest gaps in orders: worse on `signal:seed=63` +3.6, `signal:seed=34` +3.4, `liars-dice:4+mistake:100:0.5:258` +3.1, `duel:seed=56` +3.1, `duel:seed=64` +2.1, `duel:seed=932+reveal:0.7` +1.4; better on `signal:seed=19` -7.6, `duel:seed=24` -0.6, `signal:seed=30` -0.6, `duel:seed=53` -0.3, `kuhn:4` -0.0, `duel:seed=65` -0.0.

By family: duel (21) 2.11, goofspiel (12) 1.07, kuhn (10) 1.00, leduc (7) 1.00, liars-dice (2) 35.22, matrix (10) 1.00, ocp (1) 1.00, signal (33) 0.92.

late KEEP against UCF at 20,000, largest gaps in orders: worse on `duel:seed=56` +6.8, `duel:seed=64` +4.9, `liars-dice:4+mistake:100:0.5:258` +3.1, `signal:seed=34` +1.5, `signal:seed=63` +1.5, `duel:seed=24` +1.2; better on `signal:seed=19` -8.2, `duel:seed=53` -7.6, `signal:seed=30` -0.3, `kuhn:4` -0.0, `duel:seed=65` -0.0, `goofspiel:5:order=fixed:info=winners:payoff=winloss` -0.0.

By family: duel (21) 2.05, goofspiel (12) 1.11, kuhn (10) 1.00, leduc (7) 1.00, liars-dice (2) 35.22, matrix (10) 1.00, ocp (1) 1.00, signal (33) 0.68.

KEEP against UCF at 20,000, largest gaps in orders: worse on `duel:seed=56` +7.5, `duel:seed=9` +7.4, `duel:seed=64` +6.6, `duel:seed=35` +6.3, `signal:seed=34` +4.1, `leduc:suits=3` +3.8; better on `signal:seed=19` -8.2, `duel:seed=53` -3.8, `signal:seed=30` -2.1, `duel:seed=27` -0.1, `duel:seed=31` -0.0, `goofspiel:5:order=fixed:info=winners:payoff=winloss` -0.0.

By family: duel (21) 17.44, goofspiel (12) 1.16, kuhn (10) 1.00, leduc (7) 6.14, liars-dice (2) 2.56, matrix (10) 1.00, ocp (1) 1.00, signal (33) 1.04.

Games where late KEEP and UCF differ by more than an order at 20,000, run on to 50,000 (level over the range, copies 1 and 2):

| Game | UCF at 20,000 | late KEEP at 20,000 | UCF at 50,000 | late KEEP at 50,000 |
|---|---|---|---|---|
| `duel:seed=24` | -6.7, -9.2 | -6.7, -6.7 | -9.3, -9.2 | -6.9, -9.2 |
| `duel:seed=53` | -7.1, -7.1 | -14.7, -14.7 | -7.5, -7.1 | -14.7, -14.7 |
| `duel:seed=56` | -14.7, -14.7 | -8.4, -7.3 | -14.7, -14.7 | -14.7, -14.7 |
| `duel:seed=64` | -14.7, -14.7 | -9.6, -10.0 | -14.7, -14.7 | -11.0, -10.4 |
| `liars-dice:4+mistake:100:0.5:258` | -9.7, -14.7 | -9.7, -8.5 | -9.7, -14.7 | -9.7, -8.5 |
| `signal:seed=19` | -6.4, -6.5 | -14.7, -14.5 | -14.7, -14.5 | -14.7, -14.5 |
| `signal:seed=34` | -14.7, -14.7 | -11.7, -14.7 | -14.7, -14.7 | -14.7, -14.7 |
| `signal:seed=63` | -14.7, -14.7 | -14.7, -11.8 | -14.7, -14.7 | -14.7, -12.9 |

