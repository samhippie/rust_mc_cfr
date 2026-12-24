# Topic 42: UCF against UC, the same rule without the exemption from its cap

Level: log10 of the better of the answer's and the last iterate's NashConv over the payoff range, not below -13. Solved: a level of -11 or less at the budget. Checkpoints: the 16 up to 5,000 or 22 up to 50,000 that `lab run` writes (POINTS); a run's row is the first iteration at or past one, for the restart checks count too. The rules DIFFER at a checkpoint if the iteration or either NashConv there isn't the same number. They are the same rule until the exemption is used, so a difference shows it was used before. DECIDED: the first checkpoint where either rule's level is -11 or less, the last one if there is none. IN TIME: they differ at the decided checkpoint.

## a: 596 runs, 596 games, 5,000 iterations

Solved at the budget, and in how many runs the exemption shows.

| Family | Runs | UCF solves | UC solves | UC - UCF, runs | Points | Differ | Differ in time |
|---|---|---|---|---|---|---|---|
| signal | 198 | 179 (90.4%) | 178 (89.9%) | -1 | -0.5 | 13 | 12 |
| duel | 200 | 134 (67.0%) | 135 (67.5%) | +1 | +0.5 | 12 | 11 |
| leduc | 198 | 140 (70.7%) | 140 (70.7%) | +0 | +0.0 | 24 | 24 |
| all | 596 | 453 (76.0%) | 453 (76.0%) | +0 | +0.0 | 49 | 47 |

Pairs: the runs where the rules differ.

| Runs | Number | Both solve | Only UC | Only UCF | Neither | Sign test p |
|---|---|---|---|---|---|---|
| in time: signal | 12 | 5 | 0 | 1 | 6 | 1 |
| in time: duel | 11 | 3 | 1 | 0 | 7 | 1 |
| in time: leduc | 24 | 10 | 1 | 1 | 12 | 1 |
| in time: all | 47 | 18 | 2 | 2 | 25 | 1 |
| anywhere: signal | 13 | 6 | 0 | 1 | 6 | 1 |
| anywhere: duel | 12 | 4 | 1 | 0 | 7 | 1 |
| anywhere: leduc | 24 | 10 | 1 | 1 | 12 | 1 |
| anywhere: all | 49 | 20 | 2 | 2 | 25 | 1 |

Difference in level, UC - UCF, where neither solves (negative: UC is closer).

| Runs | Number | Median | Quartiles | Range | Below / above 0 |
|---|---|---|---|---|---|
| in time: signal | 6 | +0.01 | -0.02 to +0.22 | -0.18 to +3.10 | 2 / 4 |
| in time: duel | 7 | +0.11 | -0.10 to +0.17 | -0.58 to +0.43 | 3 / 4 |
| in time: leduc | 12 | -0.00 | -0.03 to +0.08 | -0.27 to +1.45 | 8 / 4 |
| in time: all | 25 | -0.00 | -0.04 to +0.14 | -0.58 to +3.10 | 13 / 12 |

On the way: solved by a checkpoint, and the median level there.

| Checkpoint | All runs: UCF solved | UC | UCF level | UC | In time: UCF solved | UC | UCF level | UC |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 313 | 312 | -13.00 | -13.00 | 3 | 2 | -5.27 | -5.27 |
| 5,000 | 453 | 453 | -13.00 | -13.00 | 20 | 20 | -8.29 | -7.29 |

Runs that differ in time and that both solve: 18. UC gets there 1 times at an earlier checkpoint, 14 at the same, 3 at a later one (by -1: 1, 0: 14, 1: 3).

UCF: solved at an earlier checkpoint and not at the budget: 0.

UC: solved at an earlier checkpoint and not at the budget: 0.

Solved by one rule only: 4.

| Game | Copy | Nodes | UCF | UC | Differ from | UCF solved at | UC solved at |
|---|---|---|---|---|---|---|---|
| `duel:seed=1864+mistake:30:0.25:4040` | 1 | 30233 | -10.77 | -12.42 | 562 |  | 5000 |
| `leduc+mistake:30:0.5:2935+dup:1:0.25:9766` | 1 | 17875 | -13.00 | -7.29 | 1000 | 5000 |  |
| `leduc:cap=1+skew:2:1930` | 1 | 3511 | -8.29 | -13.00 | 1000 |  | 1778 |
| `signal:seed=3333` | 1 | 55351 | -12.69 | -7.65 | 1778 | 5000 |  |

## b: 254 runs, 127 games, 50,000 iterations

Solved at the budget, and in how many runs the exemption shows.

| Family | Runs | UCF solves | UC solves | UC - UCF, runs | Points | Differ | Differ in time |
|---|---|---|---|---|---|---|---|
| signal | 78 | 68 (87.2%) | 69 (88.5%) | +1 | +1.3 | 26 | 25 |
| duel | 90 | 48 (53.3%) | 48 (53.3%) | +0 | +0.0 | 19 | 19 |
| leduc | 86 | 79 (91.9%) | 80 (93.0%) | +1 | +1.2 | 18 | 18 |
| all | 254 | 195 (76.8%) | 197 (77.6%) | +2 | +0.8 | 63 | 62 |

Pairs: the runs where the rules differ.

| Runs | Number | Both solve | Only UC | Only UCF | Neither | Sign test p |
|---|---|---|---|---|---|---|
| in time: signal | 25 | 19 | 1 | 0 | 5 | 1 |
| in time: duel | 19 | 6 | 1 | 1 | 11 | 1 |
| in time: leduc | 18 | 12 | 2 | 1 | 3 | 1 |
| in time: all | 62 | 37 | 4 | 2 | 19 | 0.69 |
| anywhere: signal | 26 | 20 | 1 | 0 | 5 | 1 |
| anywhere: duel | 19 | 6 | 1 | 1 | 11 | 1 |
| anywhere: leduc | 18 | 12 | 2 | 1 | 3 | 1 |
| anywhere: all | 63 | 38 | 4 | 2 | 19 | 0.69 |
| by game: more copies solved | 127 |  | 3 | 2 |  | 1 |
| control, all games: UCF copy 2 (as UC) against copy 3 (as UCF) | 127 | 93 | 3 | 6 | 25 | 0.51 |
| control, all games: UC copy 2 (as UC) against copy 3 (as UCF) | 127 | 94 | 5 | 4 | 24 | 1 |

Difference in level, UC - UCF, where neither solves (negative: UC is closer).

| Runs | Number | Median | Quartiles | Range | Below / above 0 |
|---|---|---|---|---|---|
| in time: signal | 5 | +0.27 | +0.01 to +0.33 | -0.30 to +0.65 | 1 / 4 |
| in time: duel | 11 | -0.10 | -0.27 to +0.45 | -2.39 to +0.88 | 6 / 5 |
| in time: leduc | 3 | -0.26 | -0.32 to -0.11 | -0.39 to +0.03 | 2 / 1 |
| in time: all | 19 | +0.01 | -0.28 to +0.37 | -2.39 to +0.88 | 9 / 10 |
| control: UCF copy 2 - copy 3 | 25 | +0.00 | -0.28 to +0.17 | -3.97 to +1.52 | 12 / 13 |

On the way: solved by a checkpoint, and the median level there.

| Checkpoint | All runs: UCF solved | UC | UCF level | UC | In time: UCF solved | UC | UCF level | UC |
|---|---|---|---|---|---|---|---|---|
| 1,000 | 14 | 14 | -5.48 | -5.48 | 1 | 1 | -5.17 | -5.18 |
| 5,000 | 102 | 105 | -7.57 | -7.57 | 13 | 16 | -6.89 | -6.81 |
| 20,000 | 165 | 166 | -13.00 | -13.00 | 32 | 33 | -13.00 | -12.88 |
| 50,000 | 195 | 197 | -13.00 | -13.00 | 39 | 41 | -13.00 | -13.00 |

Runs that differ in time and that both solve: 37. UC gets there 6 times at an earlier checkpoint, 27 at the same, 4 at a later one (by -3: 2, -2: 1, -1: 3, 0: 27, 1: 3, 6: 1).

UCF: solved at an earlier checkpoint and not at the budget: 0.

UC: solved at an earlier checkpoint and not at the budget: 0.

Solved by one rule only: 6.

| Game | Copy | Nodes | UCF | UC | Differ from | UCF solved at | UC solved at |
|---|---|---|---|---|---|---|---|
| `duel:seed=1690` | 2 | 24098 | -10.07 | -11.02 | 3162 |  | 50000 |
| `duel:seed=7570` | 3 | 5140 | -11.42 | -10.88 | 1778 | 50000 |  |
| `leduc:bets=2-2+dup:1:0.25:7418` | 3 | 13479 | -13.00 | -7.80 | 1000 | 50000 |  |
| `leduc:ranks=4:cap=1+skew:1:2880` | 2 | 9577 | -8.85 | -13.00 | 56 |  | 10000 |
| `leduc:ranks=4:cap=1+skew:1:2880` | 3 | 9577 | -8.57 | -13.00 | 56 |  | 50000 |
| `signal:seed=4592+dup:1:0.5:3481` | 2 | 17501 | -10.57 | -13.00 | 10000 |  | 10000 |

## c: 120 runs, 60 games, 50,000 iterations

The exemption is never used here: the rules' runs are the same at every checkpoint. Both solve 120 of 120.

## Step 2: topic 33's four large games, copies 11 to 15

Solved: a NashConv under 1e-12 in payoff units at some checkpoint, where the run then ends (topic 33's measure). Score: log10 of the better NashConv at the end, not below -12. Near: the first checkpoint at 1e-11 of the payoff range or better. Differ from, in time: as above, with this measure of solved.

| Game | Copy | Ended: UCF | UC | Solved: UCF | UC | Score: UCF | UC | Near: UCF | UC | Differ from | In time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:ranks=9+mistake:10:0.5` | 11 | 23,000 | 50,500 | yes | yes | -12.0 | -12.0 | 21,500 | 48,500 | 1,000 | yes |
| `leduc:ranks=9+mistake:10:0.5` | 12 | 50,750 | 37,250 | yes | yes | -12.0 | -12.0 | 48,250 | 35,500 | 1,250 | yes |
| `leduc:ranks=9+mistake:10:0.5` | 13 | 51,250 | 70,750 | yes | yes | -12.0 | -12.0 | 48,750 | 68,500 | 1,750 | yes |
| `leduc:ranks=9+mistake:10:0.5` | 14 | 48,500 | 48,500 | yes | yes | -12.0 | -12.0 | 47,250 | 47,250 |  | no |
| `leduc:ranks=9+mistake:10:0.5` | 15 | 100,000 | 100,000 | no | no | -10.3 | -10.3 | 75,250 | 75,250 |  | no |
| `leduc:ranks=10:independent=1` | 11 | 7,750 | 7,750 | yes | yes | -12.0 | -12.0 | 6,250 | 6,250 | 6,500 | yes |
| `leduc:ranks=10:independent=1` | 12 | 7,500 | 7,500 | yes | yes | -12.0 | -12.0 | 5,250 | 5,250 |  | no |
| `leduc:ranks=10:independent=1` | 13 | 7,750 | 7,750 | yes | yes | -12.0 | -12.0 | 5,623 | 5,623 |  | no |
| `leduc:ranks=10:independent=1` | 14 | 7,250 | 7,250 | yes | yes | -12.0 | -12.0 | 5,500 | 5,500 |  | no |
| `leduc:ranks=10:independent=1` | 15 | 7,750 | 7,750 | yes | yes | -12.0 | -12.0 | 6,250 | 6,250 |  | no |
| `leduc:ranks=10:table=7` | 11 | 13,250 | 14,000 | yes | yes | -12.0 | -12.0 | 11,250 | 11,250 | 11,250 | yes |
| `leduc:ranks=10:table=7` | 12 | 15,250 | 15,250 | yes | yes | -12.0 | -12.0 | 13,250 | 13,250 |  | no |
| `leduc:ranks=10:table=7` | 13 | 12,500 | 12,500 | yes | yes | -12.0 | -12.0 | 9,500 | 9,500 | 10,000 | yes |
| `leduc:ranks=10:table=7` | 14 | 24,500 | 24,750 | yes | yes | -12.0 | -12.0 | 21,500 | 21,250 | 21,000 | yes |
| `leduc:ranks=10:table=7` | 15 | 50,000 | 50,000 | no | no | -7.5 | -7.5 |  |  |  | no |
| `leduc:ranks=6:suits=4` | 11 | 8,500 | 8,500 | yes | yes | -12.0 | -12.0 | 7,500 | 7,500 |  | no |
| `leduc:ranks=6:suits=4` | 12 | 9,500 | 9,500 | yes | yes | -12.0 | -12.0 | 8,500 | 8,500 |  | no |
| `leduc:ranks=6:suits=4` | 13 | 10,000 | 10,000 | yes | yes | -12.0 | -12.0 | 9,000 | 9,000 |  | no |
| `leduc:ranks=6:suits=4` | 14 | 11,001 | 11,001 | yes | yes | -12.0 | -12.0 | 9,750 | 9,750 |  | no |
| `leduc:ranks=6:suits=4` | 15 | 30,000 | 30,000 | no | no | -7.3 | -7.3 |  |  |  | no |

Per game. Behind: UC's median score minus UCF's, in orders. Time: iterations to the end, UC over UCF, geometric mean of the pairs.

| Game | Runs | Solved: UCF | UC | Near: UCF | UC | Median score: UCF | UC | Behind | Differ | Differ in time | Time | Time, those that differ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:ranks=9+mistake:10:0.5` | 5 | 4 | 4 | 5 | 5 | -12.0 | -12.0 | +0.0 | 3 | 3 | 1.17 | 1.31 |
| `leduc:ranks=10:independent=1` | 5 | 5 | 5 | 5 | 5 | -12.0 | -12.0 | +0.0 | 1 | 1 | 1.00 | 1.00 |
| `leduc:ranks=10:table=7` | 5 | 4 | 4 | 4 | 4 | -12.0 | -12.0 | +0.0 | 3 | 3 | 1.01 | 1.02 |
| `leduc:ranks=6:suits=4` | 5 | 4 | 4 | 4 | 4 | -12.0 | -12.0 | +0.0 | 0 | 0 | 1.00 |  |
| all | 20 | 17 | 17 | 18 | 18 |  |  |  | 7 | 7 | 1.04 | 1.13 |

Pairs: the runs where the rules differ.

| Runs | Number | Both | Only UC | Only UCF | Neither | Sign test p |
|---|---|---|---|---|---|---|
| in time, solved | 7 | 7 | 0 | 0 | 0 | 1 |
| in time, near | 7 | 7 | 0 | 0 | 0 | 1 |
| anywhere, solved | 7 | 7 | 0 | 0 | 0 | 1 |
| anywhere, near | 7 | 7 | 0 | 0 | 0 | 1 |

Where they differ and both solve (7): UC ends earlier 1 times, at the same checkpoint 2, later 4; time 1.13.

Solved or near by one rule only: none.

Solved by neither: `leduc:ranks=9+mistake:10:0.5` 15: level UCF -11.7, UC -11.7; `leduc:ranks=10:table=7` 15: level UCF -8.9, UC -8.9; `leduc:ranks=6:suits=4` 15: level UCF -8.7, UC -8.7.

## Seen afterwards: which runs use the exemption

Not planned, and looked at once the outcome was known.

| Part | By |  | Nodes, median | Runs | Differ | Share |
|---|---|---|---|---|---|---|
| a | family | signal | 1,891 | 198 | 13 | 7% |
| a | family | duel | 941 | 200 | 12 | 6% |
| a | family | leduc | 9,577 | 198 | 24 | 12% |
| a | nodes | smallest quarter | 181 | 149 | 0 | 0% |
| a | nodes | second | 1,317 | 151 | 6 | 4% |
| a | nodes | third | 7,853 | 147 | 19 | 13% |
| a | nodes | largest quarter | 20,129 | 149 | 24 | 16% |
| a | UCF solves it | by 1,000 | 1,094 | 313 | 4 | 1% |
| a | UCF solves it | by 5,000 | 9,451 | 140 | 18 | 13% |
| a | UCF solves it | never | 9,577 | 143 | 27 | 19% |
| b | family | signal | 18,901 | 78 | 26 | 33% |
| b | family | duel | 4,373 | 90 | 19 | 21% |
| b | family | leduc | 10,371 | 86 | 18 | 21% |
| b | nodes | smallest quarter | 858 | 64 | 11 | 17% |
| b | nodes | second | 9,241 | 70 | 25 | 36% |
| b | nodes | third | 11,365 | 56 | 12 | 21% |
| b | nodes | largest quarter | 38,881 | 64 | 15 | 23% |
| b | UCF solves it | by 1,000 | 3,511 | 14 | 1 | 7% |
| b | UCF solves it | by 5,000 | 11,365 | 88 | 13 | 15% |
| b | UCF solves it | later | 9,577 | 93 | 26 | 28% |
| b | UCF solves it | never | 9,325 | 59 | 23 | 39% |

## Cost

Processor seconds a run, medians and sums. UCF only where `cost` ran it again; `both` is about those runs.

| Runs | Number | UC, median | UC, sum | Both timed | UCF, sum | UC, sum | UC / UCF, geometric mean |
|---|---|---|---|---|---|---|---|
| a: differ in time | 47 | 1.05 | 74 | 0 | 0 | 0 |  |
| a: the rest | 549 | 0.25 | 474 | 0 | 0 | 0 |  |
| b: differ in time | 62 | 9.30 | 870 | 21 | 244 | 242 | 0.992 |
| b: the rest | 192 | 9.24 | 2944 | 18 | 238 | 246 | 1.000 |
| c: the rest | 120 | 0.65 | 867 | 5 | 8 | 8 | 1.006 |

Step 2: 20 runs of UC, 1.13 core-hours, the first two of them with six going at once, which slowed them down. UCF's seconds there are from another day and another load, so the iterations above are what to compare.
