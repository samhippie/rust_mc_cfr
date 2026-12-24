# Topic 43, part 1: tables

Made by `python experiments/t43_dials.py tables`; the words are explained in that script. The plan's lines stand beside the numbers; nothing here is judged.

The clock is the first checkpoint below 1e-11. Checkpoints are 60 a factor of ten, the same for every rule: neighbours are 3.9% apart, so one ratio is known to about 4%.

## Fresh draws 101 to 120

Median iterations to 1e-11, and in brackets how many of the 20 games are solved within a million.

| Flatness | Share | UC | P100 | RSHALF | UC, copy 2 |
|---|---|---|---|---|---|
| 1 | ordinary | 163 (20) | 182 (20) | 140 (20) | 163 (20) |
| 1 | 0.03 | 216 (20) | 317 (20) | 492 (20) | 216 (20) |
| 1 | 0.003 | 2,344 (20) | 1,631 (20) | 29,286 (20) | 2,766 (20) |
| 1 | 0.0003 | 19,606 (20) | 11,017 (20) | over 1,000,000 (1) | 28,516 (19) |
| 0.1 | ordinary | 511 (20) | 392 (20) | 356 (20) | 545 (20) |
| 0.1 | 0.03 | 511 (20) | 438 (20) | 474 (20) | 522 (20) |
| 0.1 | 0.003 | 1,260 (20) | 850 (20) | 15,252 (20) | 1,260 (20) |
| 0.1 | 0.0003 | 13,082 (20) | 8,416 (20) | over 1,000,000 (7) | 11,107 (20) |
| 0.01 | ordinary | 1,712 (20) | 456 (20) | 448 (20) | 1,884 (20) |
| 0.01 | 0.03 | 4,378 (20) | 669 (20) | 1,006 (20) | 5,208 (20) |
| 0.01 | 0.003 | 7,085 (20) | 2,914 (20) | 10,798 (20) | 8,254 (20) |
| 0.01 | 0.0003 | 44,702 (20) | 36,710 (20) | 191,493 (15) | 41,368 (20) |
| 0.001 | ordinary | 13,880 (20) | 1,778 (20) | 1,039 (20) | 15,264 (20) |
| 0.001 | 0.03 | 28,204 (20) | 2,114 (20) | 3,455 (20) | 20,011 (20) |
| 0.001 | 0.003 | 241,732 (14) | 46,416 (20) | 41,370 (20) | 195,917 (15) |
| 0.001 | 0.0003 | 848,996 (11) | 399,273 (14) | 596,649 (17) | 858,328 (13) |

The ratio to UC's iterations (copy 1) in the same game: the median over the 20 draws, 5% to 95% of 10,000 resamplings of the draws, and how many draws are faster / at the same checkpoint / slower than UC. An unsolved run counts as 3,000,000. Neither: games that both leave unsolved, whose ratio is 1 by that rule.

| Flatness | Share | P100 | faster / same / slower | RSHALF | faster / same / slower | UC, copy 2 | faster / same / slower |
|---|---|---|---|---|---|---|---|
| 1 | ordinary | **1.11** (1.04 to 1.22) | 4 / 0 / 16 | **0.889** (0.795 to 0.932) | 16 / 2 / 2 | **1** (1 to 1) | 0 / 20 / 0 |
| 1 | 0.03 | **1.31** (1.17 to 1.46) | 4 / 1 / 15 | **2.32** (1.86 to 2.52) | 1 / 2 / 17 | **1** (1 to 1) | 1 / 18 / 1 |
| 1 | 0.003 | **0.962** (0.656 to 1.12) | 11 / 1 / 8 | **6.35** (5.21 to 28.2) | 1 / 0 / 19 | **1** (0.932 to 1.04) | 8 / 4 / 8 |
| 1 | 0.0003 | **0.475** (0.178 to 5.21) | 11 / 0 / 9 | **149** (81.4 to 300) | 0 / 0 / 20 | **1.12** (0.764 to 2.24) | 7 / 1 / 12 |
| 0.1 | ordinary | **0.874** (0.681 to 0.965) | 14 / 0 / 6 | **0.847** (0.53 to 1.21) | 10 / 0 / 10 | **1** (0.997 to 1) | 5 / 10 / 5 |
| 0.1 | 0.03 | **0.837** (0.711 to 1) | 13 / 1 / 6 | **0.831** (0.632 to 1.36) | 11 / 0 / 9 | **1** (0.999 to 1) | 5 / 10 / 5 |
| 0.1 | 0.003 | **0.781** (0.483 to 0.925) | 16 / 0 / 4 | **11** (6.31 to 19.2) | 3 / 1 / 16 | **1** (0.962 to 1.04) | 9 / 4 / 7 |
| 0.1 | 0.0003 | **0.875** (0.447 to 1.36) | 12 / 0 / 8 | **127** (40.8 to 162) | 1 / 1 / 18 | **0.981** (0.926 to 1.04) | 10 / 2 / 8 |
| 0.01 | ordinary | **0.291** (0.224 to 0.384) | 20 / 0 / 0 | **0.293** (0.233 to 0.329) | 20 / 0 / 0 | **1.06** (0.963 to 1.12) | 7 / 0 / 13 |
| 0.01 | 0.03 | **0.208** (0.142 to 0.305) | 20 / 0 / 0 | **0.341** (0.178 to 0.523) | 20 / 0 / 0 | **0.981** (0.764 to 1.17) | 10 / 1 / 9 |
| 0.01 | 0.003 | **0.43** (0.293 to 0.541) | 18 / 0 / 2 | **0.944** (0.681 to 1.78) | 11 / 0 / 9 | **1.04** (0.926 to 1.26) | 8 / 0 / 12 |
| 0.01 | 0.0003 | **0.981** (0.736 to 1.36) | 10 / 1 / 9 | **2.71** (1.53 to 41.4) | 3 / 0 / 17 | **1** (0.656 to 1.21) | 9 / 2 / 9 |
| 0.001 | ordinary | **0.147** (0.136 to 0.261) | 20 / 0 / 0 | **0.0843** (0.0464 to 0.152) | 20 / 0 / 0 | **1.02** (0.962 to 1.08) | 7 / 3 / 10 |
| 0.001 | 0.03 | **0.141** (0.0398 to 0.192) | 20 / 0 / 0 | **0.136** (0.0682 to 0.282) | 20 / 0 / 0 | **0.946** (0.764 to 1.12) | 10 / 1 / 9 |
| 0.001 | 0.003 | **0.165** (0.042 to 0.316) | 16 / 1 / 3 | **0.139** (0.0321 to 0.185) | 18 / 0 / 2 | **1** (0.858 to 1.53) | 7 / 4 / 9; neither 4 |
| 0.001 | 0.0003 | **0.927** (0.43 to 1) | 11 / 4 / 5; neither 4 | **0.444** (0.236 to 1) | 13 / 2 / 5; neither 2 | **1** (0.309 to 1.17) | 8 / 5 / 7; neither 4 |

### P1, the cause

Flatness 0.001, ordinary shares, the median ratio to UC. The plan's lines: at most 0.2; against it: more than 0.5.

|  | Median ratio | 90% band | Faster / same / slower |
|---|---|---|---|
| P100 | 0.147 | 0.136 to 0.261 | 20 / 0 / 0 |
| RSHALF | 0.0843 | 0.0464 to 0.152 | 20 / 0 / 0 |
| UC, copy 2 | 1.02 | 0.962 to 1.08 | 7 / 3 / 10 |

### P2, the price

Flatness 1, shares 0.003 and 0.0003. The plan's lines: a median ratio of at most 2; against it: more than 5, or two more unsolved games than UC over the two cells together.

| Share |  | Median ratio | 90% band | Faster / same / slower | Neither solves | Unsolved | UC's | More than UC |
|---|---|---|---|---|---|---|---|---|
| 0.003 | P100 | 0.962 | 0.656 to 1.12 | 11 / 1 / 8 | 0 | 0 of 20 | 0 | +0 |
| 0.003 | RSHALF | 6.35 | 5.21 to 28.2 | 1 / 0 / 19 | 0 | 0 of 20 | 0 | +0 |
| 0.003 | UC, copy 2 | 1 | 0.932 to 1.04 | 8 / 4 / 8 | 0 | 0 of 20 | 0 | +0 |
| 0.0003 | P100 | 0.475 | 0.178 to 5.21 | 11 / 0 / 9 | 0 | 0 of 20 | 0 | +0 |
| 0.0003 | RSHALF | 149 | 81.4 to 300 | 0 / 0 / 20 | 0 | 19 of 20 | 0 | +19 |
| 0.0003 | UC, copy 2 | 1.12 | 0.764 to 2.24 | 7 / 1 / 12 | 0 | 1 of 20 | 0 | +1 |
| both | P100 | 0.849 | 0.425 to 1.12 | 22 / 1 / 17 | 0 | 0 of 40 | 0 | +0 |
| both | RSHALF | 44.3 | 9.49 to 98.6 | 1 / 0 / 39 | 0 | 19 of 40 | 0 | +19 |
| both | UC, copy 2 | 1.02 | 0.98 to 1.12 | 15 / 5 / 20 | 0 | 1 of 40 | 0 | +1 |

**Looked at afterwards, not in the plan:** the spread behind the median ratios. In brackets the draws of 20 that are more than twice and more than five times as slow as UC; then the games solved within 300,000, the budget of the exploring runs.

| Flatness | Share | P100: quartiles | UC, copy 2: quartiles | Solved within 300,000: UC / P100 / UC, copy 2 |
|---|---|---|---|---|
| 1 | ordinary | 1.04 to 1.27, at most 1.83 (0, 0) | 1 to 1, at most 1 (0, 0) | 20 / 20 / 20 |
| 1 | 0.03 | 1.06 to 1.62, at most 3.01 (2, 0) | 1 to 1, at most 1.26 (0, 0) | 20 / 20 / 20 |
| 1 | 0.003 | 0.438 to 1.47, at most 3.16 (4, 0) | 0.926 to 1.06, at most 3.98 (1, 0) | 20 / 20 / 20 |
| 1 | 0.0003 | 0.158 to 8.87, at most 26.1 (7, 7) | 0.675 to 3.09, at most 19.2 (8, 3) | 17 / 13 / 17 |
| 0.1 | ordinary | 0.643 to 1.05, at most 1.51 (0, 0) | 0.989 to 1.01, at most 1.36 (0, 0) | 20 / 20 / 20 |
| 0.1 | 0.03 | 0.677 to 1.11, at most 1.85 (0, 0) | 0.989 to 1.01, at most 1.08 (0, 0) | 20 / 20 / 20 |
| 0.1 | 0.003 | 0.474 to 0.959, at most 3.04 (3, 0) | 0.925 to 1.04, at most 1.31 (0, 0) | 20 / 20 / 20 |
| 0.1 | 0.0003 | 0.242 to 1.52, at most 85.8 (4, 2) | 0.832 to 1.21, at most 10 (2, 1) | 20 / 18 / 20 |
| 0.01 | ordinary | 0.208 to 0.43, at most 0.522 (0, 0) | 0.927 to 1.13, at most 1.31 (0, 0) | 20 / 20 / 20 |
| 0.01 | 0.03 | 0.101 to 0.396, at most 0.521 (0, 0) | 0.709 to 1.31, at most 2.93 (3, 0) | 20 / 20 / 20 |
| 0.01 | 0.003 | 0.221 to 0.632, at most 1.78 (0, 0) | 0.827 to 1.37, at most 2.82 (2, 0) | 20 / 20 / 20 |
| 0.01 | 0.0003 | 0.627 to 1.43, at most 1.85 (0, 0) | 0.644 to 1.43, at most 4.47 (4, 0) | 20 / 20 / 19 |
| 0.001 | ordinary | 0.0652 to 0.281, at most 0.631 (0, 0) | 0.953 to 1.13, at most 1.58 (0, 0) | 20 / 20 / 20 |
| 0.001 | 0.03 | 0.0288 to 0.229, at most 0.764 (0, 0) | 0.757 to 1.18, at most 1.78 (0, 0) | 20 / 20 / 20 |
| 0.001 | 0.003 | 0.0189 to 0.406, at most 2.15 (1, 0) | 0.542 to 1.6, at most 11.5 (4, 2) | 13 / 18 / 11 |
| 0.001 | 0.0003 | 0.267 to 1.05, at most 4.24 (4, 0) | 0.296 to 1.51, at most 6.07 (4, 2) | 5 / 9 / 5 |

### P3, the way it works

Flatness 0.001: the part of the checks where the projected point is the best, the mean over the draws that have such a check. The plan's lines: P100 at least 25% and UC under 10%; against it: P100 under 10%. It doesn't name the shares; the pilot's numbers behind the lines came from ordinary ones.

| Share |  | Projected point best | 90% band | Draws with a check | Checks a draw, median |
|---|---|---|---|---|---|
| ordinary | UC | 6.4% | 5.1% to 7.9% | 20 of 20 | 89 |
| ordinary | P100 | 42.4% | 37.4% to 47.7% | 20 of 20 | 19.5 |
| ordinary | RSHALF | 53.7% | 44.5% to 63.3% | 20 of 20 | 15 |
| ordinary | UC, copy 2 | 6.0% | 4.8% to 7.3% | 20 of 20 | 93.5 |
| 0.03 | UC | 12.6% | 11.0% to 14.2% | 20 of 20 | 106 |
| 0.03 | P100 | 40.2% | 31.5% to 50.0% | 20 of 20 | 21 |
| 0.03 | RSHALF | 36.0% | 31.2% to 41.5% | 20 of 20 | 20.5 |
| 0.03 | UC, copy 2 | 10.8% | 9.1% to 12.5% | 20 of 20 | 100 |
| 0.003 | UC | 12.2% | 10.0% to 14.7% | 20 of 20 | 102 |
| 0.003 | P100 | 35.4% | 26.8% to 45.1% | 20 of 20 | 48 |
| 0.003 | RSHALF | 21.9% | 17.8% to 26.8% | 20 of 20 | 33 |
| 0.003 | UC, copy 2 | 11.3% | 9.9% to 12.7% | 20 of 20 | 120 |
| 0.0003 | UC | 13.6% | 11.4% to 15.7% | 20 of 20 | 86 |
| 0.0003 | P100 | 28.6% | 18.6% to 39.7% | 20 of 20 | 49.5 |
| 0.0003 | RSHALF | 14.9% | 10.5% to 20.2% | 20 of 20 | 48 |
| 0.0003 | UC, copy 2 | 12.6% | 10.3% to 15.0% | 20 of 20 | 60 |
| all four | UC | 11.2% | 10.1% to 12.3% | 80 of 80 | 100 |
| all four | P100 | 36.7% | 32.3% to 41.2% | 80 of 80 | 27.5 |
| all four | RSHALF | 31.6% | 27.7% to 35.9% | 80 of 80 | 23.5 |
| all four | UC, copy 2 | 10.2% | 9.2% to 11.2% | 80 of 80 | 99.5 |

The same in every cell, the means only.

| Flatness | Share | UC | P100 | RSHALF | UC, copy 2 |
|---|---|---|---|---|---|
| 1 | ordinary | no check | 0.0% | no check | no check |
| 1 | 0.03 | 0.0% | 6.9% | 3.5% | 0.0% |
| 1 | 0.003 | 17.0% | 13.2% | 3.3% | 17.1% |
| 1 | 0.0003 | 10.1% | 10.2% | 2.8% | 9.7% |
| 0.1 | ordinary | 46.1% | 83.3% | 100.0% | 28.8% |
| 0.1 | 0.03 | 48.1% | 70.0% | 42.2% | 46.8% |
| 0.1 | 0.003 | 24.8% | 19.5% | 10.4% | 25.3% |
| 0.1 | 0.0003 | 22.2% | 15.0% | 4.0% | 22.3% |
| 0.01 | ordinary | 17.3% | 51.3% | 74.8% | 19.3% |
| 0.01 | 0.03 | 19.9% | 43.7% | 43.4% | 20.3% |
| 0.01 | 0.003 | 25.3% | 38.0% | 20.2% | 25.2% |
| 0.01 | 0.0003 | 21.5% | 25.1% | 13.1% | 20.9% |
| 0.001 | ordinary | 6.4% | 42.4% | 53.7% | 6.0% |
| 0.001 | 0.03 | 12.6% | 40.2% | 36.0% | 10.8% |
| 0.001 | 0.003 | 12.2% | 35.4% | 21.9% | 11.3% |
| 0.001 | 0.0003 | 13.6% | 28.6% | 14.9% | 12.6% |

### The control

UC on rounding copy 2 against copy 1 is the row or column `UC, copy 2` above. By the three measures: P1's cell 1.02; P2's cells 1 and 1.12, +1 unsolved; P3 6.0% on ordinary shares, 10.2% on all four.

## Exploring: draws 1 to 18

**Exploring only.** P100 was chosen from these tables, so they say nothing about how good it is. The trees as built, without a rounding copy.

**Weights that stand still** (`/guessat`), flatness 0.001, ordinary shares, budget 300,000. `gain 10` is UC's gain without its pace.

| Weights | Median iterations | Slowest draw | Projected point best |
|---|---|---|---|
| gain 10 | 16,372 | 37,584 | 6.4% |
| pooled 100 | 970 | 6,683 | 43.2% |
| RSHALF | 547 | 2,985 | 66.9% |
| fixed at gain 10's mean | 518 | 4,734 | 72.2% |
| fixed at pooled 100's mean | 579 | 5,957 | 53.7% |
| fixed at gain 100's mean | 531 | 4,467 | 69.7% |
| fixed, one weight: gain 10's mean | 598 | 4,467 | 66.6% |
| fixed, random 0 to 1 | 562 | 2,239 | 67.2% |

**How the weights move**, the same games, passes 101 to 2,000, the median over the draws. Swing: the largest minus the smallest weight within 100 passes, the median over the passes, the mean over the infosets.

| Rule | Mean weight | Part that is exactly 0 | Swing within 100 passes | g, 95% over 5% | g, median |
|---|---|---|---|---|---|
| gain 10 | 0.500 | 0.256 | 0.868 | 64.433 | 0.582 |
| pooled 10 | 0.555 | 0.207 | 0.392 | 79.565 | 0.554 |
| pooled 100 | 0.063 | 0.631 | 0.000 | 1.024 | 1.421 |
| gain 100 | 0.600 | 0.115 | 0.216 | 8.279 | 0.508 |

**One pass's ratio** of the regrets' move to the strategy's, over the infoset's median, by the size of the strategy's move over the usual one nearby. `gain 10`, the same games, from pass 200.

| Move | Passes | Cut to 0 | Median of those above 0 | 90% quantile | Part of the sum of all ratios |
|---|---|---|---|---|---|
| (0.0, 0.05] | 1,728 | 49.2% | 56.23 | 178.15 | 47.6% |
| (0.05, 0.1] | 1,717 | 52.2% | 19.63 | 37.65 | 6.5% |
| (0.1, 0.2] | 3,460 | 54.7% | 10.13 | 18.78 | 6.7% |
| (0.2, 0.5] | 11,598 | 62.4% | 4.37 | 8.20 | 8.7% |
| (0.5, 1.0] | 44,463 | 62.6% | 0.40 | 1.29 | 7.4% |
| (1.0, 2.0] | 42,606 | 9.9% | 0.68 | 2.38 | 12.8% |
| (2.0, inf] | 16,397 | 1.0% | 1.69 | 4.04 | 10.4% |
| smallest 10% | 12,197 | 55.7% | 9.54 | 26.16 | 66.1% |

**Pooling and memory in UC**, budget 300,000. Flatness, share: the median iterations, and in brackets how many of 18 are solved.

| Rule | 1, ordinary | 0.1, ordinary | 0.01, ordinary | 0.001, ordinary | 1, 0.003 | 1, 0.0003 | 0.001, 0.003 |
|---|---|---|---|---|---|---|---|
| UC | 184 (18) | 502 (18) | 1,838 (18) | 12,278 (18) | 972 (18) | 19,394 (14) | 136,902 (10) |
| UC pooled 10 | 189 (18) | 398 (18) | 708 (18) | 11,239 (18) | 556 (18) | 5,080 (14) | 211,349 (11) |
| UC pooled 30 | 189 (18) | 410 (18) | 562 (18) | 1,746 (18) | 564 (18) | 5,866 (11) | 62,050 (13) |
| UC pooled 100 | 189 (18) | 410 (18) | 562 (18) | 970 (18) | 1,095 (18) | 2,328 (12) | 23,292 (17) |
| UC pooled 300 | 189 (18) | 410 (18) | 562 (18) | 970 (18) | 2,054 (18) | 4,496 (11) | 12,958 (17) |
| UC 100 | 213 (18) | 461 (18) | 866 (17) | over 300,000 (9) | 436 (18) | 10,474 (11) | over 300,000 (4) |
| UC fitskip | 206 (18) | 518 (18) | 1,832 (18) | 12,589 (18) | 669 (18) | 18,962 (16) | 89,126 (14) |
| UC 100 fitskip | 212 (18) | 531 (18) | 1,059 (18) | 86,604 (14) | 388 (18) | 5,020 (11) | over 300,000 (3) |
| RSHALF | 143 (18) | 387 (18) | 461 (18) | 547 (18) | 33,497 (18) | over 300,000 (0) | 18,836 (18) |

The median ratio to UC in the same game, an unsolved run counting as 900,000.

| Rule | 1, ordinary | 0.1, ordinary | 0.01, ordinary | 0.001, ordinary | 1, 0.003 | 1, 0.0003 | 0.001, 0.003 |
|---|---|---|---|---|---|---|---|
| UC | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| UC pooled 10 | 1.00 | 0.97 | 0.45 | 0.95 | 0.62 | 0.82 | 1.00 |
| UC pooled 30 | 1.00 | 0.94 | 0.29 | 0.24 | 0.84 | 0.75 | 0.68 |
| UC pooled 100 | 1.00 | 0.94 | 0.33 | 0.11 | 0.92 | 0.45 | 0.13 |
| UC pooled 300 | 1.00 | 0.94 | 0.34 | 0.15 | 0.69 | 0.65 | 0.08 |
| UC 100 | 1.09 | 1.00 | 0.61 | 32.37 | 1.00 | 1.00 | 3.70 |
| UC fitskip | 1.12 | 1.00 | 1.00 | 1.16 | 1.06 | 0.97 | 0.89 |
| UC 100 fitskip | 1.12 | 0.97 | 0.60 | 7.09 | 0.92 | 1.00 | 3.18 |
| RSHALF | 0.79 | 1.03 | 0.28 | 0.05 | 30.29 | 46.44 | 0.11 |

The projected point is the best, the mean over the draws.

| Rule | 1, ordinary | 0.1, ordinary | 0.01, ordinary | 0.001, ordinary | 1, 0.003 | 1, 0.0003 | 0.001, 0.003 |
|---|---|---|---|---|---|---|---|
| UC |  | 33% | 20% | 9% | 17% | 11% | 10% |
| UC pooled 10 |  | 88% | 48% | 15% | 11% | 9% | 12% |
| UC pooled 30 |  | 75% | 69% | 38% | 12% | 9% | 32% |
| UC pooled 100 |  | 75% | 64% | 42% | 10% | 8% | 32% |
| UC pooled 300 |  | 75% | 64% | 42% | 9% | 7% | 33% |
| UC 100 |  | 36% | 37% | 16% | 7% | 11% | 17% |
| UC fitskip |  | 54% | 19% | 8% | 10% | 11% | 12% |
| UC 100 fitskip |  | 61% | 38% | 21% | 8% | 12% | 13% |
| RSHALF |  | 100% | 85% | 67% | 5% | 7% | 26% |

**Pooling and memory without the pace**, budget 100,000 (UC and RSHALF beside it). Flatness, share: the median iterations, and in brackets how many of 18 are solved.

| Rule | 1, ordinary | 0.1, ordinary | 0.01, ordinary | 0.001, ordinary | 1, 0.003 | 1, 0.0003 |
|---|---|---|---|---|---|---|
| RSHALF | 143 (18) | 387 (18) | 461 (18) | 547 (18) | 33,497 (18) | over 100,000 (0) |
| UC | 184 (18) | 502 (18) | 1,838 (18) | 12,278 (18) | 972 (18) | 19,394 (14) |
| gain 10 | 175 (18) | 502 (18) | 1,423 (18) | 16,372 (18) | 346 (18) | 1,423 (10) |
| gain 100 | 201 (18) | 461 (18) | 841 (18) | 10,610 (18) | 436 (18) | 1,422 (10) |
| gain 1000 | 201 (18) | 448 (18) | 708 (18) | 3,350 (16) | 474 (18) | 2,512 (10) |
| pooled 10 | 189 (18) | 398 (18) | 796 (18) | 16,318 (18) | 382 (18) | 1,370 (10) |
| pooled 30 | 189 (18) | 410 (18) | 562 (18) | 3,353 (18) | 564 (18) | 1,593 (10) |
| pooled 100 | 189 (18) | 410 (18) | 562 (18) | 970 (18) | 1,095 (18) | 2,328 (10) |
| pooled 1000 | 189 (18) | 410 (18) | 562 (18) | 970 (18) | 4,476 (18) | 11,239 (10) |

The median ratio to UC in the same game, an unsolved run counting as 300,000.

| Rule | 1, ordinary | 0.1, ordinary | 0.01, ordinary | 0.001, ordinary | 1, 0.003 | 1, 0.0003 |
|---|---|---|---|---|---|---|
| RSHALF | 0.79 | 1.03 | 0.28 | 0.05 | 30.29 | 15.48 |
| UC | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| gain 10 | 1.00 | 1.00 | 0.87 | 1.41 | 1.00 | 0.83 |
| gain 100 | 1.06 | 1.00 | 0.60 | 0.89 | 1.00 | 0.82 |
| gain 1000 | 1.06 | 1.00 | 0.38 | 0.34 | 1.03 | 1.00 |
| pooled 10 | 1.00 | 0.92 | 0.55 | 1.33 | 0.67 | 0.62 |
| pooled 30 | 1.00 | 0.92 | 0.29 | 0.28 | 0.87 | 0.60 |
| pooled 100 | 1.00 | 0.92 | 0.33 | 0.11 | 0.92 | 0.83 |
| pooled 1000 | 1.00 | 0.92 | 0.34 | 0.16 | 1.09 | 1.00 |

The projected point is the best, the mean over the draws.

| Rule | 1, ordinary | 0.1, ordinary | 0.01, ordinary | 0.001, ordinary | 1, 0.003 | 1, 0.0003 |
|---|---|---|---|---|---|---|
| RSHALF |  | 100% | 85% | 67% | 5% | 7% |
| UC |  | 33% | 20% | 9% | 17% | 11% |
| gain 10 |  | 37% | 22% | 6% | 11% | 7% |
| gain 100 |  | 36% | 39% | 15% | 10% | 6% |
| gain 1000 |  | 78% | 53% | 32% | 9% | 8% |
| pooled 10 |  | 88% | 43% | 9% | 11% | 7% |
| pooled 30 |  | 75% | 69% | 33% | 14% | 8% |
| pooled 100 |  | 75% | 64% | 43% | 8% | 7% |
| pooled 1000 |  | 75% | 64% | 40% | 6% | 7% |
