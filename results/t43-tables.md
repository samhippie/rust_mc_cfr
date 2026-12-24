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

# Part 2: P100 against UC on ordinary games

Made by the same command (`t43_part2.py` holds the code and the words). UC's runs are topic 42's stored ones. Solved: a level of -11 or less. The plan's lines stand beside the numbers; nothing here is judged.

## P4 and P5

|  | P100 solves | UC solves | Runs | Difference | The line | Against |
|---|---|---|---|---|---|---|
| P4, (a) | 453 | 453 | 596 | +0 (+0.0 points) | 445 or more | 435 or fewer |
| P5, (b) | 205 | 197 | 254 | +8 (+3.1 points) | 192 or more | 185 or fewer |

## Amendment 10

The geometric mean of P100's iterations over UC's on the runs both solve. The line: at most 0.8, with the band below 1, in (a) and in (b).

|  | Geometric mean | 90% band | Faster / same checkpoint / slower |
|---|---|---|---|
| (a) | **1.090** of 435 | 1.048 to 1.131 | 77 / 215 / 143 |
| (b) | **1.010** of 189 | 0.891 to 1.135 | 49 / 65 / 75 |
| control: UC copy 3 / copy 2, (b) | **1.020** of 94 | 0.931 to 1.119 | 18 / 55 / 21 |

## (a): 596 runs, 596 games, 5,000 iterations

|  | Runs | UC solves | P100 solves | Difference | Both | Only P100 | Only UC | Neither | Sign test p |
|---|---|---|---|---|---|---|---|---|---|
| all | 596 | 453 | 453 | +0 | 435 | 18 | 18 | 125 | 1 |
| signal | 198 | 178 | 180 | +2 | 175 | 5 | 3 | 15 | 0.73 |
| duel | 200 | 135 | 131 | -4 | 128 | 3 | 7 | 62 | 0.34 |
| leduc | 198 | 140 | 142 | +2 | 132 | 10 | 8 | 48 | 0.81 |
| smallest quarter, 20 to 577 nodes | 149 | 135 | 137 | +2 | 134 | 3 | 1 | 11 | 0.62 |
| second quarter, 631 to 3,376 nodes | 151 | 135 | 133 | -2 | 132 | 1 | 3 | 15 | 0.62 |
| third quarter, 3,405 to 10,951 nodes | 147 | 95 | 94 | -1 | 88 | 6 | 7 | 46 | 1 |
| largest quarter, 10,996 to 55,891 nodes | 149 | 88 | 89 | +1 | 81 | 8 | 7 | 53 | 1 |

|  | Iterations P100 / UC, geometric mean, runs both solve | 90% band | Faster / same checkpoint / slower | Neither solves | Level P100 - UC, median | Quartiles | Range | Below / above 0 |
|---|---|---|---|---|---|---|---|---|
| all | **1.090** of 435 | 1.048 to 1.131 | 77 / 215 / 143 | 125 | +0.07 | -0.13 to +0.26 | -4.61 to +3.95 | 47 / 78 |
| signal | **1.180** of 175 | 1.126 to 1.240 | 16 / 99 / 60 | 15 | -0.01 | -0.30 to +0.16 | -4.61 to +3.30 | 8 / 7 |
| duel | **0.937** of 128 | 0.863 to 1.018 | 38 / 57 / 33 | 62 | +0.14 | -0.01 to +0.35 | -0.93 to +3.95 | 16 / 46 |
| leduc | **1.135** of 132 | 1.058 to 1.219 | 23 / 59 / 50 | 48 | +0.01 | -0.72 to +0.15 | -4.08 to +1.51 | 23 / 25 |
| smallest quarter, 20 to 577 nodes | **0.964** of 134 | 0.893 to 1.037 | 38 / 58 / 38 | 11 | +0.15 | -0.01 to +0.19 | -0.71 to +0.34 | 3 / 8 |
| second quarter, 631 to 3,376 nodes | **1.038** of 132 | 0.977 to 1.102 | 20 / 81 / 31 | 15 | +0.14 | -0.09 to +0.57 | -0.93 to +2.43 | 6 / 9 |
| third quarter, 3,405 to 10,951 nodes | **1.250** of 88 | 1.146 to 1.368 | 11 / 36 / 41 | 46 | +0.07 | -0.03 to +0.26 | -4.61 to +3.95 | 14 / 32 |
| largest quarter, 10,996 to 55,891 nodes | **1.244** of 81 | 1.148 to 1.354 | 8 / 40 / 33 | 53 | +0.02 | -0.34 to +0.24 | -4.08 to +3.30 | 24 / 29 |

Checkpoints P100 is later than UC, where both solve: -3: 2, -2: 13, -1: 62, +0: 215, +1: 128, +2: 11, +3: 3, +4: 1.

Solved by one rule only: 36.

| Game | Copy | Family | Nodes | UC | P100 | UC solved at | P100 solved at |
|---|---|---|---|---|---|---|---|
| `duel:seed=3012+noise:0.3:5453` | 1 | duel | 61 | -13.00 | -6.09 | 1,778 |  |
| `duel:seed=5810` | 1 | duel | 172 | -7.01 | -13.00 |  | 3,162 |
| `duel:seed=7802+dup:1:0.5:1927` | 1 | duel | 277 | -5.19 | -13.00 |  | 5,000 |
| `duel:seed=6661` | 1 | duel | 361 | -7.87 | -11.58 |  | 562 |
| `duel:seed=6260` | 1 | duel | 1,144 | -13.00 | -5.78 | 5,000 |  |
| `duel:seed=9915` | 1 | duel | 2,700 | -13.00 | -7.43 | 5,000 |  |
| `duel:seed=4367` | 1 | duel | 2,828 | -13.00 | -10.70 | 5,000 |  |
| `duel:seed=7953` | 1 | duel | 7,853 | -11.62 | -7.62 | 5,000 |  |
| `duel:seed=6013` | 1 | duel | 28,067 | -13.00 | -9.35 | 3,162 |  |
| `duel:seed=1864+mistake:30:0.25:4040` | 1 | duel | 30,233 | -12.42 | -9.67 | 5,000 |  |
| `leduc:cap=1+noise:0.03:7208` | 1 | leduc | 3,511 | -13.00 | -9.97 | 3,162 |  |
| `leduc:cap=1+dup:1:0.25:3640` | 1 | leduc | 6,041 | -12.40 | -9.95 | 5,000 |  |
| `leduc:cap=1+noise:0.3:6474+reveal:0.3` | 1 | leduc | 7,023 | -6.76 | -13.00 |  | 5,000 |
| `leduc:cap=1+dup:1:0.5:5086` | 1 | leduc | 8,553 | -11.70 | -6.03 | 5,000 |  |
| `leduc+noise:0.1:8071` | 1 | leduc | 9,451 | -7.51 | -13.00 |  | 5,000 |
| `leduc+skew:1:3914` | 1 | leduc | 9,451 | -6.75 | -11.19 |  | 5,000 |
| `leduc+skew:2:4425` | 1 | leduc | 9,451 | -6.07 | -13.00 |  | 5,000 |
| `leduc:bets=1-3+noise:0.3:6865` | 1 | leduc | 9,451 | -13.00 | -9.47 | 5,000 |  |
| `leduc:table=6395+noise:0.03:1333` | 1 | leduc | 9,451 | -12.48 | -6.76 | 5,000 |  |
| `leduc:ranks=4:cap=1+noise:0.1:1855+noise:0.3:6105` | 1 | leduc | 9,577 | -7.34 | -13.00 |  | 5,000 |
| `leduc:ranks=4:cap=1+skew:1:2880` | 1 | leduc | 9,577 | -7.09 | -12.19 |  | 3,162 |
| `leduc:bets=2-2+mistake:15:0.5:8216` | 1 | leduc | 11,231 | -6.41 | -13.00 |  | 5,000 |
| `leduc+mistake:15:0.5:2294` | 1 | leduc | 11,575 | -9.76 | -11.45 |  | 5,000 |
| `leduc:suits=3:cap=1+mistake:15:0.5:2016` | 1 | leduc | 17,140 | -13.00 | -6.21 | 5,000 |  |
| `leduc+skew:0.5:8881+reveal:0.3` | 1 | leduc | 18,903 | -6.46 | -13.00 |  | 3,162 |
| `leduc:table=5023+reveal:0.3` | 1 | leduc | 18,903 | -13.00 | -8.07 | 5,000 |  |
| `leduc:bets=2-2+dup:1:0.25:6913+mistake:15:1:6058` | 1 | leduc | 19,821 | -6.33 | -12.60 |  | 5,000 |
| `leduc+dup:2:0.25:6895` | 1 | leduc | 19,911 | -13.00 | -7.23 | 3,162 |  |
| `signal:seed=2915` | 1 | signal | 1,801 | -6.32 | -13.00 |  | 5,000 |
| `signal:seed=6675` | 1 | signal | 3,781 | -13.00 | -6.23 | 5,000 |  |
| `signal:seed=2336` | 1 | signal | 38,881 | -13.00 | -10.17 | 3,162 |  |
| `signal:seed=6972+noise:0.1:3609` | 1 | signal | 38,881 | -6.14 | -13.00 |  | 5,000 |
| `signal:seed=3666` | 1 | signal | 50,569 | -7.68 | -11.96 |  | 5,000 |
| `signal:seed=3333` | 1 | signal | 55,351 | -7.65 | -11.51 |  | 5,000 |
| `signal:seed=4894` | 1 | signal | 55,351 | -10.00 | -12.17 |  | 5,000 |
| `signal:seed=8335` | 1 | signal | 55,351 | -11.77 | -10.03 | 5,000 |  |

## (b): 254 runs, 127 games, 50,000 iterations

|  | Runs | UC solves | P100 solves | Difference | Both | Only P100 | Only UC | Neither | Sign test p |
|---|---|---|---|---|---|---|---|---|---|
| all | 254 | 197 | 205 | +8 | 189 | 16 | 8 | 41 | 0.15 |
| signal | 78 | 69 | 73 | +4 | 69 | 4 | 0 | 5 | 0.12 |
| duel | 90 | 48 | 51 | +3 | 43 | 8 | 5 | 34 | 0.58 |
| leduc | 86 | 80 | 81 | +1 | 77 | 4 | 3 | 2 | 1 |
| smallest quarter, 41 to 3,725 nodes | 64 | 51 | 50 | -1 | 47 | 3 | 4 | 10 | 1 |
| second quarter, 3,781 to 9,577 nodes | 70 | 48 | 53 | +5 | 47 | 6 | 1 | 16 | 0.12 |
| third quarter, 9,745 to 18,903 nodes | 56 | 42 | 45 | +3 | 40 | 5 | 2 | 9 | 0.45 |
| largest quarter, 19,155 to 55,351 nodes | 64 | 56 | 57 | +1 | 55 | 2 | 1 | 6 | 1 |

|  | Iterations P100 / UC, geometric mean, runs both solve | 90% band | Faster / same checkpoint / slower | Neither solves | Level P100 - UC, median | Quartiles | Range | Below / above 0 |
|---|---|---|---|---|---|---|---|---|
| all | **1.010** of 189 | 0.891 to 1.135 | 49 / 65 / 75 | 41 | -0.10 | -0.40 to +0.35 | -2.71 to +2.57 | 24 / 17 |
| signal | **1.048** of 69 | 0.877 to 1.240 | 15 / 27 / 27 | 5 | -0.14 | -0.32 to +0.02 | -0.53 to +2.57 | 3 / 2 |
| duel | **0.955** of 43 | 0.655 to 1.339 | 13 / 11 / 19 | 34 | -0.03 | -0.39 to +0.35 | -2.71 to +1.96 | 19 / 15 |
| leduc | **1.009** of 77 | 0.856 to 1.175 | 21 / 27 / 29 | 2 | -0.65 | -0.86 to -0.44 | -1.07 to -0.23 | 2 / 0 |
| smallest quarter, 41 to 3,725 nodes | **1.063** of 47 | 0.746 to 1.474 | 13 / 10 / 24 | 10 | +0.15 | -0.24 to +0.32 | -0.86 to +0.80 | 4 / 6 |
| second quarter, 3,781 to 9,577 nodes | **0.938** of 47 | 0.734 to 1.173 | 14 / 15 / 18 | 16 | -0.12 | -0.54 to +0.03 | -2.71 to +1.96 | 11 / 5 |
| third quarter, 9,745 to 18,903 nodes | **0.941** of 40 | 0.760 to 1.157 | 14 / 11 / 15 | 9 | -0.23 | -0.53 to -0.03 | -1.70 to +0.39 | 7 / 2 |
| largest quarter, 19,155 to 55,351 nodes | **1.085** of 55 | 0.931 to 1.256 | 8 / 29 / 18 | 6 | +0.99 | -0.15 to +1.61 | -1.85 to +2.57 | 2 / 4 |

Checkpoints P100 is later than UC, where both solve: -7: 3, -5: 3, -4: 2, -3: 9, -2: 11, -1: 21, +0: 65, +1: 44, +2: 26, +3: 4, +7: 1.

Solved by one rule only: 24.

| Game | Copy | Family | Nodes | UC | P100 | UC solved at | P100 solved at |
|---|---|---|---|---|---|---|---|
| `duel:seed=1689` | 2 | duel | 361 | -8.82 | -13.00 |  | 50,000 |
| `duel:seed=1689` | 3 | duel | 361 | -8.89 | -13.00 |  | 50,000 |
| `duel:seed=6880+dup:1:0.5:3837` | 3 | duel | 440 | -13.00 | -8.66 | 50,000 |  |
| `duel:seed=8230+mistake:100:0.5:5641` | 2 | duel | 1,019 | -10.12 | -13.00 |  | 50,000 |
| `duel:seed=2377` | 2 | duel | 3,725 | -13.00 | -6.75 | 31,623 |  |
| `duel:seed=2377` | 3 | duel | 3,725 | -13.00 | -6.75 | 31,623 |  |
| `duel:seed=7969` | 3 | duel | 4,373 | -7.99 | -13.00 |  | 50,000 |
| `duel:seed=7570` | 2 | duel | 5,140 | -10.31 | -13.00 |  | 31,623 |
| `duel:seed=7570` | 3 | duel | 5,140 | -10.88 | -13.00 |  | 31,623 |
| `duel:seed=4201` | 3 | duel | 8,380 | -13.00 | -7.35 | 31,623 |  |
| `duel:seed=4451` | 3 | duel | 11,309 | -8.20 | -13.00 |  | 31,623 |
| `duel:seed=9347` | 3 | duel | 11,309 | -8.56 | -11.64 |  | 50,000 |
| `duel:seed=1690` | 2 | duel | 24,098 | -11.02 | -6.68 | 50,000 |  |
| `leduc:cap=1+skew:2:1930` | 3 | leduc | 3,511 | -13.00 | -8.45 | 1,778 |  |
| `leduc:cap=1+mistake:15:1:1876` | 2 | leduc | 5,071 | -7.50 | -11.40 |  | 20,000 |
| `leduc:cap=1+mistake:15:1:1876` | 3 | leduc | 5,071 | -7.23 | -13.00 |  | 17,783 |
| `leduc:cap=1+dup:2:0.5:2945+noise:0.3:8116` | 2 | leduc | 10,951 | -13.00 | -8.19 | 50,000 |  |
| `leduc:cap=1+dup:2:0.5:2945+noise:0.3:8116` | 3 | leduc | 10,951 | -11.32 | -9.04 | 50,000 |  |
| `leduc:bets=2-2+mistake:15:0.5:8216` | 3 | leduc | 11,231 | -8.86 | -13.00 |  | 5,000 |
| `leduc:suits=3:cap=1+mistake:30:1:3602` | 2 | leduc | 20,593 | -8.41 | -13.00 |  | 10,000 |
| `signal:seed=8029+noise:0.3:5552` | 3 | signal | 9,451 | -8.30 | -11.74 |  | 5,623 |
| `signal:seed=7858` | 2 | signal | 9,745 | -9.14 | -12.50 |  | 5,623 |
| `signal:seed=7858` | 3 | signal | 9,745 | -9.32 | -12.40 |  | 5,623 |
| `signal:seed=8232` | 3 | signal | 38,881 | -8.04 | -13.00 |  | 31,623 |

By game in (b): P100 solves more of the two copies in 12 games, fewer in 6, sign test 0.24.

## The control: UC's copy 3 against its copy 2 in (b)

|  | Runs | copy 2 solves | copy 3 solves | Difference | Both | Only copy 3 | Only copy 2 | Neither | Sign test p |
|---|---|---|---|---|---|---|---|---|---|
| all | 127 | 99 | 98 | -1 | 94 | 4 | 5 | 24 | 1 |
| signal | 39 | 35 | 34 | -1 | 33 | 1 | 2 | 3 | 1 |
| duel | 45 | 24 | 24 | +0 | 22 | 2 | 2 | 19 | 1 |
| leduc | 43 | 40 | 40 | +0 | 39 | 1 | 1 | 2 | 1 |
| smallest quarter, 41 to 3,725 nodes | 32 | 25 | 26 | +1 | 25 | 1 | 0 | 6 | 1 |
| second quarter, 3,781 to 9,577 nodes | 35 | 24 | 24 | +0 | 23 | 1 | 1 | 10 | 1 |
| third quarter, 9,745 to 18,903 nodes | 28 | 22 | 20 | -2 | 20 | 0 | 2 | 6 | 0.5 |
| largest quarter, 19,155 to 55,351 nodes | 32 | 28 | 28 | +0 | 26 | 2 | 2 | 2 | 1 |

|  | Iterations copy 3 / copy 2, geometric mean, runs both solve | 90% band | Faster / same checkpoint / slower | Neither solves | Level copy 3 - copy 2, median | Quartiles | Range | Below / above 0 |
|---|---|---|---|---|---|---|---|---|
| all | **1.020** of 94 | 0.931 to 1.119 | 18 / 55 / 21 | 24 | -0.08 | -0.38 to +0.12 | -1.52 to +2.29 | 15 / 9 |
| signal | **0.990** of 33 | 0.860 to 1.126 | 6 / 21 / 6 | 3 | +0.16 | -0.01 to +0.25 | -0.17 to +0.35 | 1 / 2 |
| duel | **0.949** of 22 | 0.817 to 1.090 | 5 / 13 / 4 | 19 | -0.08 | -0.41 to +0.04 | -0.69 to +2.29 | 13 / 6 |
| leduc | **1.090** of 39 | 0.916 to 1.297 | 7 / 21 / 11 | 2 | -0.63 | -1.08 to -0.18 | -1.52 to +0.26 | 1 / 1 |
| smallest quarter, 41 to 3,725 nodes | **1.077** of 25 | 0.935 to 1.259 | 2 / 18 / 5 | 6 | -0.21 | -0.49 to -0.07 | -0.69 to +0.41 | 5 / 1 |
| second quarter, 3,781 to 9,577 nodes | **0.970** of 23 | 0.741 to 1.266 | 7 / 10 / 6 | 10 | +0.01 | -0.20 to +0.24 | -0.57 to +2.29 | 5 / 5 |
| third quarter, 9,745 to 18,903 nodes | **1.024** of 20 | 0.837 to 1.246 | 6 / 8 / 6 | 6 | -0.11 | -0.20 to +0.02 | -1.52 to +0.35 | 4 / 2 |
| largest quarter, 19,155 to 55,351 nodes | **1.009** of 26 | 0.911 to 1.113 | 3 / 19 / 4 | 2 | -0.20 | -0.35 to -0.04 | -0.50 to +0.11 | 1 / 1 |

## The projected point on 60 of the games

Copy 1, 5,000 iterations, ended when solved. Best: the part of the checks from iteration 100 with a projected point where that point is better than the average and the last iterate; the mean over the games that have such a check (amendment 4), 5% to 95% of 10,000 resamplings of the games.

| Family | Rule | Projected point best | 90% band | Games with a check | Checks a game, median | Checks in all | Best, over all checks together | Solved |
|---|---|---|---|---|---|---|---|---|
| all | UC | 25.0% | 18.8% to 31.7% | 38 of 60 | 10 | 1,065 | 20.2% | 46 |
| all | P100 | 32.1% | 24.7% to 40.0% | 42 of 60 | 8 | 1,166 | 26.9% | 47 |
| all | RSHALF | 28.8% | 22.3% to 35.9% | 40 of 60 | 15 | 1,016 | 27.8% | 38 |
| signal | UC | 45.8% | 27.2% to 65.5% | 9 of 18 | 0 | 186 | 29.6% | 18 |
| signal | P100 | 36.1% | 18.2% to 55.6% | 12 of 18 | 2 | 226 | 32.7% | 18 |
| signal | RSHALF | 38.8% | 24.5% to 53.5% | 10 of 18 | 2 | 185 | 37.8% | 17 |
| duel | UC | 15.6% | 10.0% to 21.6% | 10 of 19 | 19 | 324 | 17.9% | 13 |
| duel | P100 | 30.2% | 19.5% to 42.3% | 11 of 19 | 8 | 257 | 28.0% | 13 |
| duel | RSHALF | 36.8% | 22.8% to 52.7% | 11 of 19 | 7 | 234 | 33.8% | 12 |
| leduc | UC | 20.0% | 14.3% to 25.8% | 19 of 23 | 26 | 555 | 18.4% | 15 |
| leduc | P100 | 30.6% | 20.9% to 41.5% | 19 of 23 | 32 | 683 | 24.6% | 16 |
| leduc | RSHALF | 19.0% | 12.8% to 25.9% | 19 of 23 | 21 | 597 | 22.3% | 9 |

In the 36 games where all three have such a check: UC 26.3%, P100 30.1%, RSHALF 27.7%. P100's part is above UC's in 23, equal in 1 and below in 12.

## Cost

Processor seconds a run, over the runs that neither rule ended early: the full number of iterations in both. UC's stored runs were made on another day beside another load. The clock ticks in 0.016 s; runs under one tick are left out.

|  | Runs | UC, median | P100, median | P100 / UC, geometric mean | P100 / UC, sums |
|---|---|---|---|---|---|
| the log's games, both timed today | 12 | 0.57 | 0.55 | 0.992 | 1.002 |
| (a), UC timed in topic 42 | 141 | 0.94 | 0.66 | 0.718 | 0.734 |
| (b), UC timed in topic 42 | 49 | 6.02 | 4.22 | 0.717 | 0.695 |

Part 2 took 0.30 core-hours in lab runs, the check included.
