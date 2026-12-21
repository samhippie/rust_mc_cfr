# Topic 01 follow-ups 1, 2 and 5

Written by `analysis/f01_profiles.py` from `experiments/f01_profiles.py`'s results: the 136 LP-solvable mixed games, two rounding copies (copy 1: payoffs shifted by 0.0371 x range). All profiles computed in Python from `lab export` trees; NashConv in double precision.

## Follow-up 1: supports at profiles without the uniform tail

12821 actions per copy at the infosets the interior equilibrium reaches, in 136 games. An equilibrium plays an action when its probability is above 1e-06. The guess: the actions the profile plays with probability above 1e-3 (t01's §2, P3's literal reading). Missed: in the equilibrium's support, not in the guess. Extra: in the guess, not in the support. The band: the equilibrium's gap under 0.001 of the payoff range (a missed action has gap 0 at the equilibrium, so it is in the band by construction). Copies: 0 the game as exported; 1, 2, 3 every payoff shifted by 0.0371, -0.2917 and 0.618 x range (copies 2 and 3 for this follow-up only).

A behaviour strategy read off a realisation plan is a uniform fill-in at infosets the player's own plan doesn't reach. A plain average reaches every infoset the equilibrium does, but a last iterate (and, rarely, a t^5 average) can leave some unreached, so the main table counts a profile's guess only at infosets its total reach is above 1e-9; the second table counts every infoset, fill-ins included, as t01's §2 did.

**Against the interior equilibrium (star_int), at infosets the profile reaches**

| Profile | Copy | Actions the profile doesn't reach (star_int plays) | Misclassified | Missed | Extra | Misclassified in band | Extra in band | Extra under 1e-6 |
|---|---|---|---|---|---|---|---|---|
| CFR average, 100 (t01's) | 0 | 0 (0) | 3839 | 16 | 3823 | 2.8% | 2.5% | 1.6% |
| CFR average, 100 (t01's) | 1 | 0 (0) | 3778 | 14 | 3764 | 3.8% | 3.5% | 2.7% |
| CFR average, 100 (t01's) | 2 | 0 (0) | 3824 | 16 | 3808 | 4.4% | 4.0% | 3.3% |
| CFR average, 100 (t01's) | 3 | 0 (0) | 3902 | 14 | 3888 | 3.7% | 3.4% | 2.7% |
| CFR+ average (weights t), 100 | 0 | 0 (0) | 1613 | 183 | 1430 | 12.9% | 5.9% | 4.0% |
| CFR+ average (weights t), 100 | 1 | 0 (0) | 1606 | 186 | 1420 | 14.9% | 8.0% | 6.1% |
| CFR+ average (weights t), 100 | 2 | 0 (0) | 1604 | 182 | 1422 | 15.7% | 9.2% | 7.2% |
| CFR+ average (weights t), 100 | 3 | 0 (0) | 1660 | 184 | 1476 | 14.4% | 7.6% | 5.8% |
| CFR+ last iterate, 100 | 0 | 396 (242) | 564 | 457 | 107 | 55.1% | 24.3% | 15.0% |
| CFR+ last iterate, 100 | 1 | 393 (246) | 565 | 459 | 106 | 56.1% | 23.6% | 15.1% |
| CFR+ last iterate, 100 | 2 | 412 (261) | 574 | 467 | 107 | 56.6% | 26.2% | 17.8% |
| CFR+ last iterate, 100 | 3 | 439 (272) | 564 | 465 | 99 | 56.9% | 26.3% | 18.2% |
| `pdcfr+` last iterate, 100 | 0 | 473 (301) | 661 | 534 | 127 | 58.2% | 19.7% | 12.6% |
| `pdcfr+` last iterate, 100 | 1 | 464 (301) | 652 | 519 | 133 | 58.9% | 22.6% | 16.5% |
| `pdcfr+` last iterate, 100 | 2 | 472 (305) | 656 | 527 | 129 | 59.3% | 24.8% | 19.4% |
| `pdcfr+` last iterate, 100 | 3 | 509 (327) | 665 | 535 | 130 | 58.0% | 20.0% | 14.6% |
| `pdcfr+` average (weights t^5), 100 | 0 | 26 (16) | 749 | 387 | 362 | 38.2% | 13.5% | 7.7% |
| `pdcfr+` average (weights t^5), 100 | 1 | 15 (10) | 737 | 370 | 367 | 39.1% | 17.4% | 13.1% |
| `pdcfr+` average (weights t^5), 100 | 2 | 15 (10) | 745 | 377 | 368 | 38.9% | 18.5% | 12.8% |
| `pdcfr+` average (weights t^5), 100 | 3 | 15 (10) | 751 | 382 | 369 | 38.9% | 17.9% | 12.2% |
| CFR average, 1,000 | 0 | 0 (0) | 2047 | 193 | 1854 | 11.3% | 4.4% | 2.9% |
| CFR average, 1,000 | 1 | 0 (0) | 2013 | 185 | 1828 | 12.6% | 6.1% | 4.6% |
| CFR average, 1,000 | 2 | 0 (0) | 2035 | 194 | 1841 | 14.1% | 7.6% | 6.0% |
| CFR average, 1,000 | 3 | 0 (0) | 2077 | 196 | 1881 | 13.0% | 6.3% | 4.8% |

**The same at every infoset star_int reaches (fill-ins counted, t01's §2 reading)**

| Profile | Copy | Actions the profile doesn't reach (star_int plays) | Misclassified | Missed | Extra | Misclassified in band | Extra in band | Extra under 1e-6 |
|---|---|---|---|---|---|---|---|---|
| CFR average, 100 (t01's) | 0 | 0 (0) | 3839 | 16 | 3823 | 2.8% | 2.5% | 1.6% |
| CFR average, 100 (t01's) | 1 | 0 (0) | 3778 | 14 | 3764 | 3.8% | 3.5% | 2.7% |
| CFR average, 100 (t01's) | 2 | 0 (0) | 3824 | 16 | 3808 | 4.4% | 4.0% | 3.3% |
| CFR average, 100 (t01's) | 3 | 0 (0) | 3902 | 14 | 3888 | 3.7% | 3.4% | 2.7% |
| CFR+ average (weights t), 100 | 0 | 0 (0) | 1613 | 183 | 1430 | 12.9% | 5.9% | 4.0% |
| CFR+ average (weights t), 100 | 1 | 0 (0) | 1606 | 186 | 1420 | 14.9% | 8.0% | 6.1% |
| CFR+ average (weights t), 100 | 2 | 0 (0) | 1604 | 182 | 1422 | 15.7% | 9.2% | 7.2% |
| CFR+ average (weights t), 100 | 3 | 0 (0) | 1660 | 184 | 1476 | 14.4% | 7.6% | 5.8% |
| CFR+ last iterate, 100 | 0 | 0 (0) | 718 | 457 | 261 | 43.5% | 10.3% | 6.5% |
| CFR+ last iterate, 100 | 1 | 0 (0) | 712 | 459 | 253 | 45.6% | 13.0% | 9.1% |
| CFR+ last iterate, 100 | 2 | 0 (0) | 725 | 467 | 258 | 45.7% | 13.2% | 9.7% |
| CFR+ last iterate, 100 | 3 | 0 (0) | 726 | 466 | 260 | 45.2% | 12.3% | 9.2% |
| `pdcfr+` last iterate, 100 | 0 | 0 (0) | 833 | 534 | 299 | 46.5% | 9.0% | 6.0% |
| `pdcfr+` last iterate, 100 | 1 | 0 (0) | 813 | 519 | 294 | 47.7% | 11.6% | 8.8% |
| `pdcfr+` last iterate, 100 | 2 | 0 (0) | 822 | 527 | 295 | 47.9% | 12.5% | 9.8% |
| `pdcfr+` last iterate, 100 | 3 | 0 (0) | 847 | 536 | 311 | 46.2% | 9.6% | 7.4% |
| `pdcfr+` average (weights t^5), 100 | 0 | 0 (0) | 755 | 387 | 368 | 37.9% | 13.3% | 7.6% |
| `pdcfr+` average (weights t^5), 100 | 1 | 0 (0) | 738 | 370 | 368 | 39.0% | 17.4% | 13.0% |
| `pdcfr+` average (weights t^5), 100 | 2 | 0 (0) | 746 | 377 | 369 | 38.9% | 18.4% | 12.7% |
| `pdcfr+` average (weights t^5), 100 | 3 | 0 (0) | 752 | 382 | 370 | 38.8% | 17.8% | 12.2% |
| CFR average, 1,000 | 0 | 0 (0) | 2047 | 193 | 1854 | 11.3% | 4.4% | 2.9% |
| CFR average, 1,000 | 1 | 0 (0) | 2013 | 185 | 1828 | 12.6% | 6.1% | 4.6% |
| CFR average, 1,000 | 2 | 0 (0) | 2035 | 194 | 1841 | 14.1% | 7.6% | 6.0% |
| CFR average, 1,000 | 3 | 0 (0) | 2077 | 196 | 1881 | 13.0% | 6.3% | 4.8% |

**Extra actions in the band, over the copies** (at infosets the profile reaches)

| Profile | copy 0 | copy 1 | copy 2 | copy 3 | Lowest | Highest | Extra actions, all copies |
|---|---|---|---|---|---|---|---|
| CFR average, 100 (t01's) | 2.5% | 3.5% | 4.0% | 3.4% | 2.5% | 4.0% | 15283 (3.4% in band) |
| CFR+ average (weights t), 100 | 5.9% | 8.0% | 9.2% | 7.6% | 5.9% | 9.2% | 5748 (7.7% in band) |
| CFR+ last iterate, 100 | 24.3% | 23.6% | 26.2% | 26.3% | 23.6% | 26.3% | 419 (25.1% in band) |
| `pdcfr+` last iterate, 100 | 19.7% | 22.6% | 24.8% | 20.0% | 19.7% | 24.8% | 519 (21.8% in band) |
| `pdcfr+` average (weights t^5), 100 | 13.5% | 17.4% | 18.5% | 17.9% | 13.5% | 18.5% | 1466 (16.8% in band) |
| CFR average, 1,000 | 4.4% | 6.1% | 7.6% | 6.3% | 4.4% | 7.6% | 7404 (6.1% in band) |

**Against the LP vertex (star) instead** (copy 0, at infosets the profile reaches; the vertex leaves out actions other equilibria play, so its extra actions include ties)

| Profile | Missed | Extra | Extra in band | Extra under 1e-6 |
|---|---|---|---|---|
| CFR average, 100 (t01's) | 11 | 4247 | 15.1% | 14.0% |
| CFR+ average (weights t), 100 | 238 | 1914 | 28.1% | 25.7% |
| CFR+ last iterate, 100 | 451 | 582 | 64.1% | 59.1% |
| `pdcfr+` last iterate, 100 | 520 | 580 | 60.0% | 55.3% |
| `pdcfr+` average (weights t^5), 100 | 452 | 860 | 47.4% | 43.1% |
| CFR average, 1,000 | 173 | 2263 | 23.5% | 21.7% |

**The interior equilibrium's gap at the extra actions** (share of each profile's extra actions in each band; copy 0, infosets the profile reaches)

| Profile | Extra | < 1e-6 | 1e-6 to 1e-3 | 1e-3 to 1e-2 | 1e-2 to 0.1 | ≥ 0.1 |
|---|---|---|---|---|---|---|
| CFR average, 100 (t01's) | 3823 | 2% | 1% | 7% | 41% | 50% |
| CFR+ average (weights t), 100 | 1430 | 4% | 2% | 14% | 53% | 27% |
| CFR+ last iterate, 100 | 107 | 15% | 9% | 36% | 36% | 5% |
| `pdcfr+` last iterate, 100 | 127 | 13% | 7% | 36% | 36% | 8% |
| `pdcfr+` average (weights t^5), 100 | 362 | 8% | 6% | 27% | 47% | 13% |
| CFR average, 1,000 | 1854 | 3% | 2% | 11% | 50% | 34% |

**Where the extra actions are** (copy 0, infosets the profile reaches): the counterfactual reach W of their infoset at star_int (chance's and the opponent's), the reach-weighted gap W x gap (the scale of the regret an iteration adds against the action), and the probability the profile gives them

| Profile | Extra | W < 1e-3 | 1e-3 to 1e-2 | 1e-2 to 0.1 | W ≥ 0.1 | W x gap < 1e-3 | Median probability | Above 0.1 |
|---|---|---|---|---|---|---|---|---|
| CFR average, 100 (t01's) | 3823 | 2% | 15% | 56% | 27% | 27% | 0.009 | 13% |
| CFR+ average (weights t), 100 | 1430 | 1% | 15% | 59% | 25% | 42% | 0.005 | 11% |
| CFR+ last iterate, 100 | 107 | 2% | 13% | 44% | 41% | 70% | 0.096 | 49% |
| `pdcfr+` last iterate, 100 | 127 | 0% | 22% | 38% | 40% | 72% | 0.090 | 46% |
| `pdcfr+` average (weights t^5), 100 | 362 | 1% | 21% | 48% | 30% | 70% | 0.015 | 22% |
| CFR average, 1,000 | 1854 | 1% | 16% | 57% | 25% | 38% | 0.004 | 8% |

**The guess at 1e-2** (copy 0; star_int; infosets the profile reaches)

| Profile | Missed | Extra | Extra in band |
|---|---|---|---|
| CFR average, 100 (t01's) | 296 | 1785 | 4.3% |
| CFR+ average (weights t), 100 | 319 | 527 | 8.5% |
| CFR+ last iterate, 100 | 499 | 97 | 26.8% |
| `pdcfr+` last iterate, 100 | 548 | 112 | 20.5% |
| `pdcfr+` average (weights t^5), 100 | 471 | 210 | 13.8% |
| CFR average, 1,000 | 379 | 599 | 8.5% |

## Follow-up 2: the gap_near threshold against iterations

gap_near at threshold τ: the share of gaps (every action but one best one, at infosets the profile reaches above 1e-9, over the payoff range) below τ. Spearman over the 136 games between plain CFR's average after N iterations and the interior equilibrium (star_int), at the same τ. The prediction: ≥ 0.7 wherever τ is at least the profile's median NashConv over the range (cells marked **bold**), ≤ 0.5 where τ is 10 times below it or more (cells marked _italic_).

**Copy 0**

| τ | cfr10 | cfr30 | cfr100 | cfr300 | cfr1000 | cfr3000 | cfr10000 |
|---|---|---|---|---|---|---|---|
| median NashConv | 3.3e-02 | 1.1e-02 | 3.6e-03 | 1.2e-03 | 4.2e-04 | 1.6e-04 | 5.3e-05 |
| 1e-01 | **+0.78** | **+0.86** | **+0.90** | **+0.91** | **+0.90** | **+0.90** | **+0.91** |
| 3.2e-02 | +0.59 | **+0.72** | **+0.81** | **+0.85** | **+0.85** | **+0.86** | **+0.87** |
| 1e-02 | +0.51 | +0.69 | **+0.80** | **+0.87** | **+0.89** | **+0.90** | **+0.90** |
| 3.2e-03 | _+0.24_ | +0.48 | +0.63 | **+0.80** | **+0.86** | **+0.88** | **+0.90** |
| 1e-03 | _+0.14_ | _+0.23_ | +0.39 | +0.63 | **+0.74** | **+0.85** | **+0.89** |
| 3.2e-04 | _+0.15_ | _+0.17_ | _+0.26_ | +0.38 | +0.49 | **+0.64** | **+0.81** |
| 1e-04 | _+0.21_ | _+0.18_ | _+0.22_ | _+0.26_ | +0.25 | +0.41 | **+0.61** |
| 3.2e-05 | _+0.14_ | _+0.17_ | _+0.27_ | _+0.22_ | _+0.05_ | +0.24 | +0.32 |
| 1e-05 | _+0.13_ | _+0.16_ | _+0.16_ | _+0.25_ | _+0.02_ | _+0.07_ | +0.10 |
| 3.2e-06 | _+0.11_ | _+0.20_ | _+0.12_ | _+0.22_ | _+0.11_ | _+0.02_ | _+0.00_ |
| 1e-06 | _+0.11_ | _+0.14_ | _+0.10_ | _+0.17_ | _+0.12_ | _+0.09_ | _+0.09_ |

**Copy 1**

| τ | cfr10 | cfr30 | cfr100 | cfr300 | cfr1000 | cfr3000 | cfr10000 |
|---|---|---|---|---|---|---|---|
| median NashConv | 3.3e-02 | 1.1e-02 | 3.6e-03 | 1.2e-03 | 4.3e-04 | 1.6e-04 | 5.5e-05 |
| 1e-01 | **+0.78** | **+0.86** | **+0.89** | **+0.90** | **+0.90** | **+0.91** | **+0.92** |
| 3.2e-02 | +0.58 | **+0.71** | **+0.80** | **+0.83** | **+0.83** | **+0.85** | **+0.86** |
| 1e-02 | +0.49 | +0.66 | **+0.79** | **+0.86** | **+0.88** | **+0.90** | **+0.91** |
| 3.2e-03 | _+0.25_ | +0.47 | +0.61 | **+0.80** | **+0.86** | **+0.90** | **+0.92** |
| 1e-03 | _+0.15_ | _+0.22_ | +0.38 | +0.62 | **+0.74** | **+0.86** | **+0.91** |
| 3.2e-04 | _+0.17_ | _+0.18_ | _+0.26_ | +0.37 | +0.50 | **+0.60** | **+0.78** |
| 1e-04 | _+0.22_ | _+0.18_ | _+0.25_ | _+0.25_ | +0.27 | +0.32 | **+0.54** |
| 3.2e-05 | _+0.15_ | _+0.16_ | _+0.28_ | _+0.18_ | _+0.11_ | +0.19 | +0.32 |
| 1e-05 | _+0.14_ | _+0.16_ | _+0.16_ | _+0.26_ | _+0.07_ | _+0.07_ | +0.18 |
| 3.2e-06 | _+0.11_ | _+0.21_ | _+0.11_ | _+0.22_ | _+0.12_ | _+0.08_ | _-0.01_ |
| 1e-06 | _+0.11_ | _+0.15_ | _+0.10_ | _+0.17_ | _+0.12_ | _+0.20_ | _-0.05_ |

**The prediction cell by cell** (thresholds 1e-1 to 1e-5, as the follow-up set them; and 1e-1 to 1e-6 with the half decades)

| Copy | Thresholds | Cells with τ ≥ median NashConv | ... of them ≥ 0.7 | Lowest | Cells with τ ≤ median / 10 | ... of them ≤ 0.5 | Highest |
|---|---|---|---|---|---|---|---|
| 0 | decades 1e-1 to 1e-5 | 16 | 15 | +0.61 | 12 | 12 | +0.26 |
| 0 | all, 1e-1 to 1e-6 | 28 | 26 | +0.61 | 35 | 35 | +0.27 |
| 1 | decades 1e-1 to 1e-5 | 16 | 15 | +0.54 | 12 | 12 | +0.26 |
| 1 | all, 1e-1 to 1e-6 | 28 | 26 | +0.54 | 35 | 35 | +0.28 |

**The cells by τ over the profile's median NashConv** (all 77 cells per copy: Spearman's lowest, median and highest)

| τ / median NashConv | Copy 0: cells | lowest | median | highest | Copy 1: lowest | median | highest |
|---|---|---|---|---|---|---|---|
| 0 to 0.1 | 35 | +0.00 | +0.15 | +0.27 | -0.05 | +0.16 | +0.28 |
| 0.1 to 0.3 | 6 | +0.10 | +0.31 | +0.48 | +0.18 | +0.32 | +0.47 |
| 0.3 to 1 | 8 | +0.32 | +0.55 | +0.69 | +0.32 | +0.54 | +0.66 |
| 1 to 2 | 2 | +0.61 | +0.62 | +0.64 | +0.54 | +0.57 | +0.60 |
| 2 to 3 | 4 | +0.72 | +0.77 | +0.80 | +0.71 | +0.77 | +0.80 |
| 3 to 10 | 7 | +0.78 | +0.85 | +0.87 | +0.78 | +0.86 | +0.86 |
| 10 to inf | 15 | +0.85 | +0.90 | +0.91 | +0.83 | +0.90 | +0.92 |

**Per game: the error against the threshold over the game's own NashConv** (copy 0; all seven CFR averages pooled; |gap_near at the profile − at star_int|, and how often the profile's gap_near is within 0.05 of star_int's)

| τ / NashConv | Cells | Median error | 90th percentile | Within 0.05 |
|---|---|---|---|---|
| 0 to 0.01 | 2543 | 0.354 | 0.500 | 1% |
| 0.01 to 0.1 | 1854 | 0.357 | 0.500 | 1% |
| 0.1 to 0.3 | 906 | 0.333 | 0.500 | 1% |
| 0.3 to 1 | 998 | 0.272 | 0.500 | 5% |
| 1 to 3 | 903 | 0.160 | 0.333 | 23% |
| 3 to 10 | 923 | 0.076 | 0.227 | 41% |
| 10 to 100 | 1372 | 0.023 | 0.160 | 58% |
| 100 to inf | 973 | 0.000 | 0.167 | 66% |

Check against t01-traits.csv (cfr100, copy 0): largest difference in gap_near at 1e-2 0.0e+00, at 1e-3 0.0e+00.
Check against t01-traits.csv (star_int, copy 0): largest difference in gap_near at 1e-2 0.0e+00, at 1e-3 0.0e+00.

## Follow-up 5: the entropy rises against the prior

Per infoset with several histories that uniform play and star_int both reach (t01's §3 set). The prior: the belief chance's reach alone gives (players' moves weighted 1). KL to uniform: ln(histories) − H, the divergence of a belief from uniform over the infoset's histories. Rising: star_int's belief entropy above uniform play's by more than 1e-9 nats, at an infoset labelled revealing (t01's 171).

Copy 0: 5109 revealing infosets, 171 rising in 14 games, 4629 falling (copy 1: 166 rising in 14 games). At uniform play the belief equals the prior at 93% of the revealing infosets (total variation under 1e-9; largest 3.0e-01).

**The prediction by copy** (rising infosets; the follow-up's mechanism: normalised prior H < 0.99 and star_int's belief closer to uniform than the prior's, by KL)

| Copy | Rising | Games | Prior skewed | star_int closer | Both | Both, skew games | Both, other games |
|---|---|---|---|---|---|---|---|
| 0 | 171 | 14 | 46% | 40% | 39.2% | 83% of 64 | 13% of 107 |
| 1 | 166 | 14 | 48% | 42% | 41.0% | 83% of 65 | 14% of 101 |

**Rising against falling infosets** (copy 0)

| Infosets | Number | Games | Prior skewed (normalised H < 0.99) | ... < 0.999 | ... < 0.95 | Median normalised prior H | star_int closer to uniform than the prior (KL) | ... (total variation) | Both: prior < 0.99 and closer (KL) |
|---|---|---|---|---|---|---|---|---|---|
| rising | 171 | 14 | 46% | 47% | 39% | 1.000 | 40% | 36% | 39% |
| falling | 4629 | 86 | 5% | 6% | 5% | 1.000 | 0% | 0% | 0% |
| rising, skew games | 64 | 7 | 100% | 100% | 98% | 0.521 | 83% | 72% | 83% |
| rising, other games | 107 | 7 | 13% | 15% | 3% | 1.000 | 15% | 15% | 13% |
| falling, skew games | 210 | 9 | 99% | 100% | 96% | 0.660 | 0% | 4% | 0% |

**The rising infosets by game** (copy 0)

| Game | Rising | Revealing | Median normalised prior H at the rising | Median rise (nats) | Prior skewed and star_int closer |
|---|---|---|---|---|---|
| `duel:seed=38` | 8 | 24 | 0.979 | 0.010 | 75% |
| `duel:seed=4` | 8 | 24 | 0.963 | 0.001 | 100% |
| `kuhn+mistake:100:0.25:953` | 1 | 9 | 1.000 | 0.010 | 0% |
| `kuhn+mistake:15:0.25:971` | 1 | 9 | 1.000 | 0.016 | 0% |
| `kuhn+skew:0.5:662` | 3 | 9 | 0.897 | 0.011 | 100% |
| `kuhn:6+reveal:0.1+skew:1:174` | 2 | 17 | 0.768 | 0.072 | 100% |
| `kuhn:6+skew:2:422` | 3 | 17 | 0.274 | 0.116 | 100% |
| `kuhn:6+skew:2:426+depth:3` | 2 | 12 | 0.175 | 0.304 | 100% |
| `kuhn:6+skew:2:85` | 3 | 16 | 0.459 | 0.014 | 100% |
| `leduc+drop:0.5:227` | 11 | 23 | 1.000 | 0.057 | 0% |
| `leduc+drop:0.5:452+mistake:30:1:365` | 12 | 25 | 1.000 | 0.013 | 0% |
| `leduc+noise:0.1:953+skew:2:122` | 27 | 152 | 0.540 | 0.138 | 100% |
| `leduc+skew:2:883+drop:0.25:838` | 24 | 44 | 0.349 | 0.149 | 54% |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 66 | 235 | 1.000 | 0.015 | 0% |

**Uniform play's belief against the prior** (copy 0). At a revealing infoset uniform play gives the prior unless the opponent's infosets on the paths to its histories have different numbers of actions (`drop`, `mistake` and `dup` change the number at a share of infosets): uniform play then weights the paths by different products of 1/k and itself skews the belief.

| Infosets | Number | Uniform play's belief ≠ prior | ... and H(uniform) < H(star_int) ≤ H(prior): star_int moves back toward the prior | Prior skewed and star_int closer (the follow-up's mechanism) | Either |
|---|---|---|---|---|---|
| rising | 171 | 64% | 60% | 39% | 99% |
| rising, skew games | 64 | 30% | 17% | 83% | 100% |
| rising, other games | 107 | 85% | 85% | 13% | 98% |
| all revealing with uniform ≠ prior | 338 | 100% | 30% | 3% | 33% |

Revealing infosets where uniform play's belief differs from the prior: 338 in 9 games, of which 33% rise (against 1.3% of the others). Games: `kuhn+mistake:100:0.25:953`, `kuhn+mistake:15:0.25:971`, `kuhn:6+dup:2:0.25:100`, `kuhn:6+dup:2:0.5:664+mistake:15:0.25:690`, `leduc+drop:0.5:227`, `leduc+drop:0.5:452+mistake:30:1:365`, `leduc+skew:2:883+drop:0.25:838`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, `signal:seed=422+reveal:0.7+drop:0.25:670`.

