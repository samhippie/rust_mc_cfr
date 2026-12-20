# Topic 10: regret matching's last iterate, tables

Written by `python analysis/t10_theory.py`; derivations in analysis/t10_notes.md.

## P1 on topic 03's runs: an unplayed action's last exit against d S / (reach x margin)

One row per action z leaves unplayed with a strict gap, last leaving at L >= 100 (results/t10-p1-exit.csv). Ratio = measured passes (L - T0) over predicted (share x S / (gap x range)) at T0, the last checkpoint at or before L/2 where it is played.

| Subset | actions | games | median ratio | quartiles | within 2x | within 5x | Spearman(log pred, log measured) |
|---|---|---|---|---|---|---|---|
| all | 1349 | 37 | 108.25 | 20.74–680.43 | 5% | 11% | -0.04 |
| left once (flips 1) | 43 | 20 | 1.51 | 1.17–2.38 | 56% | 88% | +0.72 |
| re-entered (flips > 1) | 1306 | 37 | 116.46 | 24.61–722.75 | 3% | 9% | -0.02 |
| T0 >= 1,000 | 177 | 23 | 3409.49 | 412.40–39026.82 | 3% | 9% | -0.08 |
| T0 >= 1,000, left once | 5 | 3 | 2.11 | 2.09–2.53 | 20% | 100% | +0.70 |
| duel games | 271 | 4 | 41.85 | 4.91–378.00 | 9% | 25% | +0.09 |
| signal games | 813 | 23 | 117.69 | 27.46–878.45 | 4% | 8% | -0.11 |
| leduc games | 260 | 8 | 154.56 | 40.17–690.23 | 3% | 6% | -0.13 |

Per game, the median ratio has median 97.78 (quartiles 42.10–228.66) over 37 games.

## P1 on e10's drift record (E16)

Per recorded infoset (results/t10-p1-e10.csv): predicted speed 2 x immediate / S (immediate: the best action's counterfactual regret in one pass, so reach x margin); measured: the L1 move of a single pass (median over the first 500), and the drift: the L1 move of the two-iteration mean a pass over the first quarter. Steady: the single-pass move is less than twice the drift (the infoset moves one way, not back and forth). Crawlers: straight over the four quarters, own reach above 1e-3.

| set | infosets | median pass move / predicted | within 2x | within 5x | median drift / predicted | drift within 2x | within 5x |
|---|---|---|---|---|---|---|---|
| all recorded | 217 | 1.36 | 74% | 88% | 0.003 | 1% | 4% |
| crawlers | 116 | 1.45 | 78% | 90% | 0.006 | 3% | 6% |
| steady | 4 | 0.87 | 100% | 100% | 0.868 | 75% | 100% |
| steady crawlers | 4 | 0.87 | 100% | 100% | 0.868 | 75% | 100% |
| not steady | 213 | 1.36 | 73% | 88% | 0.003 | 0% | 2% |

Steady crawlers:

| infoset | player | actions | cf reach | own reach | S | immediate | predicted | pass move | drift | drift / predicted |
|---|---|---|---|---|---|---|---|---|---|---|
| 365710 | 1 | 5 | 0.227 | 0.314 | 0.0332 | 4.16e-06 | 0.000251 | 0.000217 | 0.000218 | 0.87 |
| 365676 | 1 | 5 | 0.189 | 0.314 | 0.0277 | 3.47e-06 | 0.000251 | 0.000217 | 0.000218 | 0.87 |
| 365642 | 1 | 5 | 0.189 | 0.314 | 0.0277 | 3.47e-06 | 0.000251 | 0.000217 | 0.000218 | 0.87 |
| 0 | 1 | 5 | 1 | 1 | 0.762 | 6.01e-07 | 1.58e-06 | 1.02e-06 | 5.48e-07 | 0.35 |

## P2 on the ten cycling games (`lab cycle`, 20,000 + 40)

Cycling infosets (results/t10-p2-cycle.csv): ratio_proj = (k_proj/S)(1+2 theta)/2, which the threshold puts at 1 for any number of actions if the projected fit is the gain the threshold is on.

| theta | actions | share of the cycling action | infosets | median ratio_proj | quartiles | median ratio with the plain fit |
|---|---|---|---|---|---|---|
| 0.5 | 2 | < 1% | 6 | 1.00 | 0.99–1.05 | 0.51 |
| 0.5 | 2 | 1–10% | 19 | 1.00 | 1.00–1.00 | 0.55 |
| 0.5 | 2 | > 10% | 88 | 1.00 | 1.00–1.00 | 0.67 |
| 0.5 | 3+ | < 1% | 7 | 1.05 | 1.00–1.15 | 0.51 |
| 0.5 | 3+ | 1–10% | 16 | 1.05 | 1.00–1.20 | 0.56 |
| 0.5 | 3+ | > 10% | 56 | 1.00 | 0.96–1.17 | 0.59 |
| 1.0 | 2 | < 1% | 13 | 1.38 | 1.00–2.07 | 0.69 |
| 1.0 | 2 | 1–10% | 29 | 1.00 | 0.98–1.00 | 0.55 |
| 1.0 | 2 | > 10% | 167 | 1.00 | 1.00–1.00 | 0.75 |
| 1.0 | 3+ | < 1% | 13 | 1.36 | 1.05–1.45 | 0.59 |
| 1.0 | 3+ | 1–10% | 35 | 1.00 | 0.95–1.13 | 0.56 |
| 1.0 | 3+ | > 10% | 99 | 1.00 | 0.94–1.19 | 0.73 |

theta 0.5: two actions median 1.00 (n 113), three or more 1.01 (n 79).

theta 1.0: two actions median 1.00 (n 209), three or more 1.00 (n 147).

Not cycling, moving more than 1e-4 a pass: median ratio_proj 1.00 (n 912).

## Problem 5 on `lab cycle` windows (3,000 + 60): the fit's floor where the lift fires

Per infoset moving more than 1e-9 a pass on 10 or more passes (results/t10-p5-cycle.csv). share_negative: passes whose projected fit is below 0 (clipped to 0 in the running k); g_run: the running k over S; floor: (1+theta)/((1+theta)^2+theta^2).

| game | rule | infosets | median share negative | median g_run | median floor | g_run above 1.2 (where E17's HI-lift would act at HI 1.2) | product below 1 / above 1 |
|---|---|---|---|---|---|---|---|
| leduc:bets=2-2 | gainp | 58 | 0.29 | 0.949 | 0.88 | 43% | 0 / 0 |
| leduc:bets=2-2 | lift (`/pace:0.4:2`) | 56 | 0.36 | 0.602 | 0.60 | 30% | 24 / 32 |
| duel:seed=24 | gainp | 4 | 0.29 | 2.3 | 1.00 | 100% | 0 / 0 |
| duel:seed=24 | lift (`/pace:0.4:2`) | 4 | 0.38 | 0.533 | 0.53 | 0% | 3 / 1 |
| duel:seed=56 | gainp | 6 | 0.18 | 1.26 | 0.80 | 50% | 0 / 0 |
| duel:seed=56 | lift (`/pace:0.4:2`) | 6 | 0.27 | 0.915 | 0.86 | 17% | 1 / 5 |

## P2 in the one-infoset model (experiments/t10_models.py p2)

Onset scale of the response found by simulating the update (S held at 1), against the linear prediction (largest eigenvalue of Q K reaching 2/(1+2 theta); for a complex one, the recurrence's band), and for the rank-one response against the raw form 2/(1+2 theta)/(1 - 2s + n s^2). kfit/(c mu): the projected fit just above onset over the eigenvalue.

| response | cases with an onset | ratio to the eigenvalue prediction, median (range) | ratio to the raw form (own) | kfit / (c mu), median (range) |
|---|---|---|---|---|
| own | 48 of 48 | 1.0001 (1.0000–1.0001) | 1.0001 (1.0000–1.0001) | 1.0000 (0.9985–1.0000) |
| psd | 48 of 48 | 1.0001 (1.0000–1.0005) | – | 1.0000 (0.9985–1.0026) |
| rot | 36 of 36 | 1.0000 (0.9998–1.0002) | – | 0.9307 (0.7313–1.1734) |

The rank-one response's factor 1/(1 - 2s + n s^2), at theta 1 (onset c*/(2/3)):

| n \ share | 0.003 | 0.03 | 0.1 | 0.3 |
|---|---|---|---|---|
| 2 | 1.006 | 1.062 | 1.220 | 1.724 |
| 3 | 1.006 | 1.061 | 1.205 | 1.493 |
| 5 | 1.006 | 1.059 | 1.177 | 1.177 |
| 10 | 1.006 | 1.054 | 1.111 | 0.769 |

## Problem 2, coupling: the stable band's upper end (experiments/t10_models.py thresh)

A complex gain mu = |mu| e^{i phi}: the largest stable |mu| over the real case's 2/(1+2 theta).

| theta | 0° | 10° | 20° | 30° | 45° | 60° | 75° | 85° |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.000 | 0.985 | 0.940 | 0.866 | 0.707 | 0.500 | 0.259 | 0.087 |
| 0.5 | 1.000 | 0.998 | 0.993 | 0.983 | 0.958 | 0.911 | 0.808 | 0.626 |
| 1 | 1.000 | 0.999 | 0.997 | 0.994 | 0.985 | 0.970 | 0.940 | 0.900 |

Topic 07's pair (alternating passes): the stable band of the self term g, by cross term h.

| theta | h 0 | h 0.03 | h 0.1 | h 0.3 | h 0.6 | h 1 |
|---|---|---|---|---|---|---|
| 0 | 0.000–2.000 | 0.000–1.970 | 0.000–1.900 | 0.000–1.700 | 0.000–1.400 | 0.000–1.000 |
| 0.5 | 0.000–1.000 | 0.000–0.970 | 0.000–0.900 | 0.000–0.700 | 0.000–0.400 | none |
| 1 | 0.000–0.667 | 0.000–0.637 | 0.000–0.567 | 0.000–0.367 | 0.000–0.067 | none |

Topic 07's pair (simultaneous passes): the stable band of the self term g, by cross term h.

| theta | h 0 | h 0.03 | h 0.1 | h 0.3 | h 0.6 | h 1 |
|---|---|---|---|---|---|---|
| 0 | 0.000–2.000 | 0.001–1.999 | 0.005–1.995 | 0.046–1.954 | 0.200–1.800 | none |
| 0.5 | 0.000–1.000 | 0.000–0.999 | 0.000–0.994 | 0.003–0.948 | 0.045–0.764 | none |
| 1 | 0.000–0.667 | 0.000–0.666 | 0.000–0.659 | 0.000–0.592 | 0.061–0.200 | none |

What a per-infoset fit reads on the alternating pair just above its onset (g = 2/(1+2 theta) - h + 0.002):

| theta | h | g | g + h | fit, infoset 1 | fit, infoset 2 |
|---|---|---|---|---|---|
| 0 | 0.03 | 1.972 | 2.002 | 2.002 | 2.002 |
| 0 | 0.1 | 1.902 | 2.002 | 2.002 | 2.002 |
| 0 | 0.3 | 1.702 | 2.002 | 2.002 | 2.002 |
| 0.5 | 0.03 | 0.972 | 1.002 | 1.002 | 1.002 |
| 0.5 | 0.1 | 0.902 | 1.002 | 1.002 | 1.002 |
| 0.5 | 0.3 | 0.702 | 1.002 | 1.002 | 1.002 |
| 1 | 0.03 | 0.639 | 0.669 | 0.669 | 0.669 |
| 1 | 0.1 | 0.569 | 0.669 | 0.669 | 0.669 |
| 1 | 0.3 | 0.369 | 0.669 | 0.669 | 0.669 |

## P4 / problem 3 in 2x2 and 3x3 games (experiments/t10_models.py restart)

Passes to NashConv 1e-12 of the range (20,000 at most); restarts; the median g = k_hat/S just after a restart (the larger of the two players); the median NashConv spike in the 20 passes after a restart over the NashConv before it.

| game | none | keep | unit:1 | unit:3 | unit:10 | unit:30 | gain |
|---|---|---|---|---|---|---|---|
| rare (2x2) | 180 | 121 (11; g 0.68; ×0.32) | 222 (3; g 1.7e+02; ×5.6e+02) | 280 (4; g 2e+02; ×2e+03) | 200 (3; g 3.5; ×50) | 200 (3; g 12; ×2.9e+02) | 182 (13; g 0.5; ×0.59) |
| rare2 (2x2) | 1619 | 1061 (16; g 0.8; ×0.87) | 2725 (6; g 55; ×37) | 3305 (7; g 16; ×23) | 4445 (7; g 4.7; ×14) | 3797 (7; g 1.6; ×2.1) | 149 (10; g 0.5; ×3.5) |
| A_0.05 (2x2) | 521 | 271 (14; g 0.66; ×0.7) | 1425 (7; g 86; ×52) | 1315 (6; g 27; ×37) | 1145 (7; g 6.5; ×7.9) | 1005 (6; g 62; ×4.7e+02) | 216 (13; g 0.5; ×1) |
| farina (3x3) | 232 | 235 (18; g 0.54; ×1) | 501 (4; g 2.8e+03; ×2.8e+03) | 541 (4; g 3.2e+03; ×7.9e+03) | 521 (4; g 2.1e+02; ×2e+03) | 461 (4; g 16; ×4.4e+02) | 547 (6; g 0.5; ×2.5e+03) |
| rps-skew (3x3) | 125 | 104 (9; g 0.58; ×0.72) | 163 (2; g 1.2e+06; ×3.9e+06) | 150 (2; g 1.1e+05; ×4.7e+05) | 158 (2; g 5.7e+03; ×6.9e+04) | 173 (2; g 1e+04; ×1.2e+06) | 109 (9; g 0.5; ×1.6) |

## Problem 4 on Cai et al.'s A_delta (experiments/t10_models.py forget)

Passes to NashConv 1e-10 (400,000 at most):

| delta | theta 1 | theta 0 | gainp | gainp+pace | gainp+pace cap100 free0.001 | gainp+pace refund above 1 |
|---|---|---|---|---|---|---|
| 0.3 | 129 | – | 84 | 84 | 84 | 84 |
| 0.1 | 305 | – | 194 | 194 | 194 | 194 |
| 0.03 | 624 | – | 94 | 94 | 94 | 94 |
| 0.01 | 2539 | – | 145 | 5453 | 5453 | 140 |
| 0.003 | 17833 | – | 375 | 15490 | 15490 | 249 |
| 0.001 | 135859 | – | 1036 | 75498 | 75498 | 347 |

P1 in A_delta's slow stage (P1's rare action unplayed, P2 between 0.9 and 0.55): P2's measured speed over |r|_1/S:

| delta | rule | passes in the stage | speed | |r|/S | ratio |
|---|---|---|---|---|---|
| 0.3 | theta 1 | 1 | 0.594 | 0.235 | 2.52 |
| 0.3 | theta 0 | 2 | 0.398 | 0.243 | 1.64 |
| 0.3 | gainp | 2 | 0.4 | 0.245 | 1.63 |
| 0.3 | gainp+pace | 2 | 0.4 | 0.245 | 1.63 |
| 0.3 | gainp+pace cap100 free0.001 | 2 | 0.4 | 0.245 | 1.63 |
| 0.3 | gainp+pace refund above 1 | 2 | 0.4 | 0.245 | 1.63 |
| 0.1 | theta 1 | 7 | 0.124 | 0.0818 | 1.52 |
| 0.1 | theta 0 | 7 | 0.0989 | 0.0774 | 1.28 |
| 0.1 | gainp | 6 | 0.106 | 0.0787 | 1.35 |
| 0.1 | gainp+pace | 6 | 0.106 | 0.0787 | 1.35 |
| 0.1 | gainp+pace cap100 free0.001 | 6 | 0.106 | 0.0787 | 1.35 |
| 0.1 | gainp+pace refund above 1 | 6 | 0.106 | 0.0787 | 1.35 |
| 0.03 | theta 1 | 25 | 0.0291 | 0.0238 | 1.22 |
| 0.03 | theta 0 | 25 | 0.0292 | 0.0233 | 1.25 |
| 0.03 | gainp | 24 | 0.0304 | 0.0235 | 1.30 |
| 0.03 | gainp+pace | 24 | 0.0304 | 0.0235 | 1.30 |
| 0.03 | gainp+pace cap100 free0.001 | 24 | 0.0304 | 0.0235 | 1.30 |
| 0.03 | gainp+pace refund above 1 | 24 | 0.0304 | 0.0235 | 1.30 |
| 0.01 | theta 1 | 74 | 0.00951 | 0.0078 | 1.22 |
| 0.01 | theta 0 | 74 | 0.00951 | 0.00775 | 1.23 |
| 0.01 | gainp | 73 | 0.00961 | 0.00776 | 1.24 |
| 0.01 | gainp+pace | 50 | 0.0138 | 0.0111 | 1.24 |
| 0.01 | gainp+pace cap100 free0.001 | 50 | 0.0138 | 0.0111 | 1.24 |
| 0.01 | gainp+pace refund above 1 | 50 | 0.0138 | 0.0111 | 1.24 |
| 0.003 | theta 1 | 248 | 0.00284 | 0.00233 | 1.22 |
| 0.003 | theta 0 | 248 | 0.00284 | 0.00232 | 1.22 |
| 0.003 | gainp | 247 | 0.00284 | 0.00233 | 1.22 |
| 0.003 | gainp+pace | 84 | 0.0282 | 0.0235 | 1.20 |
| 0.003 | gainp+pace cap100 free0.001 | 84 | 0.0282 | 0.0235 | 1.20 |
| 0.003 | gainp+pace refund above 1 | 70 | 0.0245 | 0.0181 | 1.35 |
| 0.001 | theta 1 | 743 | 0.000943 | 0.000775 | 1.22 |
| 0.001 | theta 0 | 743 | 0.000943 | 0.000774 | 1.22 |
| 0.001 | gainp | 743 | 0.000943 | 0.000775 | 1.22 |
| 0.001 | gainp+pace | 122 | 0.0297 | 0.0249 | 1.19 |
| 0.001 | gainp+pace cap100 free0.001 | 122 | 0.0297 | 0.0249 | 1.19 |
| 0.001 | gainp+pace refund above 1 | 76 | 0.0281 | 0.0216 | 1.30 |

## Problem 5: the fit's floor under a push the infoset doesn't cause (experiments/t10_models.py noise)

| theta | push sd | S | true g | running g_hat, median | pooled fit / S | median per-pass fit / S | per-pass fits below 0 | passes with g_hat > 1.2 | > 2 | derived floor |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.001 | 2 | 0.5 | 0.848 | 0.503 | 0.505 | 22% | 26% | 11% | 0.40 |
| 1 | 0.001 | 5 | 0.2 | 0.866 | 0.436 | 0.436 | 26% | 28% | 11% | 0.40 |
| 1 | 0.001 | 20 | 0.05 | 0.876 | 0.406 | 0.409 | 28% | 30% | 13% | 0.40 |
| 1 | 0.001 | 100 | 0.01 | 0.895 | 0.399 | 0.4 | 28% | 31% | 14% | 0.40 |
| 1 | 0.001 | 500 | 0.002 | 0.882 | 0.397 | 0.397 | 28% | 30% | 13% | 0.40 |
| 1 | 0.001 | 2000 | 0.0005 | 0.88 | 0.397 | 0.397 | 28% | 30% | 13% | 0.40 |
| 1 | 0.01 | 2 | 0.5 | 0.846 | 0.503 | 0.504 | 22% | 25% | 11% | 0.40 |
| 1 | 0.01 | 5 | 0.2 | 0.869 | 0.436 | 0.436 | 26% | 28% | 11% | 0.40 |
| 1 | 0.01 | 20 | 0.05 | 0.877 | 0.406 | 0.409 | 28% | 30% | 13% | 0.40 |
| 1 | 0.01 | 100 | 0.01 | 0.898 | 0.399 | 0.4 | 28% | 31% | 14% | 0.40 |
| 1 | 0.01 | 500 | 0.002 | 0.882 | 0.397 | 0.397 | 28% | 30% | 13% | 0.40 |
| 1 | 0.01 | 2000 | 0.0005 | 0.88 | 0.397 | 0.397 | 28% | 30% | 13% | 0.40 |
| 0 | 0.001 | 2 | 0.5 | 2.02 | 1.14 | 1.15 | 22% | 92% | 51% | 1.00 |
| 0 | 0.001 | 5 | 0.2 | 2 | 1.06 | 1.06 | 24% | 91% | 50% | 1.00 |
| 0 | 0.001 | 20 | 0.05 | 1.94 | 1.01 | 1.02 | 24% | 88% | 47% | 1.00 |
| 0 | 0.001 | 100 | 0.01 | 1.94 | 1 | 1 | 25% | 88% | 48% | 1.00 |
| 0 | 0.001 | 500 | 0.002 | 1.96 | 1 | 1 | 25% | 89% | 48% | 1.00 |
| 0 | 0.001 | 2000 | 0.0005 | 1.94 | 1 | 1 | 25% | 88% | 48% | 1.00 |
| 0 | 0.01 | 2 | 0.5 | 2.02 | 1.14 | 1.15 | 22% | 92% | 51% | 1.00 |
| 0 | 0.01 | 5 | 0.2 | 1.99 | 1.06 | 1.06 | 24% | 91% | 50% | 1.00 |
| 0 | 0.01 | 20 | 0.05 | 1.94 | 1.01 | 1.02 | 24% | 88% | 47% | 1.00 |
| 0 | 0.01 | 100 | 0.01 | 1.93 | 1 | 1 | 25% | 88% | 47% | 1.00 |
| 0 | 0.01 | 500 | 0.002 | 1.96 | 1 | 1 | 25% | 89% | 48% | 1.00 |
| 0 | 0.01 | 2000 | 0.0005 | 1.94 | 1 | 1 | 25% | 88% | 48% | 1.00 |

## Notes 2 and 5: what the fit reads on motion the infoset doesn't cause (experiments/t10_models.py ident)

Pooled projected fit over S for an infoset with no response of its own, against the formula ((1+theta) - (1+2 theta) c1 + theta c2) / ((1+theta)^2 + theta^2 - 2 theta (1+theta) c1); n = 3 shown (n = 2 and 5 agree to the third digit).

| push | theta 0: fit | formula | theta 0.5: fit | formula | theta 1: fit | formula |
|---|---|---|---|---|---|---|
| white | 0.9845 | 1.0000 | 0.5924 | 0.6000 | 0.3949 | 0.4000 |
| ar1 0.5 | 0.4881 | 0.5000 | 0.3491 | 0.3571 | 0.2443 | 0.2500 |
| ar1 0.9 | 0.0978 | 0.1000 | 0.0882 | 0.0913 | 0.0751 | 0.0786 |
| ar1 -0.5 | 1.4867 | 1.5000 | 0.8032 | 0.8077 | 0.5329 | 0.5357 |
| alternating | 2.0000 | 2.0000 | 1.0000 | 1.0000 | 0.6667 | 0.6667 |
| sine P 4 | 0.9999 | 1.0000 | 0.3999 | 0.4000 | 0.1999 | 0.2000 |
| sine P 19 | 0.0542 | 0.0542 | 0.0027 | 0.0027 | -0.0397 | -0.0397 |
| sine P 100 | 0.0020 | 0.0020 | 0.0000 | 0.0000 | -0.0019 | -0.0020 |

## The dips in a two-infoset model (experiments/t10_models.py dips)

| theta | a | c | pace | h_start | period | period_pred_start | period_pred_end | k_swing | growth_per_period | S1_end | S2_end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.33 | False | 0.33 | 20.4 | 19 | 19 | 1 | 0.099 | 1 | 1 |
| 1 | 0 | 0.33 | True | 0.33 | nan | 19 | 12 | 1 | nan | 0.408 | 1 |
| 1 | 0.005 | 0.33 | False | 0.33 | 20.6 | 19 | 19 | 1 | 0.0881 | 1 | 1 |
| 1 | 0.005 | 0.33 | True | 0.33 | nan | 19 | 11.1 | 1 | nan | 0.352 | 1 |
| 1 | 0.02 | 0.33 | False | 0.33 | 21.1 | 19 | 19 | 1 | 0.0627 | 1 | 1 |
| 1 | 0.02 | 0.33 | True | 0.33 | 2 | 19 | 9.34 | nan | nan | 0.25 | 1 |
| 1 | 0.005 | 0.1 | False | 0.1 | 63.6 | 62.8 | 62.8 | 151 | 0.384 | 1 | 1 |
| 1 | 0.005 | 0.1 | True | 0.1 | nan | 62.8 | 14.2 | 1 | nan | 0.125 | 0.414 |
| 1 | 0.02 | 0.1 | False | 0.1 | 65.2 | 62.8 | 62.8 | 200 | 0.143 | 1 | 1 |
| 1 | 0.02 | 0.1 | True | 0.1 | nan | 62.8 | 16.3 | 1 | nan | 0.0993 | 0.683 |
| 0 | 0 | 0.33 | False | 0.33 | 19 | 19 | 19 | 264 | 1 | 1 | 1 |
| 0 | 0 | 0.33 | True | 0.33 | 12.9 | 19 | 12.9 | 214 | 1 | 0.47 | 1 |
| 0 | 0.005 | 0.33 | False | 0.33 | 18.9 | 19 | 19 | 120 | 0.91 | 1 | 1 |
| 0 | 0.005 | 0.33 | True | 0.33 | 12.4 | 19 | 12.4 | 310 | 0.903 | 0.437 | 1 |
| 0 | 0.02 | 0.33 | False | 0.33 | 18.8 | 19 | 19 | 85.1 | 0.685 | 1 | 1 |
| 0 | 0.02 | 0.33 | True | 0.33 | 9.11 | 19 | 9.34 | 44.8 | 0.625 | 0.25 | 1 |
| 0 | 0.005 | 0.1 | False | 0.1 | 62.7 | 62.8 | 62.8 | 161 | 0.73 | 1 | 1 |
| 0 | 0.005 | 0.1 | True | 0.1 | 13.2 | 62.8 | 13.3 | 108 | 0.719 | 0.151 | 0.304 |
| 0 | 0.02 | 0.1 | False | 0.1 | 62.2 | 62.8 | 62.8 | 475 | 0.284 | 1 | 1 |
| 0 | 0.02 | 0.1 | True | 0.1 | 14.5 | 62.8 | 15.1 | 1 | 0.169 | 0.106 | 0.555 |

## P3: the significance gate (`/pacesig:2`) on E17's three sensitive games, 50,000 iterations

log10 NashConv (the better of the average and the last iterate, floored at -15), median over the 8 variants (topic 15's variants 0–7 without the cap; results/t10-sens-scores.csv). Spread over RATE: per variant, the highest minus the lowest score across the four RATEs.

| game | gate | RATE 0.5 | 0.7 | 0.9 | 0.98 | spread over RATE, median (max) over variants | variants at -12 or below, per RATE |
|---|---|---|---|---|---|---|---|
| duel:seed=24 | UNDO | -10.35 | -8.80 | -7.25 | -5.73 | 4.98 (9.52) | 4, 1, 0, 0 |
| duel:seed=24 | gated | -14.31 | -9.60 | -11.68 | -12.55 | 6.29 (9.09) | 5, 2, 4, 5 |
| leduc:bets=2-2 | UNDO | -5.12 | -5.07 | -5.03 | -5.15 | 0.17 (9.70) | 1, 0, 0, 0 |
| leduc:bets=2-2 | gated | -5.44 | -5.59 | -5.96 | -5.34 | 4.93 (9.71) | 1, 0, 2, 1 |
| signal:seed=554+mistake:30:1:257 | UNDO | -13.41 | -13.53 | -13.39 | -13.47 | 4.99 (8.28) | 6, 7, 6, 6 |
| signal:seed=554+mistake:30:1:257 | gated | -13.43 | -13.52 | -13.54 | -13.90 | 5.57 (7.02) | 7, 7, 6, 7 |

Runs at -12 or below, of 96 each: UNDO 31, gated 47.

For scale, the spread over the 8 variants at a fixed RATE (median over the four RATEs):

- duel:seed=24, UNDO: 4.83 orders
- duel:seed=24, gated: 7.74 orders
- leduc:bets=2-2, UNDO: 2.72 orders
- leduc:bets=2-2, gated: 9.60 orders
- signal:seed=554+mistake:30:1:257, UNDO: 5.79 orders
- signal:seed=554+mistake:30:1:257, gated: 6.48 orders

## P3 on six of the 18 fresh big games (topic 16's cheapest six), at their budgets

| game | UNDO | UNDO + /pacesig:2 | difference (orders) |
|---|---|---|---|
| duel:seed=201:stages=4 | -15.00 | -15.00 | +0.00 |
| goofspiel:6:info=winners | -5.81 | -5.56 | +0.25 |
| goofspiel:6:info=winners:payoff=points | -5.54 | -5.17 | +0.37 |
| leduc:ranks=11 | -14.71 | -14.49 | +0.22 |
| leduc:ranks=11+skew:1 | -6.00 | -5.61 | +0.38 |
| leduc:ranks=6:suits=4 | -14.30 | -14.57 | -0.26 |

Geometric-mean NashConv ratio, gated over UNDO: 1.44 over 6 games (seconds: UNDO 2682, gated 2704).
