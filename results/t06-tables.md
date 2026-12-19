# Topic 06: how much mixing decides how much to forget

Sets: 192 mixed games (half A 96, half B 96), 84 degenerate; LP traits on 136 (half A 69, half B 67). Full passes: 42 rules on 276 games at 5,000 iterations.

## Mixing traits of the 136 (LP equilibria)

| Trait | Profile | Median | Quartiles | Spearman with pure_w at star_int (136) |
|---|---|---|---|---|
| pure_w | star_int | 0.407 | 0 to 0.542 | +1.00 |
| pure_w | star | 0.511 | 0 to 0.793 | +0.87 |
| pure_w | cfr1000 | 0.149 | 0 to 0.255 | +0.81 |
| pure_w | pdcfr100 | 0.46 | 0 to 0.547 | +0.92 |
| pure999_w | star_int | 0.462 | 0 to 0.59 | +0.96 |
| pure999_w | star | 0.511 | 0 to 0.793 | +0.87 |
| pure999_w | cfr1000 | 0.145 | 0 to 0.25 | +0.80 |
| pure999_w | pdcfr100 | 0.46 | 0 to 0.547 | +0.92 |
| entropy_w | star_int | 0.385 | 0.243 to 0.471 | -0.79 |
| entropy_w | star | 0.318 | 0.154 to 0.452 | -0.81 |
| entropy_w | cfr1000 | 0.401 | 0.287 to 0.503 | -0.81 |
| entropy_w | pdcfr100 | 0.403 | 0.286 to 0.503 | -0.78 |
| support_w | star_int | 0.67 | 0.598 to 0.762 | -0.20 |
| support_w | star | 0.63 | 0.544 to 0.733 | -0.25 |
| support_w | cfr1000 | 0.833 | 0.669 to 0.888 | +0.14 |
| support_w | pdcfr100 | 0.667 | 0.599 to 0.751 | -0.15 |
| mix_share | star_int | 0.5 | 0.417 to 1 | -0.89 |
| mix_share | star | 0.364 | 0.217 to 1 | -0.83 |
| mix_share | cfr1000 | 0.79 | 0.667 to 1 | -0.78 |
| mix_share | pdcfr100 | 0.432 | 0.332 to 1 | -0.83 |
| min_mixed | star_int | 0.0603 | 1.94e-06 to 0.16 | -0.08 |
| min_mixed | star | 0.108 | 0.0377 to 0.228 | +0.11 |
| min_mixed | cfr1000 | 0.0015 | 0.00113 to 0.00777 | -0.40 |
| min_mixed | pdcfr100 | 0.0799 | 0.0245 to 0.168 | -0.18 |
| delta_b | star_int | 0.0528 | 1.4e-06 to 0.125 | -0.05 |
| delta_b | star | 0.0909 | 0.0169 to 0.213 | +0.18 |
| delta_b | cfr1000 | 0.00025 | 6.25e-05 to 0.00291 | -0.41 |
| delta_b | pdcfr100 | 0.059 | 0.0134 to 0.148 | -0.08 |
| pure_nc | star_int | 0.0246 | 0.0111 to 0.0557 | -0.39 |
| pure_nc | star | 0.0253 | 0.0117 to 0.0635 | -0.38 |
| mixed_reach_max | star_int | 0.333 | 0.25 to 1 | -0.73 |
| mixed_reach_max | star | 0.333 | 0.25 to 1 | -0.70 |
| mixed_reach_max | cfr1000 | 0.333 | 0.25 to 1 | -0.65 |
| mixed_reach_max | pdcfr100 | 0.333 | 0.25 to 1 | -0.72 |

Games among the 136 with a pure equilibrium inside an LP equilibrium's support (the local search's pure profile has relative NashConv below 1e-9): 6: `liars-dice:sides=2:dice=1-1:wild=0`, `liars-dice:sides=2:dice=1-2:wild=0`, `signal:seed=12`, `signal:seed=27`, `signal:seed=38`, `signal:seed=45`.
The LP vertex is pure (mixes nowhere) on 4.

## The full-pass grid: which gamma wins

Best gamma per game (mean of the near-best), by alpha/beta cell; mixed games and degenerate games. `gain 4 vs 0`: median over games of log10 NashConv at gamma 0 minus at gamma 4 (positive: gamma 4 better).

| Cell | Mixed: best gamma 0 / 1 / 2 / 4 / tie (games) | Mixed: gain 4 vs 0 | Degenerate: best gamma 0 / 1 / 2 / 4 / tie | Degenerate: gain 4 vs 0 |
|---|---|---|---|---|
| a1 b0 | 1 / 5 / 12 / 169 / 5 | +1.18 | 0 / 0 / 0 / 84 / 0 | +10.71 |
| a1 b0.5 | 0 / 8 / 17 / 156 / 11 | +1.06 | 0 / 0 / 0 / 84 / 0 | +10.70 |
| a1 b1 | 10 / 71 / 22 / 79 / 10 | +0.52 | 0 / 5 / 1 / 78 / 0 | +10.62 |
| a1.5 b0 | 0 / 65 / 65 / 43 / 19 | +1.46 | 0 / 0 / 0 / 84 / 0 | +10.72 |
| a1.5 b0.5 | 1 / 80 / 60 / 31 / 20 | +1.15 | 0 / 0 / 0 / 84 / 0 | +10.67 |
| a1.5 b1 | 15 / 149 / 19 / 3 / 6 | +0.16 | 0 / 0 / 0 / 84 / 0 | +10.62 |
| a3 b0 | 0 / 106 / 42 / 30 / 14 | +1.09 | 0 / 0 / 0 / 84 / 0 | +10.64 |
| a3 b0.5 | 0 / 106 / 55 / 19 / 12 | +0.86 | 0 / 0 / 0 / 84 / 0 | +10.63 |
| a3 b1 | 10 / 163 / 13 / 2 / 4 | +0.10 | 0 / 0 / 0 / 84 / 0 | +10.60 |
| pdcfr+ family | 0 / 11 / 9 / 168 / 4 | +7.52 | 0 / 0 / 0 / 84 / 0 | +10.72 |

Geometric mean of each rule's NashConv over plain CFR's (log10 mean of differences), mixed half A / half B / degenerate; the ten best on half A, the default and the pdcfr+ family:

| Rule | Mixed half A | Mixed half B | Degenerate |
|---|---|---|---|
| `dcfr:1.5:0:4` | 0.0131 | 0.0242 | 2.65e-11 |
| `dcfr:1.5:0:2` | 0.0139 | 0.0216 | 4.07e-07 |
| `dcfr:1:0:4` | 0.0148 | 0.0273 | 2.84e-11 |
| `dcfr:1.5:0:1` | 0.0197 | 0.0252 | 0.000629 |
| `dcfr:3:0:2` | 0.024 | 0.0301 | 4.33e-07 |
| `dcfr:3:0:4` | 0.0261 | 0.0397 | 2.95e-11 |
| `dcfr:1:0:2` | 0.0262 | 0.0385 | 4.18e-07 |
| `dcfr:1.5:0.5:2` | 0.0278 | 0.0404 | 4.4e-07 |
| `dcfr:1:0.5:4` | 0.0286 | 0.0462 | 3.16e-11 |
| `dcfr:1.5:0.5:4` | 0.0292 | 0.049 | 3.38e-11 |
| `dcfr:2.3:-:0+/predict` | 0.601 | 0.59 | 1.03 |
| `dcfr:2.3:-:1+/predict` | 0.00302 | 0.00286 | 0.000674 |
| `dcfr:2.3:-:2+/predict` | 7.15e-05 | 7.44e-05 | 4.43e-07 |
| `dcfr:2.3:-:4+/predict` | 1.55e-07 | 1.96e-07 | 2.76e-11 |
| `dcfr:2.3:-:5+/predict` | 2.75e-08 | 5.11e-08 | 2.06e-11 |

Best fixed rule of the 36 on half A: `dcfr:1.5:0:4`.

## P1: best gamma against the reach-weighted pure share (full passes)

Spearman of the best gamma with each trait at star_int (the relative-interior equilibrium) and at the vertex (star), per alpha/beta cell, on half B of the 136 (67 games) and half A (69). `pref 0-4`: the same against the continuous preference log10 NC(gamma 0) - log10 NC(gamma 4); `pref 1-4`: gamma 1 against gamma 4.

| Cell | pure_w (int), B | pure_w (int), A | pure_w (vertex), B | pref 0-4 vs pure_w (int), B | pref 1-4 vs pure_w (int), B | entropy_w (int), B | min_mixed (int), B | pure_nc (int), B |
|---|---|---|---|---|---|---|---|---|
| a1 b0 | +0.18 | +0.14 | -0.06 | +0.70 | +0.32 | -0.28 | -0.05 | +0.08 |
| a1 b0.5 | -0.07 | +0.07 | -0.16 | +0.49 | +0.10 | -0.18 | -0.18 | -0.01 |
| a1 b1 | -0.06 | -0.13 | -0.11 | +0.28 | +0.03 | +0.05 | +0.20 | +0.08 |
| a1.5 b0 | -0.07 | +0.04 | -0.20 | +0.49 | -0.00 | -0.20 | -0.39 | +0.13 |
| a1.5 b0.5 | -0.03 | -0.02 | -0.08 | +0.43 | -0.10 | -0.30 | -0.47 | -0.02 |
| a1.5 b1 | +0.00 | -0.07 | -0.01 | +0.43 | +0.00 | -0.20 | -0.15 | +0.08 |
| a3 b0 | +0.02 | +0.12 | -0.04 | +0.43 | +0.04 | -0.29 | -0.27 | +0.10 |
| a3 b0.5 | -0.01 | +0.17 | -0.06 | +0.40 | -0.12 | -0.25 | -0.51 | -0.07 |
| a3 b1 | -0.01 | -0.01 | -0.09 | +0.46 | -0.15 | -0.10 | -0.14 | +0.12 |
| pdcfr+ family | +0.37 | +0.27 | +0.30 | +0.44 | +0.44 | -0.17 | +0.18 | +0.21 |

Deciding number (cell alpha 1.5, beta 0, `dcfr`'s own): Spearman -0.07 on half B (90% bootstrap -0.28 to +0.14); P1 needs at least +0.4.

Is the preference a convergence-speed effect? On half B, cell 1.5/0: Spearman of pref 0-4 with the best log10 NashConv over gamma -0.82, with the last iterate's log10 NashConv (gamma 2's run) -0.72; of pure_w (int) with the best log10 NashConv -0.40, with the last iterate's -0.32. Best gamma against the last iterate's log10 NashConv: -0.21 (B), -0.28 (A); on all 192: -0.30.

Best gamma (cell 1.5/0) against the rough profiles' own log10 relative NashConv (how far a cheap run gets): cfr1000 +0.27 (B), +0.15 (A); pdcfr100 +0.39 (B), +0.48 (A). Same for the pdcfr+ family's best gamma: cfr1000 +0.31 (B), +0.06 (A); pdcfr100 -0.20 (B), -0.24 (A).

The least mixed probability (min_mixed) against the best gamma, per cell, half B / half A:

| Cell | star_int | star (vertex) | pdcfr100 | cfr1000 | delta_b (star_int) |
|---|---|---|---|---|---|
| a1 b0 | -0.05 / +0.06 | +0.14 / +0.02 | -0.19 / -0.07 | +0.02 / +0.03 | +0.01 / +0.09 |
| a1 b0.5 | -0.18 / -0.03 | -0.14 / -0.00 | -0.06 / -0.09 | +0.13 / +0.10 | -0.01 / -0.03 |
| a1 b1 | +0.20 / +0.58 | +0.42 / +0.62 | +0.41 / +0.58 | +0.19 / +0.44 | +0.39 / +0.61 |
| a1.5 b0 | -0.39 / -0.42 | -0.44 / -0.51 | -0.29 / -0.41 | +0.10 / -0.26 | -0.37 / -0.42 |
| a1.5 b0.5 | -0.47 / -0.39 | -0.37 / -0.44 | -0.33 / -0.37 | -0.01 / -0.19 | -0.40 / -0.38 |
| a1.5 b1 | -0.15 / +0.21 | +0.04 / +0.01 | +0.06 / +0.05 | +0.07 / +0.13 | +0.03 / +0.25 |
| a3 b0 | -0.27 / -0.41 | -0.24 / -0.29 | -0.28 / -0.30 | -0.02 / -0.11 | -0.25 / -0.40 |
| a3 b0.5 | -0.51 / -0.48 | -0.49 / -0.38 | -0.47 / -0.35 | -0.11 / -0.28 | -0.57 / -0.44 |
| a3 b1 | -0.14 / +0.07 | -0.12 / +0.02 | +0.10 / +0.08 | +0.01 / -0.01 | -0.05 / +0.06 |
| pdcfr+ family | +0.18 / +0.06 | +0.19 / +0.09 | +0.10 / +0.12 | -0.08 / -0.06 | +0.15 / +0.11 |

On all 96 games of each half, with `lab features`' solved strategy (1 - mix_share as the pure share, unweighted; and its reach-weighted entropy):

| Cell | 1 - mix_share, B (96) | 1 - mix_share, A (96) | entropy, B | entropy, A |
|---|---|---|---|---|
| a1 b0 | +0.07 | +0.13 | -0.25 | -0.16 |
| a1 b0.5 | +0.04 | -0.08 | -0.14 | +0.12 |
| a1 b1 | -0.23 | -0.29 | +0.15 | +0.28 |
| a1.5 b0 | -0.10 | -0.09 | -0.08 | -0.02 |
| a1.5 b0.5 | -0.05 | -0.05 | -0.10 | -0.05 |
| a1.5 b1 | -0.04 | -0.14 | -0.10 | +0.08 |
| a3 b0 | +0.03 | -0.01 | -0.28 | -0.15 |
| a3 b0.5 | -0.02 | +0.09 | -0.10 | -0.22 |
| a3 b1 | -0.06 | -0.07 | -0.06 | -0.03 |
| pdcfr+ family | +0.22 | +0.17 | -0.14 | -0.29 |

The best (alpha, beta) per game over the 36 rules, against the pure share at star_int (half B / A):

- alpha: -0.08 / +0.22; beta: +0.20 / -0.19; gamma of the best rule: +0.07 / -0.11.
- Best rule's alpha on the 192: 1: 59, 1.5: 88, 3: 45; beta: 0: 138, 0.5: 39, 1: 15; gamma: 0: 0, 1: 34, 2: 59, 4: 99.

How much gamma matters at alpha 1.5, beta 0: the median spread over gamma (worst / best) is 42.4x on the mixed games and 5.21e+10x on the degenerate; the per-game best gamma beats gamma 2 by 1.38x (geometric mean, mixed) and 1.53e+04x (degenerate).

## P2: games that mix only where reach is under 1%

Qualifying games (every infoset where the equilibrium mixes has total reach under 0.01): 4 at the LP vertex (`liars-dice:sides=2:dice=1-1:wild=0`, `signal:seed=27`, `signal:seed=38`, `signal:seed=45`; all mix nowhere, a pure equilibrium), 0 at the relative-interior equilibrium. With 5% instead of 1% the vertex adds 1: `ocp`.

Discounted rules' advantage over plain CFR (log10 NashConv of `cfr` minus the rule's; shown as the ratio):

| Rule | Degenerate median (84) | Mixed median (192) | Mixed, not qualifying (median) | Qualifying (vertex), each | 5% set, each |
|---|---|---|---|---|---|
| dcfr:1.5:0:2 | 3.88e+06 | 57.1 | 57.7 | 1.33, 1.89, 2.98e+05, 14.7 | 57 |
| dcfr:1.5:0:4 | 5.44e+10 | 44.9 | 47 | 0.853, 1.15, 1.21e+10, 8.95 | 43.6 |
| dcfr:3:0:4 | 5.33e+10 | 21.7 | 22.4 | 0.482, 1.73, 3.86e+09, 1.52 | 9.71 |
| best of 36 | 5.89e+10 | 99 | 108 | 39.1, 8.54, 1.98e+10, 24.2 | 95.6 |

Last iterates of plain CFR on the qualifying games (relative NashConv at 5,000; degenerate games reach 1e-12): `liars-dice:sides=2:dice=1-1:wild=0` 5.1e-02, `signal:seed=27` 7.0e-03, `signal:seed=38` 3.1e-05, `signal:seed=45` 2.8e-02.

Over the 192: Spearman of the `dcfr` advantage with plain CFR's last-iterate log10 NashConv at 5,000 -0.11, with `dcfr`'s own last iterate -0.79.

Over the 136: Spearman of the `dcfr` advantage with the vertex's mixed_reach_max -0.38, with pure_w (interior) +0.46, with pure_nc (interior) -0.26, with min_mixed (vertex) -0.40.

## P3: best gamma under outcome sampling

dcfr:2:0.5:G, G in {0, 1, 2, 4}, os:0.6/predict, clock 1,000, 1e8 nodes, 8 seeds; 67 games of half B (and 69 of half A) of the 136. Score: median over seeds of log10 relative NashConv.

Best gamma: 0: 14 / 1: 62 / 2: 8 / 4: 7 / tie 45. Median spread over gamma (worst / best): 1.37x; games where 80% of seed resamples pick the same best gamma: 51 of 136.

Geometric mean over games of each gamma's NashConv relative to gamma 1 (E4's default `dcfr:2:0.5:1`): G 0: 1.26, G 1: 1, G 2: 1.05, G 4: 1.2.

| Trait (star_int unless said) | Spearman with sampled best gamma, B | A | pref (log NC G0 - G4), B | Full passes (cell 1.5/0) on the same games, B |
|---|---|---|---|---|
| pure_w | +0.22 | +0.25 | +0.24 | -0.07 |
| entropy_w | -0.37 | -0.37 | -0.31 | -0.20 |
| min_mixed | -0.16 | -0.07 | -0.21 | -0.39 |
| pure_nc | -0.21 | -0.26 | -0.33 | +0.13 |
| pure_w (vertex) | +0.14 | +0.23 | +0.15 | -0.20 |

Deciding number: Spearman +0.22 (90% bootstrap -0.00 to +0.42) on 67 games of half B; P3 says under 0.2 in absolute value.

Sampled best gamma against full-pass best gamma (cell 1.5/0) on these games: Spearman +0.27; against the sampled spread's size: games where gamma matters at least 1.5x: 37.

Convergence-speed check: sampled best gamma against the best sampled log10 NashConv -0.27 (B), -0.17 (A); entropy_w against that level +0.05 (B). Restricted to the games whose best gamma is stable (80% of resamples): Spearman with pure_w +0.09, with entropy_w -0.25 (51 games, both halves).

On both halves together (136 games): Spearman with pure_w +0.24 (90% bootstrap +0.09 to +0.39); with entropy_w -0.38 (-0.50 to -0.25); full passes' best gamma (cell 1.5/0) on the same games: pure_w -0.00, entropy_w -0.23.

## P4: gamma set from the pure share of a rough profile

Rule: alpha 1.5, beta 0 (as `dcfr`), gamma = G_lo where the pure share at the rough profile is below tau, else G_hi; (tau, G_lo, G_hi) chosen on half A of the 136 by the geometric mean against `dcfr` (gamma 2), reported on half B. A second form fits the predictive family's gamma (against `pdcfr+`, gamma 5) the same way.

| Profile and trait | Family | Fitted (tau, G_lo, G_hi) | Half A gain | Half B: vs default | B: losses (>1.01x) | B: best fixed gamma (from A) vs default | B: rule vs best fixed |
|---|---|---|---|---|---|---|---|
| cfr1000 pure_w | dcfr | (0.224, 4, 2) | 1.15x | 0.91x | 27 of 67 | 0.938x (G 4) | 0.97x |
| cfr1000 pure_w | pdcfr+ | (-1, 0, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| cfr1000 pure999_w | dcfr | (0.224, 4, 2) | 1.15x | 0.91x | 27 of 67 | 0.938x (G 4) | 0.97x |
| cfr1000 pure999_w | pdcfr+ | (-1, 0, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| pdcfr100 pure_w | dcfr | (0.796, 2, 4) | 1.14x | 0.975x | 8 of 67 | 0.938x (G 4) | 1.04x |
| pdcfr100 pure_w | pdcfr+ | (-1, 0, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| star_int pure_w | dcfr | (0.536, 2, 4) | 1.13x | 1.1x | 13 of 67 | 0.938x (G 4) | 1.18x |
| star_int pure_w | pdcfr+ | (-1, 0, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| cfr1000 nash_conv | dcfr | (0.000575, 2, 4) | 1.21x | 1.11x | 11 of 67 | 0.938x (G 4) | 1.18x |
| cfr1000 nash_conv | pdcfr+ | (-1, 0, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| pdcfr100 nash_conv | dcfr | (2.16e-13, 4, 2) | 1.17x | 1.14x | 2 of 67 | 0.938x (G 4) | 1.21x |
| pdcfr100 nash_conv | pdcfr+ | (-1, 0, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| star_int min_mixed | dcfr | (0.122, 4, 1) | 1.21x | 0.923x | 36 of 67 | 0.938x (G 4) | 0.984x |
| star_int min_mixed | pdcfr+ | (1.02e-06, 4, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| pdcfr100 min_mixed | dcfr | (0.169, 4, 1) | 1.21x | 0.849x | 44 of 67 | 0.938x (G 4) | 0.906x |
| pdcfr100 min_mixed | pdcfr+ | (-1, 0, 5) | 1x | 1x | 0 of 67 | 1x (G 5) | 1x |
| cfr1000 min_mixed | dcfr | (0.00121, 4, 2) | 1.17x | 1.07x | 19 of 67 | 0.938x (G 4) | 1.15x |
| cfr1000 min_mixed | pdcfr+ | (0.00102, 4, 5) | 1x | 0.937x | 2 of 67 | 1x (G 5) | 0.937x |

Gains are the default's NashConv over the rule's (above 1 is better). The deciding row is cfr1000 pure_w, dcfr. The nash_conv and min_mixed rows are exploratory (not a prediction): gamma from how far the rough profile is from equilibrium, or from its least mixed probability.
The oracle (each game's best gamma, chosen after the fact) gains 1.34x over `dcfr` on half B's 67 and 1.15x over `pdcfr+` in its family.

