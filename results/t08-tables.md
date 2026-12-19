# Topic 08: chance, luck and sampling noise from the tree

284 games (E4's 276 and E6's ladder); profiles uniform, `cfr100` (CFR's 100-iteration average), `cfr100_cur` (its current iterate) and, on the 136 LP games, `star` (the LP's vertex). Outcome sampling with epsilon 0.6, as `lab probe` and E4-E8 ran it. Ratios are variance / signal as `lab probe` reports them.

## 0. The exact formula against the lab's sampling

`lab probe --est os:0.6 --warm 0 --samples 100000` (uniform play, no baseline) on all 284 games, against the exact variance at uniform play: probe over exact, min 0.910, 5% 0.984, median 1.0005, 95% 1.013, max 1.162. Lowest: `liars-dice:4+mistake:30:1:896` 0.910, `liars-dice:4+mistake:100:0.5:258` 0.916, `liars-dice:4+mistake:15:0.25:490+skew:1:421` 0.929 (heavy tails: a sample variance falls short of the variance until the rare paths are sampled). Signal over exact signal: 0.99996 to 1.00005; nodes per traversal over exact: 0.988 to 1.012 (the probe prints one decimal). The CFR average's NashConv at 100 iterations against `lab features`' cfr_nc_100: see the P1 section.

**The predictive baseline with the strategy held, given time** (`lab probe --est os:0.6/predict --warm 0 --samples 1000000`, uniform play): variance against the exact no-baseline and oracle-baseline variances, and Phase 6's 10,000-sample probe of the same

| Game | Probe, 1e6 samples | Probe, 1e4 samples (Phase 6) | Oracle (exact) | No baseline (exact) | Model, 1e4 window |
|---|---|---|---|---|---|
| `kuhn` | 3.668 | 3.754 | 3.684 | 13.09 | 3.726 |
| `leduc` | 1195 | 4764 | 1044 | 4764 | 3967 |
| `duel:seed=11` | 0.004175 | 0.0274 | 0.003942 | 1.517 | 0.02453 |
| `liars-dice:sides=3:dice=1-1:wild=1` | 39.06 | 72.89 | 38.24 | 150.2 | 69.25 |
| `goofspiel:3:order=random:info=bids:payoff=points` | 33.13 | 36.4 | 33.05 | 153.5 | 39.71 |

## 1. P1: the exact ratio against `lab probe`'s

Profile check: this CFR's 100-iteration average has NashConv within 1e-6 (relative) of `lab features`' cfr_nc_100 on 272 of 276 corpus games, within 1% on 273; ratio range 0.957-1.000 (the rest are topic 01's tie-order differences).

**Spearman with E8's probe ratio** (os:0.6/predict after 10,000 traversals of sampled CFR, seed 1, as analysis/e8.py reads it). Exact ratio = variance / signal, both summed over every infoset and action of both players, as `lab probe` sums them.

| Profile | Variant | Mixed | Degenerate | Ladder | All |
|---|---|---|---|---|---|
| uniform | oracle baseline (exact) | +0.94 (192) | +0.89 (84) | +0.99 (15) | +0.93 (284) |
| uniform | no baseline (exact) | +0.70 (192) | +0.60 (84) | +0.97 (15) | +0.69 (284) |
| uniform | modelled predictive baseline | +0.92 (192) | +0.87 (84) | +0.98 (15) | +0.91 (284) |
| uniform | external sampling, no baseline | +0.55 (192) | +0.44 (84) | +0.89 (15) | +0.55 (284) |
| cfr100 | oracle baseline (exact) | +0.83 (192) | +0.83 (84) | +0.94 (15) | +0.84 (284) |
| cfr100 | no baseline (exact) | +0.65 (192) | +0.51 (84) | +0.90 (15) | +0.67 (284) |
| cfr100 | modelled predictive baseline | +0.90 (192) | +0.88 (84) | +0.94 (15) | +0.90 (284) |
| cfr100 | external sampling, no baseline | +0.38 (192) | +0.25 (84) | +0.65 (15) | +0.42 (284) |
| cfr100_cur | oracle baseline (exact) | +0.94 (192) | +0.88 (84) | +0.97 (15) | +0.92 (284) |
| cfr100_cur | no baseline (exact) | +0.74 (192) | +0.51 (84) | +0.93 (15) | +0.71 (284) |
| cfr100_cur | modelled predictive baseline | +0.97 (192) | +0.94 (84) | +0.95 (15) | +0.96 (284) |
| cfr100_cur | external sampling, no baseline | +0.41 (192) | +0.27 (84) | +0.73 (15) | +0.42 (284) |

**Ceilings and parts:**

- The probe against itself (seed 1 against seed 2, same convention): mixed +0.98 (192), degenerate +0.96 (84), ladder +0.98 (15).
- Phase 6's probe at warm 0 (uniform play held, 10,000 samples, the baseline learning from zero) against the exact ratio at uniform: oracle baseline (exact) mixed +0.90 (192), degenerate +0.78 (84); no baseline (exact) mixed +0.88 (192), degenerate +0.88 (84); modelled predictive baseline mixed +1.00 (192), degenerate +0.99 (84).
- At cfr100, the signal alone (1 / signal) against the probe ratio: mixed -0.15 (192); the oracle variance alone: +0.59 (192).
- Warm 0 against warm 10,000 probe ratios (both the lab's): mixed +0.92 (192).

**Levels on E7's selection games** (E8's table, with the exact ratios beside it)

| Game | Probe (E8) | Probe, seed 2 | Oracle at cfr100 | No baseline at cfr100 | Model at cfr100 | Model at cfr100_cur | Oracle at uniform |
|---|---|---|---|---|---|---|---|
| `matrix:seed=28` | 0 | 0 | 1 | 26 | 1 | 0 | 2 |
| `matrix:seed=38` | 0 | 0 | 1 | 19 | 1 | 1 | 2 |
| `duel:seed=903+drop:0.5:854` | 1 | 1 | 19827 | 12587391 | 19827 | 21 | 15 |
| `kuhn+mistake:15:0.25:971` | 3 | 2 | 3 | 23 | 3 | 3 | 4 |
| `liars-dice:sides=2:dice=1-1:wild=1` | 6 | 4 | 3 | 21 | 4 | 5 | 9 |
| `duel:seed=24` | 9 | 3 | 14 | 26121 | 20 | 1 | 3 |
| `kuhn:3` | 13 | 16 | 28 | 199 | 28 | 31 | 9 |
| `kuhn` | 13 | 4 | 28 | 199 | 28 | 31 | 9 |
| `goofspiel:3:order=random:info=bids:payoff=points` | 20 | 17 | 8 | 49 | 8 | 16 | 27 |
| `kuhn:5` | 25 | 52 | 45 | 215 | 45 | 48 | 18 |
| `signal:seed=72` | 41 | 18 | 29 | 136 | 30 | 23 | 14 |
| `signal:seed=60` | 65 | 58 | 72 | 899 | 86 | 85 | 76 |
| `kuhn:8` | 65 | 69 | 76 | 315 | 77 | 81 | 32 |
| `liars-dice:sides=3:dice=1-1:wild=1` | 89 | 93 | 43 | 188 | 53 | 67 | 68 |
| `kuhn:13` | 101 | 65 | 121 | 473 | 124 | 127 | 55 |
| `signal:seed=1` | 235 | 187 | 111 | 572 | 190 | 162 | 99 |
| `leduc:ranks=3` | 689 | 792 | 485 | 4814 | 2454 | 1634 | 401 |
| `leduc` | 689 | 766 | 485 | 4814 | 2454 | 1634 | 401 |
| `duel:seed=27` | 910 | 1094 | 594 | 53261 | 9770 | 4060 | 165 |
| `goofspiel:4:order=random:info=bids:payoff=winloss` | 1220 | 1222 | 188 | 1503 | 760 | 1142 | 735 |
| `liars-dice:sides=4:dice=1-1:wild=1` | 1287 | 865 | 354 | 1348 | 763 | 1511 | 369 |
| `leduc:suits=3` | 1393 | 1256 | 508 | 5117 | 3990 | 2625 | 409 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1825 | 1244 | 178 | 1582 | 873 | 3453 | 547 |
| `liars-dice:sides=3:dice=1-2:wild=1` | 2276 | 1951 | 553 | 2947 | 2095 | 3388 | 527 |
| `goofspiel:5:order=fixed:info=bids:payoff=points` | 2949 | 2477 | 126 | 3416 | 1040 | 3660 | 330 |
| `leduc:ranks=4` | 3671 | 1928 | 969 | 8718 | 6585 | 5727 | 618 |
| `leduc:ranks=6` | 9390 | 8011 | 1965 | 17854 | 16354 | 23947 | 1100 |
| `leduc:ranks=8` | 10539 | 7315 | 3265 | 29651 | 28611 | 40861 | 1617 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 21145 | 2976 | 800 | 3519 | 2791 | 4542 | 1758 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 25351 | 26825 | 2475 | 11707 | 10833 | 13199 | 7994 |

**E6's ladder, E8's probe on 8 seeds** (seed 1 is E8's record; seeds 2-8 run here; the seed sets both the sampled CFR run that makes the profile and the probe's samples)

| Game | Seed 1 | Median of 8 | Min | Max | Model at cfr100 | Model at cfr100_cur | Oracle at cfr100 |
|---|---|---|---|---|---|---|---|
| `liars-dice:sides=2:dice=1-1:wild=1` | 6 | 5 | 3 | 10 | 4 | 5 | 3 |
| `kuhn:3` | 13 | 11 | 4 | 18 | 28 | 31 | 28 |
| `goofspiel:3:order=random:info=bids:payoff=points` | 20 | 17 | 15 | 20 | 8 | 16 | 8 |
| `kuhn:5` | 25 | 35 | 25 | 52 | 45 | 48 | 45 |
| `kuhn:8` | 65 | 71 | 57 | 84 | 77 | 81 | 76 |
| `liars-dice:sides=3:dice=1-1:wild=1` | 89 | 85 | 56 | 112 | 53 | 67 | 43 |
| `kuhn:13` | 101 | 114 | 65 | 133 | 124 | 127 | 121 |
| `leduc:ranks=3` | 689 | 762 | 660 | 932 | 2454 | 1634 | 485 |
| `liars-dice:sides=4:dice=1-1:wild=1` | 1287 | 827 | 615 | 2832 | 763 | 1511 | 354 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1825 | 1404 | 1118 | 2029 | 873 | 3453 | 178 |
| `leduc:ranks=4` | 3671 | 2438 | 1758 | 3671 | 6585 | 5727 | 969 |
| `leduc:ranks=6` | 9390 | 5920 | 4311 | 9390 | 16354 | 23947 | 1965 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 21145 | 6628 | 2976 | 21145 | 2791 | 4542 | 800 |
| `leduc:ranks=8` | 10539 | 10330 | 7315 | 13709 | 28611 | 40861 | 3265 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 25351 | 28148 | 21340 | 468229 | 10833 | 13199 | 2475 |

Spearman over the 15, the 8-seed median against: model at cfr100 +0.96 (15), model at cfr100_cur +0.96 (15), oracle at cfr100 +0.96 (15); seed 1 alone against the median +1.00 (15).

## 2. Where outcome sampling's noise comes from (no baseline, cfr100)

Shares of the per-traversal regret variance, summed over slots: each node's between-children variance on the sampled path, by the node's kind and its place relative to the infoset (above: which history is reached, the oracle baseline's whole variance; at: the traverser's sampled action; below: the sampled value, which a perfect baseline removes). Medians over mixed games per family, then the two dice.

| Set | Games | above: chance | above: opponent | above: own | at: own | below: chance | below: opponent | below: own | Oracle / no baseline |
|---|---|---|---|---|---|---|---|---|---|
| classic | 12 | 0.05 | 0.04 | 0.04 | 0.78 | 0.01 | 0.03 | 0.03 | 0.13 |
| dice | 5 | 0.01 | 0.12 | 0.09 | 0.64 | 0.00 | 0.07 | 0.05 | 0.23 |
| duel | 35 | 0.00 | 0.00 | 0.00 | 0.33 | 0.66 | 0.00 | 0.00 | 0.00 |
| goofspiel | 9 | 0.00 | 0.04 | 0.03 | 0.77 | 0.00 | 0.08 | 0.04 | 0.11 |
| ladder (not in the corpus) | 8 | 0.04 | 0.05 | 0.05 | 0.75 | 0.00 | 0.04 | 0.04 | 0.18 |
| matrix | 19 | 0.00 | 0.04 | 0.00 | 0.53 | 0.00 | 0.45 | 0.00 | 0.04 |
| signal | 56 | 0.04 | 0.04 | 0.03 | 0.80 | 0.01 | 0.02 | 0.04 | 0.11 |
| transformed | 56 | 0.03 | 0.04 | 0.04 | 0.78 | 0.00 | 0.02 | 0.03 | 0.14 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 1 | 0.005 | 0.131 | 0.091 | 0.640 | 0.000 | 0.086 | 0.047 | 0.23 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 1 | 0.002 | 0.135 | 0.075 | 0.617 | 0.000 | 0.127 | 0.045 | 0.21 |

Over E4's 192 mixed games (median): chance 0.06, opponent 0.07, own exploration 0.81; games where chance is the largest of the three: 27, the opponent: 6, own: 159. Games with no chance node below any decision (chance-below share exactly 0): 95 of 192.

## 3. P2: chance below decisions and the dice

Percentile of the 5- and 6-sided dice (one die each, wild ones) among E4's 276 games (100 = highest), at cfr100 (uniform in brackets). The 5-sided dice are in the corpus (a mixed game); the 6-sided are only on E6's ladder and are ranked as if added (277 games).

| Measure | 5 sides | 6 sides | Corpus median |
|---|---|---|---|
| chance below: share of the no-baseline variance | 0 (0) | 0 (0) | 0.000101 |
| chance below / signal | 0 (0) | 0 (0) | 0.0375 |
| chance above: share | 39 (27) | 33 (22) | 0.0179 |
| no-baseline variance / signal | 78 (89) | 88 (95) | 372 |
| oracle variance / signal | 94 (99) | 98 (100) | 28.9 |
| model variance / signal | 89 (95) | 95 (97) | 42.8 |
| at the infoset (own sampled action): share | 36 (12) | 34 (11) | 0.725 |
| opponent below: share | 88 (91) | 92 (92) | 0.0179 |
| opponent above: share | 100 (98) | 100 (99) | 0.0302 |
| largest importance weight x payoff (rare_max) | 100 (99) | 100 (100) | 7.62 |
| nodes per OS traversal | 46 (47) | 47 (49) | 5.92 |
| luck share (chance only) | 24 (26) | 24 (26) | 0.796 |

Values at cfr100: `liars-dice:sides=5:dice=1-1:wild=1` chance-below share 0.000, chance-above share 0.0047, no-baseline ratio 3519, oracle ratio 800; `liars-dice:sides=6:dice=1-1:wild=1` chance-below share 0.000, chance-above share 0.0019, no-baseline ratio 11707, oracle ratio 2475.

## 4. P3: rare large payoffs and where external sampling wins

Positives among E4's 192 mixed games (NashConv at 1e8 nodes, median of 5 seeds): default vs its ES twin >= 6x: `liars-dice:4+mistake:100:0.5:258`, `liars-dice:4+mistake:30:1:896`, `liars-dice:4+reveal:0.1+skew:2:998`; any predictive-baseline pair >= 6x: `goofspiel:4:info=winners+mistake:100:1:166`, `liars-dice:4+mistake:100:0.5:258`, `liars-dice:4+mistake:30:1:896`, `liars-dice:4+reveal:0.1+skew:2:998`; `cfr os:0.6` vs `cfr es` >= 6x (no baselines): `kuhn+skew:0.5:662`, `liars-dice:4+mistake:100:0.5:258`, `signal:seed=38`. The best outcome-sampling configuration is never 6x behind the best external-sampling one on a mixed game (max 4.7x); on degenerate games it is on 10 of 84.

**AUC on the mixed games** (P3's measure is `rare_lit`: max over traversers and terminals of the terminal's reach under sigma over its outcome-sampling probability, times |payoff| over the range)

| Measure | Profile | default vs its ES twin >= 6x | any predictive-baseline pair >= 6x | `cfr os:0.6` vs `cfr es` >= 6x (no baselines) | Spearman with log(default / ES twin) |
|---|---|---|---|---|---|
| rare large payoff (as defined) | cfr100 | 0.74 | 0.80 | 0.61 | +0.17 (192) |
| rare large payoff (as defined) | uniform | 0.40 | 0.40 | 0.40 | -0.17 (192) |
| largest abs. payoff / sampling probability (unweighted) | cfr100 | 0.99 | 0.97 | 0.60 | +0.07 (192) |
| largest abs. payoff / sampling probability (unweighted) | uniform | 0.99 | 0.97 | 0.65 | +0.13 (192) |
| largest terminal's share of E[Y^2] | cfr100 | 0.41 | 0.38 | 0.58 | -0.27 (192) |
| largest terminal's share of E[Y^2] | uniform | 0.28 | 0.29 | 0.53 | -0.21 (192) |
| no-baseline variance / signal | cfr100 | 0.57 | 0.52 | 0.45 | +0.17 (192) |
| no-baseline variance / signal | uniform | 0.67 | 0.63 | 0.41 | +0.05 (192) |
| model variance / signal | cfr100 | 0.71 | 0.67 | 0.49 | +0.30 (192) |
| model variance / signal | uniform | 0.73 | 0.71 | 0.50 | +0.18 (192) |
| oracle variance / signal | cfr100 | 0.71 | 0.69 | 0.49 | +0.34 (192) |
| oracle variance / signal | uniform | 0.82 | 0.80 | 0.56 | +0.29 (192) |
| OS / ES variance x nodes (no baselines) | cfr100 | 0.80 | 0.79 | 0.85 | +0.31 (192) |
| OS / ES variance x nodes (no baselines) | uniform | 0.87 | 0.83 | 0.70 | +0.26 (192) |

Ranks of the default's positives among the 192 (1 = highest), at cfr100: `liars-dice:4+mistake:100:0.5:258`: rare_lit 62, rare_max 3, r_os 61, cost ratio 15; `liars-dice:4+mistake:30:1:896`: rare_lit 53, rare_max 4, r_os 69, cost ratio 28; `liars-dice:4+reveal:0.1+skew:2:998`: rare_lit 37, rare_max 5, r_os 122, cost ratio 75.

Within the 9 mixed games built on liar's dice, ranks (1 = highest) of rare_max: `liars-dice:4+mistake:100:0.5:258` 3, `liars-dice:4+mistake:30:1:896` 4, `liars-dice:4+reveal:0.1+skew:2:998` 5, `liars-dice:4+reveal:0.5` 6, `liars-dice:sides=2:dice=1-1:wild=0` 9, `liars-dice:sides=2:dice=1-2:wild=0` 8, `liars-dice:sides=3:dice=1-2:wild=1` 2, `liars-dice:sides=4:dice=1-1:wild=1` 7, `liars-dice:sides=5:dice=1-1:wild=1` 1; rare_lit's AUC within them (default set): 0.33, rare_max's 0.67. An indicator for 'built on liar's dice' alone has AUC 0.98 on the 192.

## 5. P4 and luck: luck share against full-pass difficulty

The 136 LP games; outcome: E9's `pdcfr+` average NashConv after 5,000 iterations over the range (log10, floor 1e-16), E9's half split restricted to the 136 (69 on A, 67 on B). Controls: size (log total sequences, or log nodes) and sharpness (analysis/sharpness.py). Partial Spearman: ranks, controls' ranks removed by least squares from both.

| Luck measure | Profile | Raw: A | Raw: B | Partial (sequences, sharpness): A | B | All | Partial (nodes, sharpness): B |
|---|---|---|---|---|---|---|---|
| chance only | cfr100 | +0.12 (69) | +0.36 (67) | -0.04 (69) | -0.08 (67) | -0.08 (136) | -0.06 (67) |
| chance only | star | +0.01 (69) | +0.27 (67) | -0.10 (69) | -0.04 (67) | -0.08 (136) | -0.04 (67) |
| chance only | uniform | -0.06 (69) | +0.23 (67) | -0.08 (69) | -0.17 (67) | -0.13 (136) | -0.13 (67) |
| mixing (P1 + P2) | cfr100 | -0.11 (69) | -0.36 (67) | +0.04 (69) | +0.08 (67) | +0.08 (136) | +0.05 (67) |
| mixing (P1 + P2) | star | -0.01 (69) | -0.27 (67) | +0.10 (69) | +0.04 (67) | +0.08 (136) | +0.03 (67) |
| mixing (P1 + P2) | uniform | +0.06 (69) | -0.23 (67) | +0.08 (69) | +0.17 (67) | +0.13 (136) | +0.12 (67) |
| mixing-too, lower of the two players | cfr100 | +0.17 (69) | +0.36 (67) | -0.02 (69) | -0.07 (67) | -0.06 (136) | -0.05 (67) |
| mixing-too, lower of the two players | star | +0.05 (69) | +0.25 (67) | -0.08 (69) | -0.03 (67) | -0.07 (136) | -0.03 (67) |
| mixing-too, lower of the two players | uniform | +0.02 (69) | +0.21 (67) | -0.02 (69) | -0.16 (67) | -0.09 (136) | -0.13 (67) |
| P1 mixing minus P2 mixing, absolute | cfr100 | -0.26 (69) | -0.33 (67) | -0.01 (69) | +0.13 (67) | +0.07 (136) | +0.11 (67) |
| P1 mixing minus P2 mixing, absolute | star | -0.13 (69) | -0.15 (67) | +0.08 (69) | +0.13 (67) | +0.09 (136) | +0.12 (67) |
| P1 mixing minus P2 mixing, absolute | uniform | -0.11 (69) | -0.18 (67) | +0.00 (69) | +0.16 (67) | +0.08 (136) | +0.14 (67) |

Controls against the outcome (Spearman, half B): sharpness -0.66 (67), log sequences +0.14 (67). Luck (chance only) at cfr100 against size: +0.08 (136), against sharpness -0.42 (136). Luck at cfr100 against luck at star: +0.86 (136); at uniform against star: +0.69 (136).

**Luck shares over E4's corpus** (median; chance only, P1 mixing, P2 mixing; the mixing-too variant for player i is chance + the opponent's mixing; their mean over the two players is (1 + chance) / 2, so it ranks games as the chance-only share does)

| Family | Set | Games | uniform: chance | cfr100: chance | cfr100: P1 mixing | cfr100: P2 mixing | cfr100: mixing-too, lower player |
|---|---|---|---|---|---|---|---|
| classic | mixed | 12 | 0.38 | 0.83 | 0.10 | 0.07 | 0.90 |
| dice | mixed | 5 | 0.00 | 0.14 | 0.49 | 0.31 | 0.51 |
| dice | degenerate | 9 | 0.00 | 0.68 | 0.24 | 0.04 | 0.69 |
| duel | mixed | 35 | 0.98 | 0.99 | 0.00 | 0.01 | 0.99 |
| duel | degenerate | 35 | 0.92 | 1.00 | 0.00 | 0.00 | 1.00 |
| goofspiel | mixed | 9 | 0.00 | 0.00 | 0.12 | 0.87 | 0.13 |
| goofspiel | degenerate | 11 | 0.00 | 0.00 | 0.36 | 0.64 | 0.36 |
| matrix | mixed | 19 | 0.00 | 0.00 | 0.01 | 0.99 | 0.01 |
| matrix | degenerate | 1 | 0.00 | 0.00 | 0.19 | 0.81 | 0.19 |
| signal | mixed | 56 | 0.34 | 0.77 | 0.13 | 0.10 | 0.86 |
| signal | degenerate | 14 | 0.34 | 0.72 | 0.16 | 0.08 | 0.81 |
| transformed | mixed | 56 | 0.19 | 0.72 | 0.11 | 0.15 | 0.78 |
| transformed | degenerate | 14 | 0.15 | 0.65 | 0.14 | 0.06 | 0.80 |

## 6. P5: E8's rule with the exact ratio

E8's procedure (analysis/e8.py): threshold chosen by the lowest geometric mean on E7's 27 selection games (seeds 1-5), tested on E5's 37 held-out games (seeds 11-15); `/predict` below the threshold, `/guess:base:0.3` above. Only the noise measure changes; the runs are E5's and E7's.

| Noise measure | Threshold | Held out: geo. mean | 95% interval | Worst | Picks `/predict` | Selection games | Rank corr. with `/predict` over `/guess`, selection | held out |
|---|---|---|---|---|---|---|---|---|
| probe (E8) | 65 | 0.66 | 0.56-0.76 | 1.26 | 24 of 37 | 0.77 | +0.59 | +0.59 |
| exact: oracle at cfr100 | 74 | 0.66 | 0.57-0.77 | 1.26 | 23 of 37 | 0.76 | +0.63 | +0.57 |
| exact: model at cfr100 | 59 | 0.66 | 0.57-0.77 | 1.26 | 21 of 37 | 0.76 | +0.57 | +0.61 |
| exact: os at cfr100 | 260 | 0.69 | 0.59-0.80 | 1.40 | 18 of 37 | 0.76 | +0.56 | +0.43 |
| exact: model at cfr100_cur | 62 | 0.66 | 0.57-0.76 | 1.26 | 23 of 37 | 0.77 | +0.52 | +0.56 |
| exact: oracle at uniform | 15 | 0.67 | 0.57-0.79 | 1.37 | 17 of 37 | 0.77 | +0.59 | +0.51 |
| always `/predict` | - | 0.67 | 0.57-0.78 | 1.50 | - | - | - | - |
| always `/guess:base:0.3` | - | 0.81 | 0.72-0.91 | 1.40 | - | - | - | - |
| the better of the two, afterwards | - | 0.62 | 0.53-0.72 | 1.26 | - | - | - | - |

**Other thresholds, oracle at cfr100** (geometric mean of the ratio to the default; held-out worst)

| Threshold | Selection | Held out | Held out, worst |
|---|---|---|---|
| 10 | 0.78 | 0.67 | 1.37 |
| 30 | 0.77 | 0.67 | 1.26 |
| 100 | 0.77 | 0.67 | 1.26 |
| 300 | 0.78 | 0.66 | 1.41 |
| 1000 | 0.86 | 0.66 | 1.41 |
| 3000 | 0.90 | 0.67 | 1.50 |
| 10000 | 0.90 | 0.67 | 1.50 |
| 30000 | 0.90 | 0.67 | 1.50 |
