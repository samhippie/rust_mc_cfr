# Topic 01: equilibrium traits at cheap profiles

Written by `analysis/t01_profiles.py` from `experiments/t01_profiles.py`'s results. Profiles: uniform; plain CFR's average after 10, 100, 1,000 iterations; `pdcfr+`'s last iterate after 100; the LP's vertex (star); an interior equilibrium (star_int).

## 1. Each trait at each profile against its value at the equilibrium

Spearman over the 136 games, against the trait at the interior equilibrium. Gaps are taken as `lab features` takes them (every action but one best one, at infosets the profile reaches).

| Trait | uniform | cfr10 | cfr100 | cfr1000 | pdcfr100 | star |
|---|---|---|---|---|---|---|
| gap_near_0.01 | -0.08 | +0.51 | +0.80 | +0.89 | +0.76 | +0.94 |
| gap_near_0.001 | -0.04 | +0.14 | +0.39 | +0.74 | +0.38 | +0.92 |
| gap_median | +0.54 | +0.65 | +0.85 | +0.88 | +0.86 | +0.93 |
| gap_mean | +0.87 | +0.89 | +0.91 | +0.91 | +0.98 | +0.94 |
| belief_H | +0.95 | +0.99 | +1.00 | +1.00 | +1.00 | +1.00 |
| belief_Hn | +0.77 | +0.93 | +0.96 | +0.98 | +0.97 | +0.98 |
| evpi | +0.79 | +0.96 | +0.98 | +0.99 | +0.99 | +0.99 |
| evpi_max | +0.82 | +0.96 | +0.98 | +0.99 | +0.99 | +0.99 |
| support_played | +0.09 | +0.12 | +0.11 | +0.68 | +0.88 | +0.83 |
| support_wouldbe | +0.55 | +0.53 | +0.54 | +0.83 | +0.44 | +0.92 |
| mix_share | +0.29 | +0.29 | +0.32 | +0.82 | +0.89 | +0.84 |

**Medians over the 136 games**

| Trait | uniform | cfr10 | cfr100 | cfr1000 | pdcfr100 | star | star_int |
|---|---|---|---|---|---|---|---|
| gap_near_0.01 | 0.025 | 0.0897 | 0.302 | 0.367 | 0.321 | 0.444 | 0.427 |
| gap_near_0.001 | 0 | 0 | 0.046 | 0.207 | 0.244 | 0.438 | 0.392 |
| gap_median | 0.127 | 0.0829 | 0.0486 | 0.0452 | 0.0409 | 0.0286 | 0.0315 |
| gap_mean | 0.188 | 0.143 | 0.117 | 0.109 | 0.0984 | 0.0888 | 0.0906 |
| belief_H | 1.3 | 1.12 | 1.05 | 1.01 | 1 | 1.01 | 1.01 |
| belief_Hn | 1 | 0.927 | 0.889 | 0.859 | 0.849 | 0.86 | 0.849 |
| evpi | 0.0113 | 0.0249 | 0.0341 | 0.0355 | 0.0356 | 0.0375 | 0.0376 |
| evpi_max | 0.0995 | 0.135 | 0.137 | 0.148 | 0.138 | 0.148 | 0.149 |
| support_played | 1 | 1 | 1 | 0.833 | 0.667 | 0.63 | 0.667 |
| support_wouldbe | 0.453 | 0.462 | 0.511 | 0.649 | 0.571 | 0.667 | 0.674 |
| mix_share | 1 | 1 | 1 | 0.812 | 0.432 | 0.363 | 0.466 |
| nash_conv | 0.193 | 0.0331 | 0.00361 | 0.000424 | 0.000228 | 8.5e-18 | 1e-09 |

**Within families** (Spearman with the interior equilibrium's value; families with at least 10 games)

| Trait | Profile | signal (44) | transformed (32) | duel (29) | matrix (19) | classic (10) |
|---|---|---|---|---|---|---|
| gap_near_0.01 | uniform | -0.36 | +0.39 | +0.05 | -0.08 | -0.56 |
| gap_near_0.01 | cfr100 | +0.61 | +0.88 | +0.79 | +0.74 | +0.21 |
| gap_near_0.01 | cfr1000 | +0.62 | +0.92 | +0.96 | +1.00 | +0.60 |
| gap_near_0.01 | pdcfr100 | +0.50 | +0.65 | +0.94 | +0.68 | +0.65 |
| gap_near_0.001 | uniform | +0.11 | +0.24 | +0.19 | -0.00 | -0.56 |
| gap_near_0.001 | cfr100 | +0.13 | +0.48 | +0.49 | -0.05 | +0.35 |
| gap_near_0.001 | cfr1000 | +0.60 | +0.81 | +0.56 | +0.41 | +0.33 |
| gap_near_0.001 | pdcfr100 | +0.05 | +0.32 | +0.43 | +0.36 | +0.16 |
| gap_median | uniform | -0.05 | +0.67 | +0.34 | +0.20 | -0.23 |
| gap_median | cfr100 | +0.61 | +0.90 | +0.82 | +0.90 | +0.76 |
| gap_median | cfr1000 | +0.63 | +0.91 | +0.94 | +0.97 | +0.92 |
| gap_median | pdcfr100 | +0.69 | +0.83 | +0.88 | +0.89 | +0.78 |
| belief_H | uniform | +0.98 | +0.86 | +0.87 | +0.07 | +0.92 |
| belief_H | cfr100 | +0.99 | +0.98 | +0.96 | +0.97 | +1.00 |
| belief_H | cfr1000 | +1.00 | +0.99 | +0.99 | +1.00 | +0.99 |
| belief_H | pdcfr100 | +1.00 | +0.99 | +0.98 | +1.00 | +0.99 |
| evpi | uniform | +0.82 | +0.63 | +0.73 | +0.12 | +0.93 |
| evpi | cfr100 | +0.98 | +0.97 | +0.95 | +1.00 | +0.94 |
| evpi | cfr1000 | +0.99 | +0.96 | +0.99 | +1.00 | +0.96 |
| evpi | pdcfr100 | +0.99 | +0.97 | +0.98 | +1.00 | +0.92 |
| support_played | uniform | +nan | +nan | +nan | -0.04 | +nan |
| support_played | cfr100 | +0.05 | +0.18 | +0.40 | +0.37 | -0.62 |
| support_played | cfr1000 | +0.46 | +0.72 | +0.67 | +0.76 | +0.88 |
| support_played | pdcfr100 | +0.69 | +0.91 | +0.80 | +0.82 | +0.92 |
| support_wouldbe | uniform | +0.35 | +0.39 | +0.64 | +0.48 | -0.38 |
| support_wouldbe | cfr100 | +0.24 | +0.69 | +0.64 | +0.25 | -0.21 |
| support_wouldbe | cfr1000 | +0.77 | +0.93 | +0.83 | +0.43 | -0.08 |
| support_wouldbe | pdcfr100 | +0.30 | +0.60 | +0.53 | +0.44 | -0.52 |

**The same against the LP's vertex** (gap_near at 1e-2, 1e-3; belief entropy)

| Profile | gap_near_0.01 | gap_near_0.001 | belief_H | support_played |
|---|---|---|---|---|
| uniform | -0.05 | -0.02 | +0.95 | +0.06 |
| cfr10 | +0.50 | +0.21 | +0.99 | +0.11 |
| cfr100 | +0.78 | +0.43 | +0.99 | +0.08 |
| cfr1000 | +0.85 | +0.68 | +1.00 | +0.63 |
| pdcfr100 | +0.71 | +0.33 | +1.00 | +0.76 |
| star_int | +0.94 | +0.92 | +1.00 | +0.83 |

## 2. The support at CFR's 100-iteration average against the equilibrium's

13102 actions at the infosets the interior equilibrium reaches, in 136 games. An equilibrium plays an action when its probability is above 1e-06. The guesses: the actions the average plays with probability above 1e-3 (P3's literal reading, `lab features`' support threshold) or 1e-2, and the would-be support, the actions within 1e-3 of the best at the average. The band: the equilibrium's gap under 0.001 of the payoff range. An action the equilibrium plays has gap 0 there, so a missed one (in the equilibrium's support, not in the guess) is in the band by construction; what P3 can test is the extra ones (in the guess, not in the support).

| Reference | Guess | Misclassified | Missed | Extra | Misclassified in band | Extra in band | Extra under 1e-6 | Per-game median, misclassified in band |
|---|---|---|---|---|---|---|---|---|
| star_int | played > 1e-3 | 3862 (29%) | 18 | 3844 | 3% | 2% | 2% | 0% |
| star_int | played > 1e-2 | 2127 (16%) | 335 | 1792 | 15% | 4% | 3% | 12% |
| star_int | gap < 1e-3 | 2760 (21%) | 2696 | 64 | 88% | 22% | 11% | 100% |
| star | played > 1e-3 | 4350 (33%) | 11 | 4339 | 15% | 15% | 14% | 12% |
| star | played > 1e-2 | 2621 (20%) | 331 | 2290 | 27% | 24% | 22% | 25% |
| star | gap < 1e-3 | 2866 (22%) | 2498 | 368 | 83% | 65% | 61% | 100% |

**The equilibrium's gap at the extra actions** (interior equilibrium; share of the extra actions in each band)

| Guess | Extra | < 1e-6 | 1e-6 to 1e-3 | 1e-3 to 1e-2 | 1e-2 to 0.1 | ≥ 0.1 |
|---|---|---|---|---|---|---|
| played > 1e-3 | 3844 | 2% | 1% | 7% | 40% | 50% |
| played > 1e-2 | 1792 | 3% | 1% | 11% | 51% | 33% |
| gap < 1e-3 | 64 | 11% | 11% | 33% | 30% | 16% |

Over all 3925 actions the interior equilibrium doesn't play: Spearman between the average's probability and the equilibrium's gap -0.40.

## 3. Belief entropy at the equilibrium against uniform play

Labels from the tree. At an infoset with several histories, compare the opponent's (infoset, action) paths to them (the acting player's own path is the same, by perfect recall): paths with the same action indices through different infosets differ only in what the opponent saw of chance (*revealing*: play can reveal private state); different action indices are a hidden action; one path for all leaves beliefs to chance alone. Infosets can be both revealing and hidden-action. Games: revealing if any infoset is.

**Per game, reach-weighted mean belief entropy** (lower / equal / higher at the equilibrium than at uniform, 1e-9 nats)

| Games | Number | Equilibrium | Lower | Equal | Higher |
|---|---|---|---|---|---|
| revealing | 99 | star_int | 93 | 0 | 6 |
| revealing | 99 | star | 93 | 0 | 6 |
| hidden action only | 37 | star_int | 37 | 0 | 0 |
| hidden action only | 37 | star | 37 | 0 | 0 |
| neither (chance only or perfect) | 0 | star_int | 0 | 0 | 0 |
| neither (chance only or perfect) | 0 | star | 0 | 0 | 0 |

**Per infoset** (infosets with several histories that both profiles reach; counts summed over games)

| Infoset label | Equilibrium | Infosets | Lower | Higher | Games with any higher |
|---|---|---|---|---|---|
| revealing | star_int | 5109 | 4629 | 171 | 14 |
| revealing | star | 4035 | 3645 | 129 | 13 |
| both | star_int | 134 | 126 | 8 | 1 |
| both | star | 130 | 122 | 8 | 1 |
| hidden | star_int | 583 | 583 | 0 | 0 |
| hidden | star | 544 | 544 | 0 | 0 |
| chance | star_int | 419 | 0 | 0 | 0 |
| chance | star | 395 | 0 | 0 | 0 |

Revealing games where the interior equilibrium's play does depend on the private state (in some revealing group, the opponent's equilibrium probabilities differ): 99 of 99.

Revealing games where the mean rises most (star_int minus uniform, nats): `leduc+skew:2:883+drop:0.25:838` +0.040, `signal:seed=7` +0.061, `leduc+drop:0.5:452+mistake:30:1:365` +0.088, `leduc+drop:0.5:227` +0.099, `signal:seed=27` +0.106.

## 4. The 100-iteration traits in E9's stall analysis

Outcome: `pdcfr+`'s average NashConv after 5,000 iterations (E9) over the payoff range, log10, floored at 1e-16 (analysis/sharpness.py's column). E9's half split (analysis/e10.py `halves`), restricted to the 136 games: 69 on half A, 67 on half B. Candidates: every trait above at `cfr100` and `pdcfr100`, and each profile's NashConv.

Sharpness on all 136: -0.67 (sharpness.md: -0.67); on half A -0.68; on half B -0.66.

**Each candidate alone** (Spearman with the outcome)

| Candidate | Half A | Half B | All 136 |
|---|---|---|---|
| log_sharpness | -0.68 | -0.66 | -0.67 |
| cfr100:gap_near_0.01 | +0.08 | +0.36 | +0.21 |
| cfr100:gap_near_0.001 | -0.03 | +0.21 | +0.09 |
| cfr100:gap_median | -0.13 | -0.50 | -0.32 |
| cfr100:gap_mean | -0.20 | -0.45 | -0.33 |
| cfr100:belief_H | +0.42 | +0.12 | +0.29 |
| cfr100:belief_Hn | +0.26 | +0.09 | +0.19 |
| cfr100:evpi | -0.07 | -0.28 | -0.17 |
| cfr100:evpi_max | -0.03 | -0.19 | -0.12 |
| cfr100:support_played | -0.34 | -0.15 | -0.25 |
| cfr100:support_wouldbe | +0.06 | +0.01 | +0.05 |
| cfr100:mix_share | -0.12 | +0.11 | -0.02 |
| cfr100:nash_conv | +0.26 | -0.07 | +0.09 |
| pdcfr100:gap_near_0.01 | -0.11 | +0.24 | +0.07 |
| pdcfr100:gap_near_0.001 | -0.38 | -0.20 | -0.29 |
| pdcfr100:gap_median | -0.00 | -0.32 | -0.16 |
| pdcfr100:gap_mean | -0.11 | -0.35 | -0.23 |
| pdcfr100:belief_H | +0.42 | +0.11 | +0.28 |
| pdcfr100:belief_Hn | +0.27 | +0.11 | +0.20 |
| pdcfr100:evpi | -0.05 | -0.28 | -0.17 |
| pdcfr100:evpi_max | -0.02 | -0.20 | -0.12 |
| pdcfr100:support_played | +0.35 | +0.34 | +0.36 |
| pdcfr100:support_wouldbe | -0.25 | -0.19 | -0.20 |
| pdcfr100:mix_share | +0.02 | +0.38 | +0.20 |
| pdcfr100:nash_conv | +0.82 | +0.71 | +0.76 |

**Models chosen on half A** (rank regression on percentile ranks, greedy forward selection by half A's Spearman; reported as the Spearman of the fitted score with the outcome; the gain is half B's Spearman minus |sharpness's| on half B, with a 90% bootstrap interval over B's games)

| Model | Columns | Half A | Half B | Gain on B (5%, 50%, 95%) |
|---|---|---|---|---|
| sharpness alone | `log_sharpness` | +0.68 | +0.66 | +0.00, +0.00, +0.00 |
| sharpness + 1 trait (no NashConv) | `log_sharpness`, `pdcfr100:evpi` | +0.74 | +0.67 | -0.05, +0.01, +0.07 |
| sharpness + 2 traits (no NashConv) | `log_sharpness`, `pdcfr100:evpi`, `cfr100:gap_near_0.01` | +0.78 | +0.75 | +0.02, +0.09, +0.18 |
| sharpness + 1 (with NashConv) | `log_sharpness`, `pdcfr100:nash_conv` | +0.86 | +0.83 | +0.05, +0.17, +0.31 |
| sharpness + 2 (with NashConv) | `log_sharpness`, `pdcfr100:nash_conv`, `pdcfr100:mix_share` | +0.88 | +0.85 | +0.08, +0.19, +0.34 |
| 1 trait, no sharpness (no NashConv) | `cfr100:belief_H` | +0.42 | +0.12 | -0.71, -0.52, -0.36 |
| 2 traits, no sharpness (no NashConv) | `cfr100:belief_H`, `cfr100:gap_near_0.01` | +0.53 | +0.35 | -0.47, -0.30, -0.15 |
| 1, no sharpness (with NashConv) | `pdcfr100:nash_conv` | +0.82 | +0.71 | -0.09, +0.05, +0.22 |
| 2, no sharpness (with NashConv) | `pdcfr100:nash_conv`, `cfr100:support_played` | +0.84 | +0.70 | -0.11, +0.04, +0.21 |

