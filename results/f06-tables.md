# Topic 06 follow-ups

Written by analysis/f06_followups.py. Scores: the average's NashConv over the payoff range at 5,000 iterations (`lab run`'s nash_conv), log10, floored at 2e-15 (the README's floor; `f2`) and at 1e-15 (topic 06's; `f1`). A game's best gamma is topic 06's: the mean of the gammas whose score is within TIE of the best (TIE 0.01 log10 as topic 06, and log10 1.25 = 0.097 as the rounding re-check's tie for plain rules). Copies: `old` is topic 06's run; `1`, `up` and `down` are the fixed binary's runs on the game as it is and scaled by 1 +- 1e-10. Bands: 20,000 draws, each picking one copy per game and rule at random; the 5-95% range of the set's geometric mean (analysis/rep_tables.py's method). 

## Follow-up 1: the close calls on rounding copies

`dcfr`'s cell dcfr:1.5:0:G (G 0, 1, 2, 4) and `pdcfr+` on the 192 mixed games at 5,000 iterations, full passes. Copies: `1`, `up`, `down` (fixed binary, precise scoring); `old` is topic 06's run (pre-fix binary, `--jobs N`, plain scoring).

### Agreement across copies (floor f2)

| Rule | Games | New copies within 0.01 (log10) | within log10 1.25 | largest spread over new copies (game) | `1` vs `old` within 0.01 | within log10 1.25 |
|---|---|---|---|---|---|---|
| `dcfr:1.5:0:0` | 192 | 178 (93%) | 192 (100%) | 0.06 (signal:seed=60) | 192 (100%) | 192 |
| `dcfr:1.5:0:1` | 192 | 122 (64%) | 156 (81%) | 0.80 (signal:seed=27) | 192 (100%) | 192 |
| `dcfr:1.5:0:2` | 192 | 121 (63%) | 144 (75%) | 0.81 (signal:seed=27) | 192 (100%) | 192 |
| `dcfr:1.5:0:4` | 192 | 119 (62%) | 139 (72%) | 0.80 (signal:seed=27) | 192 (100%) | 192 |
| `dcfr:2.3:-:5+/predict` | 192 | 156 (81%) | 177 (92%) | 4.49 (signal:seed=55) | 192 (100%) | 192 |

All five rules: 696 of 960 game-rule pairs (72.5%) agree to 0.01 over the three new copies; 960 (100.0%) between copy `1` and topic 06's run (largest difference 0.0045 in log10). The prediction asks for 95%.

### Agreement across copies (floor f1)

| Rule | Games | New copies within 0.01 (log10) | within log10 1.25 | largest spread over new copies (game) | `1` vs `old` within 0.01 | within log10 1.25 |
|---|---|---|---|---|---|---|
| `dcfr:1.5:0:0` | 192 | 178 (93%) | 192 (100%) | 0.06 (signal:seed=60) | 192 (100%) | 192 |
| `dcfr:1.5:0:1` | 192 | 122 (64%) | 156 (81%) | 0.80 (signal:seed=27) | 192 (100%) | 192 |
| `dcfr:1.5:0:2` | 192 | 121 (63%) | 144 (75%) | 0.81 (signal:seed=27) | 192 (100%) | 192 |
| `dcfr:1.5:0:4` | 192 | 119 (62%) | 139 (72%) | 0.80 (signal:seed=27) | 192 (100%) | 192 |
| `dcfr:2.3:-:5+/predict` | 192 | 151 (79%) | 176 (92%) | 4.49 (signal:seed=55) | 192 (100%) | 192 |

All five rules: 691 of 960 game-rule pairs (72.0%) agree to 0.01 over the three new copies; 960 (100.0%) between copy `1` and topic 06's run (largest difference 0.0093 in log10). The prediction asks for 95%.

Games where any of dcfr:1.5:0:{1,2,4} moves by more than 0.01 over the new copies (f2), by family: duel 8 of 39, goofspiel 11 of 24, kuhn 3 of 18, leduc 11 of 16, liars-dice 3 of 9, matrix 1 of 19, ocp 1 of 1, signal 37 of 66.

### The per-game best gamma (cell 1.5/0, floor f2)

| Tie rule | Copy | Changed against topic 06's run (192) | Half A | Half B |
|---|---|---|---|---|
| 0.01 (topic 06's) | 1 | 0 (0%) | 0 | 0 |
| 0.01 (topic 06's) | up | 27 (14%) | 15 | 12 |
| 0.01 (topic 06's) | down | 25 (13%) | 11 | 14 |
| 0.01 (topic 06's) | the three new copies disagree | 39 (20%) | 19 | 20 |
| log10 1.25 | 1 | 0 (0%) | 0 | 0 |
| log10 1.25 | up | 21 (11%) | 14 | 7 |
| log10 1.25 | down | 17 (9%) | 11 | 6 |
| log10 1.25 | the three new copies disagree | 29 (15%) | 19 | 10 |

The prediction allows the best gamma to change on at most 5% of games (against: more than 10%).

Best gamma 0 / 1 / 2 / 4 / tie on the 192, by copy (tie 0.01): old 0 / 65 / 65 / 43 / 19; 1 0 / 65 / 65 / 43 / 19; up 0 / 64 / 67 / 46 / 15; down 0 / 66 / 65 / 40 / 21. With tie log10 1.25: old 0 / 33 / 9 / 23 / 127; 1 0 / 33 / 9 / 23 / 127; up 0 / 34 / 12 / 22 / 124; down 0 / 34 / 10 / 19 / 129.

### Gamma 2 against gamma 4 under `dcfr`'s alpha/beta

Geometric mean of NashConv(dcfr:1.5:0:4) / NashConv(dcfr:1.5:0:2); below 1: gamma 4 better.

| Floor | Set | `old` | `1` | `up` | `down` | Mean over new copies | 5-95% band (new copies) |
|---|---|---|---|---|---|---|---|
| f2 | half A (96) | 0.937 | 0.937 | 0.96 | 0.955 | 0.951 | 0.911 to 0.99 |
| f2 | half B (96) | 1.12 | 1.12 | 1.12 | 1.13 | 1.12 | 1.08 to 1.17 |
| f2 | all 192 | 1.02 | 1.02 | 1.04 | 1.04 | 1.03 | 1.01 to 1.06 |
| f1 | half A (96) | 0.937 | 0.937 | 0.96 | 0.955 | 0.951 | 0.911 to 0.99 |
| f1 | half B (96) | 1.12 | 1.12 | 1.12 | 1.13 | 1.12 | 1.08 to 1.17 |
| f1 | all 192 | 1.02 | 1.02 | 1.04 | 1.04 | 1.03 | 1.01 to 1.06 |

Topic 06 recorded 0.0131 / 0.0139 of plain CFR's NashConv on half A (gamma 4 ahead, ratio 0.94) and 0.0242 / 0.0216 on half B (gamma 2 ahead, ratio 1.12).

### P1's deciding number and min_mixed's correlation, per copy (cell 1.5/0, tie 0.01, floor f2)

| Copy | best gamma vs pure_w (star_int), half B (67) | half A (69) | vs min_mixed (star_int), B | A | vs min_mixed (pdcfr100), B | A |
|---|---|---|---|---|---|---|
| old | -0.07 | +0.04 | -0.39 | -0.42 | -0.29 | -0.41 |
| 1 | -0.07 | +0.04 | -0.39 | -0.42 | -0.29 | -0.41 |
| up | -0.02 | +0.02 | -0.40 | -0.39 | -0.39 | -0.41 |
| down | -0.05 | +0.09 | -0.33 | -0.39 | -0.22 | -0.40 |

### P4's rule and the oracle ceiling, per copy (floor f2)

P4's rule as topic 06 fitted it: alpha 1.5, beta 0, gamma by a threshold on cfr1000's pure_w, (tau, G_lo, G_hi) chosen on half A of the 136 (69) by the geometric mean against `dcfr`, reported on half B (67). `fit old`: fitted on topic 06's run and applied to each copy; `fit same`: fitted and reported on the same copy. Oracle: each game's best gamma of the four, against `dcfr`, on half B's 67; `cross`: the gamma chosen on another copy (each ordered pair of new copies, averaged).

| Copy | fit old: half-B gain over `dcfr` | losses > 1.01x / > 1.25x (of 67) | fit same: rule | half-B gain | losses > 1.01x | oracle (in-sample) | oracle (cross-copy) |
|---|---|---|---|---|---|---|---|
| old | 0.91x | 27 / 18 | (0.224, 4, 2) | 0.91x | 27 | 1.34x | n/a |
| 1 | 0.91x | 27 / 18 | (0.224, 4, 2) | 0.91x | 27 | 1.34x | 1.32x |
| up | 0.915x | 25 / 17 | (0.224, 4, 2) | 0.915x | 25 | 1.34x | 1.32x |
| down | 0.905x | 28 / 17 | (0.224, 4, 2) | 0.905x | 28 | 1.34x | 1.32x |

Topic 06's fit (on its own run): tau 0.224, gamma 4 below, 2 at or above. Topic 06 recorded 0.91x for the rule and 1.34x for the oracle.

### P2's qualifying games, per copy (floor f2)

`dcfr`'s advantage over plain CFR (NashConv of `cfr` over `dcfr`'s, averages at 5,000), and dcfr:1.5:0:4's. Topic 06's degenerate median (its own run) was 3.9e6 for `dcfr` and 5.4e10 for dcfr:1.5:0:4; within 10x needs 3.9e5 and 5.4e9.

| Game | `dcfr`: old | 1 | up | down | dcfr:1.5:0:4: old | 1 | up | down |
|---|---|---|---|---|---|---|---|---|
| `liars-dice:sides=2:dice=1-1:wild=0` | 1.33 | 1.33 | 1.33 | 1.33 | 0.853 | 0.853 | 0.853 | 0.853 |
| `signal:seed=27` | 1.89 | 1.89 | 16 | 1.04 | 1.15 | 1.15 | 9.63 | 0.63 |
| `signal:seed=38` | 2.98e+05 | 2.98e+05 | 2.98e+05 | 2.98e+05 | 1.21e+10 | 1.21e+10 | 1.21e+10 | 1.21e+10 |
| `signal:seed=45` | 14.7 | 14.7 | 53 | 30.1 | 8.95 | 8.95 | 32.2 | 18.1 |

## Follow-up 2: the joint oracle ceiling

Rules: the 36 dcfr:A:B:G cells and the predictive family dcfr:2.3:-:G+/predict, G in {0, 1, 2, 4, 5} (G 5 is `pdcfr+`): 41. The best fixed rule is chosen on half A of the mixed games from topic 06's run (the only copy of all 41 on half A); gains are the fixed rule's NashConv over the oracle's (each game's best rule), geometric mean over half B's 96. Copies of all 41 on half B: `old`, `up`, `down`. In-sample: the oracle chooses and is scored on the same copy. Cross-copy: it chooses on one copy and is scored on another (the honest ceiling, free of rounding luck). Band: in-sample oracle over draws of one copy per game and rule.

### Floor f2

| Rules | Best fixed on half A (next, gap in log10) | In-sample: old / up / down | Band of the in-sample oracle (5%, median, 95%) | Cross-copy: mean (lowest to highest of the 6 pairs) | Games whose oracle rule is the same in all three copies | Best fixed on half B per copy |
|---|---|---|---|---|---|---|
| all 41 | `dcfr:2.3:-:5+/predict` (`dcfr:2.3:-:4+/predict`, +0.70) | 1.38x / 1.37x / 1.37x | 1.37x, 1.39x, 1.45x | 1.35x (1.35x to 1.37x) | 82 of 96 | old `dcfr:2.3:-:5+/predict`, up `dcfr:2.3:-:5+/predict`, down `dcfr:2.3:-:5+/predict` |
| the 36 dcfr cells | `dcfr:1.5:0:4` (`dcfr:1.5:0:2`, +0.03) | 3.01x / 3.04x / 3x | 3x, 3.1x, 3.19x | 2.8x (2.73x to 2.84x) | 62 of 96 | old `dcfr:1.5:0:2`, up `dcfr:1.5:0:2`, down `dcfr:1.5:0:2` |
| predictive family (5) | `dcfr:2.3:-:5+/predict` (`dcfr:2.3:-:4+/predict`, +0.70) | 1.14x / 1.14x / 1.14x | 1.14x, 1.15x, 1.2x | 1.14x (1.13x to 1.14x) | 93 of 96 | old `dcfr:2.3:-:5+/predict`, up `dcfr:2.3:-:5+/predict`, down `dcfr:2.3:-:5+/predict` |

`pdcfr+` against the oracle over the 36 dcfr cells, half B (geometric mean of NashConv(pdcfr+) / NashConv(oracle)): old 8.05e-06, up 8.29e-06, down 7.55e-06.

### Floor f1

| Rules | Best fixed on half A (next, gap in log10) | In-sample: old / up / down | Band of the in-sample oracle (5%, median, 95%) | Cross-copy: mean (lowest to highest of the 6 pairs) | Games whose oracle rule is the same in all three copies | Best fixed on half B per copy |
|---|---|---|---|---|---|---|
| all 41 | `dcfr:2.3:-:5+/predict` (`dcfr:2.3:-:4+/predict`, +0.75) | 1.38x / 1.38x / 1.37x | 1.37x, 1.39x, 1.45x | 1.35x (1.33x to 1.37x) | 81 of 96 | old `dcfr:2.3:-:5+/predict`, up `dcfr:2.3:-:5+/predict`, down `dcfr:2.3:-:5+/predict` |
| the 36 dcfr cells | `dcfr:1.5:0:4` (`dcfr:1.5:0:2`, +0.03) | 3.01x / 3.04x / 3x | 3x, 3.1x, 3.19x | 2.8x (2.73x to 2.84x) | 62 of 96 | old `dcfr:1.5:0:2`, up `dcfr:1.5:0:2`, down `dcfr:1.5:0:2` |
| predictive family (5) | `dcfr:2.3:-:5+/predict` (`dcfr:2.3:-:4+/predict`, +0.75) | 1.14x / 1.14x / 1.14x | 1.14x, 1.15x, 1.2x | 1.13x (1.12x to 1.14x) | 92 of 96 | old `dcfr:2.3:-:5+/predict`, up `dcfr:2.3:-:5+/predict`, down `dcfr:2.3:-:5+/predict` |

`pdcfr+` against the oracle over the 36 dcfr cells, half B (geometric mean of NashConv(pdcfr+) / NashConv(oracle)): old 6.36e-06, up 6.57e-06, down 5.96e-06.

The prediction: the joint oracle (all 41) gains at most 2x over the best fixed rule on half B; against: more than 3x.

Topic 06's first surprise on the copies: best gamma 0 / 1 / 2 / 4 / tie per alpha/beta cell on half B's 96 (tie 0.01, floor f2).

| Cell | old | up | down |
|---|---|---|---|
| 1/0 | 0 / 2 / 7 / 83 / 4 | 0 / 2 / 5 / 85 / 4 | 0 / 3 / 6 / 81 / 6 |
| 1/0.5 | 0 / 5 / 10 / 74 / 7 | 0 / 5 / 9 / 73 / 9 | 1 / 4 / 9 / 77 / 5 |
| 1/1 | 3 / 36 / 14 / 36 / 7 | 3 / 41 / 6 / 39 / 7 | 4 / 37 / 15 / 36 / 4 |
| 1.5/0 | 0 / 37 / 30 / 17 / 12 | 0 / 37 / 27 / 21 / 11 | 0 / 37 / 28 / 17 / 14 |
| 1.5/0.5 | 0 / 45 / 29 / 14 / 8 | 0 / 43 / 32 / 18 / 3 | 0 / 42 / 35 / 12 / 7 |
| 1.5/1 | 8 / 76 / 9 / 0 / 3 | 4 / 76 / 12 / 1 / 3 | 6 / 78 / 8 / 0 / 4 |
| 3/0 | 0 / 54 / 21 / 11 / 10 | 0 / 54 / 21 / 10 / 11 | 0 / 53 / 24 / 9 / 10 |
| 3/0.5 | 0 / 53 / 28 / 7 / 8 | 0 / 52 / 30 / 6 / 8 | 1 / 52 / 31 / 7 / 5 |
| 3/1 | 3 / 88 / 2 / 1 / 2 | 6 / 84 / 4 / 1 / 1 | 5 / 86 / 4 / 1 / 0 |
| predictive (G 0-4) | 0 / 7 / 6 / 80 / 3 | 0 / 7 / 5 / 81 / 3 | 0 / 7 / 6 / 81 / 2 |

## Follow-up 3: a dynamics trait for gamma

`pdcfr+`'s last iterate (`lab run`'s nash_conv_last) at its checkpoints from 100 to 1,000 (16 a decade, 17 points), on each new copy; the trait is the least-squares slope of log10 relative NashConv against log10 iterations (floored as the scores), and alongside it the slope against iterations (decades per 1,000 iterations). Games at the floor by 100 are left out of the correlations. Outcome: the best gamma in `dcfr`'s cell (1.5/0) on the same copy; the threshold rule (topic 06's P4 fit, with the floor-by-100 games given their own gamma, also chosen on half A) is scored against `dcfr` on half B. Per-game data: results/f06-fu3.csv.

### Floor f2

| Copy | At the floor by 100 (A / B) | Spearman, log-log slope vs best gamma: half A | half B | log-linear slope: A | B | slope up to the floor: A | B | NC at 100: A | B | rule (tau, lo, hi; floor games) | half-B gain over `dcfr` | losses > 1.01x / > 1.25x (of 96) | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 / 1 | +0.08 (n 95) | +0.09 (n 95) | +0.05 | +0.08 | +0.33 | +0.23 | +0.33 | +0.42 | (-6.49, 4, 2; 4) | 1.01x | 29 / 20 | 1.27x |
| up | 1 / 1 | +0.10 (n 95) | +0.11 (n 95) | +0.07 | +0.10 | +0.33 | +0.27 | +0.34 | +0.47 | (-11.7, 4, 2; 4) | 1.07x | 12 / 9 | 1.28x |
| down | 1 / 1 | +0.11 (n 95) | +0.06 (n 95) | +0.09 | +0.06 | +0.33 | +0.20 | +0.30 | +0.45 | (-11.5, 4, 2; 4) | 1.06x | 16 / 11 | 1.28x |

### Floor f1

| Copy | At the floor by 100 (A / B) | Spearman, log-log slope vs best gamma: half A | half B | log-linear slope: A | B | slope up to the floor: A | B | NC at 100: A | B | rule (tau, lo, hi; floor games) | half-B gain over `dcfr` | losses > 1.01x / > 1.25x (of 96) | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 / 1 | +0.09 (n 95) | +0.11 (n 95) | +0.06 | +0.09 | +0.33 | +0.23 | +0.33 | +0.42 | (-6.88, 4, 2; 4) | 1.01x | 28 / 20 | 1.27x |
| up | 1 / 1 | +0.10 (n 95) | +0.13 (n 95) | +0.08 | +0.11 | +0.35 | +0.27 | +0.34 | +0.47 | (-11.9, 4, 2; 4) | 1.07x | 13 / 9 | 1.28x |
| down | 1 / 1 | +0.12 (n 95) | +0.08 (n 95) | +0.10 | +0.06 | +0.34 | +0.20 | +0.30 | +0.45 | (-11.6, 4, 2; 4) | 1.06x | 16 / 11 | 1.28x |

Over the copies (floor f2): the slope averaged over the three copies, the best gamma from the mean of the three copies' scores (tie 0.01, and log10 1.25), games at the floor by 100 in any copy left out:

- tie 0.01: log-log slope +0.12 (A, n 95), +0.07 (B, n 95; 90% bootstrap -0.10 to +0.23); log-linear slope +0.09 (A), +0.06 (B).
- tie log10 1.25: log-log slope +0.20 (A, n 95), +0.12 (B, n 95; 90% bootstrap -0.06 to +0.29); log-linear slope +0.17 (A), +0.11 (B).

Games whose `pdcfr+` last iterate is at the floor (f2) by 1,000: 1 97, up 97, down 97 of 192.

Slopes (log-log, f2, mean over copies, games not at the floor by 100): median -4.33, quartiles -10.63 to -1.10; spread over copies (max - min) median 0.000.

The prediction: Spearman at least 0.4 on both halves, and the threshold rule gains at least 1.1x over `dcfr` on half B with losses on under a quarter of games (24 of 96); against: under 0.2.

## Follow-up 5: is min_mixed a proxy for settling time?

Games in both the 136 and topic 03's 58 LP-solvable stalled games: 39; of them settled under `pdcfr+` (topic 03's T_settle at most 2/3 of the run, as topic 03's follow-up 6): 34. Best gamma: cell 1.5/0, tie 0.01, from the mean of the three new copies' scores (and per copy). Controls: `dcfr`'s last-iterate log10 relative NashConv at 5,000 (mean over the copies) and topic 03's log10 T_settle (`pdcfr+`, results/t03-runs.csv). Partial correlations are Pearson correlations of rank residuals after least squares on the controls' ranks (topic 03's follow-up 6).

| Games | Best gamma from | min_mixed at | controlling for nothing | dcfr's last iterate | log T_settle | both |
|---|---|---|---|---|---|---|
| settled overlap (n 34) | mean of copies | star_int | -0.41 (-0.64 to -0.16) | -0.38 (-0.66 to -0.09) | +0.03 (-0.29 to +0.31) | +0.03 (-0.33 to +0.31) |
| settled overlap (n 34) | mean of copies | pdcfr100 | -0.29 (-0.52 to -0.03) | -0.22 (-0.50 to +0.06) | +0.17 (-0.14 to +0.45) | +0.16 (-0.20 to +0.44) |
| settled overlap (n 34) | copy 1 | star_int | -0.40 (-0.63 to -0.15) | -0.38 (-0.67 to -0.08) | -0.07 (-0.37 to +0.23) | -0.08 (-0.41 to +0.23) |
| settled overlap (n 34) | copy up | star_int | -0.35 (-0.61 to -0.07) | -0.30 (-0.60 to +0.02) | +0.11 (-0.22 to +0.38) | +0.11 (-0.25 to +0.39) |
| settled overlap (n 34) | copy down | star_int | -0.37 (-0.60 to -0.11) | -0.36 (-0.64 to -0.07) | -0.02 (-0.34 to +0.27) | -0.03 (-0.40 to +0.26) |
| settled overlap (n 34) | topic 06's run | star_int | -0.40 (-0.63 to -0.15) | -0.38 (-0.67 to -0.08) | -0.07 (-0.37 to +0.23) | -0.08 (-0.41 to +0.23) |
| all overlap (T_settle censored for unsettled) (n 39) | mean of copies | star_int | -0.42 (-0.62 to -0.18) | -0.39 (-0.63 to -0.12) | -0.11 (-0.39 to +0.19) | -0.12 (-0.42 to +0.19) |
| all overlap (T_settle censored for unsettled) (n 39) | mean of copies | pdcfr100 | -0.37 (-0.58 to -0.12) | -0.33 (-0.57 to -0.06) | -0.06 (-0.35 to +0.28) | -0.07 (-0.39 to +0.29) |
| all overlap (T_settle censored for unsettled) (n 39) | copy 1 | star_int | -0.44 (-0.64 to -0.19) | -0.43 (-0.66 to -0.15) | -0.17 (-0.44 to +0.13) | -0.18 (-0.48 to +0.13) |
| all overlap (T_settle censored for unsettled) (n 39) | copy up | star_int | -0.35 (-0.58 to -0.09) | -0.32 (-0.58 to -0.02) | -0.03 (-0.33 to +0.26) | -0.03 (-0.34 to +0.27) |
| all overlap (T_settle censored for unsettled) (n 39) | copy down | star_int | -0.35 (-0.56 to -0.12) | -0.36 (-0.60 to -0.09) | -0.09 (-0.36 to +0.21) | -0.10 (-0.40 to +0.20) |
| all overlap (T_settle censored for unsettled) (n 39) | topic 06's run | star_int | -0.44 (-0.64 to -0.19) | -0.43 (-0.66 to -0.15) | -0.17 (-0.44 to +0.13) | -0.18 (-0.48 to +0.13) |
| all overlap without signal:seed=30 (n 38) | mean of copies | star_int | -0.41 (-0.62 to -0.15) | -0.38 (-0.64 to -0.10) | -0.11 (-0.39 to +0.19) | -0.12 (-0.43 to +0.19) |
| all overlap without signal:seed=30 (n 38) | mean of copies | pdcfr100 | -0.33 (-0.55 to -0.09) | -0.30 (-0.54 to -0.02) | -0.04 (-0.35 to +0.31) | -0.06 (-0.38 to +0.31) |
| all overlap without signal:seed=30 (n 38) | copy 1 | star_int | -0.43 (-0.64 to -0.17) | -0.42 (-0.67 to -0.13) | -0.18 (-0.46 to +0.13) | -0.19 (-0.49 to +0.12) |
| all overlap without signal:seed=30 (n 38) | copy up | star_int | -0.34 (-0.58 to -0.06) | -0.31 (-0.58 to +0.00) | -0.03 (-0.33 to +0.27) | -0.03 (-0.35 to +0.27) |
| all overlap without signal:seed=30 (n 38) | copy down | star_int | -0.34 (-0.56 to -0.09) | -0.34 (-0.60 to -0.06) | -0.09 (-0.37 to +0.21) | -0.10 (-0.42 to +0.20) |
| all overlap without signal:seed=30 (n 38) | topic 06's run | star_int | -0.43 (-0.64 to -0.17) | -0.42 (-0.67 to -0.13) | -0.18 (-0.46 to +0.13) | -0.19 (-0.49 to +0.12) |

The other way round, log T_settle with the best gamma (mean of copies): settled overlap (n 34): +0.62 plain, +0.51 given min_mixed (+0.24 to +0.71); all overlap (T_settle censored for unsettled) (n 39): +0.53 plain, +0.36 given min_mixed (+0.08 to +0.61).
signal:seed=30 is in the overlap but not settled (T_settle 786242 of 1000000).


On the 136 (and per half), controlling for `dcfr`'s last iterate only (best gamma from the mean of the copies):

| Games | n | min_mixed (star_int) with best gamma | controlling for dcfr's last iterate | min_mixed with dcfr's last iterate | best gamma with dcfr's last iterate |
|---|---|---|---|---|---|
| the 136 | 136 | -0.43 | -0.36 (-0.49 to -0.22) | +0.42 | -0.28 |
| half A (69) | 69 | -0.42 | -0.32 (-0.51 to -0.13) | +0.48 | -0.32 |
| half B (67) | 67 | -0.40 | -0.35 (-0.55 to -0.14) | +0.36 | -0.24 |

On the settled overlap (34): Spearman of min_mixed (star_int) with log T_settle -0.70, with topic 03's delta_b +0.76; best gamma (mean of copies) with log T_settle +0.62, with dcfr's last iterate -0.20; log T_settle with dcfr's last iterate -0.38. Best gamma (mean of copies) 0 / 1 / 2 / 4 / tie on the settled overlap: 0 / 6 / 15 / 10 / 3.

The prediction: min_mixed's correlation (about -0.4) weakens to between -0.2 and 0 once settling is controlled for; against: it stays at -0.35 or stronger.

## Follow-up 4: why the six pure-equilibrium games don't lock in

experiments/f06_pure.py: the pure point from topic 06's local search; each sequence's range over the player's equilibrium set (value held within 1e-9 x range); topic 03's counterfactual gaps at the pure point (ties: gap at most 1e-11 x range, at infosets the point reaches by its own play; `live`: the infoset's opponent-and-chance reach at the point is above 1e-9); plain CFR (topic 03's engine) for 5,000 iterations. Control: the degenerate games with at most 200 sequences a player (61 with a pure point found by the same search; `goofspiel:4:info=winners+depth:6` has none found).

| Game | Free sequences (range > 1e-6) P1 / P2 | of them > 1e-3 | Dimension, lower bound, P1 / P2 | Unplayed reached actions | exact ties (live) | smallest live gap above a tie | CFR last iterate at 5,000: NashConv / L1 to the equilibrium set / L1 to the pure point | lab `cfr` (topic 06's run) last iterate |
|---|---|---|---|---|---|---|---|---|
| `liars-dice:sides=2:dice=1-1:wild=0` | 21 / 16 | 37 | 6 / 5 | 21 | 16 (7) | 0.25 | 0.051 / 0.92 / 15.7 | 0.051 |
| `liars-dice:sides=2:dice=1-2:wild=0` | 19 / 157 | 176 | 2 / 69 | 88 | 74 (12) | 0.125 | 0.031 / 1.01 / 39.8 | 0.031 |
| `signal:seed=12` | 14 / 136 | 150 | 6 / 70 | 61 | 53 (9) | 0.00227 | 0.00011 / 0.00348 / 38.7 | 2.1e-05 |
| `signal:seed=27` | 40 / 40 | 80 | 6 / 10 | 30 | 26 (12) | 0.0625 | 0.016 / 1.63 / 26 | 0.007 |
| `signal:seed=38` | 33 / 107 | 140 | 17 / 56 | 49 | 42 (9) | 0.00926 | 3.1e-05 / 0.00336 / 31.8 | 3.1e-05 |
| `signal:seed=45` | 42 / 42 | 84 | 8 / 12 | 30 | 26 (10) | 0.0312 | 0 / 0 / 20 | 0.028 |

Lab `cfr`'s last iterate at 5,000 on the five copies of results/f06-cfr.csv (relative NashConv; copies below 1e-12):

- `liars-dice:sides=2:dice=1-1:wild=0`: 0.051 to 0.051; 0 of 5 copies below 1e-12.
- `liars-dice:sides=2:dice=1-2:wild=0`: 0.031 to 0.031; 0 of 5 copies below 1e-12.
- `signal:seed=12`: -1.6e-35 to 7.6e-05; 3 of 5 copies below 1e-12.
- `signal:seed=27`: 0.007 to 0.021; 0 of 5 copies below 1e-12.
- `signal:seed=38`: 3.1e-05 to 3.1e-05; 0 of 5 copies below 1e-12.
- `signal:seed=45`: 0.027 to 0.035; 0 of 5 copies below 1e-12.

The six: isolated 0 of 6; an exact tie at a live infoset on 6 of 6; the prediction's condition (not isolated, or an unplayed action with gap under 1e-6) on 6 of 6.

Control (degenerate games, plain CFR's last iterate locks in), by family:

| Family | Games | Not isolated (range > 1e-6) | Not isolated (range > 1e-3) | Exact tie at a live infoset | Prediction's condition holds |
|---|---|---|---|---|---|
| duel | 32 | 15 | 10 | 0 | 15 |
| goofspiel | 4 | 4 | 4 | 4 | 4 |
| kuhn | 1 | 1 | 1 | 1 | 1 |
| liars-dice | 4 | 4 | 4 | 4 | 4 |
| matrix | 1 | 0 | 0 | 0 | 0 |
| signal | 19 | 19 | 19 | 17 | 19 |
| all | 61 | 43 | 38 | 26 | 43 |

Same families as the six: signal 19 degenerate games, not isolated on 19, live tie on 17; liars-dice 4, not isolated on 4.

## E4's degenerate test on rounding copies

Plain `cfr`, 5,000 iterations, full passes, all 276 games, copies 1, up, down, up3, down3 (results/f06-cfr.csv). A game is degenerate when the last iterate's relative NashConv is below 1e-12 (analysis/e4.py).

| Copy | Degenerate | Differs from E4's split |
|---|---|---|
| 1 | 84 | 0 |
| up | 84 | 0 |
| down | 85 | 1 |
| up3 | 85 | 1 |
| down3 | 85 | 1 |

Games whose class depends on the copy: 1; games where some copy differs from E4's split: 1.

| Game | E4's class | Copies degenerate | Last iterate per copy |
|---|---|---|---|
| `signal:seed=12` | mixed | 3 of 5 | 1 2.1e-05, up 7.6e-05, down 9.7e-35, up3 -1.6e-35, down3 6.1e-36 |

