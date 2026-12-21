# Topic 02 follow-ups

136 LP-solvable mixed games (results/sharpness.csv); sharpness is analysis/sharpness.py's. Fixed lab binary (target-alt2, 5ff558e), precise NashConv unless a row says otherwise.

## Follow-up 1. The run slope's elasticity on sharpness: restart rule against plain `pdcfr+`

analysis/t02_sharpness.py's predeclared window and linear-phase test, unchanged (window: the last 20% of the run before the curve reaches 1e-13 of the range, or of the whole budget; linear: at least 5 checkpoints, OLS slope negative, R^2 >= 0.9, fitted drop >= 0.2 decades). Curve: the running minimum of log10(NashConv / range) of the better of the average and the last iterate (the restart rule, as in P2) or of the last iterate (plain `pdcfr+`, the follow-up's primary). Elasticity: OLS slope of log10 rate on log10 sharpness over the linear games; band: 5-95% over 2,000 bootstrap draws of those games. Plain `pdcfr+` runs: results/f02-curves.csv (`lab run --jobs 1`, 20,000 iterations, 200 checkpoints a decade, precise scoring).

| Run | Budget | Linear games | Reach 1e-13 | Elasticity | 5-95% band | Spearman, linear games | Spearman, every fit |
|---|---|---|---|---|---|---|---|
| restart rule, recorded (old binary, plain scoring) | 5,000 | 73 | 116 | 0.18 | 0.11 to 0.24 | +0.354 | +0.62 |
| restart rule, recorded (old binary, plain scoring) | 20,000 | 77 | 126 | 0.28 | 0.18 to 0.39 | +0.448 | +0.62 |
| restart rule, scale 1 (rep-t02, plain scoring) | 5,000 | 74 | 116 | 0.18 | 0.12 to 0.24 | +0.379 | +0.62 |
| restart rule, scale 1 (rep-t02, plain scoring) | 20,000 | 78 | 126 | 0.28 | 0.18 to 0.37 | +0.467 | +0.62 |
| restart rule, scale 1.0000000001 (rep-t02, plain scoring) | 5,000 | 71 | 116 | 0.17 | 0.09 to 0.23 | +0.340 | +0.62 |
| restart rule, scale 1.0000000001 (rep-t02, plain scoring) | 20,000 | 75 | 126 | 0.27 | 0.17 to 0.37 | +0.438 | +0.62 |
| restart rule, scale 0.9999999999 (rep-t02, plain scoring) | 5,000 | 73 | 116 | 0.18 | 0.11 to 0.25 | +0.362 | +0.61 |
| restart rule, scale 0.9999999999 (rep-t02, plain scoring) | 20,000 | 77 | 126 | 0.28 | 0.18 to 0.37 | +0.455 | +0.62 |
| restart rule, scale 1 (precise scoring) | 5,000 | 74 | 116 | 0.18 | 0.11 to 0.24 | +0.379 | +0.62 |
| restart rule, scale 1 (precise scoring) | 20,000 | 78 | 126 | 0.28 | 0.18 to 0.37 | +0.467 | +0.62 |
| plain `pdcfr+`, last iterate, scale 1 | 5,000 | 102 | 99 | 0.27 | 0.20 to 0.35 | +0.484 | +0.69 |
| plain `pdcfr+`, last iterate, scale 1 | 20,000 | 108 | 109 | 0.39 | 0.29 to 0.49 | +0.555 | +0.69 |
| plain `pdcfr+`, last iterate, scale 1.0000000001 | 5,000 | 101 | 99 | 0.26 | 0.19 to 0.33 | +0.490 | +0.69 |
| plain `pdcfr+`, last iterate, scale 1.0000000001 | 20,000 | 108 | 108 | 0.39 | 0.30 to 0.49 | +0.564 | +0.69 |
| plain `pdcfr+`, last iterate, scale 0.9999999999 | 5,000 | 101 | 100 | 0.27 | 0.19 to 0.35 | +0.474 | +0.69 |
| plain `pdcfr+`, last iterate, scale 0.9999999999 | 20,000 | 108 | 108 | 0.39 | 0.29 to 0.49 | +0.549 | +0.69 |
| plain `pdcfr+`, last iterate without running minimum, scale 1 | 5,000 | 96 | 99 | 0.28 | 0.21 to 0.35 | +0.491 | +0.69 |
| plain `pdcfr+`, last iterate without running minimum, scale 1 | 20,000 | 101 | 109 | 0.37 | 0.29 to 0.46 | +0.557 | +0.69 |
| plain `pdcfr+`, last iterate without running minimum, scale 1.0000000001 | 5,000 | 95 | 99 | 0.26 | 0.19 to 0.33 | +0.495 | +0.69 |
| plain `pdcfr+`, last iterate without running minimum, scale 1.0000000001 | 20,000 | 101 | 108 | 0.37 | 0.28 to 0.46 | +0.566 | +0.69 |
| plain `pdcfr+`, last iterate without running minimum, scale 0.9999999999 | 5,000 | 95 | 100 | 0.26 | 0.19 to 0.32 | +0.476 | +0.69 |
| plain `pdcfr+`, last iterate without running minimum, scale 0.9999999999 | 20,000 | 101 | 108 | 0.37 | 0.28 to 0.46 | +0.550 | +0.69 |
| plain `pdcfr+`, better of average and last, scale 1 | 5,000 | 102 | 99 | 0.32 | 0.24 to 0.41 | +0.514 | +0.69 |
| plain `pdcfr+`, better of average and last, scale 1 | 20,000 | 108 | 109 | 0.45 | 0.34 to 0.55 | +0.589 | +0.69 |
| plain `pdcfr+`, better of average and last, scale 1.0000000001 | 5,000 | 102 | 99 | 0.33 | 0.24 to 0.42 | +0.532 | +0.70 |
| plain `pdcfr+`, better of average and last, scale 1.0000000001 | 20,000 | 108 | 108 | 0.45 | 0.35 to 0.55 | +0.598 | +0.69 |
| plain `pdcfr+`, better of average and last, scale 0.9999999999 | 5,000 | 101 | 100 | 0.31 | 0.22 to 0.39 | +0.502 | +0.69 |
| plain `pdcfr+`, better of average and last, scale 0.9999999999 | 20,000 | 109 | 108 | 0.47 | 0.36 to 0.58 | +0.593 | +0.69 |

**By quarter of sharpness** (scale 1; linear games, and their median rate in decades per 1,000 iterations)

| Quarter | Games | Restart rule 5,000 | Restart rule 20,000 | Plain last 5,000 | Plain last 20,000 |
|---|---|---|---|---|---|
| flattest | 34 | 9, 8.79 | 13, 4.13 | 10, 6.15 | 15, 3.94 |
| second | 34 | 15, 18.4 | 15, 18.4 | 28, 18 | 29, 17.9 |
| third | 34 | 23, 45.8 | 23, 45.8 | 30, 27.6 | 30, 27.6 |
| sharpest | 34 | 27, 43.1 | 27, 43.1 | 34, 64.2 | 34, 64.2 |

**Paired, on the games linear under both rules at the same budget** (restart rule: rep-t02's copy at that scale, plain scoring, for scales other than 1; plain `pdcfr+`: last iterate). Band: 5-95% over 2,000 bootstrap draws of the common games, the difference drawn on the same games.

| Scale | Budget | Common linear games | Restart rule's elasticity | Plain's elasticity | Plain less restart, 5-95% band |
|---|---|---|---|---|---|
| 1 | 5,000 | 66 | 0.08 | 0.27 | +0.18 (+0.09 to +0.29) |
| 1 | 20,000 | 70 | 0.18 | 0.47 | +0.29 (+0.19 to +0.39) |
| 1.0000000001 | 5,000 | 65 | 0.08 | 0.24 | +0.16 (+0.07 to +0.24) |
| 1.0000000001 | 20,000 | 69 | 0.16 | 0.45 | +0.28 (+0.18 to +0.39) |
| 0.9999999999 | 5,000 | 66 | 0.11 | 0.27 | +0.17 (+0.07 to +0.25) |
| 0.9999999999 | 20,000 | 70 | 0.18 | 0.46 | +0.28 (+0.17 to +0.39) |

Games linear under both the restart rule (5,000) and plain `pdcfr+`'s last iterate (20,000), scale 1: 68; plain's rate over the restart rule's, median 1.28 (10th to 90th percentile 0.25 to 1.86). Window ends, plain last iterate at 20,000, linear games: median 501 iterations; restart rule at 5,000: 430.

## Follow-up 3. Are crawler labels stable?

`lab cycle --steps 999 --window 401` with the fixed binary under P6's three rules, on five rounding copies of each of the 136 games (scales 1, 1.0000000001, 0.9999999999, 1.0000000002, 0.9999999998), E16's crawl test as experiments/t02_sharpness.py applies it (results/f02-crawl.csv). Overlap: |A and B| / |A or B| of two runs' crawler sets, pooled over games. Recorded: results/t02-crawl.csv (old binary).

| Rule | Crawlers per copy | Games with crawlers per copy | Overlap between copies (10 pairs): lowest, median, highest | Recorded's overlap with each copy | Crawl in all 5 copies | In all of the first 3 | In any copy | Games with crawlers in all 5 |
|---|---|---|---|---|---|---|---|---|
| quarter (E16's rule) | 217, 237, 235, 226, 211 | 30, 30, 31, 30, 28 | 62%, 64%, 69% | 95%, 68%, 64%, 63%, 71% (recorded 217) | 160 | 171 | 362 | 22 |
| plain `pdcfr+` | 300, 302, 261, 285, 286 | 32, 32, 31, 32, 32 | 78%, 83%, 91% | 93%, 82%, 83%, 91%, 90% (recorded 290) | 246 | 247 | 357 | 28 |
| `gainp` | 208, 200, 224, 223, 195 | 32, 31, 32, 31, 30 | 44%, 50%, 57% | 90%, 51%, 43%, 48%, 46% (recorded 211) | 101 | 112 | 393 | 20 |

**P6 recomputed** (analysis/t02_sharpness.py's test; the pool and own reach from the unscaled copy; 10,000 permutations within games)

| Crawler set | Games with crawlers | Crawlers | With punishability | In the least punishable 10% | Expected by chance | p (as many or more) | p (as few or fewer) | Median percentile of crawlers' punishability |
|---|---|---|---|---|---|---|---|---|
| quarter (E16's rule), recorded (old binary, one run) | 30 | 217 | 211 | 22 (10%) | 24.0 (11%) | 0.708 | 0.372 | 0.50 |
| quarter (E16's rule), fixed binary, unscaled copy only | 30 | 217 | 211 | 22 (10%) | 23.9 (11%) | 0.705 | 0.378 | 0.50 |
| quarter (E16's rule), crawls in all 5 copies | 22 | 160 | 155 | 15 (10%) | 17.5 (11%) | 0.794 | 0.296 | 0.51 |
| quarter (E16's rule), crawls in all of the first 3 copies | 26 | 171 | 166 | 15 (9%) | 18.7 (11%) | 0.871 | 0.196 | 0.52 |
| plain `pdcfr+`, recorded (old binary, one run) | 32 | 290 | 274 | 42 (15%) | 31.1 (11%) | 0.023 | 0.986 | 0.41 |
| plain `pdcfr+`, fixed binary, unscaled copy only | 32 | 300 | 284 | 43 (15%) | 32.4 (11%) | 0.0256 | 0.983 | 0.42 |
| plain `pdcfr+`, crawls in all 5 copies | 28 | 246 | 230 | 35 (15%) | 26.1 (11%) | 0.0317 | 0.982 | 0.43 |
| plain `pdcfr+`, crawls in all of the first 3 copies | 28 | 247 | 231 | 35 (15%) | 26.2 (11%) | 0.0322 | 0.981 | 0.43 |
| `gainp`, recorded (old binary, one run) | 32 | 211 | 211 | 30 (14%) | 24.6 (12%) | 0.13 | 0.912 | 0.42 |
| `gainp`, fixed binary, unscaled copy only | 32 | 208 | 208 | 29 (14%) | 24.2 (12%) | 0.162 | 0.886 | 0.42 |
| `gainp`, crawls in all 5 copies | 20 | 101 | 101 | 14 (14%) | 11.5 (11%) | 0.244 | 0.848 | 0.50 |
| `gainp`, crawls in all of the first 3 copies | 24 | 112 | 112 | 14 (12%) | 13.0 (12%) | 0.41 | 0.701 | 0.52 |

**P6 per copy** (each copy's own crawlers and pool): crawlers in the least punishable 10% / expected; p (as many or more)

| Rule | scale 1 | scale 1.0000000001 | scale 0.9999999999 | scale 1.0000000002 | scale 0.9999999998 |
|---|---|---|---|---|---|
| quarter (E16's rule) | 22 / 23.9; p 0.71 | 23 / 25.7; p 0.76 | 25 / 25.7; p 0.58 | 24 / 24.5; p 0.56 | 20 / 22.9; p 0.79 |
| plain `pdcfr+` | 43 / 32.4; p 0.028 | 45 / 32.3; p 0.011 | 37 / 27.7; p 0.033 | 42 / 30.5; p 0.015 | 43 / 30.6; p 0.0095 |
| `gainp` | 29 / 24.2; p 0.15 | 28 / 22.8; p 0.13 | 28 / 25.1; p 0.3 | 31 / 25.7; p 0.14 | 27 / 22.3; p 0.16 |

**The gain's k against punishability, fixed binary (unscaled copy).** Pooled over 5822 infosets in 136 games, Spearman +0.46; within games (at least 5, 103 games) median +0.21. Recorded: +0.46 pooled, +0.21 within games.

## Follow-up 4. A matched null for P6

Each crawler's 5 nearest non-crawling infosets in the same game that could crawl (own reach above 1e-3 and a punishability), on own reach and regret signal, as percentile ranks over all such infosets (Euclidean distance on the two ranks). Regret signal: the median over the record's 401 iterations of the infoset's largest |instantaneous regret| over the payoff range. Secondary: the same with the regrets' step (the summed |instantaneous regret| over the positive regret sum) as the second covariate. Matched rate: the mean share of the matches in the least punishable 10%. p: 10,000 draws of one match per crawler. Controls must not crawl in any copy; the crawler sets are those that crawl in all 5 copies, and the unscaled copy's alone; covariates from the unscaled copy.

| Rule, crawler set | Matching on | Crawlers | In the least punishable 10% | Matched rate | Ratio | p (as many or more) | p (as few or fewer) | Unmatched chance rate | Median log10 own reach: crawlers, matches, pool | Median log10 second covariate (floor 1e-12): crawlers, matches, pool | Median match distance (percentile points) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| quarter (E16's rule), all 5 copies | own reach, signal | 155 | 15 (10%) | 17.3 (11%) | 0.87 | 0.794 | 0.305 | 11% | -0.37, -0.35, -0.29 | -4.60, -4.31, -3.40 | 3.6 |
| quarter (E16's rule), all 5 copies | own reach, step_rel | 155 | 15 (10%) | 21.3 (14%) | 0.70 | 0.964 | 0.0627 | 11% | -0.37, -0.36, -0.29 | -2.70, -2.11, -1.01 | 2.7 |
| quarter (E16's rule), unscaled copy | own reach, signal | 211 | 22 (10%) | 23.7 (11%) | 0.93 | 0.709 | 0.382 | 11% | -0.37, -0.35, -0.34 | -4.98, -4.74, -3.44 | 3.6 |
| quarter (E16's rule), unscaled copy | own reach, step_rel | 211 | 22 (10%) | 26.7 (13%) | 0.82 | 0.884 | 0.169 | 11% | -0.37, -0.36, -0.34 | -2.84, -2.61, -1.05 | 2.9 |
| plain `pdcfr+`, all 5 copies | own reach, signal | 230 | 35 (15%) | 33.5 (15%) | 1.04 | 0.407 | 0.676 | 11% | -0.33, -0.26, -0.30 | -4.54, -4.53, -3.38 | 3.7 |
| plain `pdcfr+`, all 5 copies | own reach, step_rel | 230 | 35 (15%) | 33.9 (15%) | 1.03 | 0.448 | 0.632 | 11% | -0.33, -0.26, -0.30 | -2.71, -2.61, -1.18 | 2.7 |
| plain `pdcfr+`, unscaled copy | own reach, signal | 284 | 43 (15%) | 42.7 (15%) | 1.01 | 0.514 | 0.565 | 11% | -0.32, -0.26, -0.34 | -4.65, -4.65, -3.37 | 3.6 |
| plain `pdcfr+`, unscaled copy | own reach, step_rel | 284 | 43 (15%) | 42.5 (15%) | 1.01 | 0.503 | 0.576 | 11% | -0.32, -0.26, -0.34 | -2.73, -2.67, -1.17 | 2.9 |
| `gainp`, all 5 copies | own reach, signal | 101 | 14 (14%) | 15.2 (15%) | 0.92 | 0.715 | 0.417 | 11% | -0.37, -0.25, -0.38 | -5.18, -4.91, -3.28 | 4.8 |
| `gainp`, all 5 copies | own reach, step_rel | 101 | 14 (14%) | 17.0 (17%) | 0.82 | 0.859 | 0.228 | 11% | -0.37, -0.25, -0.38 | -3.49, -2.42, -0.96 | 4.0 |
| `gainp`, unscaled copy | own reach, signal | 208 | 29 (14%) | 31.9 (15%) | 0.91 | 0.776 | 0.3 | 12% | -0.36, -0.33, -0.34 | -5.41, -5.40, -3.49 | 4.0 |
| `gainp`, unscaled copy | own reach, step_rel | 208 | 29 (14%) | 35.5 (17%) | 0.82 | 0.928 | 0.105 | 12% | -0.36, -0.32, -0.34 | -3.40, -2.71, -1.07 | 3.9 |

**The regret signal, crawlers and punishability** (unscaled copy; infosets that could crawl)

| Rule | Median percentile of crawlers' signal in their game's pool (all 5 copies) | Spearman of signal with punishability, pooled | Same, within games (median, games with >= 5) |
|---|---|---|---|
| quarter (E16's rule) | 0.42 | +0.43 | +0.42 |
| plain `pdcfr+` | 0.32 | +0.43 | +0.40 |
| `gainp` | 0.35 | +0.43 | +0.40 |

## Follow-up 2. Do plateaus drift along the joint flat direction?

Plateau (fixed before looking): on plain `pdcfr+`'s run curve (results/f02-curves.csv), the longest stretch of at least 500 iterations, starting at iteration 500 or later, over which the running minimum of log10(last iterate's NashConv / range) falls by less than 0.3 decades and stays above -12 (results/f02-plateaus.csv). Copies: scale 1 and 1.0000000001 (plain rule). Games with a plateau: 38 (scale 1), 39 (scale 1.0000000001), of 136.

Drift: the two-iteration midpoint (removes a period-2 cycle) of each player's realisation plan, from `lab cycle` at the plateau's ends (and at three points between, for 4 segments), end less start. Flat direction d, per player: sharpness.py's ranges at 1e-6 and 1e-5 of the range; the sequence whose range grows most, on its faster-growing side; x1 the point nearest star_int (L1) that attains the extreme at 1e-6, x2 the point nearest x1 that attains it at 1e-5; d = x2 - x1. Cosines are over the player's sequences (the empty one left out). Random baseline: 1,000 random realisation plans y (uniform Dirichlet at every infoset), directions y - (midpoint at the plateau's start), their |cos| with d. Error: the midpoint at the start less its L1-nearest point of the player's equilibrium set (within 1e-9 of the range). Hull: the linear space of the equilibrium set's affine hull from star_int's supports (as punishability_lp's); 'off the hull' is the part of a vector orthogonal to it (moving inside the hull costs nothing to first order). Primary: the binding player (the larger growth, whose sharpness is the game's), all plateaus.

Check (results/f02-drift-check.csv): `lab run`'s last iterate at checkpoint t is player 1's iterate at `lab cycle`'s step t with player 2's at step t + 1 (alternating updates). At the 77 plateau starts, that pairing's NashConv matches `lab run`'s to a median relative 7.8e-10 (largest 8.7e-06); both at step t: median 1.6e-02, largest 1.9e+00. So `lab cycle` follows `lab run`'s trajectory.

The flat-direction LPs reproduce sharpness.csv's growth (largest relative gap 6.7e-12). d with outer delta 3e-6 instead of 1e-5: |cos| median 1.000, lowest 0.418.

**The flat directions** (39 games, both players): infosets whose behaviour d changes (at least 1e-3 of its largest change), median 14, range 1 to 67; more than one infoset in 97% of (game, player); binding player: median 15, more than one in 100%. Hull dimension 0 (star_int's supports pin a single point) for 21 of 78 (game, player); share of d's length inside the hull where it isn't: median 0.52.

| Rows | Scale | Plateaus | Median |cos(drift, d)| | Median random |cos(r, d)| | Above the random 90th percentile | Median percentile among random | Median segment |cos| | Median share of the drift inside the hull | Median |cos| off the hull | Median random, off the hull | Median |cos(error, d)| | Median random |cos(r, error)| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| binding player | 1 | 38 | 0.33 | 0.12 | 23 of 38 | 0.96 | 0.33 | 0.32 | 0.44 | 0.16 | 0.32 | 0.12 |
| binding player | 1.0000000001 | 39 | 0.42 | 0.13 | 24 of 39 | 0.97 | 0.32 | 0.34 | 0.47 | 0.16 | 0.26 | 0.13 |
| binding, hull dimension 0 | 1 | 9 | 1.00 | 0.40 | 8 of 9 | 1.00 | 1.00 | 0.00 | 1.00 | 0.40 | 1.00 | 0.38 |
| binding, hull dimension 0 | 1.0000000001 | 9 | 1.00 | 0.38 | 8 of 9 | 1.00 | 1.00 | 0.00 | 1.00 | 0.38 | 1.00 | 0.39 |
| binding, hull dimension > 0 | 1 | 29 | 0.18 | 0.09 | 15 of 29 | 0.91 | 0.18 | 0.43 | 0.30 | 0.10 | 0.14 | 0.08 |
| binding, hull dimension > 0 | 1.0000000001 | 30 | 0.20 | 0.09 | 16 of 30 | 0.93 | 0.20 | 0.48 | 0.27 | 0.11 | 0.16 | 0.09 |
| binding, unique by sharpness.csv's widths | 1 | 6 | 1.00 | 0.31 | 6 of 6 | 1.00 | 1.00 | 0.17 | 1.00 | 0.51 | 1.00 | 0.31 |
| binding, unique by sharpness.csv's widths | 1.0000000001 | 6 | 1.00 | 0.30 | 6 of 6 | 1.00 | 1.00 | 0.17 | 1.00 | 0.51 | 1.00 | 0.30 |
| other player | 1 | 38 | 0.25 | 0.13 | 24 of 38 | 0.99 | 0.21 | 0.03 | 0.43 | 0.16 | 0.25 | 0.15 |
| other player | 1.0000000001 | 39 | 0.29 | 0.13 | 26 of 39 | 1.00 | 0.21 | 0.06 | 0.36 | 0.16 | 0.21 | 0.16 |
| both players | 1 | 76 | 0.28 | 0.13 | 47 of 76 | 0.98 | 0.27 | 0.21 | 0.43 | 0.16 | 0.29 | 0.13 |
| both players | 1.0000000001 | 78 | 0.34 | 0.13 | 50 of 78 | 0.98 | 0.27 | 0.20 | 0.45 | 0.16 | 0.24 | 0.14 |
**Control for the single direction**: the same construction for one sequence drawn at random among the sharper ones (range growing 1e-3 to 0.1 times as fast as the fastest), on the plateaus where the game has such a sequence.

| Rows | Scale | Plateaus with a control | Median |cos(drift, d)| | Median |cos(drift, control)| | d above the control |
|---|---|---|---|---|---|
| binding player | 1 | 33 | 0.21 | 0.34 | 17 of 33 |
| binding player | 1.0000000001 | 34 | 0.28 | 0.32 | 18 of 34 |
| binding, hull dimension 0 | 1 | 5 | 1.00 | 0.52 | 4 of 5 |
| binding, hull dimension 0 | 1.0000000001 | 5 | 1.00 | 0.52 | 5 of 5 |
| binding, hull dimension > 0 | 1 | 28 | 0.16 | 0.30 | 13 of 28 |
| binding, hull dimension > 0 | 1.0000000001 | 29 | 0.18 | 0.25 | 13 of 29 |
| other player | 1 | 34 | 0.21 | 0.18 | 15 of 34 |
| other player | 1.0000000001 | 35 | 0.24 | 0.14 | 18 of 35 |
| both players | 1 | 67 | 0.21 | 0.27 | 32 of 67 |
| both players | 1.0000000001 | 69 | 0.24 | 0.25 | 36 of 69 |

**Which way the drift goes** (results/f02-drift-sign.csv): the signed cosine of the drift with the error at the plateau's start (negative: towards the L1-nearest equilibrium point), and the error's L1 length at the plateau's end over its start. Binding player.

| Rows | Scale | Plateaus | Median signed cos(drift, error) | Negative | Median |cos(drift, error)| | Median error end / start | Error shrinks | Median drift / error at start (L1) |
|---|---|---|---|---|---|---|---|---|
| binding player | 1 | 38 | -0.91 | 28 of 38 | 0.96 | 0.41 | 24 of 38 | 1.21 |
| binding player | 1.0000000001 | 39 | -0.92 | 27 of 39 | 0.95 | 0.45 | 25 of 39 | 1.24 |
| binding, hull dimension 0 | 1 | 9 | -1.00 | 6 of 9 | 1.00 | 0.37 | 6 of 9 | 1.45 |
| binding, hull dimension 0 | 1.0000000001 | 9 | -1.00 | 7 of 9 | 1.00 | 0.34 | 7 of 9 | 1.42 |
| binding, hull dimension > 0 | 1 | 29 | -0.83 | 22 of 29 | 0.92 | 0.45 | 18 of 29 | 1.16 |
| binding, hull dimension > 0 | 1.0000000001 | 30 | -0.86 | 20 of 30 | 0.93 | 0.46 | 18 of 30 | 1.17 |

Plateaus whose start is already within 1e-4 (L1) of the equilibrium set, binding player, scale 1: 8 of 38; among the others, signed cosine median -0.98, negative in 26 of 30.

**The near-flat span.** The same construction for every sequence whose range grows at least a tenth as fast as the fastest (local sharpness within 10x of the game's; at most the 20 fastest), and the span of those directions. Share: |projection of the drift on the span| / |drift| (the cosine of the angle to the span); random: the same for the random directions. Off the hull: the drift, the directions and the random directions with the hull's linear space projected out first. Control: the same construction for as many sequences drawn at random among those whose range grows between 1e-3 and 0.1 times as fast as the fastest (sharper directions built the same way).

| Rows | Scale | Plateaus | Median near-flat sequences | Median span dimension | Median share | Median random share | Median percentile among random | Off the hull: median share | Off the hull: median random | Off the hull: median percentile | Control span dimension | Control: median share | Control: median random | Control, off the hull: median share | Near-flat share above the control's |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| binding player | 1 | 38 | 68 | 14 | 0.95 | 0.47 | 1.00 | 0.98 | 0.47 | 1.00 | 18 | 0.80 | 0.59 | 0.85 | 19 of 33 |
| binding player | 1.0000000001 | 39 | 70 | 14 | 0.97 | 0.48 | 1.00 | 0.97 | 0.47 | 1.00 | 19 | 0.79 | 0.59 | 0.86 | 19 of 34 |
| binding, hull dimension 0 | 1 | 9 | 6 | 2 | 1.00 | 0.66 | 1.00 | 1.00 | 0.66 | 1.00 | 1 | 0.80 | 0.80 | 0.80 | 4 of 5 |
| binding, hull dimension 0 | 1.0000000001 | 9 | 6 | 2 | 1.00 | 0.65 | 1.00 | 1.00 | 0.65 | 1.00 | 1 | 0.80 | 0.80 | 0.80 | 4 of 5 |
| binding, hull dimension > 0 | 1 | 29 | 74 | 15 | 0.88 | 0.46 | 1.00 | 0.96 | 0.44 | 1.00 | 19 | 0.80 | 0.56 | 0.88 | 15 of 28 |
| binding, hull dimension > 0 | 1.0000000001 | 30 | 74 | 16 | 0.90 | 0.47 | 1.00 | 0.96 | 0.44 | 1.00 | 20 | 0.78 | 0.56 | 0.87 | 15 of 29 |
| binding, unique by sharpness.csv's widths | 1 | 6 | 5 | 2 | 1.00 | 0.70 | 1.00 | 1.00 | 0.57 | 1.00 | 2 | 0.75 | 0.51 | 0.91 | 4 of 4 |
| binding, unique by sharpness.csv's widths | 1.0000000001 | 6 | 5 | 2 | 1.00 | 0.70 | 1.00 | 1.00 | 0.57 | 1.00 | 2 | 0.75 | 0.50 | 0.91 | 4 of 4 |
| other player | 1 | 38 | 62 | 10 | 0.93 | 0.43 | 1.00 | 0.96 | 0.44 | 1.00 | 17 | 0.82 | 0.60 | 0.86 | 20 of 34 |
| other player | 1.0000000001 | 39 | 67 | 11 | 0.92 | 0.44 | 1.00 | 0.96 | 0.44 | 1.00 | 17 | 0.80 | 0.61 | 0.87 | 21 of 35 |
| both players | 1 | 76 | 66 | 14 | 0.94 | 0.46 | 1.00 | 0.97 | 0.46 | 1.00 | 18 | 0.80 | 0.60 | 0.86 | 39 of 67 |
| both players | 1.0000000001 | 78 | 68 | 14 | 0.94 | 0.46 | 1.00 | 0.97 | 0.47 | 1.00 | 18 | 0.80 | 0.60 | 0.87 | 40 of 69 |

**The flat direction at the plateau's own level** (deltas NashConv(midpoint at the plateau's start) / range and a tenth of it, clipped to [1e-8, 1e-3], tight LP tolerances): the binding player

| Scale | Plateaus | Median level (log10) | Same sequence as d | Median |cos(d_level, d)| | Median local sharpness at the level over sharpness.csv's (log10) | Median |cos(drift, d_level)| | Median random | Above the random median | Median |cos(error, d_level)| |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 38 | -5.3 | 15 of 38 | 0.85 | -0.00 | 0.35 | 0.18 | 26 of 38 | 0.19 |
| 1.0000000001 | 39 | -5.3 | 15 of 39 | 0.82 | -0.00 | 0.42 | 0.18 | 26 of 39 | 0.16 |

Within the binding player's plateaus (scale 1): Spearman of |cos(drift, d)| with log sharpness +0.23, with the sequences -0.62, with the random baseline +0.49, with log plateau level -0.03 (38 plateaus).

**Per game, binding player** (scale 1; the last two columns are the copy)

| Game | Hull dim | Plateau | |cos(drift, d)| | Random | Control | Inside the hull | |cos| off the hull | |cos(error, d)| | |cos(drift, d_level)| | Near-flat share | Control share | |cos| (copy) | Random (copy) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=10` | 8 | 3236-20000 | 0.32 | 0.07 | 0.22 | 0.00 | 0.32 | 0.48 | 0.00 | 1.00 | 0.51 | 0.32 | 0.07 |
| `duel:seed=11` | 0 | 7161-14962 | 1.00 | 0.55 | 0.52 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.83 | 1.00 | 0.54 |
| `duel:seed=24` | 0 | 4519-20000 | 1.00 | 0.57 | 0.43 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.44 | 1.00 | 0.59 |
| `duel:seed=35` | 3 | 923-20000 | 1.00 | 0.21 | - | 0.35 | 1.00 | 1.00 | 1.00 | 1.00 | - | 1.00 | 0.20 |
| `duel:seed=38` | 26 | 10593-13183 | 0.48 | 0.05 | 0.29 | 0.30 | 0.52 | 0.49 | 0.27 | 0.84 | 0.48 | 0.48 | 0.05 |
| `duel:seed=383+depth:5` | 0 | 5012-6457 | 1.00 | 0.74 | - | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | - | 1.00 | 0.75 |
| `duel:seed=4` | 0 | 5248-5957 | 0.52 | 0.12 | - | 0.00 | 0.52 | 0.34 | 0.99 | 1.00 | - | 0.52 | 0.13 |
| `duel:seed=42` | 3 | 1531-3020 | 1.00 | 0.25 | 0.78 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 0.78 | 1.00 | 0.24 |
| `duel:seed=53` | 0 | 501-20000 | 0.70 | 0.26 | - | 0.00 | 0.70 | 0.70 | 0.70 | 0.81 | - | 0.70 | 0.26 |
| `duel:seed=55` | 8 | 5188-20000 | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.99 | 0.30 | 0.00 | 0.05 |
| `duel:seed=56` | 3 | 1216-20000 | 0.93 | 0.19 | 0.35 | 0.54 | 0.92 | 1.00 | 0.92 | 0.93 | 0.54 | 0.93 | 0.19 |
| `duel:seed=57` | 17 | 2455-4955 | 0.13 | 0.25 | 0.87 | 0.84 | 0.24 | 0.13 | 0.28 | 1.00 | 1.00 | 0.13 | 0.25 |
| `duel:seed=64` | 0 | 2570-20000 | 1.00 | 0.21 | 0.64 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 | 0.21 |
| `duel:seed=65` | 14 | 10351-20000 | 0.97 | 0.02 | 0.09 | 0.00 | 0.97 | 0.96 | 0.00 | 1.00 | 0.34 | 0.97 | 0.02 |
| `duel:seed=9` | 0 | 2786-20000 | 0.88 | 0.40 | - | 0.00 | 0.88 | 0.88 | 1.00 | 1.00 | - | 0.88 | 0.38 |
| `kuhn+noise:0.03:905` | 0 | 501-2600 | 1.00 | 0.38 | 0.72 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.72 | 1.00 | 0.36 |
| `leduc` | 36 | 1318-6457 | 0.01 | 0.06 | 0.08 | 0.89 | 0.05 | 0.02 | 0.08 | 0.55 | 0.47 | 0.01 | 0.06 |
| `leduc+noise:0.1:953+skew:2:122` | 3 | 1778-20000 | 0.57 | 0.32 | 0.58 | 0.27 | 0.60 | 0.71 | 0.13 | 0.59 | 0.81 | 0.79 | 0.32 |
| `leduc+skew:2:883+drop:0.25:838` | 41 | 1884-20000 | 0.00 | 0.21 | 0.07 | 0.01 | 0.00 | 0.00 | 0.01 | 0.65 | 0.74 | 0.00 | 0.21 |
| `leduc:bets=2-2` | 53 | 7079-20000 | 0.02 | 0.11 | 0.32 | 0.52 | 0.41 | 0.03 | 0.02 | 0.71 | 0.68 | 0.01 | 0.11 |
| `leduc:cap=1` | 6 | 543-20000 | 0.72 | 0.14 | 0.03 | 0.35 | 0.90 | 0.69 | 0.73 | 0.97 | 0.82 | 0.72 | 0.14 |
| `leduc:suits=3` | 15 | 3162-10593 | 0.11 | 0.04 | 0.96 | 0.58 | 0.05 | 0.14 | 0.11 | 0.98 | 1.00 | 0.11 | 0.04 |
| `signal:seed=1` | 26 | 14791-17378 | 0.06 | 0.08 | 0.25 | 0.66 | 0.01 | 0.26 | 0.48 | 0.62 | 0.98 | 0.06 | 0.08 |
| `signal:seed=14` | 7 | 14962-16032 | 0.18 | 0.08 | 0.41 | 0.83 | 0.18 | 0.10 | 0.23 | 0.98 | 0.95 | 0.18 | 0.08 |
| `signal:seed=20` | 65 | 11885-13183 | 0.11 | 0.12 | 0.34 | 0.91 | 0.48 | 0.01 | 0.12 | 0.35 | 0.77 | 0.11 | 0.11 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 17 | 8128-14125 | 0.33 | 0.37 | 0.08 | 0.22 | 0.34 | 0.02 | 0.02 | 0.80 | 0.54 | 0.61 | 0.38 |
| `signal:seed=30` | 13 | 1161-20000 | 0.65 | 0.09 | 0.01 | 0.43 | 0.75 | 0.62 | 0.55 | 0.92 | 0.77 | 0.49 | 0.08 |
| `signal:seed=31` | 4 | 8810-9441 | 0.21 | 0.07 | 0.12 | 0.42 | 0.23 | 0.21 | 0.21 | 0.58 | 0.73 | 0.21 | 0.07 |
| `signal:seed=34` | 59 | 5689-20000 | 0.09 | 0.06 | 0.64 | 0.66 | 0.20 | 0.09 | 0.05 | 0.68 | 0.83 | 0.09 | 0.06 |
| `signal:seed=37` | 15 | 4315-7586 | 0.24 | 0.09 | 0.58 | 0.23 | 0.16 | 0.48 | 0.86 | 0.75 | 0.99 | 0.24 | 0.08 |
| `signal:seed=4` | 34 | 501-2317 | 0.03 | 0.19 | 0.07 | 1.00 | 0.47 | 0.08 | 0.02 | 0.55 | 0.83 | 0.03 | 0.20 |
| `signal:seed=43` | 13 | 501-4365 | 0.06 | 0.08 | 0.01 | 0.25 | 0.27 | 0.06 | 0.06 | 0.73 | 0.98 | 0.05 | 0.09 |
| `signal:seed=44` | 6 | 501-20000 | 0.56 | 0.08 | 0.37 | 0.74 | 0.30 | 0.55 | 0.43 | 0.88 | 0.93 | 0.56 | 0.08 |
| `signal:seed=48` | 69 | 1622-5888 | 0.42 | 0.03 | 0.25 | 0.41 | 0.76 | 0.14 | 0.42 | 0.80 | 0.38 | 0.42 | 0.03 |
| `signal:seed=52` | 54 | 955-1884 | 0.11 | 0.09 | 0.87 | 0.92 | 0.03 | 0.11 | 0.93 | 0.97 | 0.97 | 0.11 | 0.09 |
| `signal:seed=533+noise:0.3:898` | 30 | 6383-20000 | 0.01 | 0.05 | 0.61 | 0.98 | 0.04 | 0.05 | 0.47 | 0.99 | 0.97 | 0.01 | 0.05 |
| `signal:seed=54` | 8 | 4624-20000 | 0.10 | 0.16 | 0.51 | 0.20 | 0.12 | 0.29 | 0.16 | 1.00 | 0.93 | 0.10 | 0.16 |
| `signal:seed=55` | 36 | - | - | - | - | - | - | - | - | - | - | 0.35 | 0.51 |
| `signal:seed=7` | 0 | 2042-3981 | 0.17 | 0.50 | 0.23 | 0.00 | 0.17 | 0.03 | 0.17 | 0.27 | 0.91 | 0.43 | 0.50 |
