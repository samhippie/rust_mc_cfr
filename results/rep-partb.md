# Part B: recorded verdicts re-checked over rounding copies

Written by `analysis/rep_partb.py`. Scores are log10 min(answer, last iterate) NashConv at the budget, floored at 1e-15 unless a section says otherwise. A rounding copy is the game with its payoffs shifted by a multiple of the range (0, 1e-13, 0.0371, -0.2917, 0.618) and/or scaled by 1 +- 1e-10: the same game in exact arithmetic for every rule here (experiments/rep_shift.py). The unshifted, unscaled copy equals `lab run --jobs 1` with the fixed binary.

## The bug alone: recorded runs against the fixed binary, same game, no shift

Per set and rule, the games whose recorded score (old binary, mostly `--jobs 4`) differs from the fixed binary's unshifted copy (identical to `lab run --jobs 1`) by more than 1e-9 in log10. Recorded files as in analysis/rep_tables.py `old_scores`.

| Set | Rule | Games moved | Largest move | Games (recorded -> fixed) |
|---|---|---|---|---|
| mixed | UCF | 9 of 192 | 1.02 | `duel:seed=10` -8.61 -> -7.85, `duel:seed=38` -15.00 -> -14.92, `duel:seed=51` -6.57 -> -6.54, `duel:seed=55` -6.95 -> -6.55, `duel:seed=56` -7.26 -> -6.35, `duel:seed=64` -9.65 -> -9.69, `duel:seed=65` -13.22 -> -12.20, `duel:seed=68` -10.09 -> -9.57, `duel:seed=932+reveal:0.7` -6.04 -> -6.05 |
| mixed | UC | 9 of 192 | 1.02 | `duel:seed=10` -8.61 -> -7.85, `duel:seed=38` -15.00 -> -14.92, `duel:seed=51` -6.57 -> -6.54, `duel:seed=55` -6.95 -> -6.55, `duel:seed=56` -7.26 -> -6.35, `duel:seed=64` -9.65 -> -9.69, `duel:seed=65` -13.22 -> -12.20, `duel:seed=68` -10.09 -> -9.57, `duel:seed=932+reveal:0.7` -6.04 -> -6.05 |
| mixed | UNDO | 9 of 192 | 1.02 | `duel:seed=10` -8.61 -> -7.85, `duel:seed=38` -15.00 -> -14.92, `duel:seed=51` -6.57 -> -6.54, `duel:seed=55` -6.95 -> -6.55, `duel:seed=56` -7.26 -> -6.35, `duel:seed=64` -9.65 -> -9.69, `duel:seed=65` -13.22 -> -12.20, `duel:seed=68` -10.09 -> -9.57, `duel:seed=932+reveal:0.7` -6.04 -> -6.05 |
| mixed | R/sparse | 6 of 192 | 0.23 | `duel:seed=10` -4.74 -> -4.74, `duel:seed=38` -14.90 -> -14.90, `duel:seed=56` -14.77 -> -15.00, `duel:seed=65` -8.67 -> -8.67, `duel:seed=68` -7.13 -> -7.13, `duel:seed=932+reveal:0.7` -5.38 -> -5.38 |
| mixed | PDCFR+ | 1 of 192 | 0.00 | `duel:seed=4` -11.21 -> -11.21 |
| hard | UCF | 1 of 14 | 0.07 | `duel:seed=51` -14.93 -> -15.00 |
| hard | UC | 1 of 14 | 0.07 | `duel:seed=51` -14.93 -> -15.00 |
| hard | UNDO | 1 of 14 | 0.07 | `duel:seed=51` -14.93 -> -15.00 |
| hard | R/sparse | 0 of 14 | 0.00 |  |
| hard | PDCFR+ | 0 of 14 | 0.00 |  |
| stalled | UCF | 6 of 61 | 0.40 | `duel:seed=10` -14.98 -> -15.00, `duel:seed=51` -14.93 -> -15.00, `duel:seed=55` -14.53 -> -14.93, `duel:seed=65` -14.95 -> -14.98, `duel:seed=68` -14.96 -> -15.00, `duel:seed=932+reveal:0.7` -15.00 -> -14.79 |
| stalled | UC | 6 of 61 | 0.40 | `duel:seed=10` -14.98 -> -15.00, `duel:seed=51` -14.93 -> -15.00, `duel:seed=55` -14.53 -> -14.93, `duel:seed=65` -14.95 -> -14.98, `duel:seed=68` -14.96 -> -15.00, `duel:seed=932+reveal:0.7` -15.00 -> -14.79 |
| stalled | UNDO | 6 of 61 | 0.40 | `duel:seed=10` -14.98 -> -15.00, `duel:seed=51` -14.93 -> -15.00, `duel:seed=55` -14.53 -> -14.93, `duel:seed=65` -14.95 -> -14.98, `duel:seed=68` -14.96 -> -15.00, `duel:seed=932+reveal:0.7` -15.00 -> -14.79 |
| stalled | R/sparse | 4 of 61 | 0.43 | `duel:seed=10` -15.00 -> -14.57, `duel:seed=55` -13.81 -> -13.75, `duel:seed=68` -14.64 -> -14.62, `duel:seed=932+reveal:0.7` -13.43 -> -13.39 |
| stalled | PDCFR+ | 4 of 61 | 0.00 | `duel:seed=35` -8.79 -> -8.79, `duel:seed=38` -14.65 -> -14.65, `duel:seed=64` -8.62 -> -8.62, `duel:seed=65` -8.28 -> -8.28 |

## Counts at the floor (E19's 'At the floor' column) over rounding copies

Games whose score is at the floor (-15, the lab's) per copy, lowest to highest over the five shifted copies, against the recorded single run (results/e19-tables.md). Also the count at a floor relative to the range (5e-16 x range), where a game counts as 'at the floor' if its NashConv is at or below that.

| Set | Rule | Recorded | Copies, abs floor (lowest to highest) | Copies, rel floor |
|---|---|---|---|---|
| half A at 5,000 | ucf | 70 | 59 to 70 | 75 to 80 |
| half A at 5,000 | uc | 70 | 59 to 70 | 75 to 81 |
| half A at 5,000 | undo | 69 | 61 to 70 | 77 to 81 |
| half A at 5,000 | rs |  | 54 to 68 | 67 to 73 |
| half A at 5,000 | pdcfr |  | 52 to 63 | 63 to 65 |
| half B at 5,000 | ucf | 61 | 50 to 64 | 63 to 75 |
| half B at 5,000 | uc | 61 | 50 to 63 | 63 to 74 |
| half B at 5,000 | undo | 61 | 52 to 65 | 65 to 74 |
| half B at 5,000 | rs |  | 51 to 68 | 67 to 72 |
| half B at 5,000 | pdcfr |  | 45 to 55 | 55 to 58 |

## Topic 01 P5 and topic 02: the E9 outcome column (PDCFR+ at 5,000)

Spearman of log sharpness with log10(answer NashConv / range), floored at 1e-16, as analysis/t02_sharpness.py and topic 01's section 4 use it. Recorded: results/e9-full.csv.gz (old binary, `--jobs 4`). New: the five copies of results/rep-mixed.csv (shift 0 = `lab run --jobs 1` with the fixed binary).

| Outcome | All 136 | Half B (67) | Games whose value moved by more than 0.01 against the record |
|---|---|---|---|
| recorded | -0.672 | -0.655 | |
| copy 0.0 | -0.672 | -0.655 | 0 |
| copy 1.0 | -0.671 | -0.649 | 35 |
| copy 2.0 | -0.668 | -0.640 | 35 |
| copy 3.0 | -0.662 | -0.636 | 44 |
| copy 4.0 | -0.668 | -0.661 | 48 |
| recorded, floor 1e-15 x range | -0.708 | -0.668 | |
| recorded, floor 5e-15 x range | -0.721 | -0.698 | |

## Topic 16 P1 (SAPCFR+ against half prediction, 3x line), re-floored

results/t16-mixed.csv.gz, half B at 5,000 (both rules plain: no restarts, no gain). The recorded verdict: 3.02 (refuted, just past 3).

| Ratio | Floor | Games | Geometric mean |
|---|---|---|---|
| `pcfr+/guess:cur:1:0.3333333333` / `pdcfr+/guess:cur:1:0.5` | abs 1e-15 | 96 | 3.02 |
| `pcfr+/guess:cur:1:0.3333333333` / `pdcfr+/guess:cur:1:0.5` | rel 5e-16 x range | 96 | 2.85 |
| `pcfr+/guess:cur:1:0.3333333333` / `pdcfr+/guess:cur:1:0.5` | rel 2e-15 x range | 96 | 2.7 |
| `pdcfr+/guess:cur:1:0.3333333333` / `pdcfr+/guess:cur:1:0.5` | abs 1e-15 | 96 | 1.33 |
| `pdcfr+/guess:cur:1:0.3333333333` / `pdcfr+/guess:cur:1:0.5` | rel 5e-16 x range | 96 | 1.33 |
| `pdcfr+/guess:cur:1:0.3333333333` / `pdcfr+/guess:cur:1:0.5` | rel 2e-15 x range | 96 | 1.3 |

Rounding noise of a plain rule's half-B ratio: PDCFR+'s shifted copies against its unshifted copy give 0.959, 0.965, 1.13, 1.22 (results/rep-mixed.csv).

## Topic 14 and E19 on single sensitive games

Each cell: lowest / median / highest score over the rounding copies (number of copies). UCF's copies at 50,000 come from the stalled set (results/rep-stalled61-*.csv), at 100,000 from the hard set, on r9m from the t14 panel (results/rep-t14.csv); UCF's 50,000 copies of the sensitive seven include five more on the game scaled by 1.0000000001 (results/rep-t15.csv). Recorded: the topic's or E19's own run.

| Claim | Game | Budget | Rule | Rule recorded | Rule over copies | UCF recorded | UCF over copies |
|---|---|---|---|---|---|---|---|
| P3: GROW solves it (UCF -6.20) | `leduc+noise:0.1:953+skew:2:122` | 50,000 | grow | -14.16 | -14.16 / -13.23 / -7.58 (5) | -6.20 | -6.20 / -6.04 / -5.62 (10) |
| P3 at 100,000 (UCF -6.28) | `leduc+noise:0.1:953+skew:2:122` | 100,000 | grow | -14.27 | -14.52 / -13.60 / -7.58 (5) | -6.28 | -6.28 / -6.19 / -5.97 (5) |
| P3: GROW's one freeze (UCF -15.0, E19 at --jobs 4) | `duel:seed=64` | 50,000 | grow | -7.73 | -8.65 / -8.22 / -8.03 (5) | -15.00 | -15.00 / -15.00 / -15.00 (5) |
| GROW loses duel:24 (-7.04 against -15.00) | `duel:seed=24` | 50,000 | grow | -7.04 | -9.57 / -7.45 / -6.98 (5) | -15.00 | -15.00 / -10.57 / -8.75 (10) |
| GROW beats UCF on signal:9 (-9.15 against -6.64) | `signal:seed=9` | 50,000 | grow | -9.15 | -9.82 / -9.15 / -8.50 (5) | -6.64 | -6.67 / -6.03 / -4.99 (10) |
| GROW2 solves duel:53 (-7.66 to -15.00) | `duel:seed=53` | 100,000 | grow2 | -15.00 | -15.00 / -15.00 / -15.00 (5) | -15.00 | -15.00 / -7.24 / -7.24 (5) |
| SYM_UCF on signal:554 (-8.60 to -13.36) | `signal:seed=554+mistake:30:1:257` | 50,000 | symucf | -13.36 | -13.92 / -13.67 / -5.12 (5) | -8.60 | -15.00 / -8.74 / -6.52 (10) |
| P5: EXEMPT reaches -13.5 or better | `leduc:ranks=9+mistake:10:0.5` | 50,000 | exempt | -13.61 | -15.00 / -13.78 / -8.41 (5) | -10.86 | -15.00 / -13.88 / -8.41 (5) |
| P4: FREEHG recovers half the gap (-12.51) | `leduc:ranks=9+mistake:10:0.5` | 50,000 | freehg | -12.22 | -14.57 / -13.60 / -7.69 (5) | -10.86 | -15.00 / -13.88 / -8.41 (5) |
| E19: UCF 1.45x UNDO on the fresh 18, all from this game | `leduc:ranks=9+mistake:10:0.5` | 50,000 | undo | -14.16 | -14.45 / -13.75 / -7.72 (5) | -10.86 | -15.00 / -13.88 / -8.41 (5) |

## Topic 15 P1: the sensitive seven under rounding copies alone

Topic 15 ran 30 variants of UCF (parameters within +-10%) and classed each run of a game as 'floor' (within 1 order of the game's lowest score, when that is -12 or below), 'plateau' (within 1 order of its highest) or 'between'. Here the same classes for UCF itself over its rounding copies at 50,000 (unchanged parameters; up to 10 copies: 5 shifts of the game and 5 of the game scaled by 1.0000000001), with the classes' reference points (lowest, highest) taken from the 30 variants so the two are on one scale.

| Game | 30 variants: floor / plateau / between (lowest, highest) | Rounding copies: floor / plateau / between | Copies: lowest / median / highest |
|---|---|---|---|
| `leduc:bets=2-2` | 26/4/0 (-15.0, -6.9) | 10/0/0 | -15.00 / -14.71 / -14.15 (10) |
| `duel:seed=24` | 6/6/18 (-15.0, -7.7) | 3/0/7 | -15.00 / -10.57 / -8.75 (10) |
| `signal:seed=554+mistake:30:1:257` | 18/4/8 (-14.4, -6.1) | 3/1/6 | -15.00 / -8.74 / -6.52 (10) |
| `duel:seed=51` | 30/0/0 (-15.0, -14.7) | 10/0/0 | -15.00 / -15.00 / -14.84 (10) |
| `duel:seed=27` | 3/24/3 (-15.0, -7.8) | 1/5/4 | -14.59 / -8.65 / -7.97 (10) |
| `signal:seed=9` | 0/5/25 (-7.0, -4.8) | 0/3/7 | -6.67 / -6.03 / -4.99 (10) |
| `leduc+noise:0.1:953+skew:2:122` | 0/30/0 (-6.3, -5.6) | 0/10/0 | -6.20 / -6.04 / -5.62 (10) |

## Topic 15 P5: early warning from `lab cycle` (AUC 0.66 against a 0.65 line)

UCF at 5,000, window 10, on E11's 69 stalled games; the recorded records (results/t15-cycle.csv.gz, old `lab cycle`, which built duel and skew games at a different precision from `lab run`) against a rerun with the fixed binary (results/rep-t15-cycle.csv, experiments/rep_t15_cycle.py, same reduction).

| Measure | AUC recorded | AUC fixed binary | Games whose count changed |
|---|---|---|---|
| near | 0.661 | 0.652 | 10 |
| near_share | 0.811 | 0.690 | 10 |
| near_any | 0.699 | 0.695 | 10 |
| live | 0.622 | 0.622 | 0 |

Games whose 'near' count changed: `duel:seed=10` 3 -> 4, `duel:seed=24` 1 -> 0, `duel:seed=27` 107 -> 130, `duel:seed=51` 122 -> 120, `duel:seed=56` 1 -> 0, `duel:seed=65` 3 -> 8, `duel:seed=932+reveal:0.7` 81 -> 76, `leduc+noise:0.1:953+skew:2:122` 33 -> 30, `leduc+skew:2:883+drop:0.25:838` 13 -> 11, `signal:seed=890+skew:1:891` 62 -> 73.

Against a label from rounding alone (UCF's five shifted copies at 50,000 span 3 orders or more; 4 of the 61 stalled games with copies: `duel:seed=24`, `duel:seed=27`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, `signal:seed=554+mistake:30:1:257`), fixed-binary records:

- near: AUC 0.636
- near_share: AUC 0.612

## Topic 10 P3: the nudge baseline it asked for

Topic 10 compared the spread of UNDO's score over RATE (0.5-0.98) and over topic 15's variants with a gated pace. Here UNDO itself (RATE 0.5) over rounding copies at 50,000 (results/rep-stalled61-*.csv): the spread a rounding nudge alone gives.

| Game | UNDO over copies (lowest / median / highest) | Spread | Topic 10: spread over RATE, median over variants (UNDO) | Over variants at a fixed RATE (UNDO) |
|---|---|---|---|---|
| `duel:seed=24` | -14.61 / -9.62 / -8.44 (5) | 6.17 | 4.98 | 4.83 |
| `leduc:bets=2-2` | -5.11 / -5.08 / -4.96 (5) | 0.15 | 0.17 | 2.72 |
| `signal:seed=554+mistake:30:1:257` | -15.00 / -13.64 / -8.60 (5) | 6.40 | 4.99 | 5.79 |

## Topic 16: published rules beat UCF on signal:seed=9 at 100,000

UCF recorded -6.39 (results/e19-free-hard.csv.gz); over copies -6.71 / -6.33 / -5.92 (5) (results/rep-hard-*.csv).

| Rule | Recorded (results/t16-hard.csv.gz) | Over copies | Beats every UCF copy? | Beats UCF's median copy? |
|---|---|---|---|---|
| IR-PCFR+ | -6.71 | -6.71 / -6.70 / -6.67 (5) | no | yes |
| Restarted PCFR+ (1/2) | -6.90 | -6.97 / -6.85 / -6.77 (5) | yes | yes |
| SAPCFR+ | -7.37 | -7.37 / -7.29 / -7.27 (5) | yes | yes |

## Topic 09 P9 and P4: free trigger and beta 0.2 against R/sparse, half B at 5,000

Recorded (results/t09-tables.md, half B): the step trigger is 17.4x R/sparse (P9's verdict itself uses its 3.52x against exact checks without extrapolation, `pdcfr+/restart-avg:0.5:1.5/sparse`, which was not rerun here); beta 0.2 without extrapolation 5.03x R/sparse (P4 half refuted, 3x line). Here both rules and R/sparse over five shifted copies each (results/rep-t09.csv, results/rep-mixed.csv); 20,000 draws of one copy per game and rule.

| Rule / R/sparse | Unshifted copies | Mean over copies | 5-95% over copies | Draws above 3x |
|---|---|---|---|---|
| step trigger (P9) | 17.5 | 17.1 | 12.6 to 22.6 | 100% |
| beta 0.2, no extrapolation (P4) | 5.06 | 4.73 | 3.61 to 6.1 | 100% |

## Topic 05 P4: the duel:seed=42 reversal

Recorded (results/t05-p4-pairs.csv.gz): PDCFR+ at 5,000 solves `duel:seed=42` (last iterate -3.5e-17) and reaches only 2.76e-7 after the reveal. Fixed binary, revealed game on 10 rounding copies (5 shifts x 2 scales, results/rep-t05-duel42.csv): min(answer, last) from 2.758e-07 to 2.758e-07. The original's five copies (results/rep-mixed.csv, PDCFR+) all end with the last iterate at or below 4e-14. The reversal is real, not a rounding effect.

## Topic 02 P2: the restart rule's run slope against sharpness

Recorded: Spearman +0.35 on 73 linear-phase games at 5,000 (refuted against a 0.4 line); +0.45 on 77 at 20,000 (results/t02-tables.md). Rerun with the fixed binary at `--jobs 1`, unscaled and scaled by 1 +- 1e-10 (results/rep-t02-curves.csv), with analysis/t02_sharpness.py's own window fit.

| Run | Budget | Linear games | Spearman, linear games | Elasticity (5,000) |
|---|---|---|---|---|
| recorded (--jobs 6) | 5,000 | 73 | +0.354 | 0.18 |
| recorded (--jobs 6) | 20,000 | 77 | +0.448 |  |
| scale 1 | 5,000 | 74 | +0.379 | 0.18 |
| scale 1 | 20,000 | 78 | +0.467 |  |
| scale 1.0000000001 | 5,000 | 71 | +0.340 | 0.17 |
| scale 1.0000000001 | 20,000 | 75 | +0.438 |  |
| scale 0.9999999999 | 5,000 | 73 | +0.362 | 0.18 |
| scale 0.9999999999 | 20,000 | 77 | +0.455 |  |

