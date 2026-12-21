# Topic 16 follow-up 1: the ablation ladder

Written by `analysis/f16_ladder.py`.     python analysis/f16_ladder.py        # writes results/f16-ladder.md Steps (each adds one change to the one before):   1 pcfr+/restart-avg:0.5                                          Restarted PCFR+ at 1/2 (the lab's kept-mass reading)   2 pdcfr+/restart-avg:0.5                                         PDCFR+ as the base   3 pdcfr+/guess:cur:1:0.5/restart-avg:0.5                         plus half prediction   4 pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10       plus extrapolated restart candidates   5 pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse            R/sparse: full prediction again, sparse                                                                    checks, check growth 1.5 (three changes)   6 pdcfr+/gainp:10:0.6/pace:0.1:undo + step 5's tail              UNDO: plus the gain's damping and the pace   7 pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + tail     UCF: plus the pace cap and FREE Runs and copies:   half B at 5,000   steps 1-4: results/f16-halfb.csv (2 copies: the game scaled by 1 and 1 + 1e-10;                     pinned binary lab-6c633a7+f16.exe, `lab run --jobs 1`, precise scoring).                     Steps 5-7: the re-check's results/rep-mixed.csv (5 shifted copies, audit_shift,                     plain scoring: the re-check predates the precise default).   the 69 at 50,000  steps 1-4: results/f16-long69.csv (step 1: 2 copies, 5 on signal:seed=9 and                     signal:seed=554+mistake:30:1:257; steps 2-4: 1 copy, 2 on the two signal games;                     precise). Step 5 (R/sparse): the 61's two `lab run` copies (K = 1 and 1 + 1e-10,                     results/rep-stalled61-rs@run+pdcfr@run-1+1.0000000001.csv), E11's recorded single run                     on the 8 heavy games (results/e11-long.csv), and on the two signal games topic 15's                     5 copies (results/f15-ladder-plain.csv, precise) in place of the re-check's 2.                     Steps 6-7: the 61's five shifted copies (results/rep-stalled61-ucf+uc+undo-1.csv) and                     on the 8 heavy games the recorded run (E17's results/e17-long.csv for UNDO, E19's                     results/e19-free-long.csv for UCF) plus the copies in results/rep2-stalled8.csv                     (1 +- 1e-10 where the re-check's budget reached them). Plain scoring on every reused                     run except topic 15's.

## Half B of the 192 at 5,000, floor rel2 (96 games with every step)

| step | rule | copies per game (median) | mean score | over the step before (band) | over UCF, step 7 (band) |
|---|---|---|---|---|---|
| 1 Restarted PCFR+ (1/2) | `pcfr+/restart-avg:0.5` | 2-2 (2) | -11.210 | - | 38.5 (31.4-47.3) |
| 2 on PDCFR+ | `pdcfr+/restart-avg:0.5` | 2-2 (2) | -11.404 | 0.64 (0.632-0.648) | 24.7 (20.1-30.3) |
| 3 + half prediction | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5` | 2-2 (2) | -11.767 | 0.434 (0.388-0.484) | 10.7 (8.41-13.6) |
| 4 + extrapolation | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10` | 2-2 (2) | -12.308 | 0.288 (0.245-0.337) | 3.08 (2.47-3.85) |
| 5 R/sparse | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -11.971 | 2.17 (1.92-2.74) | 6.69 (5.3-8.75) |
| 6 UNDO | `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -12.758 | 0.163 (0.123-0.214) | 1.09 (0.811-1.48) |
| 7 UCF | `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -12.796 | 0.915 (0.679-1.24) | - |

| part (rel2) | ratio | share of the gap's log |
|---|---|---|
| whole gap: step 1 over step 7 | 38.5 | 100% |
| base switch: step 1 over step 2 | 1.56 | 12% |
| half prediction: 2 over 3 | 2.31 | 23% |
| extrapolation: 3 over 4 | 3.47 | 34% |
| to R/sparse: 4 over 5 | 0.46 | -21% |
| published-style parts: 2 over 5 | 3.69 | 36% |
| steps 1-4: 1 over 4 | 12.5 | 69% |
| after R/sparse: 5 over 7 | 6.69 | 52% |
| gain and pace with UNDO: 5 over 6 | 6.13 | 50% |
| cap and FREE: 6 over 7 | 1.09 | 2% |

## Half B of the 192 at 5,000, floor abs (96 games with every step)

| step | rule | copies per game (median) | mean score | over the step before (band) | over UCF, step 7 (band) |
|---|---|---|---|---|---|
| 1 Restarted PCFR+ (1/2) | `pcfr+/restart-avg:0.5` | 2-2 (2) | -11.909 | - | 54.8 (43.1-69) |
| 2 on PDCFR+ | `pdcfr+/restart-avg:0.5` | 2-2 (2) | -12.148 | 0.576 (0.568-0.586) | 31.6 (24.8-39.8) |
| 3 + half prediction | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5` | 2-2 (2) | -12.544 | 0.402 (0.354-0.456) | 12.7 (9.57-16.8) |
| 4 + extrapolation | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10` | 2-2 (2) | -13.145 | 0.251 (0.21-0.299) | 3.19 (2.47-4.08) |
| 5 R/sparse | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -12.731 | 2.59 (2.22-3.3) | 8.26 (6.24-11.2) |
| 6 UNDO | `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -13.609 | 0.132 (0.0955-0.181) | 1.09 (0.773-1.55) |
| 7 UCF | `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -13.648 | 0.915 (0.647-1.3) | - |

| part (abs) | ratio | share of the gap's log |
|---|---|---|
| whole gap: step 1 over step 7 | 54.8 | 100% |
| base switch: step 1 over step 2 | 1.73 | 14% |
| half prediction: 2 over 3 | 2.49 | 23% |
| extrapolation: 3 over 4 | 3.99 | 35% |
| to R/sparse: 4 over 5 | 0.386 | -24% |
| published-style parts: 2 over 5 | 3.83 | 34% |
| steps 1-4: 1 over 4 | 17.2 | 71% |
| after R/sparse: 5 over 7 | 8.26 | 53% |
| gain and pace with UNDO: 5 over 6 | 7.56 | 51% |
| cap and FREE: 6 over 7 | 1.09 | 2% |

## E11's 69 stalled games at 50,000, floor rel2 (69 games with every step)

| step | rule | copies per game (median) | mean score | over the step before (band) | over UCF, step 7 (band) |
|---|---|---|---|---|---|
| 1 Restarted PCFR+ (1/2) | `pcfr+/restart-avg:0.5` | 2-5 (2) | -11.828 | - | 33.2 (25.5-43) |
| 2 on PDCFR+ | `pdcfr+/restart-avg:0.5` | 1-2 (1) | -11.882 | 0.883 (0.842-0.925) | 29.3 (22.8-38.7) |
| 3 + half prediction | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5` | 1-2 (1) | -12.381 | 0.317 (0.317-0.317) | 9.28 (7.23-12.3) |
| 4 + extrapolation | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10` | 1-2 (1) | -12.570 | 0.648 (0.647-0.649) | 6.01 (4.69-7.94) |
| 5 R/sparse | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-5 (2) | -12.110 | 2.88 (2.79-2.92) | 17.3 (13.5-22.7) |
| 6 UNDO | `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-5 (5) | -13.215 | 0.0786 (0.0604-0.111) | 1.36 (0.952-2.02) |
| 7 UCF | `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-5 (5) | -13.349 | 0.734 (0.498-1.05) | - |

| part (rel2) | ratio | share of the gap's log |
|---|---|---|
| whole gap: step 1 over step 7 | 33.2 | 100% |
| base switch: step 1 over step 2 | 1.13 | 4% |
| half prediction: 2 over 3 | 3.16 | 33% |
| extrapolation: 3 over 4 | 1.54 | 12% |
| to R/sparse: 4 over 5 | 0.347 | -30% |
| published-style parts: 2 over 5 | 1.69 | 15% |
| steps 1-4: 1 over 4 | 5.52 | 49% |
| after R/sparse: 5 over 7 | 17.3 | 81% |
| gain and pace with UNDO: 5 over 6 | 12.7 | 73% |
| cap and FREE: 6 over 7 | 1.36 | 9% |

## E11's 69 stalled games at 50,000, floor abs (69 games with every step)

| step | rule | copies per game (median) | mean score | over the step before (band) | over UCF, step 7 (band) |
|---|---|---|---|---|---|
| 1 Restarted PCFR+ (1/2) | `pcfr+/restart-avg:0.5` | 2-5 (2) | -12.547 | - | 48.9 (34.9-66.3) |
| 2 on PDCFR+ | `pdcfr+/restart-avg:0.5` | 1-2 (1) | -12.571 | 0.946 (0.858-1.04) | 46.2 (33.2-63.1) |
| 3 + half prediction | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5` | 1-2 (1) | -13.178 | 0.247 (0.246-0.248) | 11.4 (8.2-15.6) |
| 4 + extrapolation | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10` | 1-2 (1) | -13.395 | 0.607 (0.599-0.616) | 6.93 (4.97-9.47) |
| 5 R/sparse | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-5 (2) | -12.903 | 3.11 (2.95-3.26) | 21.5 (15.4-29) |
| 6 UNDO | `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-5 (5) | -14.100 | 0.0635 (0.0475-0.0918) | 1.37 (0.886-2.15) |
| 7 UCF | `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-5 (5) | -14.236 | 0.732 (0.464-1.13) | - |

| part (abs) | ratio | share of the gap's log |
|---|---|---|
| whole gap: step 1 over step 7 | 48.9 | 100% |
| base switch: step 1 over step 2 | 1.06 | 1% |
| half prediction: 2 over 3 | 4.05 | 36% |
| extrapolation: 3 over 4 | 1.65 | 13% |
| to R/sparse: 4 over 5 | 0.322 | -29% |
| published-style parts: 2 over 5 | 2.15 | 20% |
| steps 1-4: 1 over 4 | 7.05 | 50% |
| after R/sparse: 5 over 7 | 21.5 | 79% |
| gain and pace with UNDO: 5 over 6 | 15.8 | 71% |
| cap and FREE: 6 over 7 | 1.37 | 8% |

### The 54x gap, then and now

- floor rel2: topic 16's single runs (t16-long, e19-free-long; 69 games): 33.7x; on the copies here: 33.2 (25.5-43) (69 games; UCF better in every copy on 19, worse in every copy on 0)
- floor abs: topic 16's single runs (t16-long, e19-free-long; 69 games): 54.3x; on the copies here: 48.9 (34.9-66.3) (69 games; UCF better in every copy on 23, worse in every copy on 4)

### The two signal games (every step, lowest / median / highest copy, rel2)

| game | 1 Restarted PCFR+ (1/2) | 2 on PDCFR+ | 3 + half prediction | 4 + extrapolation | 5 R/sparse | 6 UNDO | 7 UCF |
|---|---|---|---|---|---|---|---|
| `signal:seed=9` | -6.86 / -6.74 / -6.52 (5) | -6.96 / -6.96 / -6.95 (2) | -7.00 / -6.97 / -6.95 (2) | -7.00 / -6.97 / -6.95 (2) | -7.47 / -6.33 / -6.28 (5) | -6.48 / -6.41 / -5.13 (5) | -6.67 / -6.33 / -4.99 (5) |
| `signal:seed=554+mistake:30:1:257` | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (2) | -12.92 / -12.92 / -12.92 (2) | -12.92 / -12.92 / -12.92 (2) | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -8.60 (5) | -12.92 / -12.92 / -8.44 (5) |

### the 61, floor rel2 (61 games)

| step | rule | copies per game (median) | mean score | over the step before (band) | over UCF, step 7 (band) |
|---|---|---|---|---|---|
| 1 Restarted PCFR+ (1/2) | `pcfr+/restart-avg:0.5` | 2-5 (2) | -11.614 | - | 50.2 (38-68.3) |
| 2 on PDCFR+ | `pdcfr+/restart-avg:0.5` | 1-2 (1) | -11.678 | 0.863 (0.855-0.87) | 43.3 (32.6-59.1) |
| 3 + half prediction | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5` | 1-2 (1) | -12.220 | 0.287 (0.287-0.288) | 12.4 (9.37-17) |
| 4 + extrapolation | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10` | 1-2 (1) | -12.433 | 0.612 (0.611-0.613) | 7.61 (5.74-10.4) |
| 5 R/sparse | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 2-5 (2) | -11.913 | 3.31 (3.19-3.36) | 25.2 (19.1-34.2) |
| 6 UNDO | `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -13.162 | 0.0563 (0.0417-0.0824) | 1.42 (0.944-2.2) |
| 7 UCF | `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5-5 (5) | -13.314 | 0.704 (0.455-1.05) | - |

### the heavy 8, floor rel2 (8 games)

| step | rule | copies per game (median) | mean score | over the step before (band) | over UCF, step 7 (band) |
|---|---|---|---|---|---|
| 1 Restarted PCFR+ (1/2) | `pcfr+/restart-avg:0.5` | 2-2 (2) | -13.463 | - | 1.42 (1-2.02) |
| 2 on PDCFR+ | `pdcfr+/restart-avg:0.5` | 1-1 (1) | -13.441 | 1.05 (0.741-1.49) | 1.49 (1.49-1.49) |
| 3 + half prediction | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5` | 1-1 (1) | -13.615 | 0.67 (0.67-0.67) | 1 (1-1) |
| 4 + extrapolation | `pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10` | 1-1 (1) | -13.615 | 1 (1-1) | 1 (1-1) |
| 5 R/sparse | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-1 (1) | -13.615 | 1 (1-1) | 1 (1-1) |
| 6 UNDO | `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-3 (3) | -13.615 | 1 (1-1) | 1 (1-1) |
| 7 UCF | `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 1-3 (3) | -13.615 | 1 (1-1) | - |

## Verdict lines

- Half B of the 192 at 5,000, rel2, 96 games: whole gap 38.5x; base switch 1.56x; steps 1-4 close 12.5x (69% of the log); after R/sparse 6.69x (52%)
- Half B of the 192 at 5,000, abs, 96 games: whole gap 54.8x; base switch 1.73x; steps 1-4 close 17.2x (71% of the log); after R/sparse 8.26x (53%)
- E11's 69 stalled games at 50,000, rel2, 69 games: whole gap 33.2x; base switch 1.13x; steps 1-4 close 5.52x (49% of the log); after R/sparse 17.3x (81%)
- E11's 69 stalled games at 50,000, abs, 69 games: whole gap 48.9x; base switch 1.06x; steps 1-4 close 7.05x (50% of the log); after R/sparse 21.5x (79%)

