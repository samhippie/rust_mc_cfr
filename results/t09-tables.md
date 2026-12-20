# Topic 09: restart cascades (tables)

Written by analysis/t09_cascades.py; definitions in its docstring.

## P1: do cascades start when the support stops changing?

Cascades: chains of 3 or more restarts, each within max(200, 0.1 t) iterations of the last, NashConv falling 100 times or more over the chain. "Follows settlement": no support change inside the cascade and its onset at most 10% of the budget after the last change before it. On the stalled games the support is tracked every iteration (threshold 1e-6 on realisation plans); on big-6 and fresh-18 only at the checks (any change in which sequences have probability above 0); fresh-4-traced is four of the fresh games rerun under R/sparse with the support traced every iteration like the stalled ones (t09-p1big). The last column is a looser reading: no change inside the cascade, and the first restart of any kind after the last change within 10% of the budget. "Far" ignores changes in the 2 iterations after each restart.

| Set | Rule | Runs | Runs with a cascade | Cascades (onset >= 100) | Follows settlement | Follows (far) | Changes inside (median) | Lag / budget (median) | Last cascade per run: follows | follows (far) | No change inside, first restart after T_prev within 10% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stalled-58 | R/sparse | 58 | 50 | 38 | 63% (24) | 63% (24) | 0 | 0.012 | 70% of 30 | 70% | 84% |
| fresh-4-traced | R/sparse | 4 | 3 | 2 | 0% (0) | 0% (0) | 20 | 0.103 | 0% of 2 | 0% | 0% |
| big-6 | R/sparse | 6 | 4 | 3 | 0% (0) | 0% (0) | 114 | 0.000 | 0% of 3 | 0% | 0% |
| fresh-18 | R/sparse | 17 | 13 | 5 | 0% (0) | 0% (0) | 21 | 0.000 | 0% of 5 | 0% | 0% |
| big-6 | UCF | 6 | 5 | 7 | 14% (1) | 14% (1) | 46 | 0.000 | 20% of 5 | 20% | 14% |
| fresh-18 | UCF | 17 | 15 | 13 | 46% (6) | 46% (6) | 0 | 0.018 | 50% of 10 | 50% | 46% |

On the stalled games, 4 of 38 cascades have support changes inside them (median 0 iterations with a change); of the 34 without, 24 start within 10% of the budget after the last change (median lag 0.0161 of the budget).

Against topic 03's T_settle (PDCFR+ without restarts, 1e-6 threshold; results/t03-runs.csv `t_settle_1e6`), the first late cascade's onset under R/sparse (n 30 games): Spearman of the logs +0.47; onset within 5,000 iterations of T_settle on 67%; onset before T_settle on 33%.

## P2 and P8: restart spacing in a cascade against sharpness

Per game: the mean gap between consecutive restarts over all its cascades (R/sparse; the 192 at 5,000 iterations from E12's caps run, the 58 stalled at 50,000 from t09-p1). Sharpness: analysis/sharpness.py's (global) and topic 02's face sharpness, both relative to the payoff range, LP-solvable games only. P2 asks for Spearman >= 0.5 with 1/sharpness; P8 for an OLS slope of log spacing on log sharpness in [-2.5, -1.5]. The reverse-regression slope (OLS slope / R^2, the slope if all the scatter were noise in sharpness) bounds how steep the relation could be if sharpness were measured with error.

| Games | Sharpness | n | Spearman (spacing, 1/sharpness) | Half A | Half B | Partial, size held (sequences) | OLS slope of log spacing on log sharpness | R^2 | Reverse-regression slope |
|---|---|---|---|---|---|---|---|---|---|
| 192 (5,000) | global | 116 | +0.51 | +0.46 (n 57) | +0.55 (n 59) | +0.45 | -0.16 | 0.26 | -0.60 |
| 192 (5,000) | face | 116 | +0.48 | +0.39 (n 57) | +0.56 (n 59) | +0.42 | -0.05 | 0.13 | -0.39 |
| stalled 58 (50,000) | global | 34 | +0.45 | +0.65 (n 14) | +0.35 (n 20) | +0.38 | -0.21 | 0.18 | -1.16 |
| stalled 58 (50,000) | face | 34 | +0.49 | +0.65 (n 14) | +0.42 (n 20) | +0.43 | -0.21 | 0.20 | -1.04 |
| 192, late cascades only (onset >= 100) | global | 28 | +0.45 | +0.36 (n 16) | +0.70 (n 12) | +0.45 | -0.21 | 0.24 | -0.87 |
| 192, late cascades only (onset >= 100) | face | 28 | +0.45 | +0.28 (n 16) | +0.72 (n 12) | +0.43 | -0.13 | 0.16 | -0.84 |
| 192, iterations per decade of fall | global | 116 | +0.57 | +0.49 (n 57) | +0.66 (n 59) | +0.46 | -0.21 | 0.34 | -0.62 |
| 192, iterations per decade of fall | face | 116 | +0.58 | +0.48 (n 57) | +0.66 (n 59) | +0.48 | -0.08 | 0.22 | -0.35 |
| stalled 58, iterations per decade | global | 34 | +0.54 | +0.69 (n 14) | +0.52 (n 20) | +0.46 | -0.32 | 0.24 | -1.30 |
| stalled 58, iterations per decade | face | 34 | +0.58 | +0.68 (n 14) | +0.61 (n 20) | +0.51 | -0.31 | 0.26 | -1.18 |

Within cascades of 5 or more restarts (239), the gaps grow from one restart to the next by a median factor 1.07 (log-linear fit per cascade); growing in 76%.

## P3, P4, P7, P9 on the 192 mixed games (5,000 iterations)

**P3: the support-stability trigger, half A** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against R/sparse + warm-up 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse/stable:10 | 96 | 0.682 | 1 | 20% | 14% | 2 | 4 | 5.18e+03 | 66, 69 | 0.897 (n 96) |
| R/sparse/stable:30 | 96 | 0.583 | 1 | 20% | 12% | 1 | 4 | 38.8 | 66, 70 | 0.766 (n 96) |
| R/sparse/stable:100 | 96 | 0.746 | 1 | 21% | 10% | 4 | 4 | 7.53e+08 | 66, 70 | 0.981 (n 96) |
| R/sparse/stable:30:once | 96 | 0.633 | 1 | 17% | 15% | 3 | 4 | 422 | 66, 69 | 0.832 (n 96) |
| R/sparse/stable:100:once | 96 | 0.745 | 1 | 20% | 11% | 5 | 4 | 7.53e+08 | 66, 70 | 0.979 (n 96) |
| R/sparse + warm-up 100 | 96 | 0.76 | 1 | 17% | 12% | 2 | 4 | 1.71e+07 | 66, 72 | 1 |

**P3: the support-stability trigger, half B** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against R/sparse + warm-up 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse/stable:10 | 96 | 0.697 | 1 | 23% | 15% | 2 | 5 | 101 | 67, 62 | 1.02 (n 96) |
| R/sparse/stable:30 | 96 | 0.662 | 1 | 22% | 10% | 2 | 5 | 21.8 | 67, 68 | 0.972 (n 96) |
| R/sparse/stable:100 | 96 | 0.686 | 1 | 22% | 10% | 1 | 4 | 11.9 | 67, 68 | 1.01 (n 96) |
| R/sparse/stable:30:once | 96 | 0.628 | 1 | 22% | 10% | 2 | 5 | 21.8 | 67, 67 | 0.922 (n 96) |
| R/sparse/stable:100:once | 96 | 0.689 | 1 | 21% | 11% | 1 | 4 | 11.9 | 67, 68 | 1.01 (n 96) |
| R/sparse + warm-up 100 | 96 | 0.682 | 1 | 21% | 9% | 1 | 6 | 1.09e+10 | 67, 66 | 1 |

**P4: the Applegate-style criterion (beta of the last restart's NashConv), half A** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against exact checks, no extrapolation |
|---|---|---|---|---|---|---|---|---|---|---|
| pdcfr+/restart-avg:0.2:1.5 | 96 | 2.48 | 1 | 10% | 16% | 7 | 1 | 3.67e+08 | 66, 69 | 1.86 (n 96) |
| pdcfr+/restart-avg:0.368:1.5 | 96 | 1.9 | 1 | 15% | 20% | 7 | 0 | 1.89e+08 | 66, 66 | 1.43 (n 96) |
| pdcfr+/restart-avg:0.2:1.5/sparse | 96 | 1.44 | 1 | 15% | 21% | 5 | 1 | 4.29e+07 | 66, 63 | 1.08 (n 96) |
| pdcfr+/restart-avg:0.368:1.5/sparse | 96 | 1.28 | 1 | 15% | 25% | 7 | 2 | 4.15e+07 | 66, 62 | 0.962 (n 96) |
| pdcfr+/restart-avg:0.2:1.5/extrapolate:10:10/sparse | 96 | 0.906 | 1 | 16% | 15% | 4 | 3 | 5.9e+06 | 66, 69 | 0.679 (n 96) |
| pdcfr+/restart-avg:0.368:1.5/extrapolate:10:10/sparse | 96 | 0.654 | 1 | 19% | 14% | 2 | 2 | 48.8 | 66, 68 | 0.49 (n 96) |
| exact checks, no extrapolation | 96 | 1.33 | 1 | 8% | 18% | 5 | 1 | 9.7e+07 | 66, 68 | 1 |

**P4: the Applegate-style criterion (beta of the last restart's NashConv), half B** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against exact checks, no extrapolation |
|---|---|---|---|---|---|---|---|---|---|---|
| pdcfr+/restart-avg:0.2:1.5 | 96 | 5.03 | 1 | 11% | 25% | 11 | 1 | 5.17e+09 | 67, 61 | 1.02 (n 96) |
| pdcfr+/restart-avg:0.368:1.5 | 96 | 4.16 | 1 | 12% | 19% | 10 | 3 | 2.88e+09 | 67, 63 | 0.842 (n 96) |
| pdcfr+/restart-avg:0.2:1.5/sparse | 96 | 5.39 | 1 | 16% | 22% | 13 | 2 | 7.03e+09 | 67, 60 | 1.09 (n 96) |
| pdcfr+/restart-avg:0.368:1.5/sparse | 96 | 4 | 1 | 15% | 26% | 9 | 2 | 1.18e+10 | 67, 58 | 0.809 (n 96) |
| pdcfr+/restart-avg:0.2:1.5/extrapolate:10:10/sparse | 96 | 0.923 | 1 | 19% | 16% | 2 | 2 | 22.2 | 67, 63 | 0.187 (n 96) |
| pdcfr+/restart-avg:0.368:1.5/extrapolate:10:10/sparse | 96 | 1.14 | 1 | 20% | 12% | 3 | 5 | 1.18e+10 | 67, 65 | 0.23 (n 96) |
| exact checks, no extrapolation | 96 | 4.94 | 1 | 8% | 21% | 9 | 0 | 1.24e+10 | 67, 61 | 1 |

**P7: the unit mass at restarts, half A** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against R/sparse + /rescale |
|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse/unit:3 | 96 | 32.4 | 1 | 3% | 39% | 28 | 1 | 1.13e+11 | 66, 57 | 2.04 (n 96) |
| R/sparse/unit:10 | 96 | 38.2 | 1 | 7% | 36% | 28 | 1 | 1.29e+13 | 66, 56 | 2.41 (n 96) |
| R/sparse/unit:30 | 96 | 344 | 1 | 2% | 49% | 38 | 1 | 1.69e+13 | 66, 48 | 21.7 (n 96) |
| R/sparse + /rescale | 96 | 15.9 | 1 | 4% | 32% | 21 | 1 | 1.73e+10 | 66, 61 | 1 |

**P7: the unit mass at restarts, half B** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against R/sparse + /rescale |
|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse/unit:3 | 96 | 91.5 | 1 | 4% | 47% | 32 | 0 | 2.25e+13 | 67, 48 | 1.23 (n 96) |
| R/sparse/unit:10 | 96 | 143 | 1 | 3% | 48% | 32 | 0 | 7.87e+13 | 67, 47 | 1.92 (n 96) |
| R/sparse/unit:30 | 96 | 261 | 1.33 | 3% | 52% | 36 | 0 | 5.74e+13 | 67, 44 | 3.5 (n 96) |
| R/sparse + /rescale | 96 | 74.5 | 1 | 3% | 47% | 28 | 0 | 1.85e+10 | 67, 48 | 1 |

**P9: the step trigger, half A** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against exact checks, no extrapolation | Against E12's bound trigger |
|---|---|---|---|---|---|---|---|---|---|---|---|
| step trigger (P9) | 96 | 5.58 | 1 | 9% | 27% | 12 | 2 | 2.22e+09 | 66, 62 | 4.18 (n 96) | 2.21 (n 96) |
| E12's bound trigger | 96 | 2.53 | 1 | 14% | 18% | 8 | 0 | 8.32e+09 | 66, 67 | 1.89 (n 96) | 1 |
| exact checks, no extrapolation | 96 | 1.33 | 1 | 8% | 18% | 5 | 1 | 9.7e+07 | 66, 68 | 1 | 0.528 (n 96) |

**P9: the step trigger, half B** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against exact checks, no extrapolation | Against E12's bound trigger |
|---|---|---|---|---|---|---|---|---|---|---|---|
| step trigger (P9) | 96 | 17.4 | 1 | 12% | 36% | 20 | 1 | 9.99e+09 | 67, 49 | 3.52 (n 96) | 2.17 (n 96) |
| E12's bound trigger | 96 | 8.03 | 1 | 10% | 28% | 13 | 1 | 1.38e+10 | 67, 57 | 1.63 (n 96) | 1 |
| exact checks, no extrapolation | 96 | 4.94 | 1 | 8% | 21% | 9 | 0 | 1.24e+10 | 67, 61 | 1 | 0.615 (n 96) |

**Half A's choices**: stable: `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/stable:30`; applegate: `pdcfr+/restart-avg:0.368:1.5/sparse`; applegate-x: `pdcfr+/restart-avg:0.368:1.5/extrapolate:10:10/sparse`; unit: `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/unit:3`; step: `pdcfr+/restart-avg:0.5:1.5/sparse/trigger:step`

P4, half A: with the extrapolation, 0.51 times the NashConv of without (n 96).
P4, half B: with the extrapolation, 0.285 times the NashConv of without (n 96).

**E12's three lasting losses to early restarts** (log10 NashConv at 5,000)

| Rule | `liars-dice:sides=5:dice=1-1:wild=1` | `signal:seed=4` | `signal:seed=43` |
|---|---|---|---|
| PDCFR+ (no restarts) | -13.47 | -14.89 | -6.99 |
| R/sparse | -5.56 | -4.73 | -4.71 |
| R/sparse + warm-up 100 | -15.00 | -11.04 | -11.04 |
| R/sparse/stable:10 | -15.00 | -14.77 | -12.58 |
| R/sparse/stable:30 | -15.00 | -15.00 | -12.41 |
| R/sparse/stable:100 | -15.00 | -15.00 | -11.62 |
| R/sparse/stable:30:once | -15.00 | -15.00 | -12.41 |
| R/sparse/stable:100:once | -15.00 | -15.00 | -11.62 |
| pdcfr+/restart-avg:0.368:1.5/sparse | -15.00 | -15.00 | -6.47 |
| pdcfr+/restart-avg:0.368:1.5/extrapolate:10:10/sparse | -15.00 | -14.84 | -5.83 |
| R/sparse/unit:3 | -4.18 | -4.12 | -4.23 |
| R/sparse + /rescale | -4.56 | -4.35 | -4.59 |
| step trigger (P9) | -8.41 | -6.70 | -6.19 |
| E12's bound trigger | -5.36 | -4.68 | -7.08 |

## The 14 hard games (50,000 iterations) and the 58 LP-solvable stalled games (50,000)

**The 14 hard games** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against R/sparse + warm-up 100 | Against R/sparse + /rescale |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse + warm-up 100 | 14 | 0.945 | 1 | 36% | 36% | 0 | 0 | 2.05 | 0, 0 | 1 | 0.1 (n 14) |
| R/sparse/stable:30 | 14 | 0.946 | 0.986 | 43% | 21% | 0 | 0 | 1.78 | 0, 0 | 1 (n 14) | 0.1 (n 14) |
| pdcfr+/restart-avg:0.368:1.5/sparse | 14 | 0.671 | 0.98 | 50% | 29% | 0 | 1 | 2 | 0, 0 | 0.711 (n 14) | 0.0713 (n 14) |
| pdcfr+/restart-avg:0.368:1.5/extrapolate:10:10/sparse | 14 | 0.267 | 0.995 | 43% | 29% | 0 | 1 | 2.01 | 0, 0 | 0.283 (n 14) | 0.0284 (n 14) |
| step trigger (P9) | 14 | 1 | 0.998 | 29% | 36% | 0 | 0 | 2.42 | 0, 0 | 1.06 (n 14) | 0.106 (n 14) |
| R/sparse/unit:3 | 14 | 2.91 | 8.36 | 21% | 71% | 7 | 2 | 107 | 0, 0 | 3.09 (n 14) | 0.309 (n 14) |
| R/sparse/unit:10 | 14 | 3.1 | 2.53 | 7% | 86% | 5 | 1 | 345 | 0, 0 | 3.28 (n 14) | 0.329 (n 14) |
| R/sparse/unit:30 | 14 | 3.51 | 13.7 | 14% | 79% | 8 | 1 | 79.9 | 0, 0 | 3.72 (n 14) | 0.373 (n 14) |
| R/sparse + /rescale | 14 | 9.42 | 5.46 | 0% | 86% | 6 | 0 | 144 | 0, 0 | 9.98 (n 14) | 1 |

**The 58 LP-solvable stalled games** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against R/sparse + /rescale |
|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse/unit:3 | 58 | 1.45e+03 | 25.4 | 10% | 69% | 36 | 2 | 5.6e+10 | 29, 11 | 0.392 (n 58) |
| R/sparse/unit:10 | 58 | 2.95e+03 | 111 | 3% | 72% | 35 | 1 | 4.85e+11 | 29, 14 | 0.794 (n 58) |
| R/sparse/unit:30 | 58 | 7.14e+03 | 77.5 | 3% | 74% | 38 | 1 | 1.62e+12 | 29, 12 | 1.92 (n 58) |
| R/sparse + /rescale | 58 | 3.71e+03 | 293 | 0% | 76% | 38 | 0 | 8.12e+10 | 29, 12 | 1 |
| R/sparse + warm-up 100 | 58 | 1.21 | 1 | 28% | 21% | 1 | 0 | 7.33e+08 | 29, 31 | 0.000327 (n 58) |

Per game, the hard set (log10 NashConv at 50,000):

| Game | R/sparse | R/sparse + warm-up 100 | R/sparse/stable:30 | pdcfr+/restart-avg:0.368:1.5/sparse | pdcfr+/restart-avg:0.368:1.5/extrapolate:10:10/sparse | step trigger (P9) | R/sparse/unit:3 | R/sparse/unit:10 | R/sparse/unit:30 | R/sparse + /rescale |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=53` | -7.23 | -7.23 | -7.23 | -7.23 | -7.23 | -7.23 | -7.23 | -7.23 | -7.23 | -7.23 |
| `leduc:cap=1` | -5.68 | -5.37 | -5.85 | -5.71 | -5.71 | -5.96 | -3.83 | -4.49 | -4.58 | -4.49 |
| `leduc+skew:2:883+drop:0.25:838` | -6.11 | -6.12 | -6.11 | -6.11 | -6.11 | -6.11 | -5.81 | -5.19 | -4.93 | -5.97 |
| `signal:seed=30` | -5.66 | -5.71 | -5.71 | -5.36 | -5.35 | -5.67 | -3.80 | -4.62 | -3.78 | -5.13 |
| `leduc:bets=2-2` | -5.60 | -5.82 | -6.00 | -6.27 | -6.26 | -5.72 | -8.19 | -5.43 | -5.85 | -5.27 |
| `signal:seed=34` | -5.49 | -5.45 | -5.40 | -5.43 | -5.41 | -5.42 | -4.79 | -5.22 | -4.95 | -3.60 |
| `leduc+noise:0.1:953+skew:2:122` | -5.78 | -5.78 | -5.82 | -5.80 | -5.84 | -5.90 | -4.37 | -5.55 | -3.98 | -3.62 |
| `duel:seed=27` | -7.11 | -7.10 | -7.18 | -7.18 | -7.14 | -6.72 | -5.08 | -4.98 | -5.20 | -5.39 |
| `signal:seed=9` | -6.35 | -6.81 | -6.37 | -8.28 | -13.93 | -6.43 | -5.15 | -3.81 | -4.79 | -4.78 |
| `signal:seed=63` | -6.03 | -6.08 | -5.78 | -6.01 | -6.01 | -6.03 | -4.89 | -5.02 | -4.59 | -3.90 |
| `signal:seed=5` | -5.87 | -5.86 | -5.87 | -5.89 | -5.88 | -5.88 | -8.75 | -9.29 | -10.77 | -4.93 |
| `duel:seed=51` | -6.63 | -6.63 | -6.63 | -6.63 | -6.63 | -6.60 | -6.66 | -6.52 | -6.59 | -6.62 |
| `signal:seed=890+skew:1:891` | -5.14 | -5.12 | -5.14 | -5.22 | -5.23 | -5.03 | -5.02 | -4.95 | -5.10 | -4.60 |
| `signal:seed=19` | -5.00 | -4.93 | -4.92 | -4.97 | -4.95 | -4.94 | -3.60 | -4.46 | -3.67 | -4.49 |

## P3 on seven big games (chosen in advance)

| Game | Budget | R/sparse | R/sparse + warm-up 100 | R/sparse/stable:30 |
|---|---|---|---|---|
| `leduc:ranks=9:bets=3-3` | 50,000 | -14.58 | -14.95 | -7.27 |
| `leduc:ranks=12` | 20,000 | -5.35 | -5.65 | -5.36 |
| `liars-dice:sides=6:wild=0` | 50,000 | -15.00 | -15.00 | -15.00 |
| `goofspiel:6:info=winners` | 5,000 | -4.61 | -4.62 | -4.66 |
| `leduc:ranks=6:suits=4` | 20,000 | -5.56 | -5.61 | -5.66 |
| `leduc:ranks=11+skew:1` | 20,000 | -5.19 | -5.25 | -5.10 |
| `goofspiel:6:order=fixed` | 5,000 | -14.90 | -11.91 | -15.00 |

**The seven** (against R/sparse; ratio = geometric mean of NashConv ratios)

| Rule | Games | Ratio | Median | Ahead | Behind | 10x behind | 10x ahead | Worst | At the floor (base, rule) | Against R/sparse + warm-up 100 |
|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse + warm-up 100 | 7 | 2.06 | 0.901 | 71% | 14% | 1 | 0 | 995 | 1, 1 | 1 |
| R/sparse/stable:30 | 7 | 10.5 | 0.999 | 43% | 29% | 1 | 0 | 2.04e+07 | 1, 2 | 5.1 (n 7) |

First restart iteration (t09-fresh-events.csv): `goofspiel:6:info=winners` 2188; `goofspiel:6:order=fixed` 2323; `leduc:ranks=12` 5179; `leduc:ranks=6:suits=4` 5429; `liars-dice:sides=6:wild=0` 49

## P5: does stability after a restart predict the next restart?

Restarts (kinds average and extrapolated) on the seven sensitive games and `duel:seed=53` (50,000 iterations; UNDO, UC and the plain pace from t09-sens, UCF from E19). Stable: the iterate's NashConv at every check within 50 iterations (before any next restart) at most 10 times the restart's. Soon: the next restart within 1,000 iterations.

| Rule | Restarts | Stable | Soon (base rate) | Accuracy | Balanced accuracy | Soon if stable | Soon if not | Restarts with the next after 50: n, accuracy |
|---|---|---|---|---|---|---|---|---|
| plain pace (never undone) | 81 | 75% | 79% | 79% | 72% | 89% | 50% | 42, 69% |
| UNDO | 88 | 81% | 70% | 72% | 61% | 76% | 47% | 53, 58% |
| UC | 114 | 83% | 78% | 79% | 65% | 84% | 47% | 72, 71% |
| UCF | 114 | 83% | 78% | 79% | 65% | 84% | 47% | 72, 71% |
| UNDO, UC and plain pace pooled | 283 | 80% | 76% | 77% | 65% | 83% | 48% | 167, 66% |

UCF restarts at exactly the same iterations as UC on all eight games (the 0.001 floor never acts here), so it is left out of the pooled row and of what follows.

The last restart before each run's final 1,000 iterations whose next comes later than 1,000 (or never): 8 of 20 were stable by this measure.

Per run (rule, game): restarts, accuracy, base rate

| Rule | Game | Restarts | Accuracy | Soon |
|---|---|---|---|---|
| plain pace (never undone) | `duel:seed=24` | 7 | 71% | 71% |
| plain pace (never undone) | `duel:seed=27` | 13 | 85% | 77% |
| plain pace (never undone) | `duel:seed=51` | 13 | 85% | 85% |
| plain pace (never undone) | `duel:seed=53` | 3 | 67% | 67% |
| plain pace (never undone) | `leduc+noise:0.1:953+skew:2:122` | 10 | 70% | 70% |
| plain pace (never undone) | `leduc:bets=2-2` | 11 | 82% | 91% |
| plain pace (never undone) | `signal:seed=554+mistake:30:1:257` | 10 | 80% | 70% |
| plain pace (never undone) | `signal:seed=9` | 14 | 79% | 86% |
| UC | `duel:seed=24` | 20 | 75% | 80% |
| UC | `duel:seed=27` | 13 | 69% | 69% |
| UC | `duel:seed=51` | 7 | 71% | 71% |
| UC | `duel:seed=53` | 3 | 67% | 67% |
| UC | `leduc+noise:0.1:953+skew:2:122` | 9 | 56% | 56% |
| UC | `leduc:bets=2-2` | 29 | 86% | 90% |
| UC | `signal:seed=554+mistake:30:1:257` | 19 | 89% | 84% |
| UC | `signal:seed=9` | 14 | 86% | 71% |
| UNDO | `duel:seed=24` | 14 | 50% | 50% |
| UNDO | `duel:seed=27` | 13 | 69% | 69% |
| UNDO | `duel:seed=51` | 7 | 71% | 71% |
| UNDO | `duel:seed=53` | 3 | 67% | 67% |
| UNDO | `leduc+noise:0.1:953+skew:2:122` | 9 | 56% | 56% |
| UNDO | `leduc:bets=2-2` | 9 | 67% | 89% |
| UNDO | `signal:seed=554+mistake:30:1:257` | 19 | 89% | 84% |
| UNDO | `signal:seed=9` | 14 | 86% | 71% |

## P6: which infosets the pace shrinks inside a stretch without restarts

E19's cycle records under UNDO (13 windows of 50 or 100 passes, F:/claude-hdd-scratch/rust_mc_cfr-lab/e19). Shrunk: the pace's product fell inside the window. Support (realisation probability above 1e-6) changed inside the window; differs from the final support (UNDO's last pass at 50,000, t09 p6 records); moving: mean L1 change of sigma per pass above 1e-6; recurrence unsettled: a one-ratio linear recurrence of sigma's steps (d_t+1 = rho d_t) leaves more than 1% of their square; late under PDCFR+: one of its actions changed support status after the window's start in topic 03's run without restarts.

| Window | Effect of the stretch | Infosets | Shrunk | Shrunk: support changed | Shrunk: not final support | Shrunk: moving | Shrunk: recurrence unsettled | Shrunk: late under PDCFR+ | Not shrunk: changed / not final / moving / unsettled |
|---|---|---|---|---|---|---|---|---|---|
| d51-3000 | revives | 1372 | 6 | 0% | 0% | 83% | 100% | 0% | 0% / 1% / 2% / 7% |
| d51-6000 | revives | 1372 | 2 | 0% | 0% | 100% | 100% | 0% | 0% / 1% / 3% / 7% |
| d51-12000 | revives | 1372 | 0 |  |  | nan% | nan% |  | 0% / 1% / 3% / 7% |
| d51-16000 | revives | 1372 | 1 | 0% | 0% | 0% | 100% | 0% | 0% / 1% / 1% / 7% |
| r9m-1000 | revives | 2484 | 16 | 75% | 38% | 100% | 75% |  | 11% / 5% / 25% / 16% |
| r9m-4000 | revives | 2484 | 15 | 67% | 60% | 100% | 47% |  | 9% / 4% / 23% / 15% |
| r9m-7000 | revives | 2484 | 7 | 0% | 0% | 100% | 100% |  | 0% / 0% / 16% / 16% |
| bets-1500 | stalls | 288 | 1 | 0% | 0% | 100% | 100% | 0% | 0% / 0% / 20% / 20% |
| bets-3000 | stalls | 288 | 0 |  |  | nan% | nan% |  | 0% / 0% / 19% / 20% |
| bets-10000 | stalls | 288 | 3 | 0% | 0% | 100% | 100% | 0% | 0% / 0% / 19% / 19% |
| d24-3000 | slows | 4 | 1 | 0% | 0% | 100% | 100% | 0% | 33% / 33% / 100% / 100% |
| d24-12000 | slows | 4 | 0 |  |  | nan% | nan% |  | 0% / 0% / 0% / 0% |
| d24-20000 | slows | 4 | 0 |  |  | nan% | nan% |  | 0% / 0% / 0% / 0% |

By effect (shrunk infosets pooled over the windows):

| Effect | Shrunk infosets | Support changed | Not final support | Moving | Recurrence unsettled | Median shrink (log10) |
|---|---|---|---|---|---|---|
| revives | 47 | 47% | 32% | 96% | 74% | -0.11 |
| stalls | 4 | 0% | 0% | 100% | 100% | -0.086 |
| slows | 1 | 0% | 0% | 100% | 100% | -0.079 |

