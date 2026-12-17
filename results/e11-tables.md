# E11: guards against bad restarts, longer budgets and bigger games

## Guards against bad restarts

192 mixed games, 5,000 iterations with checks counted. The unguarded rule is E10's choice, `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10`. Ratios are of NashConv to `pdcfr+`'s on the same games; "worst" is the largest.

| Rule | Half A: mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor | Half B: mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | -12.80 | 0.23 | 23% | 14% | 2.07e+10 | 67 | -12.74 | 0.0743 | 29% | 11% | 221 | 70 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` (chosen: lowest mean on half A) | -12.84 | 0.207 | 21% | 16% | 1.45e+10 | 66 | -12.79 | 0.0659 | 26% | 14% | 190 | 67 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/rollback:2` | -12.59 | 0.37 | 19% | 18% | 2.49e+10 | 67 | -12.53 | 0.118 | 25% | 19% | 263 | 65 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/rollback:4` | -12.65 | 0.324 | 21% | 12% | 2.45e+10 | 70 | -12.61 | 0.0992 | 29% | 15% | 244 | 67 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse/rollback:4` | -12.64 | 0.328 | 17% | 18% | 1.66e+10 | 69 | -12.55 | 0.114 | 25% | 19% | 291 | 63 |
| `pcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | -12.71 | 0.283 | 21% | 15% | 1.29e+10 | 70 | -12.48 | 0.136 | 27% | 18% | 2.81e+10 | 62 |
| `pdcfr+/restart-avg:0.5:1.5/sparse` | -12.72 | 0.276 | 21% | 10% | 1.49e+10 | 68 | -12.10 | 0.326 | 22% | 21% | 182 | 61 |
| `pdcfr+` | -12.16 | 1 | 0% | 0% | 1 | 63 | -11.61 | 1 | 0% | 0% | 1 | 55 |
| `pcfr+` | -11.78 | 2.38 | 12% | 25% | 5.96e+09 | 60 | -11.48 | 1.35 | 21% | 22% | 1.84e+10 | 58 |

`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` against the unguarded rule on half B: geometric mean ratio 0.887, ahead on 15% of games and behind on 16%, largest loss 27.7, largest gain 7.95e-06.

**Splitting the budget between `pdcfr+` and the restart rule** (from the same runs' checkpoints: one for 1,778 iterations and the other for 3,162, 4,940 in all, scoring the better; against `pdcfr+` for 5,000)

| Half | Runs | Mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |
|---|---|---|---|---|---|---|---|
| A | the restart rule for 5,000 | -12.80 | 0.23 | 23% | 14% | 2.07e+10 | 67 |
| A | `pdcfr+` 1,778 + restart rule 3,162 | -12.47 | 0.49 | 16% | 19% | 2.78e+10 | 68 |
| A | `pdcfr+` 3,162 + restart rule 1,778 | -12.14 | 1.05 | 6% | 28% | 2.6e+07 | 67 |
| A | `pdcfr+` for 3,162 alone | -11.75 | 2.54 | 1% | 34% | 2.6e+07 | 62 |
| B | the restart rule for 5,000 | -12.74 | 0.0743 | 29% | 11% | 221 | 70 |
| B | `pdcfr+` 1,778 + restart rule 3,162 | -12.03 | 0.376 | 24% | 22% | 1.25e+10 | 65 |
| B | `pdcfr+` 3,162 + restart rule 1,778 | -11.87 | 0.553 | 20% | 27% | 9.65e+09 | 63 |
| B | `pdcfr+` for 3,162 alone | -11.05 | 3.6 | 7% | 41% | 9.65e+09 | 52 |

## 50,000 iterations

The 69 games where `pdcfr+` stops short of the floor at 5,000 (E9), run ten times longer. The 5,000 column is from the guard runs above.

**Games at the floor, of 69**

| Rule | 5,000 | 10,000 | 17,783 | 31,623 | 50,000 |
|---|---|---|---|---|---|
| `pdcfr+` | 0 | 11 | 14 | 17 | 22 |
| `pcfr+` | 3 | 11 | 12 | 15 | 20 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 19 | 28 | 32 | 32 | 37 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 18 | 28 | 32 | 36 | 34 |

**Mean log10 NashConv**

| Rule | 5,000 | 10,000 | 17,783 | 31,623 | 50,000 |
|---|---|---|---|---|---|
| `pdcfr+` | -6.34 | -7.90 | -8.67 | -9.79 | -10.47 |
| `pcfr+` | -6.19 | -7.58 | -8.29 | -9.16 | -9.99 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | -8.97 | -10.76 | -11.69 | -12.44 | -12.79 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | -9.09 | -10.73 | -11.78 | -12.37 | -12.89 |

**Against `pdcfr+` at the same budget, all (69 games)**

| Rule | Budget | Mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |
|---|---|---|---|---|---|---|---|
| `pcfr+` | 5,000  | -6.19 | 1.4 | 42% | 54% | 4.66e+08 | 3 |
| `pcfr+` | 10,000  | -7.58 | 2.11 | 36% | 51% | 6.28e+09 | 11 |
| `pcfr+` | 50,000  | -9.99 | 2.98 | 28% | 45% | 2.75e+09 | 20 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 5,000  | -8.97 | 0.00235 | 68% | 28% | 221 | 19 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 10,000  | -10.76 | 0.00137 | 62% | 19% | 5.32 | 28 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 50,000  | -12.79 | 0.0047 | 58% | 12% | 7.84e+08 | 37 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5,000  | -9.09 | 0.00176 | 62% | 29% | 8.22e+07 | 18 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 10,000  | -10.73 | 0.00147 | 65% | 12% | 5.6e+08 | 28 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 50,000  | -12.89 | 0.0038 | 51% | 13% | 1.09e+08 | 34 |

**Against `pdcfr+` at the same budget, half B only (38 games)**

| Rule | Budget | Mean log10 | Geo. mean ratio | Ahead | Behind | Worst | At the floor |
|---|---|---|---|---|---|---|---|
| `pcfr+` | 5,000  | -6.37 | 1.17 | 45% | 50% | 2.74e+08 | 2 |
| `pcfr+` | 10,000  | -7.49 | 1.51 | 45% | 42% | 6.28e+09 | 6 |
| `pcfr+` | 50,000  | -9.59 | 2.6 | 37% | 37% | 2.75e+09 | 11 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 5,000  | -9.28 | 0.00144 | 66% | 29% | 221 | 12 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 10,000  | -10.67 | 0.000995 | 61% | 26% | 5.32 | 18 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 50,000  | -12.06 | 0.00874 | 55% | 13% | 7.84e+08 | 20 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 5,000  | -9.43 | 0.00102 | 61% | 26% | 190 | 12 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 10,000  | -10.79 | 0.000753 | 68% | 11% | 3.25 | 17 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 50,000  | -12.50 | 0.00319 | 53% | 8% | 2.58 | 21 |

**The restart rule's largest losses and gains at 50,000** (log10 NashConv: rule, `pdcfr+`; and at 5,000)

- `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`: -6.1, -15.0; at 5,000 -4.1, -4.5
- `goofspiel:4:order=random:info=bids:payoff=points`: -13.8, -15.0; at 5,000 -14.9, -10.3
- `leduc:ranks=4`: -5.5, -5.8; at 5,000 -4.6, -4.9
- `leduc:cap=1`: -5.6, -5.9; at 5,000 -4.6, -4.8
- `signal:seed=13`: -14.8, -15.0; at 5,000 -5.8, -5.7
- `goofspiel:4:order=random:info=winners:payoff=points`: -14.7, -6.5; at 5,000 -5.0, -5.0
- `duel:seed=55`: -14.4, -6.1; at 5,000 -5.2, -4.9
- `duel:seed=24`: -15.0, -6.6; at 5,000 -15.0, -5.3
- `duel:seed=10`: -15.0, -6.4; at 5,000 -4.7, -4.9
- `duel:seed=56`: -15.0, -6.0; at 5,000 -14.3, -5.0

Of the 3 games where the restart rule was 10 times or more behind `pdcfr+` at 5,000, it is within 10 times at 50,000 on 3 and at the floor on 3 (`pdcfr+` on 2).

## Bigger games

2,000 iterations with checks counted; NashConv of the best of the answer and the last iterate.

| Game | Budget | `pdcfr+` | `pcfr+` | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` |
|---|---|---|---|---|---|
| `leduc:ranks=10` | 562 | 1.58e-03 | 2.19e-03 | 3.67e-03 | 2.57e-03 |
| `leduc:ranks=13` | 562 | 1.29e-03 | 2.21e-03 | 3.43e-03 | 1.46e-03 |
| `liars-dice:sides=7` | 562 | 2.49e-03 | 2.51e-03 | 4.06e-03 | 4.05e-03 |
| `liars-dice:sides=8` | 562 | 2.73e-03 | 2.63e-03 | 5.15e-03 | 4.53e-03 |
| `goofspiel:6:order=fixed` | 562 | 8.44e-04 | 1.62e-03 | 1.47e-03 | 4.83e-03 |
| `liars-dice:dice=2-1:sides=4` | 562 | 1.80e-03 | 1.02e-03 | 2.93e-03 | 2.61e-03 |
| `leduc:ranks=10` | 1,000 | 5.55e-04 | 8.59e-04 | 1.60e-03 | 7.98e-04 |
| `leduc:ranks=13` | 1,000 | 5.29e-04 | 4.67e-04 | 9.49e-04 | 8.26e-04 |
| `liars-dice:sides=7` | 1,000 | 1.25e-03 | 1.30e-03 | 1.54e-03 | 1.77e-03 |
| `liars-dice:sides=8` | 1,000 | 1.60e-03 | 1.17e-03 | 1.86e-03 | 1.80e-03 |
| `goofspiel:6:order=fixed` | 1,000 | 3.65e-05 | 3.28e-04 | 4.29e-04 | 6.40e-04 |
| `liars-dice:dice=2-1:sides=4` | 1,000 | 1.25e-04 | 1.95e-04 | 5.68e-04 | 1.55e-04 |
| `leduc:ranks=10` | 2,000 | 2.21e-04 | 2.33e-04 | 4.83e-04 | 2.56e-04 |
| `leduc:ranks=13` | 2,000 | 1.51e-04 | 1.29e-04 | 2.46e-04 | 1.29e-04 |
| `liars-dice:sides=7` | 2,000 | 3.68e-04 | 3.63e-04 | 5.86e-04 | 2.72e-04 |
| `liars-dice:sides=8` | 2,000 | 2.91e-04 | 1.65e-04 | 4.58e-04 | 3.17e-04 |
| `goofspiel:6:order=fixed` | 2,000 | 5.27e-06 | 4.05e-05 | 7.67e-06 | 2.82e-08 |
| `liars-dice:dice=2-1:sides=4` | 2,000 | 2.70e-05 | 2.59e-05 | 6.74e-05 | 1.47e-05 |

