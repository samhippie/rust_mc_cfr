# Topic 14 tables

Written by `analysis/t14_control.py`. Reads results/t14-*.csv (experiments/t14_control.py) and the E16-E19 runs it compares against, writes results/t14-tables.md and gzips the raw result files. Scores are log10 of the better of the average (or restart point) and the last iterate, floored at -15, as in E15-E19; ratios are geometric means of NashConv. single the sensitive seven and duel:seed=53 at 50,000: per game, with restarts r9m leduc:ranks=9+mistake:10:0.5 at 50,000: every rule, with its restarts and longest gap hard the 14 hard games at 100,000 stalled E11's 69 stalled games at 50,000: GROW and SYM_UCF against UCF and UNDO, and the freeze count (P3): a game is frozen under a rule if it ends 10 times or more behind the reference and its score moves less than an order between 5,623 and 50,000. The same count for E18's PMU against UNDO checks the definition (E18 reported 12). big E11's six big games at E12's budgets: FREEH against UCF and UNDO

## The sensitive seven and duel:seed=53 at 50,000

| Game | Budget | gainp | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UCF | SYM_U (UNDO + sym) | SYM_UC (UC + sym) | SYM_UCF (UCF + sym) | GROW (UCF + grow 8/10 x1.5) | FREEH (UC + k below 1e-3 for 20) | GROW2 (UCF + grow 10/10 x1.25, exploratory) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | 50,000 | -14.54 | -4.96 | -14.85 | -14.85 | -4.88 | -5.36 | -4.75 | -14.67 | -5.09 | -14.99 |
| `duel:seed=24` | 50,000 | -15.00 | -12.38 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -7.04 | -15.00 | -9.61 |
| `signal:seed=554+mistake:30:1:257` | 50,000 | -14.06 | -8.60 | -8.60 | -8.60 | -6.99 | -6.99 | -13.36 | -9.20 | -8.60 | -13.74 |
| `duel:seed=51` | 50,000 | -6.63 | -14.93 | -14.93 | -14.93 | -10.82 | -10.82 | -10.82 | -14.83 | -14.93 | -15.00 |
| `duel:seed=27` | 50,000 | -7.07 | -8.19 | -8.49 | -8.49 | -4.76 | -4.70 | -4.76 | -7.65 | -8.19 | -8.37 |
| `signal:seed=9` | 50,000 | -6.32 | -6.41 | -6.64 | -6.64 | -5.40 | -5.34 | -5.49 | -9.15 | -6.41 | -7.56 |
| `leduc+noise:0.1:953+skew:2:122` | 50,000 | -5.96 | -6.20 | -6.20 | -6.20 | -5.53 | -6.04 | -5.56 | -14.16 | -6.26 | -6.47 |
| `duel:seed=53` | 50,000 | -7.24 | -7.66 | -7.66 | -7.66 | -7.74 | -7.74 | -7.74 | -7.78 | -7.66 | -13.52 |

Restarts under each new rule (and UCF): count, last, longest gap.

| Game | Rule | Restarts | Last | Longest gap |
|---|---|---|---|---|
| `leduc:bets=2-2` | UCF | 30 | 14,406 | 5,395 (to 6,342) |
| `leduc:bets=2-2` | SYM_U (UNDO + sym) | 11 | 916 | 474 (to 558) |
| `leduc:bets=2-2` | SYM_UC (UC + sym) | 12 | 1,156 | 474 (to 558) |
| `leduc:bets=2-2` | SYM_UCF (UCF + sym) | 10 | 990 | 474 (to 805) |
| `leduc:bets=2-2` | GROW (UCF + grow 8/10 x1.5) | 27 | 12,213 | 8,092 (to 10,693) |
| `leduc:bets=2-2` | FREEH (UC + k below 1e-3 for 20) | 9 | 886 | 474 (to 825) |
| `duel:seed=24` | UCF | 21 | 18,330 | 8,092 (to 18,330) |
| `duel:seed=24` | SYM_U (UNDO + sym) | 19 | 6,159 | 1,185 (to 1,347) |
| `duel:seed=24` | SYM_UC (UC + sym) | 19 | 6,159 | 1,185 (to 1,347) |
| `duel:seed=24` | SYM_UCF (UCF + sym) | 19 | 6,159 | 1,185 (to 1,347) |
| `duel:seed=24` | GROW (UCF + grow 8/10 x1.5) | 8 | 15,492 | 12,138 (to 12,827) |
| `duel:seed=24` | FREEH (UC + k below 1e-3 for 20) | 21 | 18,330 | 8,092 (to 18,330) |
| `signal:seed=554+mistake:30:1:257` | UCF | 19 | 7,075 | 2,398 (to 5,771) |
| `signal:seed=554+mistake:30:1:257` | SYM_U (UNDO + sym) | 11 | 2,539 | 474 (to 643) |
| `signal:seed=554+mistake:30:1:257` | SYM_UC (UC + sym) | 11 | 2,539 | 474 (to 643) |
| `signal:seed=554+mistake:30:1:257` | SYM_UCF (UCF + sym) | 26 | 8,647 | 711 (to 1,344) |
| `signal:seed=554+mistake:30:1:257` | GROW (UCF + grow 8/10 x1.5) | 17 | 25,031 | 18,207 (to 22,283) |
| `signal:seed=554+mistake:30:1:257` | FREEH (UC + k below 1e-3 for 20) | 19 | 7,075 | 2,398 (to 5,771) |
| `duel:seed=51` | UCF | 8 | 20,024 | 18,207 (to 19,999) |
| `duel:seed=51` | SYM_U (UNDO + sym) | 7 | 1,303 | 1,206 (to 1,233) |
| `duel:seed=51` | SYM_UC (UC + sym) | 7 | 1,303 | 1,206 (to 1,233) |
| `duel:seed=51` | SYM_UCF (UCF + sym) | 7 | 1,303 | 1,206 (to 1,233) |
| `duel:seed=51` | GROW (UCF + grow 8/10 x1.5) | 13 | 19,570 | 18,207 (to 19,350) |
| `duel:seed=51` | FREEH (UC + k below 1e-3 for 20) | 8 | 20,024 | 18,207 (to 19,999) |
| `duel:seed=27` | UCF | 13 | 14,363 | 8,092 (to 9,545) |
| `duel:seed=27` | SYM_U (UNDO + sym) | 7 | 19,037 | 18,418 (to 18,497) |
| `duel:seed=27` | SYM_UC (UC + sym) | 7 | 6,043 | 5,395 (to 6,001) |
| `duel:seed=27` | SYM_UCF (UCF + sym) | 5 | 606 | 316 (to 606) |
| `duel:seed=27` | GROW (UCF + grow 8/10 x1.5) | 10 | 45,428 | 27,626 (to 33,290) |
| `duel:seed=27` | FREEH (UC + k below 1e-3 for 20) | 13 | 11,516 | 8,092 (to 10,220) |
| `signal:seed=9` | UCF | 14 | 9,974 | 5,395 (to 9,974) |
| `signal:seed=9` | SYM_U (UNDO + sym) | 13 | 5,016 | 3,597 (to 4,559) |
| `signal:seed=9` | SYM_UC (UC + sym) | 13 | 4,938 | 3,597 (to 4,559) |
| `signal:seed=9` | SYM_UCF (UCF + sym) | 13 | 4,938 | 3,597 (to 4,559) |
| `signal:seed=9` | GROW (UCF + grow 8/10 x1.5) | 14 | 35,948 | 12,201 (to 35,948) |
| `signal:seed=9` | FREEH (UC + k below 1e-3 for 20) | 14 | 31,889 | 27,310 (to 31,889) |
| `leduc+noise:0.1:953+skew:2:122` | UCF | 9 | 16,589 | 12,138 (to 16,589) |
| `leduc+noise:0.1:953+skew:2:122` | SYM_U (UNDO + sym) | 10 | 8,634 | 5,395 (to 7,568) |
| `leduc+noise:0.1:953+skew:2:122` | SYM_UC (UC + sym) | 13 | 47,571 | 40,965 (to 43,974) |
| `leduc+noise:0.1:953+skew:2:122` | SYM_UCF (UCF + sym) | 9 | 2,035 | 711 (to 2,035) |
| `leduc+noise:0.1:953+skew:2:122` | GROW (UCF + grow 8/10 x1.5) | 11 | 39,394 | 12,138 (to 39,394) |
| `leduc+noise:0.1:953+skew:2:122` | FREEH (UC + k below 1e-3 for 20) | 9 | 16,589 | 12,138 (to 16,589) |
| `duel:seed=53` | UCF | 3 | 34 | 19 (to 34) |
| `duel:seed=53` | SYM_U (UNDO + sym) | 3 | 34 | 19 (to 34) |
| `duel:seed=53` | SYM_UC (UC + sym) | 3 | 34 | 19 (to 34) |
| `duel:seed=53` | SYM_UCF (UCF + sym) | 3 | 34 | 19 (to 34) |
| `duel:seed=53` | GROW (UCF + grow 8/10 x1.5) | 4 | 54 | 20 (to 54) |
| `duel:seed=53` | FREEH (UC + k below 1e-3 for 20) | 3 | 34 | 19 (to 34) |

## leduc:ranks=9+mistake:10:0.5 at 50,000

| Rule | log10 at 7,000 | at 20,000 | at 50,000 | Restarts | Last | Longest gap |
|---|---|---|---|---|---|---|
| gainp | -5.25 | -6.00 | -6.91 | 0 |  |  |
| pace undone (UNDO) | -3.61 | -13.24 | -14.16 | 27 | 17,696 | 8,092 (to 8,352) |
| UC (UNDO, pace capped at 100) | -5.82 | -7.35 | -8.92 | 16 | 23,819 | 18,207 (to 21,026) |
| UCF | -5.65 | -7.16 | -10.86 | 17 | 48,972 | 41,059 (to 45,364) |
| SYM_U (UNDO + sym) | -5.09 | -6.07 | -6.40 | 12 | 2,242 | 1,066 (to 2,031) |
| SYM_UC (UC + sym) | -5.55 | -6.27 | -6.06 | 12 | 2,469 | 711 (to 921) |
| SYM_UCF (UCF + sym) | -5.28 | -6.44 | -6.31 | 13 | 2,837 | 1,066 (to 2,837) |
| GROW (UCF + grow 8/10 x1.5) | -5.39 | -6.64 | -13.90 | 31 | 40,424 | 27,310 (to 29,429) |
| FREEH (UC + k below 1e-3 for 20) | -5.65 | -6.82 | -11.77 | 20 | 49,268 | 41,439 (to 44,585) |
| FREEHG (UC + g below 1e-3 for 20) | -5.72 | -6.66 | -12.22 | 20 | 49,406 | 41,281 (to 44,288) |
| EXEMPT (UCF, g 0.1-0.2 at 7,000 uncapped) | -5.66 | -7.09 | -13.61 | 27 | 40,349 | 27,784 (to 32,089) |

## The 14 hard games at 100,000

**At 100,000 iterations**

| Rule | Mean log10 | Against pace undone (UNDO) | Against UCF | 10x behind pace undone (UNDO) | 10x behind UCF | Games | At the floor |
|---|---|---|---|---|---|---|---|
| gainp | -11.69 | 4.29 | 20.6 | 3 | 3 | 14 | 0 |
| pace undone (UNDO) | -12.32 | 1 | 4.79 | 0 | 1 | 14 | 1 |
| UC (UNDO, pace capped at 100) | -13.04 | 0.193 | 0.923 | 0 | 0 | 14 | 1 |
| UCF | -13.00 | 0.209 | 1 | 0 | 0 | 14 | 1 |
| SYM_U (UNDO + sym) | -9.51 | 649 | 3.11e+03 | 6 | 6 | 14 | 1 |
| SYM_UCF (UCF + sym) | -8.81 | 3.23e+03 | 1.55e+04 | 7 | 7 | 14 | 1 |
| GROW (UCF + grow 8/10 x1.5) | -13.27 | 0.113 | 0.543 | 2 | 2 | 14 | 5 |
| FREEH (UC + k below 1e-3 for 20) | -12.73 | 0.392 | 1.88 | 0 | 1 | 14 | 1 |
| GROW2 (UCF + grow 10/10 x1.25, exploratory) | -12.97 | 0.226 | 1.08 | 1 | 1 | 14 | 5 |

| Game | Budget | gainp | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UCF | SYM_U (UNDO + sym) | SYM_UCF (UCF + sym) | GROW (UCF + grow 8/10 x1.5) | FREEH (UC + k below 1e-3 for 20) | GROW2 (UCF + grow 10/10 x1.25, exploratory) |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=53` | 100,000 | -7.74 | -15.00 | -15.00 | -15.00 | -7.91 | -7.91 | -15.00 | -15.00 | -15.00 |
| `leduc:cap=1` | 100,000 | -14.29 | -14.33 | -14.53 | -14.53 | -6.57 | -6.25 | -15.00 | -14.52 | -15.00 |
| `leduc+skew:2:883+drop:0.25:838` | 100,000 | -14.93 | -14.40 | -14.40 | -14.40 | -14.40 | -14.40 | -15.00 | -14.40 | -14.07 |
| `signal:seed=30` | 100,000 | -14.09 | -14.93 | -14.91 | -14.42 | -5.70 | -5.70 | -9.71 | -14.81 | -8.38 |
| `leduc:bets=2-2` | 100,000 | -14.76 | -5.23 | -14.84 | -14.84 | -4.88 | -4.75 | -14.57 | -10.59 | -14.84 |
| `signal:seed=34` | 100,000 | -13.77 | -14.02 | -14.02 | -14.02 | -13.70 | -13.70 | -9.00 | -14.02 | -14.52 |
| `leduc+noise:0.1:953+skew:2:122` | 100,000 | -6.13 | -6.20 | -6.28 | -6.28 | -6.09 | -6.19 | -14.27 | -6.20 | -7.45 |
| `duel:seed=27` | 100,000 | -7.38 | -8.44 | -8.84 | -8.84 | -5.05 | -5.14 | -9.14 | -8.44 | -9.81 |
| `signal:seed=9` | 100,000 | -6.45 | -6.62 | -6.39 | -6.39 | -5.52 | -5.42 | -9.90 | -6.62 | -7.95 |
| `signal:seed=63` | 100,000 | -14.30 | -14.67 | -14.67 | -14.67 | -4.82 | -4.81 | -14.97 | -14.67 | -14.55 |
| `signal:seed=5` | 100,000 | -14.17 | -14.88 | -14.88 | -14.88 | -14.58 | -14.51 | -15.00 | -14.88 | -15.00 |
| `duel:seed=51` | 100,000 | -6.69 | -14.93 | -14.93 | -14.93 | -15.00 | -15.00 | -14.80 | -14.93 | -15.00 |
| `signal:seed=890+skew:1:891` | 100,000 | -14.36 | -14.57 | -14.38 | -14.38 | -14.52 | -14.44 | -14.44 | -14.57 | -14.98 |
| `signal:seed=19` | 100,000 | -14.59 | -14.30 | -14.47 | -14.47 | -14.43 | -5.17 | -15.00 | -14.56 | -15.00 |

## E11's 69 stalled games at 50,000

**At 50,000 iterations**

| Rule | Mean log10 | Against pace undone (UNDO) | Against UCF | 10x behind pace undone (UNDO) | 10x behind UCF | Games | At the floor |
|---|---|---|---|---|---|---|---|
| gainp | -14.15 | 0.899 | 1.36 | 2 | 3 | 69 | 34 |
| pace undone (UNDO) | -14.11 | 1 | 1.52 | 0 | 2 | 69 | 34 |
| UC (UNDO, pace capped at 100) | -14.29 | 0.659 | 0.999 | 0 | 0 | 69 | 35 |
| UCF | -14.29 | 0.66 | 1 | 0 | 0 | 69 | 36 |
| PMU (UNDO, gain pooled + mass) | -13.13 | 9.45 | 14.3 | 18 | 18 | 69 | 38 |
| GROW (UCF + grow 8/10 x1.5) | -13.34 | 5.81 | 8.8 | 13 | 13 | 69 | 34 |
| SYM_UCF (UCF + sym) | -12.68 | 26.7 | 40.5 | 12 | 14 | 69 | 30 |
| GROW2 (UCF + grow 10/10 x1.25, exploratory) | -13.85 | 1.81 | 2.75 | 8 | 8 | 69 | 42 |

Frozen: 10 times or more behind the reference at 50,000 and moving less than an order between 5,623 and 50,000.

| Rule | Reference | Games | 10x behind | Frozen | Frozen games |
|---|---|---|---|---|---|
| PMU (UNDO, gain pooled + mass) | pace undone (UNDO) | 69 | 18 | 15 | `duel:seed=10` (-5.2 vs -15.0), `duel:seed=24` (-4.7 vs -12.4), `duel:seed=27` (-6.0 vs -8.2), `duel:seed=35` (-4.8 vs -15.0), `duel:seed=55` (-6.9 vs -14.5), `duel:seed=56` (-5.6 vs -15.0), `duel:seed=64` (-8.4 vs -15.0), `duel:seed=68` (-4.7 vs -15.0), `duel:seed=9` (-6.3 vs -15.0), `goofspiel:4:order=random:info=winners:payoff=points` (-4.9 vs -13.7), `leduc:suits=3` (-13.6 vs -14.6), `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (-4.4 vs -15.0), `signal:seed=29` (-13.7 vs -15.0), `signal:seed=49` (-14.0 vs -15.0), `signal:seed=554+mistake:30:1:257` (-4.4 vs -8.6) |
| GROW (UCF + grow 8/10 x1.5) | UCF | 69 | 13 | 1 | `duel:seed=64` (-7.7 vs -15.0) |
| GROW (UCF + grow 8/10 x1.5) | pace undone (UNDO) | 69 | 13 | 1 | `duel:seed=64` (-7.7 vs -15.0) |
| SYM_UCF (UCF + sym) | UCF | 69 | 14 | 13 | `duel:seed=27` (-4.8 vs -8.5), `duel:seed=55` (-5.7 vs -14.5), `duel:seed=68` (-4.8 vs -15.0), `goofspiel:5:order=fixed:info=winners:payoff=points` (-4.2 vs -14.4), `leduc+reveal:0.1+dup:2:0.5:930` (-3.8 vs -14.3), `leduc:bets=2-2` (-4.8 vs -14.8), `leduc:cap=1` (-6.0 vs -15.0), `leduc:ranks=4` (-6.2 vs -15.0), `signal:seed=19` (-4.8 vs -14.5), `signal:seed=30` (-5.4 vs -14.4), `signal:seed=533+noise:0.3:898` (-7.7 vs -15.0), `signal:seed=63` (-4.5 vs -14.7), `signal:seed=9` (-5.5 vs -6.6) |
| GROW2 (UCF + grow 10/10 x1.25, exploratory) | UCF | 69 | 8 | 0 |  |

GROW (UCF + grow 8/10 x1.5) against UCF game by game: 2 games an order or more ahead (`leduc+noise:0.1:953+skew:2:122` (-6.20 to -14.16), `signal:seed=9` (-6.64 to -9.15)), 13 an order or more behind.

SYM_UCF (UCF + sym) against UCF game by game: 1 games an order or more ahead (`signal:seed=554+mistake:30:1:257` (-8.60 to -13.36)), 14 an order or more behind.

GROW2 (UCF + grow 10/10 x1.25, exploratory) against UCF game by game: 2 games an order or more ahead (`duel:seed=53` (-7.66 to -15.00), `signal:seed=554+mistake:30:1:257` (-8.60 to -13.74)), 8 an order or more behind.

## E11's six big games at E12's budgets

**At their budgets**

| Rule | Mean log10 | Against pace undone (UNDO) | Against UCF | 10x behind pace undone (UNDO) | 10x behind UCF | Games | At the floor |
|---|---|---|---|---|---|---|---|
| pace undone (UNDO) | -12.84 | 1 | 5.75 | 0 | 1 | 6 | 2 |
| UC (UNDO, pace capped at 100) | -12.08 | 5.76 | 33.1 | 1 | 2 | 6 | 1 |
| UCF | -13.60 | 0.174 | 1 | 0 | 0 | 6 | 3 |
| FREEH (UC + k below 1e-3 for 20) | -12.18 | 4.55 | 26.2 | 1 | 1 | 6 | 1 |

| Game | Budget | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UCF | FREEH (UC + k below 1e-3 for 20) |
|---|---|---|---|---|---|
| `liars-dice:sides=8` | 10,000 | -10.16 | -12.21 | -15.00 | -6.23 |
| `goofspiel:6:order=fixed` | 5,000 | -15.00 | -8.52 | -14.90 | -14.98 |
| `leduc:ranks=10` | 50,000 | -14.90 | -14.59 | -14.59 | -14.90 |
| `liars-dice:dice=2-1:sides=4` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 |
| `leduc:ranks=13` | 20,000 | -7.18 | -7.20 | -7.11 | -7.18 |
| `liars-dice:sides=7` | 20,000 | -14.80 | -14.95 | -15.00 | -14.80 |

