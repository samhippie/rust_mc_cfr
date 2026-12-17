# E13 tables

## The 14 hard games

log10 NashConv over the payoff range at 100,000 iterations.

| Game | `pdcfr+` | R/sparse | quarter | switch, F 3 | switch, F 1 | fit, 10 | switch, F 3, min 1,000 |
|---|---|---|---|---|---|---|---|
| `duel:seed=53` | -7.1 | -7.1 | -7.5 | -7.1 | -7.1 | -7.6 | -7.1 |
| `leduc:cap=1` | -7.1 | -7.1 | -15.3 | -15.8 | -8.3 | -16.0 | -15.1 |
| `leduc+skew:2:883+drop:0.25:838` | -16.9 | -16.9 | -16.3 | -15.6 | -16.8 | -9.4 | -15.5 |
| `signal:seed=30` | -6.9 | -6.9 | -7.3 | -15.2 | -15.2 | -15.7 | -15.9 |
| `leduc:bets=2-2` | -7.5 | -7.4 | -9.5 | -7.0 | -15.3 | -7.2 | -15.1 |
| `signal:seed=34` | -6.9 | -7.0 | -15.2 | -15.5 | -15.1 | -7.8 | -15.2 |
| `leduc+noise:0.1:953+skew:2:122` | -7.4 | -7.3 | -7.6 | -8.0 | -7.6 | -7.5 | -8.3 |
| `duel:seed=27` | -7.4 | -7.7 | -8.0 | -7.5 | -7.9 | -7.7 | -8.3 |
| `signal:seed=9` | -8.7 | -8.8 | -8.5 | -15.9 | -13.2 | -7.2 | -15.2 |
| `signal:seed=63` | -7.7 | -7.6 | -15.9 | -15.1 | -15.3 | -9.2 | -15.3 |
| `signal:seed=5` | -14.3 | -16.1 | -16.7 | -15.3 | -15.3 | -7.5 | -15.4 |
| `duel:seed=51` | -7.0 | -7.0 | -7.1 | -7.0 | -7.0 | -6.9 | -7.0 |
| `signal:seed=890+skew:1:891` | -8.0 | -16.1 | -16.1 | -15.0 | -15.4 | -16.0 | -15.6 |
| `signal:seed=19` | -6.6 | -6.6 | -7.1 | -11.5 | -15.1 | -7.2 | -6.5 |
| Solved (1e-13) | 2 | 3 | 6 | 8 | 9 | 3 | 9 |

**The 192 mixed games at 5,000 iterations, half A** (floor counts: the rule's, then the other's)

| Rule | Against | Ratio | Ahead | Behind | 10x ahead | 10x behind | At the floor |
|---|---|---|---|---|---|---|---|
| switch, F 3 | R/sparse | 0.442 | 13 | 6 | 5 | 1 | 70 (66) |
| switch, F 3 | quarter | 2.75 | 11 | 19 | 3 | 10 | 70 (72) |
| switch, F 3 | `pdcfr+` | 0.0915 | 23 | 12 | 18 | 1 | 70 (63) |
| switch, F 1 | R/sparse | 0.479 | 16 | 17 | 6 | 4 | 65 (66) |
| switch, F 1 | quarter | 2.98 | 10 | 23 | 2 | 11 | 65 (72) |
| switch, F 1 | `pdcfr+` | 0.0992 | 24 | 12 | 18 | 2 | 65 (63) |
| fit, 10 | R/sparse | 1.64 | 23 | 15 | 6 | 8 | 62 (66) |
| fit, 10 | quarter | 10.2 | 6 | 29 | 2 | 18 | 62 (72) |
| fit, 10 | `pdcfr+` | 0.34 | 25 | 13 | 14 | 6 | 62 (63) |
| switch, F 3, min 1,000 | R/sparse | 0.8 | 6 | 1 | 1 | 1 | 69 (66) |
| switch, F 3, min 1,000 | quarter | 4.97 | 8 | 20 | 2 | 14 | 69 (72) |
| switch, F 3, min 1,000 | `pdcfr+` | 0.166 | 20 | 12 | 14 | 1 | 69 (63) |

**The 192 mixed games at 5,000 iterations, half B** (floor counts: the rule's, then the other's)

| Rule | Against | Ratio | Ahead | Behind | 10x ahead | 10x behind | At the floor |
|---|---|---|---|---|---|---|---|
| switch, F 3 | R/sparse | 0.54 | 10 | 7 | 4 | 0 | 67 (67) |
| switch, F 3 | quarter | 2.03 | 9 | 20 | 3 | 9 | 67 (69) |
| switch, F 3 | `pdcfr+` | 0.0356 | 30 | 10 | 24 | 0 | 67 (55) |
| switch, F 1 | R/sparse | 0.521 | 15 | 14 | 6 | 1 | 66 (67) |
| switch, F 1 | quarter | 1.96 | 11 | 22 | 4 | 8 | 66 (69) |
| switch, F 1 | `pdcfr+` | 0.0344 | 30 | 12 | 23 | 2 | 66 (55) |
| fit, 10 | R/sparse | 5.87 | 17 | 29 | 4 | 14 | 50 (67) |
| fit, 10 | quarter | 22.1 | 10 | 37 | 1 | 18 | 50 (69) |
| fit, 10 | `pdcfr+` | 0.387 | 31 | 25 | 17 | 7 | 50 (55) |
| switch, F 3, min 1,000 | R/sparse | 0.828 | 5 | 2 | 2 | 0 | 67 (67) |
| switch, F 3, min 1,000 | quarter | 3.12 | 9 | 22 | 3 | 10 | 67 (69) |
| switch, F 3, min 1,000 | `pdcfr+` | 0.0546 | 28 | 10 | 22 | 1 | 67 (55) |

**E11's 69 stalled games at 50,000 iterations**

| Rule | Against | Ratio | Ahead | Behind | 10x ahead | 10x behind | At the floor |
|---|---|---|---|---|---|---|---|
| switch, F 3 | R/sparse | 0.208 | 17 | 14 | 7 | 3 | 37 (34) |
| switch, F 3 | quarter | 0.938 | 11 | 24 | 3 | 5 | 37 (38) |
| switch, F 3 | `pdcfr+` | 0.000789 | 39 | 5 | 32 | 1 | 37 (22) |
| switch, F 1 | R/sparse | 0.13 | 19 | 19 | 9 | 3 | 31 (34) |
| switch, F 1 | quarter | 0.587 | 15 | 26 | 5 | 6 | 31 (38) |
| switch, F 1 | `pdcfr+` | 0.000494 | 39 | 6 | 34 | 3 | 31 (22) |
| fit, 10 | R/sparse | 8.44 | 18 | 30 | 5 | 19 | 23 (34) |
| fit, 10 | quarter | 38.2 | 9 | 39 | 3 | 24 | 23 (38) |
| fit, 10 | `pdcfr+` | 0.0321 | 34 | 19 | 23 | 10 | 23 (22) |
| switch, F 3, min 1,000 | R/sparse | 0.144 | 17 | 10 | 9 | 3 | 36 (34) |
| switch, F 3, min 1,000 | quarter | 0.649 | 13 | 22 | 6 | 7 | 36 (38) |
| switch, F 3, min 1,000 | `pdcfr+` | 0.000545 | 42 | 4 | 34 | 2 | 36 (22) |

- switch, F 3, largest losses to R/sparse: `leduc+reveal:0.3+reveal:0.1` -13.6 against -15.0, `leduc+reveal:0.1+dup:2:0.5:930` -13.6 against -14.8, `leduc+reveal:0.1` -13.7 against -14.9
- switch, F 1, largest losses to R/sparse: `leduc+reveal:0.1+dup:2:0.5:930` -13.7 against -14.8, `leduc:ranks=5` -13.9 against -15.0, `leduc+noise:0.1:953+skew:2:122` -4.7 against -5.8
- fit, 10, largest losses to R/sparse: `leduc:ranks=4` -6.1 against -14.6, `signal:seed=6` -5.7 against -13.9, `leduc:suits=3` -6.4 against -14.3
- switch, F 3, min 1,000, largest losses to R/sparse: `signal:seed=6` -6.4 against -13.9, `leduc+reveal:0.1` -13.7 against -14.9, `leduc+reveal:0.3+reveal:0.1` -13.9 against -15.0

## The six big games

log10 NashConv at each checkpoint up to the game's budget.

| Game | Rule | 2,000 | 5,000 | 10,000 | 20,000 | 50,000 |
|---|---|---|---|---|---|---|
| `goofspiel:6:order=fixed` | `pdcfr+` | -5.33 | -9.95 |  |  |  |
| `goofspiel:6:order=fixed` | R/sparse | -5.76 | -14.90 |  |  |  |
| `goofspiel:6:order=fixed` | quarter | -4.81 | -5.76 |  |  |  |
| `goofspiel:6:order=fixed` | switch, F 3 | -4.95 | -14.25 |  |  |  |
| `goofspiel:6:order=fixed` | switch, F 1 | -5.73 | -10.95 |  |  |  |
| `goofspiel:6:order=fixed` | switch, F 3, min 1,000 | -5.76 | -14.90 |  |  |  |
| `liars-dice:sides=8` | `pdcfr+` | -3.42 | -4.18 | -5.16 |  |  |
| `liars-dice:sides=8` | R/sparse | -3.32 | -4.40 | -4.97 |  |  |
| `liars-dice:sides=8` | quarter | -3.78 | -4.55 | -6.98 |  |  |
| `liars-dice:sides=8` | switch, F 3 | -3.50 | -4.30 | -5.19 |  |  |
| `liars-dice:sides=8` | switch, F 1 | -3.64 | -4.33 | -5.74 |  |  |
| `liars-dice:sides=8` | switch, F 3, min 1,000 | -3.32 | -4.40 | -4.97 |  |  |
| `leduc:ranks=13` | `pdcfr+` | -3.63 | -4.19 | -5.19 | -5.77 |  |
| `leduc:ranks=13` | R/sparse | -3.73 | -4.18 | -5.12 | -5.97 |  |
| `leduc:ranks=13` | quarter | -4.49 | -4.69 | -5.77 | -6.03 |  |
| `leduc:ranks=13` | switch, F 3 | -3.73 | -4.18 | -5.30 | -6.06 |  |
| `leduc:ranks=13` | switch, F 1 | -3.71 | -4.39 | -5.27 | -5.94 |  |
| `leduc:ranks=13` | switch, F 3, min 1,000 | -3.73 | -4.18 | -5.28 | -5.77 |  |
| `liars-dice:sides=7` | `pdcfr+` | -3.08 | -4.51 | -5.47 | -6.03 |  |
| `liars-dice:sides=7` | R/sparse | -3.39 | -3.71 | -6.91 | -14.46 |  |
| `liars-dice:sides=7` | quarter | -4.03 | -5.74 | -7.07 | -7.39 |  |
| `liars-dice:sides=7` | switch, F 3 | -3.39 | -4.21 | -5.50 | -6.37 |  |
| `liars-dice:sides=7` | switch, F 1 | -3.20 | -3.68 | -5.69 | -6.01 |  |
| `liars-dice:sides=7` | switch, F 3, min 1,000 | -3.39 | -3.71 | -6.91 | -14.46 |  |
| `leduc:ranks=10` | `pdcfr+` | -3.52 | -4.05 | -4.92 | -5.37 | -6.05 |
| `leduc:ranks=10` | R/sparse | -3.61 | -3.83 | -4.72 | -5.13 | -6.04 |
| `leduc:ranks=10` | quarter | -3.80 | -4.18 | -5.19 | -5.52 | -8.62 |
| `leduc:ranks=10` | switch, F 3 | -3.67 | -3.94 | -5.04 | -5.42 | -14.73 |
| `leduc:ranks=10` | switch, F 1 | -3.54 | -4.03 | -4.41 | -5.26 | -13.87 |
| `leduc:ranks=10` | switch, F 3, min 1,000 | -3.61 | -3.83 | -5.13 | -5.30 | -5.91 |
| `liars-dice:dice=2-1:sides=4` | `pdcfr+` | -4.45 | -5.37 | -8.49 | -11.91 | -15.00 |
| `liars-dice:dice=2-1:sides=4` | R/sparse | -4.72 | -5.92 | -7.00 | -7.00 | -15.00 |
| `liars-dice:dice=2-1:sides=4` | quarter | -4.29 | -9.94 | -15.00 | -15.00 | -15.00 |
| `liars-dice:dice=2-1:sides=4` | switch, F 3 | -4.72 | -5.92 | -7.00 | -7.00 | -15.00 |
| `liars-dice:dice=2-1:sides=4` | switch, F 1 | -4.16 | -5.20 | -11.19 | -11.34 | -11.34 |
| `liars-dice:dice=2-1:sides=4` | switch, F 3, min 1,000 | -4.72 | -5.92 | -7.00 | -7.00 | -15.00 |

| Rule | Against | Ratio at the budget | Ahead 10x | Behind 10x |
|---|---|---|---|---|
| switch, F 3 | `pdcfr+` | 0.00535 | 2 | 0 |
| switch, F 3 | R/sparse | 0.908 | 1 | 1 |
| switch, F 3 | quarter | 0.0107 | 2 | 2 |
| switch, F 1 | `pdcfr+` | 0.105 | 1 | 1 |
| switch, F 1 | R/sparse | 17.8 | 1 | 3 |
| switch, F 1 | quarter | 0.209 | 2 | 3 |
| switch, F 3, min 1,000 | `pdcfr+` | 0.00666 | 2 | 0 |
| switch, F 3, min 1,000 | R/sparse | 1.13 | 0 | 0 |
| switch, F 3, min 1,000 | quarter | 0.0133 | 2 | 2 |
