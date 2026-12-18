# E17 tables

Written by `analysis/e17.py`. screen      `/pace` on R/sparse with `/gainp:10:0.6`, on the 192 mixed games at 5,000             iterations: half A picks the pace, half B checks it. sets        The chosen pace on the 14 hard games (100,000) and E11's 69 stalled games             (50,000), and on the 18 fresh big games at their budgets. Ratios are geometric means of NashConv (log10 of the better of the average or restart point and the last iterate, floored at -15), below 1 in the rule's favour. A run counts at 5,000 iterations if its last point is at most 5 past it (E15 and E16's tables dropped those). pokesim's endgames are in results/e17-endgames.md (analysis/e14_endgames.py).

## Pace on the 192 mixed games

**At 5,000 iterations, half A** (the screen)

| Rule | Mean log10 | Against R/sparse | Against gain, 0.3 | Against gainp, 0.6 | 10x behind R/sparse | 10x behind gain, 0.3 | 10x behind gainp, 0.6 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.84 | 1 | 7.82 | 8.84 | 0 | 14 | 16 | 96 | 66 |
| quarter | -13.64 | 0.161 | 1.26 | 1.42 | 2 | 8 | 5 | 96 | 72 |
| gain, 0.3 | -13.74 | 0.128 | 1 | 1.13 | 1 | 0 | 2 | 96 | 64 |
| gainp, 0.6 | -13.79 | 0.113 | 0.885 | 1 | 3 | 8 | 0 | 96 | 65 |
| pace 0.1 | -14.13 | 0.0515 | 0.403 | 0.455 | 2 | 4 | 2 | 96 | 66 |
| pace 0.4 | -13.99 | 0.0712 | 0.556 | 0.629 | 4 | 7 | 3 | 96 | 60 |
| pace 0.4:2 | -11.03 | 65.4 | 511 | 578 | 35 | 41 | 42 | 96 | 41 |
| pace 0.8:1.2 | -10.85 | 97.6 | 763 | 862 | 35 | 39 | 38 | 96 | 42 |
| pace 0.03 | -13.85 | 0.0994 | 0.777 | 0.878 | 2 | 6 | 4 | 96 | 64 |
| pace 0.2 | -14.13 | 0.0522 | 0.408 | 0.461 | 3 | 5 | 2 | 96 | 63 |
| pace 0.1:0:0.9 | -14.06 | 0.061 | 0.477 | 0.539 | 3 | 6 | 4 | 96 | 67 |
| pace 0.1:undo | -14.02 | 0.0661 | 0.517 | 0.584 | 3 | 6 | 5 | 96 | 69 |

**Half B**

| Rule | Mean log10 | Against R/sparse | Against gain, 0.3 | Against gainp, 0.6 | 10x behind R/sparse | 10x behind gain, 0.3 | 10x behind gainp, 0.6 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.79 | 1 | 2.77 | 2.38 | 0 | 12 | 9 | 96 | 67 |
| quarter | -13.36 | 0.266 | 0.736 | 0.632 | 2 | 6 | 4 | 96 | 69 |
| gain, 0.3 | -13.23 | 0.361 | 1 | 0.859 | 3 | 0 | 3 | 96 | 61 |
| gainp, 0.6 | -13.17 | 0.421 | 1.16 | 1 | 5 | 6 | 0 | 96 | 57 |
| pace 0.1 | -13.62 | 0.146 | 0.405 | 0.347 | 4 | 2 | 2 | 96 | 59 |
| pace 0.4 | -13.64 | 0.142 | 0.393 | 0.338 | 3 | 3 | 2 | 96 | 58 |
| pace 0.4:2 | -10.80 | 97.4 | 270 | 232 | 34 | 36 | 36 | 96 | 36 |
| pace 0.8:1.2 | -9.50 | 1.94e+03 | 5.37e+03 | 4.61e+03 | 50 | 52 | 52 | 96 | 30 |
| pace 0.03 | -13.72 | 0.117 | 0.323 | 0.277 | 4 | 2 | 3 | 96 | 63 |
| pace 0.2 | -13.65 | 0.137 | 0.381 | 0.327 | 3 | 3 | 4 | 96 | 62 |
| pace 0.1:0:0.9 | -13.54 | 0.178 | 0.493 | 0.423 | 3 | 1 | 3 | 96 | 62 |
| pace 0.1:undo | -13.58 | 0.164 | 0.453 | 0.389 | 3 | 2 | 2 | 96 | 61 |

## The chosen pace on the hard, stalled and fresh big games

**The 14 hard games at 100,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against gain, 0.3 | Against gainp, 0.6 | 10x behind R/sparse | 10x behind gain, 0.3 | 10x behind gainp, 0.6 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -8.15 | 1 | 3.49e+03 | 3.47e+03 | 0 | 6 | 6 | 14 | 1 |
| quarter | -10.19 | 0.00913 | 31.9 | 31.7 | 0 | 3 | 3 | 14 | 1 |
| switch, 3 | -11.17 | 0.000957 | 3.35 | 3.32 | 1 | 3 | 2 | 14 | 0 |
| gain, 0.3 | -11.69 | 0.000286 | 1 | 0.993 | 2 | 0 | 1 | 14 | 1 |
| gainp, 0.6 | -11.69 | 0.000288 | 1.01 | 1 | 1 | 0 | 0 | 14 | 0 |
| pace 0.1 | -12.14 | 0.000101 | 0.354 | 0.352 | 1 | 1 | 1 | 14 | 1 |
| pace 0.1:undo | -12.32 | 6.71e-05 | 0.235 | 0.233 | 0 | 1 | 1 | 14 | 1 |

**E11's 69 stalled games at 50,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against gain, 0.3 | Against gainp, 0.6 | 10x behind R/sparse | 10x behind gain, 0.3 | 10x behind gainp, 0.6 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.89 | 1 | 10.8 | 18.5 | 0 | 10 | 11 | 69 | 34 |
| quarter | -13.54 | 0.221 | 2.38 | 4.08 | 2 | 4 | 6 | 69 | 39 |
| switch, 3 | -13.57 | 0.208 | 2.24 | 3.83 | 3 | 6 | 7 | 69 | 37 |
| gain, 0.3 | -13.92 | 0.0929 | 1 | 1.71 | 1 | 0 | 3 | 69 | 33 |
| gainp, 0.6 | -14.15 | 0.0542 | 0.584 | 1 | 0 | 0 | 0 | 69 | 34 |
| pace 0.1 | -13.91 | 0.0956 | 1.03 | 1.76 | 3 | 3 | 5 | 69 | 33 |
| pace 0.1:undo | -14.11 | 0.0603 | 0.649 | 1.11 | 2 | 3 | 3 | 69 | 34 |

**The 18 fresh big games at their budgets**

| Rule | Mean log10 | Against R/sparse | Against gain, 0.3 | Against gainp, 0.6 | 10x behind R/sparse | 10x behind gain, 0.3 | 10x behind gainp, 0.6 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -8.02 | 1 | 14.9 | 16 | 0 | 5 | 4 | 18 | 4 |
| quarter | -9.19 | 0.0687 | 1.02 | 1.1 | 1 | 2 | 1 | 18 | 4 |
| switch, 3 | -8.94 | 0.121 | 1.8 | 1.93 | 0 | 3 | 2 | 18 | 4 |
| gain, 0.3 | -9.20 | 0.0672 | 1 | 1.07 | 0 | 0 | 0 | 18 | 4 |
| gainp, 0.6 | -9.23 | 0.0626 | 0.931 | 1 | 0 | 0 | 0 | 18 | 4 |
| pace 0.1 | -10.57 | 0.00282 | 0.042 | 0.0451 | 0 | 1 | 2 | 18 | 3 |
| pace 0.1:undo | -12.15 | 7.45e-05 | 0.00111 | 0.00119 | 0 | 0 | 0 | 18 | 4 |

| Game | Budget | R/sparse | quarter | switch, 3 | gain, 0.3 | gainp, 0.6 | pace 0.1 | pace 0.1:undo |
|---|---|---|---|---|---|---|---|---|
| `goofspiel:6:info=winners` | 5,000 | -4.61 | -4.98 | -4.61 | -5.62 | -5.57 | -5.89 | -5.81 |
| `liars-dice:sides=7:wild=0` | 20,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |
| `leduc:ranks=12` | 20,000 | -5.35 | -5.93 | -5.53 | -5.95 | -5.74 | -7.49 | -7.85 |
| `leduc:ranks=7:suits=3` | 50,000 | -5.46 | -6.72 | -5.46 | -7.89 | -7.47 | -14.14 | -14.43 |
| `leduc:ranks=9:bets=3-3` | 50,000 | -14.58 | -15.00 | -14.98 | -14.37 | -15.00 | -14.68 | -14.60 |
| `liars-dice:sides=6:wild=0` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |
| `goofspiel:6:payoff=points` | 5,000 | -3.50 | -4.11 | -3.50 | -4.31 | -3.91 | -13.59 | -13.17 |
| `goofspiel:6:info=winners:payoff=points` | 5,000 | -3.73 | -4.18 | -3.73 | -3.71 | -3.77 | -7.28 | -5.54 |
| `leduc:ranks=5:rounds=3` | 10,000 | -3.89 | -4.48 | -3.89 | -4.00 | -3.95 | -5.24 | -5.23 |
| `leduc:ranks=8:suits=3` | 20,000 | -5.26 | -5.48 | -5.26 | -5.29 | -5.34 | -13.92 | -14.16 |
| `leduc:ranks=6:suits=4` | 20,000 | -5.56 | -5.63 | -5.56 | -5.63 | -5.61 | -5.68 | -14.30 |
| `leduc:ranks=11` | 20,000 | -7.68 | -14.79 | -14.03 | -13.60 | -14.33 | -14.16 | -14.71 |
| `leduc:ranks=11+skew:1` | 20,000 | -5.19 | -5.22 | -5.35 | -5.40 | -5.38 | -5.85 | -6.00 |
| `leduc:ranks=10:independent=1` | 50,000 | -6.59 | -13.72 | -9.17 | -14.42 | -14.43 | -7.51 | -14.59 |
| `leduc:ranks=10:table=7` | 50,000 | -6.50 | -9.05 | -13.95 | -8.68 | -8.85 | -7.80 | -14.17 |
| `leduc:ranks=9+mistake:10:0.5` | 50,000 | -6.52 | -13.86 | -5.92 | -6.64 | -6.91 | -7.16 | -14.16 |
| `liars-dice:dice=1-2:sides=4` | 50,000 | -15.00 | -7.18 | -15.00 | -15.00 | -14.82 | -14.90 | -15.00 |
| `duel:seed=201:stages=4` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |

