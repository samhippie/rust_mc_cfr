# E15 tables

## Twelve more fresh big games

**At their budgets**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -7.03 | 1 | 33.5 | 0 | 4 of 12 | 2 |
| quarter | -8.56 | 0.0298 | 1 | 1 | 0 of 12 | 1 |
| switch, 3 | -8.36 | 0.0469 | 1.57 | 0 | 2 of 12 | 2 |

| Game | Budget | R/sparse | quarter | switch, 3 |
|---|---|---|---|---|
| `goofspiel:6:payoff=points` | 5,000 | -3.50 | -4.11 | -3.50 |
| `goofspiel:6:info=winners:payoff=points` | 5,000 | -3.73 | -4.18 | -3.73 |
| `leduc:ranks=5:rounds=3` | 10,000 | -3.89 | -4.48 | -3.89 |
| `leduc:ranks=8:suits=3` | 20,000 | -5.26 | -5.48 | -5.26 |
| `leduc:ranks=6:suits=4` | 20,000 | -5.56 | -5.63 | -5.56 |
| `leduc:ranks=11` | 20,000 | -7.68 | -14.79 | -14.03 |
| `leduc:ranks=11+skew:1` | 20,000 | -5.19 | -5.22 | -5.35 |
| `leduc:ranks=10:independent=1` | 50,000 | -6.59 | -13.72 | -9.17 |
| `leduc:ranks=10:table=7` | 50,000 | -6.50 | -9.05 | -13.95 |
| `leduc:ranks=9+mistake:10:0.5` | 50,000 | -6.52 | -13.86 | -5.92 |
| `liars-dice:dice=1-2:sides=4` | 50,000 | -15.00 | -7.18 | -15.00 |
| `duel:seed=201:stages=4` | 50,000 | -15.00 | -15.00 | -15.00 |

**The 18 fresh big games (E14's six and these twelve)**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -8.02 | 1 | 14.6 | 0 | 5 of 18 | 4 |
| quarter | -9.19 | 0.0687 | 1 | 1 | 0 of 18 | 4 |
| switch, 3 | -8.94 | 0.121 | 1.76 | 0 | 3 of 18 | 4 |

**All 24 big games**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -8.57 | 1 | 2.45 | 0 | 7 of 24 | 5 |
| quarter | -8.96 | 0.407 | 1 | 3 | 0 of 24 | 5 |
| switch, 3 | -9.27 | 0.2 | 0.491 | 1 | 5 of 24 | 5 |

## The gain and the trend on the four sets

**The 192 mixed games at 5,000 iterations, half A** (the screen of C)

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -12.84 | 1 | 6.21 | 0 | 15 of 96 | 66 |
| quarter | -13.64 | 0.161 | 1 | 2 | 0 of 96 | 72 |
| switch, 3 | -13.20 | 0.442 | 2.75 | 1 | 10 of 96 | 70 |
| gain, 0.3 | -13.74 | 0.128 | 0.794 | 1 | 3 of 96 | 64 |
| gain, 0.5 | -13.53 | 0.207 | 1.29 | 4 | 4 of 96 | 65 |
| gain, 0.7 | -12.91 | 1.07 | 6.69 | 3 | 12 of 95 | 67 |
| quarter + trend | -13.65 | 0.225 | 1.15 | 1 | 3 of 94 | 71 |
| R/sparse + trend | -12.89 | 1.08 | 5.45 | 4 | 12 of 95 | 68 |

**Half B**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -12.79 | 1 | 3.76 | 0 | 10 of 96 | 67 |
| quarter | -13.36 | 0.266 | 1 | 2 | 0 of 96 | 69 |
| switch, 3 | -13.06 | 0.54 | 2.03 | 0 | 9 of 96 | 68 |
| gain, 0.3 | -13.30 | 0.374 | 1.42 | 3 | 5 of 95 | 61 |
| gain, 0.5 | -13.20 | 0.391 | 1.47 | 4 | 6 of 96 | 69 |
| gain, 0.7 | -12.30 | 3.12 | 11.7 | 8 | 16 of 96 | 56 |
| quarter + trend | -13.37 | 0.262 | 0.987 | 2 | 5 of 96 | 69 |
| R/sparse + trend | -13.14 | 0.59 | 2.11 | 1 | 7 of 94 | 67 |

**The 14 hard games at 100,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -8.15 | 1 | 110 | 0 | 4 of 14 | 1 |
| quarter | -10.19 | 0.00913 | 1 | 0 | 0 of 14 | 1 |
| switch, 3 | -11.17 | 0.000957 | 0.105 | 1 | 3 of 14 | 0 |
| gain, 0.3 | -11.69 | 0.000286 | 0.0313 | 2 | 1 of 14 | 1 |
| quarter + trend | -11.37 | 0.000598 | 0.0655 | 0 | 0 of 14 | 5 |

**E11's 69 stalled games at 50,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -12.89 | 1 | 4.52 | 0 | 8 of 69 | 34 |
| quarter | -13.54 | 0.221 | 1 | 2 | 0 of 69 | 39 |
| switch, 3 | -13.57 | 0.208 | 0.938 | 3 | 5 of 69 | 37 |
| gain, 0.3 | -13.92 | 0.0929 | 0.42 | 1 | 2 of 69 | 33 |
| quarter + trend | -13.98 | 0.0814 | 0.368 | 0 | 0 of 69 | 42 |

**The six big games at their budgets**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | At the floor |
|---|---|---|---|---|---|---|
| R/sparse | -10.22 | 1 | 0.0118 | 0 | 2 of 6 | 1 |
| quarter | -8.29 | 85 | 1 | 2 | 0 of 6 | 1 |
| switch, 3 | -10.27 | 0.908 | 0.0107 | 1 | 2 of 6 | 1 |
| gain, 0.3 | -10.59 | 0.429 | 0.00505 | 2 | 1 of 6 | 0 |
| quarter + trend | -9.41 | 6.5 | 0.0765 | 1 | 0 of 6 | 1 |

| Game | Budget | R/sparse | quarter | switch, 3 | gain, 0.3 | quarter + trend |
|---|---|---|---|---|---|---|
| `liars-dice:sides=8` | 10,000 | -4.97 | -6.98 | -5.19 | -8.18 | -6.63 |
| `goofspiel:6:order=fixed` | 5,000 | -14.90 | -5.76 | -14.25 | -14.95 | -5.57 |
| `leduc:ranks=10` | 50,000 | -6.04 | -8.62 | -14.73 | -14.55 | -8.38 |
| `liars-dice:dice=2-1:sides=4` | 50,000 | -15.00 | -15.00 | -15.00 | -10.57 | -15.00 |
| `leduc:ranks=13` | 20,000 | -5.97 | -6.03 | -6.06 | -6.06 | -5.93 |
| `liars-dice:sides=7` | 20,000 | -14.46 | -7.39 | -6.37 | -9.23 | -14.96 |
