# E14 tables

## A portfolio of the two scales, and a warm-up

Warm-up 100 makes no restart checks before iteration 100; half A of the 192 chose 100 of 20, 100 and 300.

**The 14 hard games at 100,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | 10x behind the better | At the floor |
|---|---|---|---|---|---|---|---|
| R/sparse | -8.15 | 1 | 110 | 0 | 4 | 4 of 14 | 1 |
| quarter | -10.19 | 0.00913 | 1 | 0 | 0 | 0 of 14 | 1 |
| switch, 3 | -11.17 | 0.000957 | 0.105 | 1 | 3 | 3 of 14 | 0 |
| switch, 3, min 1,000 | -11.46 | 0.000488 | 0.0535 | 0 | 0 | 0 of 14 | 0 |
| warm-up 100 | -8.50 | 0.442 | 48.4 | 0 | 4 | 4 of 14 | 1 |
| portfolio | -9.16 | 0.0978 | 10.7 | 1 | 3 | 3 of 14 | 1 |
| portfolio, conservative | -8.05 | 1.25 | 137 | 2 | 4 | 5 of 14 | 1 |

**The 192 mixed games at 5,000 iterations, half A**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | 10x behind the better | At the floor |
|---|---|---|---|---|---|---|---|
| R/sparse | -12.84 | 1 | 6.21 | 0 | 15 | 15 of 96 | 66 |
| quarter | -13.64 | 0.161 | 1 | 2 | 0 | 2 of 96 | 72 |
| switch, 3 | -13.20 | 0.442 | 2.75 | 1 | 10 | 11 of 96 | 70 |
| switch, 3, min 1,000 | -12.94 | 0.8 | 4.97 | 1 | 14 | 14 of 96 | 69 |
| warm-up 100 | -12.96 | 0.76 | 4.72 | 2 | 13 | 13 of 96 | 72 |
| portfolio | -12.66 | 1.52 | 9.45 | 10 | 20 | 21 of 96 | 68 |
| portfolio, conservative | -12.10 | 5.53 | 34.3 | 10 | 23 | 23 of 96 | 68 |

**Half B**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | 10x behind the better | At the floor |
|---|---|---|---|---|---|---|---|
| R/sparse | -12.79 | 1 | 3.76 | 0 | 10 | 10 of 96 | 67 |
| quarter | -13.36 | 0.266 | 1 | 2 | 0 | 2 of 96 | 69 |
| switch, 3 | -13.06 | 0.54 | 2.03 | 0 | 9 | 9 of 96 | 68 |
| switch, 3, min 1,000 | -12.87 | 0.828 | 3.12 | 0 | 10 | 10 of 96 | 68 |
| warm-up 100 | -12.96 | 0.682 | 2.56 | 1 | 9 | 9 of 96 | 66 |
| portfolio | -12.70 | 1.22 | 4.58 | 8 | 13 | 15 of 96 | 66 |
| portfolio, conservative | -12.19 | 4.01 | 15.1 | 10 | 17 | 19 of 96 | 66 |

**E11's 69 stalled games at 50,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | 10x behind the better | At the floor |
|---|---|---|---|---|---|---|---|
| R/sparse | -12.89 | 1 | 4.52 | 0 | 8 | 8 of 69 | 34 |
| quarter | -13.54 | 0.221 | 1 | 2 | 0 | 2 of 69 | 39 |
| switch, 3 | -13.57 | 0.208 | 0.938 | 3 | 5 | 6 of 69 | 37 |
| switch, 3, min 1,000 | -13.73 | 0.144 | 0.649 | 3 | 7 | 7 of 69 | 36 |
| warm-up 100 | -12.94 | 0.89 | 4.02 | 1 | 7 | 7 of 69 | 38 |
| portfolio | -13.02 | 0.735 | 3.32 | 5 | 10 | 10 of 69 | 37 |
| portfolio, conservative | -12.53 | 2.29 | 10.3 | 6 | 12 | 12 of 69 | 37 |

**The six big games at their budgets**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | 10x behind the better | At the floor |
|---|---|---|---|---|---|---|---|
| R/sparse | -10.22 | 1 | 0.0118 | 0 | 2 | 2 of 6 | 1 |
| quarter | -8.29 | 85 | 1 | 2 | 0 | 2 of 6 | 1 |
| switch, 3 | -10.27 | 0.908 | 0.0107 | 1 | 2 | 2 of 6 | 1 |
| switch, 3, min 1,000 | -10.17 | 1.13 | 0.0133 | 0 | 2 | 2 of 6 | 1 |
| warm-up 100 | -9.99 | 1.73 | 0.0203 | 1 | 2 | 3 of 6 | 2 |
| portfolio | -7.94 | 194 | 2.28 | 2 | 1 | 3 of 6 | 1 |
| portfolio, conservative | -7.28 | 886 | 10.4 | 2 | 2 | 4 of 6 | 1 |

| Game | Budget | R/sparse | quarter | switch, 3 | switch, 3, min 1,000 | warm-up 100 | portfolio | portfolio, conservative |
|---|---|---|---|---|---|---|---|---|
| `goofspiel:6:order=fixed` | 5,000 | -14.90 | -5.76 | -14.25 | -14.90 | -11.91 | -7.35 | -5.76 |
| `liars-dice:sides=8` | 10,000 | -4.97 | -6.98 | -5.19 | -4.97 | -5.91 | -6.12 | -4.55 |
| `leduc:ranks=13` | 20,000 | -5.97 | -6.03 | -6.06 | -5.77 | -6.07 | -5.77 | -5.77 |
| `liars-dice:sides=7` | 20,000 | -14.46 | -7.39 | -6.37 | -14.46 | -15.00 | -7.07 | -7.07 |
| `leduc:ranks=10` | 50,000 | -6.04 | -8.62 | -14.73 | -5.91 | -6.03 | -6.31 | -5.52 |
| `liars-dice:dice=2-1:sides=4` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |

## Six fresh big games

Other versions of the lab's families, 0.3 to 2.7 million nodes, that no rule was designed against.

**At their budgets**

| Rule | Mean log10 | Against R/sparse | Against quarter | 10x behind R/sparse | 10x behind quarter | 10x behind the better | At the floor |
|---|---|---|---|---|---|---|---|
| R/sparse | -10.00 | 1 | 2.75 | 0 | 1 | 1 of 6 | 2 |
| quarter | -10.44 | 0.364 | 1 | 0 | 0 | 0 of 6 | 3 |
| switch, 3 | -10.10 | 0.801 | 2.2 | 0 | 1 | 1 of 6 | 2 |
| warm-up 100 | -10.11 | 0.767 | 2.11 | 0 | 1 | 1 of 6 | 2 |

| Game | Budget | R/sparse | quarter | switch, 3 | warm-up 100 |
|---|---|---|---|---|---|
| `goofspiel:6:info=winners` | 5,000 | -4.61 | -4.98 | -4.61 | -4.62 |
| `liars-dice:sides=7:wild=0` | 20,000 | -15.00 | -15.00 | -15.00 | -15.00 |
| `leduc:ranks=12` | 20,000 | -5.35 | -5.93 | -5.53 | -5.65 |
| `leduc:ranks=7:suits=3` | 50,000 | -5.46 | -6.72 | -5.46 | -5.46 |
| `leduc:ranks=9:bets=3-3` | 50,000 | -14.58 | -15.00 | -14.98 | -14.95 |
| `liars-dice:sides=6:wild=0` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 |
