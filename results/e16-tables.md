# E16 tables

## Why the gain's margin is so tight

**The infosets that swing with period two** on `leduc+skew:2:883+drop:0.25:838` from 30,000 iterations (40 more): the model's ratio g (1 + 2 theta) / 2, above 1 where it says the infoset cycles, with the gain's running k (plain fit), k fitted over the window by the plain fit, and k projected through the normalisation.

| Rule | Infoset | Player | Actions | Swing (L1) | S | theta | Ratio, running k | Ratio, plain fit | Ratio, projected |
|---|---|---|---|---|---|---|---|---|---|
| `pdcfr+` | 48 | 2 | 3 | 0.0059 | 0.233 | 1.00 |  | 0.55 | 0.95 |
| `pdcfr+` | 34 | 2 | 2 | 0.0124 | 2.38 | 1.00 |  | 0.79 | 1.57 |
| `pdcfr+` | 4 | 1 | 2 | 0.0164 | 2.08 | 1.00 |  | 0.52 | 1.00 |
| `pdcfr+` | 45 | 1 | 2 | 0.0045 | 0.244 | 1.00 |  | 0.95 | 1.00 |
| `pdcfr+` | 125 | 1 | 2 | 0.0040 | 0.252 | 1.00 |  | 0.67 | 1.00 |
| `pdcfr+` | 123 | 1 | 2 | 0.0044 | 0.163 | 1.00 |  | 0.66 | 1.00 |
| `pdcfr+` | 3 | 2 | 2 | 0.0055 | 0.0534 | 1.00 |  | 0.89 | 1.00 |
| `pdcfr+` | 96 | 2 | 2 | 0.0042 | 0.0819 | 1.00 |  | 0.70 | 1.00 |
| `pdcfr+/gain:10:0.8` | 48 | 2 | 3 | 0.0054 | 0.218 | 1.00 | 0.55 | 0.55 | 0.94 |
| `pdcfr+/gain:10:0.8` | 34 | 2 | 2 | 0.0125 | 2.08 | 0.73 | 0.80 | 0.80 | 1.59 |
| `pdcfr+/gain:10:0.8` | 4 | 1 | 2 | 0.0178 | 1.92 | 1.00 | 0.52 | 0.52 | 1.00 |
| `pdcfr+/gain:10:0.8` | 45 | 1 | 2 | 0.0030 | 0.134 | 0.00 | 0.95 | 0.95 | 1.00 |
| `pdcfr+/gain:10:0.8` | 125 | 1 | 2 | 0.0040 | 0.235 | 1.00 | 0.67 | 0.67 | 1.00 |
| `pdcfr+/gain:10:0.8` | 123 | 1 | 2 | 0.0036 | 0.146 | 1.00 | 0.66 | 0.66 | 1.00 |
| `pdcfr+/gain:10:0.8` | 3 | 2 | 2 | 0.0020 | 0.0558 | 0.00 | 0.89 | 0.89 | 1.00 |
| `pdcfr+/gain:10:0.8` | 96 | 2 | 2 | 0.0047 | 0.0526 | 1.00 | 0.70 | 0.70 | 1.00 |

**The last iterate there at 30,000 iterations, by margin and fit** (NashConv over the range; infosets swinging with period two):

| Rule | NashConv | Swinging infosets |
|---|---|---|
| `pdcfr+` | 2.479e-4 | 8 |
| `pdcfr+/gain:10` | 3.043e-4 | 8 |
| `pdcfr+/gain:10:0.5` | 2.628e-11 | 0 |
| `pdcfr+/gain:10:0.3` | 8.860e-5 | 0 |
| `pdcfr+/gainp:10` | 2.277e-5 | 0 |
| `pdcfr+/gainp:10:0.9` | 1.281e-17 | 0 |
| `pdcfr+/gainp:10:1` | 1.780e-4 | 5 |
| `pdcfr+/gainp:10:0.6` | 1.117e-4 | 0 |

**The 192 mixed games at 5,000 iterations, half A** (the screen of C)

| Rule | Mean log10 | Against R/sparse | Against quarter | Against gain, 0.3 | 10x behind R/sparse | 10x behind quarter | 10x behind gain, 0.3 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.84 | 1 | 6.21 | 7.82 | 0 | 15 | 14 | 96 | 66 |
| quarter | -13.64 | 0.161 | 1 | 1.26 | 2 | 0 | 8 | 96 | 72 |
| gain, 0.3 | -13.74 | 0.128 | 0.794 | 1 | 1 | 3 | 0 | 96 | 64 |
| gain, 0.5 | -13.53 | 0.207 | 1.29 | 1.62 | 4 | 4 | 7 | 96 | 65 |
| gain, 0.7 | -12.91 | 1.07 | 6.69 | 8.21 | 3 | 12 | 15 | 95 | 67 |
| gainp, 0.6 | -13.79 | 0.113 | 0.702 | 0.885 | 3 | 4 | 8 | 96 | 65 |
| gainp, 0.8 | -13.77 | 0.147 | 0.749 | 1.15 | 4 | 6 | 8 | 95 | 69 |
| gainp, 0.9 | -13.38 | 0.293 | 1.82 | 2.29 | 5 | 10 | 12 | 96 | 62 |

**Half B**

| Rule | Mean log10 | Against R/sparse | Against quarter | Against gain, 0.3 | 10x behind R/sparse | 10x behind quarter | 10x behind gain, 0.3 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.88 | 1 | 3.79 | 2.68 | 0 | 10 | 11 | 95 | 67 |
| quarter | -13.46 | 0.264 | 1 | 0.706 | 2 | 0 | 5 | 95 | 69 |
| gain, 0.3 | -13.30 | 0.374 | 1.42 | 1 | 3 | 5 | 0 | 95 | 61 |
| gain, 0.5 | -13.28 | 0.399 | 1.51 | 1.07 | 4 | 6 | 4 | 95 | 69 |
| gain, 0.7 | -12.38 | 3.14 | 11.9 | 8.41 | 8 | 16 | 17 | 95 | 56 |
| gainp, 0.6 | -13.23 | 0.446 | 1.69 | 1.19 | 5 | 7 | 6 | 95 | 57 |
| gainp, 0.8 | -13.06 | 0.652 | 2.47 | 1.75 | 7 | 8 | 9 | 95 | 52 |
| gainp, 0.9 | -13.02 | 0.717 | 2.72 | 1.92 | 7 | 8 | 9 | 95 | 59 |

**The 14 hard games at 100,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against quarter | Against gain, 0.3 | 10x behind R/sparse | 10x behind quarter | 10x behind gain, 0.3 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -8.15 | 1 | 110 | 3.49e+03 | 0 | 4 | 6 | 14 | 1 |
| quarter | -10.19 | 0.00913 | 1 | 31.9 | 0 | 0 | 3 | 14 | 1 |
| switch, 3 | -11.17 | 0.000957 | 0.105 | 3.35 | 1 | 3 | 3 | 14 | 0 |
| gain, 0.3 | -11.69 | 0.000286 | 0.0313 | 1 | 2 | 1 | 0 | 14 | 1 |
| gainp, 0.6 | -11.69 | 0.000288 | 0.0316 | 1.01 | 1 | 0 | 0 | 14 | 0 |

**E11's 69 stalled games at 50,000 iterations**

| Rule | Mean log10 | Against R/sparse | Against quarter | Against gain, 0.3 | 10x behind R/sparse | 10x behind quarter | 10x behind gain, 0.3 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.89 | 1 | 4.52 | 10.8 | 0 | 8 | 10 | 69 | 34 |
| quarter | -13.54 | 0.221 | 1 | 2.38 | 2 | 0 | 4 | 69 | 39 |
| switch, 3 | -13.57 | 0.208 | 0.938 | 2.24 | 3 | 5 | 6 | 69 | 37 |
| gain, 0.3 | -13.92 | 0.0929 | 0.42 | 1 | 1 | 2 | 0 | 69 | 33 |
| gainp, 0.6 | -14.15 | 0.0542 | 0.245 | 0.584 | 0 | 0 | 0 | 69 | 34 |

## The projected gain on the 18 fresh big games

**The 18 fresh big games at their budgets** (E11's six big games not run)

| Rule | Mean log10 | Against R/sparse | Against quarter | Against switch, 3 | Against gain, 0.3 | 10x behind R/sparse | 10x behind quarter | 10x behind switch, 3 | 10x behind gain, 0.3 | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -8.02 | 1 | 14.6 | 8.28 | 14.9 | 0 | 5 | 3 | 5 | 18 | 4 |
| quarter | -9.19 | 0.0687 | 1 | 0.569 | 1.02 | 1 | 0 | 2 | 2 | 18 | 4 |
| switch, 3 | -8.94 | 0.121 | 1.76 | 1 | 1.8 | 0 | 3 | 0 | 3 | 18 | 4 |
| gain, 0.3 | -9.20 | 0.0672 | 0.978 | 0.556 | 1 | 0 | 2 | 1 | 0 | 18 | 4 |
| gainp, 0.6 | -9.23 | 0.0626 | 0.911 | 0.518 | 0.931 | 0 | 1 | 1 | 0 | 18 | 4 |

| Game | Budget | R/sparse | quarter | switch, 3 | gain, 0.3 | gainp, 0.6 |
|---|---|---|---|---|---|---|
| `goofspiel:6:info=winners` | 5,000 | -4.61 | -4.98 | -4.61 | -5.62 | -5.57 |
| `liars-dice:sides=7:wild=0` | 20,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |
| `leduc:ranks=12` | 20,000 | -5.35 | -5.93 | -5.53 | -5.95 | -5.74 |
| `leduc:ranks=7:suits=3` | 50,000 | -5.46 | -6.72 | -5.46 | -7.89 | -7.47 |
| `leduc:ranks=9:bets=3-3` | 50,000 | -14.58 | -15.00 | -14.98 | -14.37 | -15.00 |
| `liars-dice:sides=6:wild=0` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |
| `goofspiel:6:payoff=points` | 5,000 | -3.50 | -4.11 | -3.50 | -4.31 | -3.91 |
| `goofspiel:6:info=winners:payoff=points` | 5,000 | -3.73 | -4.18 | -3.73 | -3.71 | -3.77 |
| `leduc:ranks=5:rounds=3` | 10,000 | -3.89 | -4.48 | -3.89 | -4.00 | -3.95 |
| `leduc:ranks=8:suits=3` | 20,000 | -5.26 | -5.48 | -5.26 | -5.29 | -5.34 |
| `leduc:ranks=6:suits=4` | 20,000 | -5.56 | -5.63 | -5.56 | -5.63 | -5.61 |
| `leduc:ranks=11` | 20,000 | -7.68 | -14.79 | -14.03 | -13.60 | -14.33 |
| `leduc:ranks=11+skew:1` | 20,000 | -5.19 | -5.22 | -5.35 | -5.40 | -5.38 |
| `leduc:ranks=10:independent=1` | 50,000 | -6.59 | -13.72 | -9.17 | -14.42 | -14.43 |
| `leduc:ranks=10:table=7` | 50,000 | -6.50 | -9.05 | -13.95 | -8.68 | -8.85 |
| `leduc:ranks=9+mistake:10:0.5` | 50,000 | -6.52 | -13.86 | -5.92 | -6.64 | -6.91 |
| `liars-dice:dice=1-2:sides=4` | 50,000 | -15.00 | -7.18 | -15.00 | -15.00 | -14.82 |
| `duel:seed=201:stages=4` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |

## Where the gain lost on the big games

At the restart checks (more than 100 iterations since the last restart): the median of the last iterate's NashConv over the average's since the restart, and the average's, by stretch of the run.

| Game | Rule | Restarts | Last | Steps | Iterate / average | Average |
|---|---|---|---|---|---|---|
| `leduc:ranks=10:table=7` | R/sparse | 18 | 49114 | 0 to 5,000 | 2.87 | 3.1e-03 |
| `leduc:ranks=10:table=7` | R/sparse | 18 | 49114 | 5,000 to 15,000 | 1.00 | 1.0e-03 |
| `leduc:ranks=10:table=7` | R/sparse | 18 | 49114 | 15,000 to 30,000 | 19.76 | 6.4e-05 |
| `leduc:ranks=10:table=7` | R/sparse | 18 | 49114 | 30,000 to 60,000 | 17.09 | 3.7e-05 |
| `leduc:ranks=10:table=7` | quarter | 22 | 39056 | 0 to 5,000 | 4.60 | 8.3e-04 |
| `leduc:ranks=10:table=7` | quarter | 22 | 39056 | 5,000 to 15,000 | 24.82 | 4.0e-05 |
| `leduc:ranks=10:table=7` | quarter | 22 | 39056 | 15,000 to 30,000 | 149.06 | 2.0e-05 |
| `leduc:ranks=10:table=7` | quarter | 22 | 39056 | 30,000 to 60,000 | 131.34 | 4.5e-08 |
| `leduc:ranks=10:table=7` | switch | 32 | 38502 | 0 to 5,000 | 0.91 | 1.3e-03 |
| `leduc:ranks=10:table=7` | switch | 32 | 38502 | 5,000 to 15,000 | 3.12 | 3.6e-05 |
| `leduc:ranks=10:table=7` | switch | 32 | 38502 | 15,000 to 30,000 | 39.73 | 1.1e-06 |
| `leduc:ranks=10:table=7` | switch | 32 | 38502 | 30,000 to 60,000 | 1.17 | 2.3e-11 |
| `leduc:ranks=10:table=7` | gain, 0.3 | 20 | 27073 | 0 to 5,000 | 1.91 | 2.7e-03 |
| `leduc:ranks=10:table=7` | gain, 0.3 | 20 | 27073 | 5,000 to 15,000 | 2.14 | 1.3e-06 |
| `leduc:ranks=10:table=7` | gain, 0.3 | 20 | 27073 | 15,000 to 30,000 | 57.39 | 3.3e-07 |
| `leduc:ranks=10:table=7` | gain, 0.3 | 20 | 27073 | 30,000 to 60,000 | 6837.60 | 3.0e-09 |
| `liars-dice:sides=7` | R/sparse | 34 | 15114 | 0 to 5,000 | 1.43 | 1.9e-03 |
| `liars-dice:sides=7` | R/sparse | 34 | 15114 | 5,000 to 15,000 | 1.33 | 8.4e-10 |
| `liars-dice:sides=7` | R/sparse | 34 | 15114 | 15,000 to 30,000 | 1.00 | 4.8e-15 |
| `liars-dice:sides=7` | switch | 14 | 16613 | 0 to 5,000 | 2.15 | 2.1e-04 |
| `liars-dice:sides=7` | switch | 14 | 16613 | 5,000 to 15,000 | 1.02 | 3.0e-06 |
| `liars-dice:sides=7` | switch | 14 | 16613 | 15,000 to 30,000 | 1.01 | 5.7e-07 |
| `liars-dice:sides=7` | gain, 0.3 | 18 | 18670 | 0 to 5,000 | 1.22 | 1.4e-05 |
| `liars-dice:sides=7` | gain, 0.3 | 18 | 18670 | 5,000 to 15,000 | 32.30 | 1.7e-06 |
| `liars-dice:sides=7` | gain, 0.3 | 18 | 18670 | 15,000 to 30,000 | 1.19 | 1.3e-07 |
| `leduc:ranks=9+mistake:10:0.5` | R/sparse | 13 | 13772 | 0 to 5,000 | 4.10 | 5.8e-03 |
| `leduc:ranks=9+mistake:10:0.5` | R/sparse | 13 | 13772 | 5,000 to 15,000 | 9.97 | 7.2e-05 |
| `leduc:ranks=9+mistake:10:0.5` | R/sparse | 13 | 13772 | 15,000 to 30,000 | 25.39 | 4.0e-05 |
| `leduc:ranks=9+mistake:10:0.5` | R/sparse | 13 | 13772 | 30,000 to 60,000 | 32.09 | 6.7e-06 |
| `leduc:ranks=9+mistake:10:0.5` | quarter | 29 | 19997 | 0 to 5,000 | 0.72 | 5.5e-03 |
| `leduc:ranks=9+mistake:10:0.5` | quarter | 29 | 19997 | 5,000 to 15,000 | 1.34 | 7.8e-07 |
| `leduc:ranks=9+mistake:10:0.5` | quarter | 29 | 19997 | 15,000 to 30,000 | 1.24 | 8.2e-13 |
| `leduc:ranks=9+mistake:10:0.5` | switch | 12 | 6620 | 0 to 5,000 | 2.28 | 5.8e-05 |
| `leduc:ranks=9+mistake:10:0.5` | switch | 12 | 6620 | 5,000 to 15,000 | 1.10 | 7.1e-06 |
| `leduc:ranks=9+mistake:10:0.5` | switch | 12 | 6620 | 15,000 to 30,000 | 0.01 | 1.6e-03 |
| `leduc:ranks=9+mistake:10:0.5` | switch | 12 | 6620 | 30,000 to 60,000 | 0.67 | 8.6e-04 |
| `leduc:ranks=9+mistake:10:0.5` | gain, 0.3 | 14 | 2350 | 0 to 5,000 | 4.12 | 1.8e-04 |
| `leduc:ranks=9+mistake:10:0.5` | gain, 0.3 | 14 | 2350 | 5,000 to 15,000 | 0.19 | 1.3e-03 |
| `leduc:ranks=9+mistake:10:0.5` | gain, 0.3 | 14 | 2350 | 15,000 to 30,000 | 0.24 | 4.0e-04 |
| `leduc:ranks=9+mistake:10:0.5` | gain, 0.3 | 14 | 2350 | 30,000 to 60,000 | 0.29 | 2.1e-04 |
| `liars-dice:dice=2-1:sides=4` | R/sparse | 24 | 36682 | 0 to 5,000 | 1.04 | 1.2e-06 |
| `liars-dice:dice=2-1:sides=4` | R/sparse | 24 | 36682 | 5,000 to 15,000 | 1.00 | 1.0e-07 |
| `liars-dice:dice=2-1:sides=4` | R/sparse | 24 | 36682 | 15,000 to 30,000 | 1.00 | 1.0e-07 |
| `liars-dice:dice=2-1:sides=4` | switch | 25 | 37047 | 0 to 5,000 | 1.04 | 1.2e-06 |
| `liars-dice:dice=2-1:sides=4` | switch | 25 | 37047 | 5,000 to 15,000 | 1.00 | 1.0e-07 |
| `liars-dice:dice=2-1:sides=4` | switch | 25 | 37047 | 15,000 to 30,000 | 1.00 | 1.0e-07 |
| `liars-dice:dice=2-1:sides=4` | gain, 0.3 | 16 | 13409 | 0 to 5,000 | 0.90 | 3.9e-06 |
| `liars-dice:dice=2-1:sides=4` | gain, 0.3 | 16 | 13409 | 5,000 to 15,000 | 0.95 | 2.6e-07 |
| `liars-dice:dice=2-1:sides=4` | gain, 0.3 | 16 | 13409 | 15,000 to 30,000 | 1.00 | 2.7e-11 |
| `liars-dice:dice=2-1:sides=4` | gain, 0.3 | 16 | 13409 | 30,000 to 60,000 | 1.00 | 2.7e-11 |

**`leduc:ranks=10:table=7` from 40,000 iterations** (40 more; `lab cycle`). The infosets whose strategy moves most in one step (L1), with its return over two steps (back; a cycle of period two returns), their gain's scale theta and the model's ratio.

| Rule | Last iterate | Infoset | Player | Actions | Swing | Back / swing | S | theta | cf reach | Ratio, running k | Ratio, plain fit | Ratio, projected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pdcfr+/gain:10:0.3` | 2.036e-6 | 1399 | 2 | 2 | 8.3e-04 | 0.16 | 0.00334 | 0.00 | 2.7e-03 | 0.58 | 0.50 | 1.00 |
| `pdcfr+/gain:10:0.3` | 2.036e-6 | 1400 | 2 | 2 | 4.2e-04 | 0.16 | 0.00928 | 0.00 | 1.3e-04 | 0.57 | 0.50 | 1.00 |
| `pdcfr+/gain:10:0.3` | 2.036e-6 | 65 | 1 | 3 | 2.4e-04 | 0.17 | 0.0352 | 0.00 | 3.7e-03 | 0.65 | 0.66 | 1.00 |
| `pdcfr+/gain:10:0.3` | 2.036e-6 | 2487 | 1 | 3 | 2.3e-04 | 0.17 | 0.0359 | 0.00 | 3.7e-03 | 0.64 | 0.65 | 1.00 |
| `pdcfr+/gain:10:0.3` | 2.036e-6 | 2640 | 1 | 3 | 2.2e-04 | 0.17 | 0.0392 | 0.00 | 3.7e-03 | 0.67 | 0.67 | 1.00 |
| `pdcfr+/gain:10:0.3` | 2.036e-6 | 1875 | 1 | 3 | 2.1e-04 | 0.17 | 0.0203 | 0.00 | 1.9e-03 | 0.67 | 0.68 | 1.00 |
| `pdcfr+/gainp:10:0.6` | 4.131e-7 | 1244 | 2 | 2 | 6.8e-05 | 0.81 | 0.00302 | 0.00 | 5.2e-08 | 1.07 | 0.77 | 0.80 |
| `pdcfr+/gainp:10:0.6` | 4.131e-7 | 1091 | 2 | 2 | 6.2e-05 | 0.82 | 0.00321 | 0.00 | 5.0e-08 | 1.68 | 0.39 | 0.79 |
| `pdcfr+/gainp:10:0.6` | 4.131e-7 | 317 | 2 | 2 | 5.6e-05 | 0.81 | 0.00235 | 0.00 | 2.6e-08 | 1.07 | 0.60 | 0.80 |
| `pdcfr+/gainp:10:0.6` | 4.131e-7 | 1397 | 2 | 2 | 5.5e-05 | 0.81 | 0.00378 | 0.00 | 5.2e-08 | 1.07 | 0.77 | 0.80 |
| `pdcfr+/gainp:10:0.6` | 4.131e-7 | 2964 | 1 | 3 | 4.4e-05 | 0.69 | 0.0182 | 0.00 | 3.9e-03 | 0.97 | 0.41 | 0.84 |
| `pdcfr+/gainp:10:0.6` | 4.131e-7 | 649 | 2 | 2 | 4.4e-05 | 1.06 | 0.0025 | 0.00 | 2.2e-03 | 1.01 | 0.51 | 0.73 |

## pokesim's e10: what the drift follows

The quarter without restarts (`--algorithm pdcfr+ --predict-scale 0.25`) from 1,000 iterations (T). The drift check (`POKESIM_DRIFT=2000`) records from T+100 the infosets whose plans moved most; `analysis/e16_drift.py`:

```
227 drifting infosets; weighted by immediate regret:
  cosine between consecutive quarters' moves: mean 0.545, share of regret where any is below 0.5: 31%
  length of a quarter's move over the one before (geometric mean): 0.272
  share of regret at infosets with an action that reached 0 in the second half: 1%
  cf reach: weighted median 2.06e-03; own reach: weighted median 3.14e-01

The 15 holding most immediate regret:
 infoset  player  actions  cf_reach  own_reach  immediate    first     last  cos_mean  cos_min  slowdown  min_share
  365710       1        5     0.227      0.314   4.16e-06    0.109    0.105         1        1     0.987          0
   70108       1        5   0.00195      0.686    3.8e-06 0.000107 3.48e-09    -0.333       -1    0.0319          0
  365676       1        5     0.189      0.314   3.47e-06    0.109    0.105         1        1     0.987          0
  365642       1        5     0.189      0.314   3.47e-06    0.109    0.105         1        1     0.987          0
   70109       2        5   0.00206      0.647   2.87e-06 0.000362 2.52e-08         1        1    0.0412          0
   55912       1        5   0.00195      0.686   1.49e-06 0.000279 8.42e-07    -0.333       -1     0.144          0
   50928       2        5   0.00171      0.647   1.43e-06  0.00196 0.000243    -0.771   -0.976     0.499          0
  429429       2        5   0.00103    0.00576   1.42e-06 0.000792 2.74e-08         1        1    0.0326          0
       0       1        5         1          1   6.01e-07 0.000274 0.000264         1        1     0.988          0
  418381       2        5  0.000856    0.00576   5.81e-07   0.0167  0.00772     0.833     0.72     0.774          0
   50927       1        5   0.00162      0.686   5.09e-07  0.00406  0.00175    -0.976   -0.996     0.755          0
       2       2        5     0.273          1    2.4e-07 1.59e-05 4.67e-06         1        1     0.665          0
   55913       2        5   0.00206      0.647   1.42e-07 0.000968 7.58e-06    -0.927   -0.999     0.199          0
  421217       2        5   0.00103    0.00576   7.21e-08  0.00153  2.5e-05    -0.185   -0.878     0.254          0
       1       2        5     0.545          1   3.85e-08 5.27e-06 7.33e-07     0.333       -1     0.518          0
```

**Shrinking regret sums** (`POKESIM_SHRINK=F`): at T+400 an infoset set's regrets and last instant regrets are multiplied by F, which keeps their strategies and makes their next steps 1/F times as long. Crawling: moved straight (cosine above 0.9) and without slowing over T to T+400, own reach above 1e-3. Settled: as many, as well reached, that moved less than 1e-4. NashConv of the iterate:

| Infosets | T+400 | T+500 | T+700 | T+1,000 | T+1,300 | T+1,500 | T+1,700 | T+1,900 | T+2,100 |
|---|---|---|---|---|---|---|---|---|---|
| left alone | 1.39e-05 | 1.49e-05 | 1.46e-05 | 1.39e-05 | 1.16e-05 | 1.22e-05 | 1.33e-05 | 1.17e-05 | 1.02e-05 |
| crawling, times 0.1 | 1.39e-05 | 1.49e-05 | 1.23e-05 | 1.04e-05 | 9.89e-06 | 8.23e-06 | 3.08e-06 | 3.10e-06 | 2.96e-06 |
| crawling, times 0.3 | 1.39e-05 | 1.36e-05 | 1.69e-05 | 1.13e-05 | 1.17e-05 | 1.17e-05 | 7.00e-06 | 2.02e-05 | 1.30e-05 |
| settled, times 0.1 | 1.39e-05 | 1.65e-05 | 1.65e-05 | 1.51e-05 | 1.29e-05 | 1.14e-05 | 1.13e-05 | 1.20e-05 | 1.17e-05 |
| all, times 0.1 | 1.39e-05 | 2.01e-03 | 1.08e-04 | 7.22e-05 | 5.12e-05 | 1.07e-05 | 2.05e-06 | 2.35e-06 | 2.68e-07 |

- crawling, times 0.1: 5 infosets crawl (straight and steady over T to T+400, own reach above 1e-3), holding 55.9% of the summed immediate regret; their regrets times 0.1
- crawling, times 0.3: 5 infosets crawl (straight and steady over T to T+400, own reach above 1e-3); shrinking 5 (crawl), holding 55.9% of the summed immediate regret: their regrets times 0.3
- settled, times 0.1: 5 infosets crawl (straight and steady over T to T+400, own reach above 1e-3); shrinking 5 (settled), holding 0.2% of the summed immediate regret: their regrets times 0.1
- all, times 0.1: 5 infosets crawl (straight and steady over T to T+400, own reach above 1e-3); shrinking 991951 (all), holding 100.0% of the summed immediate regret: their regrets times 0.1

## The support oracle on the 34 stalled games

PDCFR+ for 20,000 iterations on each game, and on the game cut down to the actions the LP's equilibrium plays or ties where its own player reaches (E12's oracle): the least NashConv over the range (last iterate or average, every 50 iterations) of the run on the game, and of the cut-down run in the full game and in the cut-down game (best responses with the kept actions only). `Unique`: every sequence's range over the equilibria is a point (E12's notion; E9's, the infosets both players reach, holds on the same one game). `Ranges kept`: each kept sequence's range over the cut-down game's equilibria equals its range over the full game's (a bounding box: a wider one shows the cut adds equilibria, an equal one doesn't show it adds none).

| Cut-down run | Games | Unique | Ranges kept | Uncut run at 1e-13 or below |
|---|---|---|---|---|
| finds an equilibrium the game lacks | 17 | 0 | 1 | 5 |
| helps | 1 | 0 | 1 | 0 |
| no faster | 16 | 1 | 15 | 5 |

| Game | Sequences (larger player) | Sequences cut (both) | Unique | Ranges kept | Uncut | Cut, full game | Cut, cut-down game |
|---|---|---|---|---|---|---|---|
| `duel:seed=383+depth:5` | 5 | 0 | no | yes | 2.7e-11 | 2.7e-11 | 2.7e-11 |
| `matrix:seed=27` | 6 | 2 | yes | yes | 1.0e-15 | 1.0e-15 | 1.0e-15 |
| `duel:seed=11` | 7 | 4 | no | yes | 5.3e-08 | 5.1e-08 | 5.1e-08 |
| `duel:seed=53` | 7 | 4 | no | yes | 8.6e-08 | 1.0e-15 | 1.0e-15 |
| `duel:seed=24` | 7 | 4 | no | yes | 1.1e-07 | 8.5e-08 | 8.5e-08 |
| `duel:seed=9` | 7 | 0 | no | yes | 3.0e-08 | 3.0e-08 | 3.0e-08 |
| `duel:seed=64` | 10 | 6 | no | yes | 1.3e-09 | 1.0e-09 | 1.0e-09 |
| `duel:seed=35` | 10 | 6 | no | yes | 3.7e-09 | 3.5e-09 | 3.5e-09 |
| `duel:seed=56` | 10 | 6 | no | yes | 1.2e-06 | 1.0e-06 | 1.0e-06 |
| `duel:seed=31` | 31 | 32 | no | yes | 1.0e-15 | 1.0e-15 | 1.0e-15 |
| `duel:seed=62` | 31 | 32 | no | yes | 1.0e-15 | 1.0e-15 | 1.0e-15 |
| `duel:seed=4` | 53 | 0 | no | yes | 1.0e-15 | 1.0e-15 | 1.0e-15 |
| `duel:seed=10` | 71 | 0 | no | yes | 1.8e-07 | 1.8e-07 | 1.8e-07 |
| `duel:seed=57` | 79 | 70 | no | yes | 1.0e-15 | 1.0e-15 | 1.0e-15 |
| `signal:seed=533+noise:0.3:898` | 209 | 141 | no | no | 5.4e-08 | 4.0e-08 | 4.0e-08 |
| `duel:seed=55` | 220 | 292 | no | yes | 1.2e-07 | 1.3e-07 | 1.3e-07 |
| `duel:seed=65` | 247 | 330 | no | yes | 2.6e-08 | 1.3e-08 | 1.3e-08 |
| `kuhn:6+mistake:15:1:308` | 37 | 34 | no | no | 1.0e-15 | 1.4e-04 | 1.0e-15 |
| `signal:seed=31` | 51 | 59 | no | no | 1.0e-15 | 1.0e-03 | 1.0e-15 |
| `leduc:cap=1` | 121 | 55 | no | no | 9.3e-07 | 6.4e-03 | 3.5e-07 |
| `signal:seed=1` | 121 | 49 | no | no | 5.7e-10 | 1.6e-02 | 2.2e-11 |
| `signal:seed=44` | 121 | 70 | no | no | 2.7e-07 | 8.9e-03 | 9.1e-10 |
| `signal:seed=43` | 121 | 60 | no | no | 1.0e-15 | 2.1e-03 | 1.0e-15 |
| `leduc+skew:2:883+drop:0.25:838` | 164 | 59 | no | no | 7.6e-07 | 3.2e-03 | 7.4e-07 |
| `duel:seed=38` | 169 | 132 | no | yes | 1.2e-09 | 8.1e-03 | 1.4e-09 |
| `signal:seed=14` | 209 | 149 | no | no | 1.5e-14 | 4.5e-03 | 1.0e-15 |
| `signal:seed=30` | 209 | 117 | no | no | 1.7e-06 | 3.2e-05 | 6.8e-07 |
| `signal:seed=7` | 209 | 37 | no | no | 1.0e-15 | 3.2e-03 | 1.0e-15 |
| `signal:seed=37` | 321 | 241 | no | no | 1.4e-09 | 2.9e-03 | 1.5e-09 |
| `signal:seed=34` | 337 | 285 | no | no | 5.2e-07 | 1.6e-02 | 6.5e-07 |
| `leduc:suits=3` | 337 | 232 | no | no | 3.4e-07 | 1.1e-02 | 3.7e-07 |
| `leduc` | 337 | 234 | no | no | 4.4e-08 | 4.5e-02 | 4.6e-09 |
| `signal:seed=54` | 337 | 235 | no | no | 1.7e-07 | 3.5e-02 | 7.9e-08 |
| `signal:seed=48` | 337 | 255 | no | no | 7.1e-10 | 4.2e-02 | 1.2e-11 |

