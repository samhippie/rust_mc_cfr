# E18 tables

Written by `analysis/e18.py`. screen The refunds and the pooled gain on R/sparse, on the 192 mixed games at 5,000 iterations: half A picks, half B checks; and the gain and the pace without restarts, against PDCFR+. sensitive The seven stalled games E17 left: the three the undone pace loses by orders to the gain alone, the two it wins by orders, and two every rule stalls on; with UC and UNDO capped at 10 and at 3. capped The pace capped (`/pacecap:CAP`), on UNDO and PMU, on the 20 stalled games PMU or UNDO stall on (50,000). sets The refunds, PMU (the pooled gain with its lift, under the undone pace) and UC (UNDO with the pace capped at 100) on the 14 hard games (100,000) and E11's 69 stalled games (50,000). fresh PMU (stopped after 10 of them) and UC on the 18 fresh big games at their budgets. big The undone pace, PMU (stopped after 4) and UC on E11's six big games at E12's budgets. loose Caps from 10 to 1,000,000 on four sensitive games (50,000) and goofspiel:6:order=fixed (5,000). hold The pace held once restarts stop (`/pacehold:F`) on the sensitive games, duel:53, leduc:ranks=9+mistake:10:0.5 and goofspiel:6:order=fixed. gap Where restarts stop and come back under gainp, UNDO and the hold on three of the sensitive games, and under UNDO, UC and the looser caps on leduc:ranks=9+mistake:10:0.5 and goofspiel:6:order=fixed; and on how many of the 69 stalled games UC's run is UNDO's to the last digit (its cap never binds). Ratios are geometric means of NashConv (log10 of the better of the average or restart point and the last iterate, floored at -15), below 1 in the rule's favour. A run counts at 5,000 iterations if its last point is at most 5 past it.

## Refunds and the pooled gain on the 192 mixed games

**At 5,000 iterations, half A** (the screen)

| Rule | Mean log10 | Against gain, 0.3 | Against gainp | Against pace undone (UNDO) | 10x behind gain, 0.3 | 10x behind gainp | 10x behind pace undone (UNDO) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.84 | 7.82 | 8.84 | 15.1 | 14 | 16 | 19 | 96 | 66 |
| gain, 0.3 | -13.74 | 1 | 1.13 | 1.94 | 0 | 2 | 8 | 96 | 64 |
| gainp | -13.79 | 0.885 | 1 | 1.71 | 8 | 0 | 9 | 96 | 65 |
| pace | -14.13 | 0.403 | 0.455 | 0.779 | 4 | 2 | 1 | 96 | 66 |
| pace undone (UNDO) | -14.02 | 0.517 | 0.584 | 1 | 6 | 5 | 0 | 96 | 69 |
| UNDO + refund at 0.4 | -13.96 | 0.603 | 0.681 | 1.17 | 5 | 2 | 4 | 96 | 64 |
| UNDO + refund at 1 | -14.11 | 0.42 | 0.475 | 0.813 | 5 | 2 | 3 | 96 | 68 |
| pace + refund at 0.4 | -13.82 | 0.832 | 0.94 | 1.61 | 8 | 8 | 6 | 96 | 65 |
| gainp pooled | -13.67 | 1.17 | 1.32 | 2.27 | 6 | 5 | 11 | 96 | 72 |
| gainp pooled + mass | -13.14 | 3.95 | 4.47 | 7.65 | 12 | 13 | 17 | 96 | 70 |
| UNDO, gain pooled | -13.97 | 0.587 | 0.664 | 1.14 | 5 | 2 | 4 | 96 | 76 |
| PMU (UNDO, gain pooled + mass) | -14.16 | 0.379 | 0.428 | 0.734 | 5 | 5 | 6 | 96 | 78 |
| UNDO, pace capped at 10 | -13.92 | 0.649 | 0.734 | 1.26 | 5 | 4 | 2 | 96 | 65 |
| UNDO, pace capped at 30 | -14.00 | 0.55 | 0.621 | 1.06 | 6 | 3 | 1 | 96 | 68 |
| UC (UNDO, pace capped at 100) | -14.04 | 0.495 | 0.56 | 0.959 | 6 | 5 | 0 | 96 | 70 |

**Half B**

| Rule | Mean log10 | Against gain, 0.3 | Against gainp | Against pace undone (UNDO) | 10x behind gain, 0.3 | 10x behind gainp | 10x behind pace undone (UNDO) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -12.79 | 2.77 | 2.38 | 6.11 | 12 | 9 | 15 | 96 | 67 |
| gain, 0.3 | -13.23 | 1 | 0.859 | 2.21 | 0 | 3 | 8 | 96 | 61 |
| gainp | -13.17 | 1.16 | 1 | 2.57 | 6 | 0 | 11 | 96 | 57 |
| pace | -13.62 | 0.405 | 0.347 | 0.892 | 2 | 2 | 2 | 96 | 59 |
| pace undone (UNDO) | -13.58 | 0.453 | 0.389 | 1 | 2 | 2 | 0 | 96 | 61 |
| UNDO + refund at 0.4 | -13.25 | 0.958 | 0.823 | 2.11 | 6 | 7 | 10 | 96 | 63 |
| UNDO + refund at 1 | -13.40 | 0.68 | 0.584 | 1.5 | 3 | 4 | 5 | 96 | 61 |
| pace + refund at 0.4 | -13.17 | 1.16 | 0.992 | 2.55 | 8 | 7 | 10 | 96 | 59 |
| gainp pooled | -13.21 | 1.05 | 0.903 | 2.32 | 3 | 4 | 10 | 96 | 69 |
| gainp pooled + mass | -12.74 | 3.11 | 2.67 | 6.86 | 12 | 13 | 16 | 96 | 67 |
| UNDO, gain pooled | -13.64 | 0.393 | 0.338 | 0.868 | 5 | 4 | 4 | 96 | 68 |
| PMU (UNDO, gain pooled + mass) | -13.72 | 0.323 | 0.277 | 0.712 | 6 | 6 | 9 | 96 | 71 |
| UNDO, pace capped at 10 | -13.51 | 0.526 | 0.452 | 1.16 | 2 | 1 | 3 | 96 | 61 |
| UNDO, pace capped at 30 | -13.67 | 0.363 | 0.312 | 0.801 | 3 | 2 | 2 | 96 | 61 |
| UC (UNDO, pace capped at 100) | -13.70 | 0.342 | 0.294 | 0.755 | 2 | 2 | 0 | 96 | 61 |

## Without restarts

**At 5,000 iterations, half A**

| Rule | Mean log10 | Against PDCFR+ (no restarts) | Against PDCFR+ + gainp | 10x behind PDCFR+ (no restarts) | 10x behind PDCFR+ + gainp | Games | At the floor |
|---|---|---|---|---|---|---|---|
| PDCFR+ (no restarts) | -12.16 | 1 | 1.59 | 0 | 14 | 96 | 63 |
| PDCFR+ + gainp | -12.36 | 0.627 | 1 | 6 | 0 | 96 | 64 |
| PDCFR+ + gainp + pace | -12.50 | 0.455 | 0.725 | 6 | 5 | 96 | 64 |
| PDCFR+ + gainp + pace + refund | -12.07 | 1.22 | 1.94 | 9 | 9 | 96 | 62 |

**Half B**

| Rule | Mean log10 | Against PDCFR+ (no restarts) | Against PDCFR+ + gainp | 10x behind PDCFR+ (no restarts) | 10x behind PDCFR+ + gainp | Games | At the floor |
|---|---|---|---|---|---|---|---|
| PDCFR+ (no restarts) | -11.61 | 1 | 1.56 | 0 | 14 | 96 | 55 |
| PDCFR+ + gainp | -11.80 | 0.642 | 1 | 6 | 0 | 96 | 54 |
| PDCFR+ + gainp + pace | -12.07 | 0.346 | 0.539 | 6 | 4 | 96 | 54 |
| PDCFR+ + gainp + pace + refund | -11.73 | 0.761 | 1.19 | 6 | 9 | 96 | 59 |

**All 192**

| Rule | Mean log10 | Against PDCFR+ (no restarts) | Against PDCFR+ + gainp | 10x behind PDCFR+ (no restarts) | 10x behind PDCFR+ + gainp | Games | At the floor |
|---|---|---|---|---|---|---|---|
| PDCFR+ (no restarts) | -11.88 | 1 | 1.58 | 0 | 28 | 192 | 118 |
| PDCFR+ + gainp | -12.08 | 0.635 | 1 | 12 | 0 | 192 | 118 |
| PDCFR+ + gainp + pace | -12.29 | 0.397 | 0.625 | 12 | 9 | 192 | 118 |
| PDCFR+ + gainp + pace + refund | -11.90 | 0.963 | 1.52 | 15 | 18 | 192 | 121 |

## The seven sensitive games at 50,000 iterations

| Game | Budget | gainp | pace | pace undone (UNDO) | UNDO + refund at 0.4 | UNDO + refund at 1 | pace + refund at 0.4 | gainp pooled | gainp pooled + mass | UNDO, gain pooled | PMU (UNDO, gain pooled + mass) | UC (UNDO, pace capped at 100) | UNDO, pace capped at 10 | UNDO, pace capped at 3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | 50,000 | -14.54 | -5.14 | -4.96 | -15.00 | -15.00 | -14.83 | -14.44 | -13.37 | -15.00 | -14.20 | -14.85 | -14.94 | -14.75 |
| `duel:seed=24` | 50,000 | -15.00 | -6.77 | -12.38 | -5.69 | -4.29 | -5.94 | -15.00 | -14.97 | -8.01 | -4.73 | -15.00 | -15.00 | -15.00 |
| `signal:seed=554+mistake:30:1:257` | 50,000 | -14.06 | -5.33 | -8.60 | -13.29 | -7.47 | -13.63 | -14.25 | -2.94 | -7.61 | -4.45 | -8.60 | -8.80 | -13.23 |
| `duel:seed=51` | 50,000 | -6.63 | -14.82 | -14.93 | -6.86 | -15.00 | -6.82 | -6.61 | -6.39 | -6.46 | -14.70 | -14.93 | -14.98 | -6.79 |
| `duel:seed=27` | 50,000 | -7.07 | -7.51 | -8.19 | -4.17 | -4.30 | -4.13 | -6.77 | -6.50 | -7.94 | -5.95 | -8.49 | -13.16 | -8.14 |
| `signal:seed=9` | 50,000 | -6.32 | -5.22 | -6.41 | -5.67 | -6.45 | -5.64 | -6.85 | -6.06 | -5.22 | -14.94 | -6.64 | -6.05 | -5.49 |
| `leduc+noise:0.1:953+skew:2:122` | 50,000 | -5.96 | -5.94 | -6.20 | -5.52 | -5.78 | -5.58 | -6.05 | -4.66 | -5.03 | -11.96 | -6.20 | -6.15 | -5.98 |

## The capped pace on 20 stalled games at 50,000 iterations

**The 20 games**

| Rule | Mean log10 | Against gainp | Against pace undone (UNDO) | Against PMU (UNDO, gain pooled + mass) | 10x behind gainp | 10x behind pace undone (UNDO) | 10x behind PMU (UNDO, gain pooled + mass) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gainp | -13.11 | 1 | 0.158 | 5.36e-05 | 0 | 1 | 4 | 20 | 10 |
| pace undone (UNDO) | -12.31 | 6.33 | 1 | 0.000339 | 3 | 0 | 5 | 20 | 7 |
| UC (UNDO, pace capped at 100) | -12.96 | 1.43 | 0.226 | 7.67e-05 | 1 | 0 | 4 | 20 | 7 |
| PMU (UNDO, gain pooled + mass) | -8.84 | 1.87e+04 | 2.95e+03 | 1 | 15 | 15 | 0 | 20 | 2 |
| PMU, pace capped at 100 | -11.11 | 102 | 16.1 | 0.00546 | 9 | 8 | 4 | 20 | 6 |
| PMU, pace capped at 10 | -10.40 | 520 | 82.2 | 0.0279 | 10 | 10 | 6 | 20 | 5 |

| Game | Budget | gainp | pace undone (UNDO) | UC (UNDO, pace capped at 100) | PMU (UNDO, gain pooled + mass) | PMU, pace capped at 100 | PMU, pace capped at 10 |
|---|---|---|---|---|---|---|---|
| `duel:seed=10` | 50,000 | -15.00 | -14.98 | -14.98 | -5.23 | -15.00 | -15.00 |
| `duel:seed=24` | 50,000 | -15.00 | -12.38 | -15.00 | -4.73 | -14.68 | -12.67 |
| `duel:seed=35` | 50,000 | -15.00 | -15.00 | -15.00 | -4.82 | -15.00 | -15.00 |
| `duel:seed=55` | 50,000 | -14.65 | -14.53 | -14.53 | -6.91 | -8.99 | -10.64 |
| `duel:seed=56` | 50,000 | -15.00 | -15.00 | -15.00 | -5.57 | -15.00 | -15.00 |
| `duel:seed=64` | 50,000 | -15.00 | -15.00 | -15.00 | -8.45 | -15.00 | -15.00 |
| `duel:seed=68` | 50,000 | -15.00 | -14.96 | -14.96 | -4.74 | -4.83 | -11.61 |
| `duel:seed=9` | 50,000 | -15.00 | -15.00 | -15.00 | -6.32 | -15.00 | -15.00 |
| `duel:seed=27` | 50,000 | -7.07 | -8.19 | -8.49 | -5.95 | -7.51 | -6.76 |
| `duel:seed=65` | 50,000 | -14.81 | -14.95 | -14.95 | -13.24 | -10.05 | -7.28 |
| `duel:seed=932+reveal:0.7` | 50,000 | -15.00 | -15.00 | -15.00 | -12.85 | -10.88 | -8.54 |
| `goofspiel:4:order=random:info=winners:payoff=points` | 50,000 | -13.86 | -13.73 | -13.73 | -4.90 | -4.75 | -4.75 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 50,000 | -15.00 | -15.00 | -15.00 | -4.43 | -5.09 | -14.70 |
| `signal:seed=554+mistake:30:1:257` | 50,000 | -14.06 | -8.60 | -8.60 | -4.45 | -4.39 | -4.72 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 50,000 | -15.00 | -15.00 | -14.89 | -13.17 | -13.99 | -12.83 |
| `leduc:bets=2-2` | 50,000 | -14.54 | -4.96 | -14.85 | -14.20 | -11.20 | -6.68 |
| `signal:seed=9` | 50,000 | -6.32 | -6.41 | -6.64 | -14.94 | -14.81 | -14.95 |
| `duel:seed=53` | 50,000 | -7.24 | -7.66 | -7.66 | -15.00 | -15.00 | -8.31 |
| `leduc+noise:0.1:953+skew:2:122` | 50,000 | -5.96 | -6.20 | -6.20 | -11.96 | -6.58 | -5.17 |
| `signal:seed=34` | 50,000 | -13.77 | -13.68 | -13.68 | -15.00 | -14.34 | -3.34 |

## The refunds, PMU and UC on the hard and stalled games

**The 14 hard games at 100,000 iterations**

| Rule | Mean log10 | Against gain, 0.3 | Against gainp | Against pace undone (UNDO) | 10x behind gain, 0.3 | 10x behind gainp | 10x behind pace undone (UNDO) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gain, 0.3 | -11.69 | 1 | 0.993 | 4.26 | 0 | 1 | 2 | 14 | 1 |
| gainp | -11.69 | 1.01 | 1 | 4.29 | 0 | 0 | 3 | 14 | 0 |
| pace | -12.14 | 0.354 | 0.352 | 1.51 | 1 | 1 | 0 | 14 | 1 |
| pace undone (UNDO) | -12.32 | 0.235 | 0.233 | 1 | 1 | 1 | 0 | 14 | 1 |
| UNDO + refund at 0.4 | -10.70 | 9.75 | 9.68 | 41.6 | 3 | 3 | 4 | 14 | 1 |
| UNDO + refund at 1 | -12.16 | 0.344 | 0.341 | 1.47 | 1 | 1 | 2 | 14 | 3 |
| pace + refund at 0.4 | -11.72 | 0.934 | 0.927 | 3.98 | 2 | 2 | 3 | 14 | 2 |
| PMU (UNDO, gain pooled + mass) | -13.87 | 0.00663 | 0.00658 | 0.0283 | 1 | 1 | 1 | 14 | 7 |
| UNDO, pace capped at 10 | -12.93 | 0.0575 | 0.0571 | 0.245 | 0 | 0 | 1 | 14 | 3 |
| UNDO, pace capped at 30 | -12.93 | 0.0582 | 0.0578 | 0.248 | 0 | 0 | 1 | 14 | 1 |
| UC (UNDO, pace capped at 100) | -13.04 | 0.0452 | 0.0449 | 0.193 | 0 | 0 | 0 | 14 | 1 |

**E11's 69 stalled games at 50,000 iterations**

| Rule | Mean log10 | Against gain, 0.3 | Against gainp | Against pace undone (UNDO) | 10x behind gain, 0.3 | 10x behind gainp | 10x behind pace undone (UNDO) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gain, 0.3 | -13.92 | 1 | 1.71 | 1.54 | 0 | 3 | 4 | 69 | 33 |
| gainp | -14.15 | 0.584 | 1 | 0.899 | 0 | 0 | 2 | 69 | 34 |
| pace | -13.91 | 1.03 | 1.76 | 1.59 | 3 | 5 | 3 | 69 | 33 |
| pace undone (UNDO) | -14.11 | 0.649 | 1.11 | 1 | 3 | 3 | 0 | 69 | 34 |
| UNDO + refund at 0.4 | -13.46 | 2.91 | 4.98 | 4.48 | 7 | 6 | 7 | 69 | 35 |
| UNDO + refund at 1 | -13.85 | 1.18 | 2.03 | 1.82 | 5 | 6 | 5 | 69 | 31 |
| pace + refund at 0.4 | -13.62 | 1.98 | 3.39 | 3.04 | 6 | 5 | 6 | 69 | 33 |
| PMU (UNDO, gain pooled + mass) | -13.13 | 6.14 | 10.5 | 9.45 | 16 | 16 | 18 | 69 | 38 |
| UNDO, pace capped at 10 | -14.29 | 0.423 | 0.725 | 0.652 | 1 | 1 | 0 | 69 | 37 |
| UNDO, pace capped at 30 | -14.39 | 0.34 | 0.582 | 0.523 | 1 | 1 | 0 | 69 | 36 |
| UC (UNDO, pace capped at 100) | -14.29 | 0.428 | 0.733 | 0.659 | 1 | 1 | 0 | 69 | 35 |

## PMU and UC on the 18 fresh big games

**At their budgets**

| Rule | Mean log10 | Against gain, 0.3 | Against gainp | Against pace undone (UNDO) | 10x behind gain, 0.3 | 10x behind gainp | 10x behind pace undone (UNDO) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -8.02 | 14.9 | 16 | 1.34e+04 | 5 | 4 | 12 | 18 | 4 |
| quarter | -9.19 | 1.02 | 1.1 | 921 | 2 | 1 | 8 | 18 | 4 |
| switch, 3 | -8.94 | 1.8 | 1.93 | 1.62e+03 | 3 | 2 | 10 | 18 | 4 |
| gain, 0.3 | -9.20 | 1 | 1.07 | 901 | 0 | 0 | 10 | 18 | 4 |
| gainp | -9.23 | 0.931 | 1 | 839 | 0 | 0 | 9 | 18 | 4 |
| pace | -10.57 | 0.042 | 0.0451 | 37.8 | 1 | 2 | 4 | 18 | 3 |
| pace undone (UNDO) | -12.15 | 0.00111 | 0.00119 | 1 | 0 | 0 | 0 | 18 | 4 |
| PMU (UNDO, gain pooled + mass) | -9.30 | 0.31 | 0.342 | 3.57e+03 | 3 | 3 | 6 | 10 | 2 |
| UC (UNDO, pace capped at 100) | -11.85 | 0.00224 | 0.0024 | 2.02 | 0 | 0 | 1 | 18 | 4 |

| Game | Budget | R/sparse | quarter | switch, 3 | gain, 0.3 | gainp | pace | pace undone (UNDO) | PMU (UNDO, gain pooled + mass) | UC (UNDO, pace capped at 100) |
|---|---|---|---|---|---|---|---|---|---|---|
| `goofspiel:6:info=winners` | 5,000 | -4.61 | -4.98 | -4.61 | -5.62 | -5.57 | -5.89 | -5.81 | nan | -5.94 |
| `liars-dice:sides=7:wild=0` | 20,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |
| `leduc:ranks=12` | 20,000 | -5.35 | -5.93 | -5.53 | -5.95 | -5.74 | -7.49 | -7.85 | -4.40 | -7.72 |
| `leduc:ranks=7:suits=3` | 50,000 | -5.46 | -6.72 | -5.46 | -7.89 | -7.47 | -14.14 | -14.43 | -13.84 | -14.06 |
| `leduc:ranks=9:bets=3-3` | 50,000 | -14.58 | -15.00 | -14.98 | -14.37 | -15.00 | -14.68 | -14.60 | -15.00 | -14.86 |
| `liars-dice:sides=6:wild=0` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | nan | -15.00 |
| `goofspiel:6:payoff=points` | 5,000 | -3.50 | -4.11 | -3.50 | -4.31 | -3.91 | -13.59 | -13.17 | nan | -13.52 |
| `goofspiel:6:info=winners:payoff=points` | 5,000 | -3.73 | -4.18 | -3.73 | -3.71 | -3.77 | -7.28 | -5.54 | nan | -6.58 |
| `leduc:ranks=5:rounds=3` | 10,000 | -3.89 | -4.48 | -3.89 | -4.00 | -3.95 | -5.24 | -5.23 | -5.15 | -5.65 |
| `leduc:ranks=8:suits=3` | 20,000 | -5.26 | -5.48 | -5.26 | -5.29 | -5.34 | -13.92 | -14.16 | -5.77 | -13.77 |
| `leduc:ranks=6:suits=4` | 20,000 | -5.56 | -5.63 | -5.56 | -5.63 | -5.61 | -5.68 | -14.30 | -12.52 | -13.78 |
| `leduc:ranks=11` | 20,000 | -7.68 | -14.79 | -14.03 | -13.60 | -14.33 | -14.16 | -14.71 | nan | -13.74 |
| `leduc:ranks=11+skew:1` | 20,000 | -5.19 | -5.22 | -5.35 | -5.40 | -5.38 | -5.85 | -6.00 | nan | -5.93 |
| `leduc:ranks=10:independent=1` | 50,000 | -6.59 | -13.72 | -9.17 | -14.42 | -14.43 | -7.51 | -14.59 | -9.55 | -15.00 |
| `leduc:ranks=10:table=7` | 50,000 | -6.50 | -9.05 | -13.95 | -8.68 | -8.85 | -7.80 | -14.17 | -5.56 | -13.79 |
| `leduc:ranks=9+mistake:10:0.5` | 50,000 | -6.52 | -13.86 | -5.92 | -6.64 | -6.91 | -7.16 | -14.16 | -6.16 | -8.92 |
| `liars-dice:dice=1-2:sides=4` | 50,000 | -15.00 | -7.18 | -15.00 | -15.00 | -14.82 | -14.90 | -15.00 | nan | -14.95 |
| `duel:seed=201:stages=4` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 | nan | -15.00 |

## The six big games

**At their budgets**

| Rule | Mean log10 | Against R/sparse | Against gain, 0.3 | Against pace undone (UNDO) | 10x behind R/sparse | 10x behind gain, 0.3 | 10x behind pace undone (UNDO) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| R/sparse | -10.22 | 1 | 2.33 | 412 | 0 | 2 | 3 | 6 | 1 |
| quarter | -8.29 | 85 | 198 | 3.5e+04 | 2 | 4 | 5 | 6 | 1 |
| switch, 3 | -10.27 | 0.908 | 2.11 | 374 | 1 | 2 | 3 | 6 | 1 |
| gain, 0.3 | -10.59 | 0.429 | 1 | 177 | 2 | 0 | 4 | 6 | 0 |
| pace undone (UNDO) | -12.84 | 0.00243 | 0.00565 | 1 | 0 | 0 | 0 | 6 | 2 |
| PMU (UNDO, gain pooled + mass) | -8.52 | 70.7 | 38.5 | 2.83e+04 | 2 | 1 | 3 | 4 | 0 |
| UC (UNDO, pace capped at 100) | -12.08 | 0.014 | 0.0325 | 5.76 | 1 | 1 | 1 | 6 | 1 |

| Game | Budget | R/sparse | quarter | switch, 3 | gain, 0.3 | pace undone (UNDO) | PMU (UNDO, gain pooled + mass) | UC (UNDO, pace capped at 100) |
|---|---|---|---|---|---|---|---|---|
| `liars-dice:sides=8` | 10,000 | -4.97 | -6.98 | -5.19 | -8.18 | -10.16 | nan | -12.21 |
| `goofspiel:6:order=fixed` | 5,000 | -14.90 | -5.76 | -14.25 | -14.95 | -15.00 | nan | -8.52 |
| `leduc:ranks=10` | 50,000 | -6.04 | -8.62 | -14.73 | -14.55 | -14.90 | -13.95 | -14.59 |
| `liars-dice:dice=2-1:sides=4` | 50,000 | -15.00 | -15.00 | -15.00 | -10.57 | -15.00 | -11.38 | -15.00 |
| `leduc:ranks=13` | 20,000 | -5.97 | -6.03 | -6.06 | -6.06 | -7.18 | -5.38 | -7.20 |
| `liars-dice:sides=7` | 20,000 | -14.46 | -7.39 | -6.37 | -9.23 | -14.80 | -3.36 | -14.95 |

## Looser caps

| Game | Budget | gainp | pace undone (UNDO) | UNDO, pace capped at 3 | UNDO, pace capped at 10 | UNDO, pace capped at 30 | UC (UNDO, pace capped at 100) | UNDO, capped at 1,000 | UNDO, capped at 10,000 | UNDO, capped at 1,000,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | 50,000 | -14.54 | -4.96 | -14.75 | -14.94 | -14.59 | -14.85 | -14.59 | -15.00 | -15.00 |
| `duel:seed=24` | 50,000 | -15.00 | -12.38 | -15.00 | -15.00 | -14.88 | -15.00 | -8.56 | -12.38 | -12.38 |
| `duel:seed=27` | 50,000 | -7.07 | -8.19 | -8.14 | -13.16 | -11.76 | -8.49 | -8.19 | -8.19 | -8.19 |
| `signal:seed=554+mistake:30:1:257` | 50,000 | -14.06 | -8.60 | -13.23 | -8.80 | -12.15 | -8.60 | -8.60 | -8.60 | -8.60 |
| `goofspiel:6:order=fixed` | 5,000 | nan | -15.00 | nan | nan | nan | -8.52 | -9.80 | -10.61 | -12.32 |

## The pace held once restarts stop

| Game | Budget | gainp | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UNDO, held (F 1) | UNDO, held (F 0.25) |
|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | 50,000 | -14.54 | -4.96 | -14.85 | -14.88 | -14.95 |
| `duel:seed=24` | 50,000 | -15.00 | -12.38 | -15.00 | -15.00 | -14.81 |
| `signal:seed=554+mistake:30:1:257` | 50,000 | -14.06 | -8.60 | -8.60 | -6.90 | -13.32 |
| `duel:seed=51` | 50,000 | -6.63 | -14.93 | -14.93 | -6.73 | -6.59 |
| `duel:seed=27` | 50,000 | -7.07 | -8.19 | -8.49 | -7.55 | -6.94 |
| `signal:seed=9` | 50,000 | -6.32 | -6.41 | -6.64 | -6.33 | -6.11 |
| `leduc+noise:0.1:953+skew:2:122` | 50,000 | -5.96 | -6.20 | -6.20 | -6.10 | -6.10 |
| `duel:seed=53` | 50,000 | -7.24 | -7.66 | -7.66 | -7.24 | -7.24 |
| `leduc:ranks=9+mistake:10:0.5` | 50,000 | -6.91 | -14.16 | -8.92 | -7.42 | -7.35 |
| `goofspiel:6:order=fixed` | 5,000 | nan | -15.00 | -8.52 | -15.00 | -14.98 |

## Where restarts stop and come back

Every restart (to the average or the extrapolated point), and the longest stretch without one, ending at the restart that closed it.

| Game | Rule | Budget | log10 NashConv at the end | Restarts | Last restart | Longest gap | Restarts at |
|---|---|---|---|---|---|---|---|
| `duel:seed=51` | UNDO, held (F 1) | 50,000 | -6.73 | 6 | 1,562 | 1,493 (to 1,520) | 6, 9, 18, 27, 1,520, 1,562 |
| `duel:seed=51` | gainp | 50,000 | -6.63 | 4 | 27 | 9 (to 18) | 6, 9, 18, 27 |
| `duel:seed=51` | pace undone (UNDO) | 50,000 | -14.93 | 8 | 20,024 | 18,207 (to 19,999) | 6, 9, 18, 27, 1,792, 19,999, 20,005, 20,024 |
| `duel:seed=24` | UNDO, held (F 1) | 50,000 | -15.00 | 15 | 21,231 | 12,279 (to 12,300) | 4, 11, 21, 12,300, 12,774, 13,485, 14,196, 14,290, 15,001, 20,396, 20,459, 20,522, 20,616, 21,090, 21,231 |
| `duel:seed=24` | gainp | 50,000 | -15.00 | 17 | 5,016 | 1,540 (to 1,561) | 4, 11, 21, 1,561, 1,877, 2,588, 3,062, 3,378, 3,382, 4,093, 4,567, 4,883, 4,946, 4,948, 5,011, 5,014, 5,016 |
| `duel:seed=24` | pace undone (UNDO) | 50,000 | -12.38 | 14 | 47,720 | 19,806 (to 47,720) | 4, 11, 21, 162, 1,228, 1,939, 3,538, 4,604, 5,315, 6,026, 9,623, 9,665, 27,914, 47,720 |
| `leduc:bets=2-2` | UNDO, held (F 1) | 50,000 | -14.88 | 24 | 14,732 | 12,454 (to 13,468) | 6, 42, 70, 281, 309, 372, 846, 888, 951, 1,014, 13,468, 13,523, 13,551, 13,692, 13,786, 13,880, 13,922, 14,016, 14,110, 14,267, 14,427, 14,549, 14,591, 14,732 |
| `leduc:bets=2-2` | gainp | 50,000 | -14.54 | 26 | 4,705 | 1,599 (to 2,852) | 6, 23, 42, 136, 164, 375, 990, 1,018, 1,112, 1,253, 2,852, 2,946, 3,115, 3,368, 3,509, 3,666, 3,760, 3,788, 3,882, 3,976, 4,070, 4,164, 4,206, 4,522, 4,663, 4,705 |
| `leduc:bets=2-2` | pace undone (UNDO) | 50,000 | -4.96 | 9 | 886 | 474 (to 825) | 6, 42, 70, 281, 309, 351, 825, 844, 886 |
| `leduc:ranks=9+mistake:10:0.5` | UC (UNDO, pace capped at 100) | 50,000 | -8.92 | 16 | 23,819 | 18,207 (to 21,026) | 4, 10, 36, 55, 196, 238, 280, 2,678, 2,819, 21,026, 21,641, 21,782, 22,493, 23,204, 23,678, 23,819 |
| `leduc:ranks=9+mistake:10:0.5` | pace undone (UNDO) | 50,000 | -14.16 | 27 | 17,696 | 8,092 (to 8,352) | 4, 10, 36, 55, 149, 155, 218, 260, 8,352, 8,493, 9,559, 9,875, 10,349, 10,823, 10,917, 11,391, 11,865, 12,339, 12,813, 13,524, 13,552, 14,263, 14,357, 15,423, 16,489, 16,630, 17,696 |
| `goofspiel:6:order=fixed` | UC (UNDO, pace capped at 100) | 5,000 | -8.52 | 17 | 3,980 | 1,599 (to 2,381) | 13, 19, 28, 75, 182, 498, 502, 511, 515, 534, 562, 604, 646, 740, 782, 2,381, 3,980 |
| `goofspiel:6:order=fixed` | UNDO, capped at 1,000 | 5,000 | -9.80 | 16 | 4,527 | 3,597 (to 4,527) | 13, 19, 28, 75, 182, 656, 659, 668, 672, 681, 687, 700, 742, 836, 930, 4,527 |
| `goofspiel:6:order=fixed` | UNDO, capped at 1,000,000 | 5,000 | -12.32 | 16 | 1,450 | 480 (to 662) | 13, 19, 28, 75, 182, 662, 681, 709, 772, 835, 854, 1,065, 1,084, 1,400, 1,431, 1,450 |
| `goofspiel:6:order=fixed` | UNDO, capped at 10,000 | 5,000 | -10.61 | 14 | 1,085 | 474 (to 656) | 13, 19, 28, 75, 182, 656, 659, 663, 682, 701, 842, 861, 874, 1,085 |
| `goofspiel:6:order=fixed` | pace undone (UNDO) | 5,000 | -15.00 | 20 | 1,462 | 474 (to 1,400) | 13, 19, 28, 75, 182, 498, 500, 502, 506, 525, 567, 630, 841, 904, 917, 926, 1,400, 1,406, 1,434, 1,462 |

On 50 of the 69 stalled games UC's run is UNDO's to the last digit at every point, so its cap never binds; among them `duel:seed=51`, `duel:seed=53`, `signal:seed=554+mistake:30:1:257`.

