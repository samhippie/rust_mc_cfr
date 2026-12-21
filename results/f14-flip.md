# Topic 14 follow-up 3: a two-cycle test in place of FREE

Written by `analysis/f14_flip.py` (data in its docstring). Scores: log10 min(average, last iterate) NashConv at the budget, floored at 2e-15 x range (rel2). FLIP = UC + `/pacefreeflip:0.2:20`.

## E18's sensitive seven and duel:seed=53 at 50,000 (5 copies each, same scales)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| FLIP / UCF | 8 | 0.959 | 0.0789 to 11.4 | 51% | 0 / 0 | 0 / 0 | 0 / 0 |
| FLIP / UC | 8 | 1.05 | 0.0905 to 12.2 | 49% | 0 / 0 | 0 / 0 | 0 / 0 |

FLIP's runs equal UC's in every copy on 3 of 8 games, UCF's on 2.

| Game | FLIP: lowest / median / highest (copies) | UCF | UC | FLIP vs UCF | FLIP vs UC |
|---|---|---|---|---|---|
| `leduc:bets=2-2` | -13.44 / -13.44 / -13.44 (5) | -13.44 / -13.44 / -13.44 (5) | -13.44 / -13.44 / -13.44 (5) | depends | depends |
| `duel:seed=24` | -14.40 / -9.91 / -9.52 (5) | -14.40 / -10.64 / -7.93 (5) | -14.40 / -9.91 / -9.52 (5) | depends | depends |
| `signal:seed=554+mistake:30:1:257` | -12.92 / -8.60 / -5.86 (5) | -12.92 / -8.60 / -6.52 (5) | -12.92 / -8.60 / -6.52 (5) | depends | depends |
| `duel:seed=51` | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | depends | depends |
| `duel:seed=27` | -11.63 / -8.49 / -8.31 (5) | -11.62 / -8.49 / -8.31 (5) | -11.68 / -8.49 / -8.31 (5) | depends | depends |
| `signal:seed=9` | -6.64 / -5.82 / -4.86 (5) | -6.64 / -5.89 / -4.86 (5) | -6.64 / -5.89 / -4.86 (5) | depends | depends |
| `leduc+noise:0.1:953+skew:2:122` | -6.20 / -6.11 / -5.89 (5) | -6.20 / -6.13 / -5.89 (5) | -6.20 / -6.13 / -5.89 (5) | depends | depends |
| `duel:seed=53` | -7.97 / -7.61 / -7.24 (5) | -7.97 / -7.61 / -7.24 (5) | -7.97 / -7.61 / -7.24 (5) | depends | depends |

## The 61 cheaper stalled games at 50,000 (FLIP 2 copies; UCF and UC 5)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| FLIP / UCF, the 61 | 61 | 1.25 | 0.883 to 1.77 | 14% | 0 / 0 | 0 / 4 | 0 / 1 |
| FLIP / UC, the 61 | 61 | 1.1 | 0.733 to 1.61 | 34% | 0 / 0 | 0 / 3 | 0 / 2 |
| UCF / UC, the 61 (reference) | 61 | 0.873 | 0.57 to 1.33 | 70% | 0 / 0 | 0 / 0 | 0 / 1 |

| Game | FLIP | UCF | UC | FLIP vs UCF | FLIP vs UC |
|---|---|---|---|---|---|
| `duel:seed=24` | -14.40 / -13.37 / -12.35 (2) | -14.40 / -14.40 / -10.28 (5) | -14.40 / -11.69 / -9.59 (5) | depends | depends |
| `duel:seed=27` | -11.63 / -10.06 / -8.49 (2) | -14.40 / -8.49 / -7.97 (5) | -14.40 / -8.49 / -7.97 (5) | depends | depends |
| `liars-dice:sides=5:dice=1-1:wild=1` | -14.40 / -11.90 / -9.39 (2) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -10.37 (5) | depends | depends |
| `signal:seed=30` | -13.62 / -12.61 / -11.60 (2) | -13.62 / -13.62 / -13.62 (5) | -13.62 / -13.62 / -13.62 (5) | depends | depends |
| `signal:seed=554+mistake:30:1:257` | -8.60 / -7.23 / -5.86 (2) | -12.92 / -12.92 / -8.44 (5) | -12.92 / -12.92 / -8.44 (5) | depends | depends |

## Two of the big six

FLIP: the game itself on both; on `liars-dice:sides=8` also scales 1 +- 1e-10 when results/f14-flipld8-*.csv exist. UCF and UC: the recorded run (the game itself) and rep2's scales 1 +- 1e-10 (results/rep2-bigsix.csv.gz; leduc:ranks=13 also 1 +- 2e-10, f14-free13.csv). rel2 per copy; the average alone in brackets.

| Game | Budget | Copy | FLIP | UCF | UC |
|---|---|---|---|---|---|
| `liars-dice:sides=8` | 10,000 | 1 | -6.34 (-6.34) | -14.40 (-14.40) | -12.21 (-12.21) |
| `liars-dice:sides=8` | 10,000 | 0.9999999999 | -6.71 (-6.66) | -14.40 (-14.40) | -8.45 (-8.45) |
| `liars-dice:sides=8` | 10,000 | 1.0000000001 | -13.24 (-13.24) | -6.43 (-6.34) | -6.26 (-6.26) |
| `liars-dice:sides=8` | | at the floor | 0 of 3 (FLIP) | | |
| | | | | 2 of 3 (UCF) | |
| | | | | | 0 of 3 (UC) |
| `leduc:ranks=13` | 20,000 | 1 | -7.20 (-7.20) | -7.11 (-7.11) | -7.20 (-7.20) |
| `leduc:ranks=13` | 20,000 | 0.9999999998 | - | -6.52 (-6.52) | -6.88 (-6.88) |
| `leduc:ranks=13` | 20,000 | 0.9999999999 | - | -7.09 (-7.09) | -7.45 (-7.45) |
| `leduc:ranks=13` | 20,000 | 1.0000000001 | - | -7.07 (-7.07) | -7.26 (-7.26) |
| `leduc:ranks=13` | 20,000 | 1.0000000002 | - | -6.99 (-6.99) | -6.93 (-6.93) |
| `leduc:ranks=13` | | at the floor | 0 of 1 (FLIP) | | |
| | | | | 0 of 5 (UCF) | |
| | | | | | 0 of 5 (UC) |

