# F4, all numbers

uc: UC. q30, q100, q300: UC without checks before that pass. half: half prediction. c23: `pdcfr+/pull:23`. Passes to an error (share of the payoff range), brackets are 95% bands of the median.

## fresh: 150 games

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes | 20 | 50 | 94 | 184 | 254 | 316 |
| uc: all games together | 3265 | 9159 | 22283 | 136092 | 206639 | 236944 |
| uc: never there | 0 | 0 | 0 | 2 | 10 | 12 |
| q30: median passes | 10 | 28 | 78 | 174 | 242 | 321 |
| q30: all games together | 1654 | 6651 | 20056 | 126948 | 201618 | 235568 |
| q30: never there | 0 | 0 | 0 | 2 | 9 | 12 |
| q100: median passes | 10 | 28 | 68 | 163 | 236 | 304 |
| q100: all games together | 1630 | 5715 | 17963 | 129212 | 205967 | 229469 |
| q100: never there | 0 | 0 | 0 | 0 | 10 | 11 |
| q300: median passes | 10 | 28 | 68 | 220 | 354 | 408 |
| q300: all games together | 1630 | 5608 | 17517 | 115381 | 189232 | 217501 |
| q300: never there | 0 | 0 | 0 | 1 | 8 | 10 |
| half: median passes | 8 | 27 | 75 | 326 | 470 | 552 |
| half: all games together | 1614 | 6573 | 24851 | 239703 | 443526 | 490061 |
| half: never there | 0 | 0 | 0 | 9 | 31 | 37 |
| c23: median passes | 9 | 24 | 55 | 162 | 210 | 260 |
| c23: all games together | 1455 | 5734 | 20053 | 181390 | 278634 | 301851 |
| c23: never there | 0 | 0 | 0 | 5 | 17 | 19 |
| q100 over uc | 0.45 [0.42, 0.47] | 0.56 [0.52, 0.59] | 0.68 [0.61, 0.72] | 0.81 [0.73, 0.91] | 0.90 [0.82, 0.96] | 0.91 [0.86, 1.00] |
| over 2 times quicker / slower | 95 / 2 | 56 / 0 | 34 / 2 | 24 / 2 | 24 / 5 | 20 / 4 |
| q100 over q30 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.91 [0.87, 1.00] | 0.91 [0.86, 0.97] | 0.95 [0.87, 1.00] | 0.94 [0.91, 1.00] |
| over 2 times quicker / slower | 0 / 0 | 1 / 1 | 1 / 0 | 2 / 4 | 4 / 7 | 6 / 2 |
| q100 over q300 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 1 / 0 | 9 / 3 | 10 / 1 | 7 / 1 |
| q100 over half | 1.00 [1.00, 1.00] | 0.95 [0.90, 1.00] | 0.83 [0.78, 0.87] | 0.67 [0.59, 0.82] | 0.67 [0.47, 0.85] | 0.71 [0.48, 0.87] |
| over 2 times quicker / slower | 2 / 2 | 3 / 3 | 17 / 4 | 57 / 8 | 65 / 10 | 64 / 11 |
| q100 over c23 | 1.00 [1.00, 1.07] | 1.00 [0.97, 1.09] | 1.00 [0.92, 1.05] | 0.95 [0.85, 1.10] | 1.00 [0.95, 1.15] | 1.00 [0.91, 1.24] |
| over 2 times quicker / slower | 1 / 5 | 1 / 7 | 14 / 10 | 22 / 29 | 24 / 36 | 26 / 37 |
| q30 over uc | 0.45 [0.42, 0.47] | 0.60 [0.54, 0.65] | 0.80 [0.73, 0.84] | 0.87 [0.82, 0.95] | 0.95 [0.87, 1.00] | 0.95 [0.91, 1.00] |
| over 2 times quicker / slower | 95 / 2 | 48 / 3 | 23 / 2 | 19 / 2 | 16 / 3 | 10 / 3 |
| q300 over uc | 0.45 [0.42, 0.47] | 0.56 [0.52, 0.59] | 0.67 [0.59, 0.71] | 0.86 [0.77, 0.99] | 0.91 [0.84, 0.99] | 0.95 [0.87, 1.00] |
| over 2 times quicker / slower | 95 / 2 | 56 / 0 | 36 / 2 | 27 / 8 | 26 / 9 | 22 / 12 |
| half over uc | 0.44 [0.40, 0.46] | 0.56 [0.53, 0.61] | 0.79 [0.72, 0.87] | 1.07 [0.91, 1.33] | 1.23 [1.04, 1.54] | 1.30 [1.05, 1.55] |
| over 2 times quicker / slower | 100 / 1 | 49 / 1 | 27 / 6 | 18 / 40 | 15 / 53 | 16 / 53 |
| c23 over uc | 0.41 [0.40, 0.44] | 0.51 [0.48, 0.55] | 0.61 [0.56, 0.68] | 0.71 [0.61, 0.90] | 0.77 [0.61, 0.91] | 0.78 [0.60, 1.00] |
| over 2 times quicker / slower | 105 / 1 | 67 / 0 | 47 / 4 | 44 / 18 | 45 / 16 | 39 / 19 |

**MAIN LINE.** To 1e-3 over half prediction 0.955 [0.900, 1.000], to 1e-6 over UC 0.810 [0.731, 0.914], not at 1e-10 11 against UC's 12 of 150: YES (parts that hold: (True, True, True), that say no: (False, False, False))
- signal (30): to 1e-3 over half 0.89 [0.76, 1.00], to 1e-6 over UC 0.79 [0.67, 0.92], to 1e-10 0.87 [0.81, 0.94]
- duel (30): to 1e-3 over half 1.00 [0.89, 1.12], to 1e-6 over UC 0.98 [0.91, 1.08], to 1e-10 1.00 [0.91, 1.02]
- leduc (30): to 1e-3 over half 0.94 [0.85, 1.00], to 1e-6 over UC 0.72 [0.55, 1.09], to 1e-10 0.96 [0.75, 1.03]
- liars-dice (30): to 1e-3 over half 0.94 [0.84, 1.07], to 1e-6 over UC 0.69 [0.43, 0.89], to 1e-10 0.73 [0.57, 0.95]
- goofspiel (30): to 1e-3 over half 0.98 [0.78, 1.03], to 1e-6 over UC 0.85 [0.67, 1.09], to 1e-10 0.88 [0.67, 1.01]
- whole base games drawn again (81), to 1e-3 over half: 0.917 to 1.000
- whole base games drawn again (81), to 1e-6 over UC: 0.747 to 0.910

## Why: UC's early checks, 150 games

Before pass 100 UC makes 46 checks (median). They cost 56 passes (35 to 96 in 8 of 10 games).
Restarts from the average or a projection before pass 100: median 4 (mean 6.1; 0 in 4 games). Checks after which only the average starts anew: 2.
Kinds of all 7522 early checks: {'check': 6095, 'average': 894, 'reanchor': 516, 'extrapolated': 17}
At an early restart the point it goes on from has 0.46 times the error of the strategy it leaves (median)

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| the checks' cost: UC with free early checks over UC | 0.43 [0.42, 0.45] | 0.53 [0.52, 0.57] | 0.62 [0.59, 0.67] | 0.72 [0.64, 0.84] | 0.77 [0.70, 0.88] | 0.82 [0.76, 0.90] |
| the restarts: quiet UC over UC with free early checks | 1.00 [1.00, 1.00] | 1.00 [0.96, 1.02] | 1.03 [0.97, 1.07] | 1.08 [1.01, 1.17] | 1.05 [1.00, 1.12] | 1.05 [1.00, 1.14] |
| both: quiet UC over UC | 0.45 [0.42, 0.47] | 0.56 [0.52, 0.59] | 0.68 [0.61, 0.72] | 0.81 [0.73, 0.91] | 0.90 [0.82, 0.96] | 0.91 [0.86, 1.00] |
| RESTART LINE to 1e-03 | NEITHER SHOWN |
| RESTART LINE to 1e-06 | early restarts HELP |
| quiet UC against UC with free early checks, over 2 times quicker / slower | 1 / 7 | 3 / 7 | 4 / 10 | 7 / 20 | 7 / 23 | 4 / 20 |
| all games together: UC, with free early checks, quiet | 3265, 1542, 1630 | 9159, 5594, 5715 | 22283, 17078, 17963 | 136092, 129386, 129212 | 206639, 199371, 205967 | 236944, 229050, 229469 |
| the restarts, games with 4 early restarts or more (96) | 1.00 [1.00, 1.00] | 0.99 [0.93, 1.02] | 1.05 [0.96, 1.14] | 1.06 [1.01, 1.15] | 1.06 [1.00, 1.18] | 1.04 [1.00, 1.19] |
| the restarts, fewer (54) | 1.00 [1.00, 1.12] | 1.00 [0.98, 1.18] | 1.00 [0.92, 1.07] | 1.14 [0.91, 1.23] | 1.04 [0.91, 1.08] | 1.05 [0.98, 1.18] |

## 30, 100 or 300: 150 games

| passes over those of 100 | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| 30, all (150) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.10 [1.00, 1.15] | 1.10 [1.03, 1.16] | 1.05 [1.00, 1.15] | 1.06 [1.00, 1.10] |
| 300, all (150) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| 30, short, under 95 passes to 1e-6 (50) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.14 [1.00, 1.26] | 1.26 [1.00, 1.38] | 1.20 [1.00, 1.43] |
| 300, short, under 95 passes to 1e-6 (50) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| 30, middle, to 423 (50) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.14] | 1.18 [1.05, 1.24] | 1.04 [0.96, 1.16] | 1.02 [0.96, 1.16] | 1.05 [1.00, 1.15] |
| 300, middle, to 423 (50) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.04 [1.00, 1.30] | 1.16 [1.00, 1.45] | 1.13 [1.00, 1.45] |
| 30, long (50) | 1.00 [1.00, 1.00] | 1.15 [1.00, 1.21] | 1.14 [1.09, 1.21] | 1.13 [0.95, 1.27] | 1.00 [1.00, 1.10] | 1.00 [1.00, 1.10] |
| 300, long (50) | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [0.92, 1.00] | 0.95 [0.91, 1.00] | 1.00 [0.87, 1.01] | 1.00 [0.91, 1.00] |
| NUMBER LINE | 100 |
| uc: 90 of 100 games within so many times the best of UC, 30, 100, 300 | 3.00 | 2.75 | 2.52 | 2.52 | 2.48 | 2.42 |
| q30: 90 of 100 games within so many times the best of UC, 30, 100, 300 | 1.00 | 1.36 | 1.58 | 1.66 | 1.64 | 1.71 |
| q100: 90 of 100 games within so many times the best of UC, 30, 100, 300 | 1.00 | 1.04 | 1.33 | 1.71 | 1.71 | 1.60 |
| q300: 90 of 100 games within so many times the best of UC, 30, 100, 300 | 1.00 | 1.00 | 1.28 | 2.05 | 2.14 | 2.05 |

## A run that ends early: error of the best strategy at hand after so many passes, 150 games

| | 10 | 20 | 30 | 50 | 75 | 100 | 150 |
|---|---|---|---|---|---|---|---|
| uc: median error | 3.8e-02 | 9.3e-03 | 4.0e-03 | 9.9e-04 | 2.2e-04 | 6.0e-05 | 7.1e-06 |
| q30: median error | 8.2e-03 | 1.8e-03 | 7.8e-04 | 3.1e-04 | 1.1e-04 | 3.6e-05 | 4.2e-06 |
| q100: median error | 8.2e-03 | 1.8e-03 | 6.7e-04 | 1.9e-04 | 4.4e-05 | 2.6e-05 | 2.1e-06 |
| half: median error | 6.8e-03 | 1.5e-03 | 6.5e-04 | 2.2e-04 | 7.0e-05 | 3.5e-05 | 9.2e-06 |
| c23: median error | 6.1e-03 | 1.3e-03 | 3.6e-04 | 1.3e-04 | 3.5e-05 | 1.5e-05 | 1.4e-06 |
| q100 over uc | 0.24 [0.22, 0.30] | 0.22 [0.19, 0.30] | 0.23 [0.15, 0.29] | 0.20 [0.14, 0.32] | 0.26 [0.15, 0.36] | 0.35 [0.26, 0.52] | 0.62 [0.45, 0.80] |
| q100 over half | 0.99 [0.95, 1.08] | 0.98 [0.92, 1.03] | 0.92 [0.89, 0.98] | 0.88 [0.78, 0.99] | 0.84 [0.71, 0.95] | 0.83 [0.69, 1.00] | 1.00 [0.81, 1.00] |
| q100: the last strategy is the better one | 52% | 39% | 34% | 30% | 35% | 31% | 34% |

## easy: 60 games

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes | 8 | 9 | 10 | 10 | 10 | 10 |
| uc: all games together | 463 | 630 | 708 | 762 | 762 | 762 |
| uc: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q30: median passes | 3 | 4 | 4 | 4 | 4 | 4 |
| q30: all games together | 191 | 272 | 334 | 342 | 342 | 342 |
| q30: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q100: median passes | 3 | 4 | 4 | 4 | 4 | 4 |
| q100: all games together | 191 | 272 | 327 | 334 | 334 | 334 |
| q100: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q300: median passes | 3 | 4 | 4 | 4 | 4 | 4 |
| q300: all games together | 191 | 272 | 327 | 334 | 334 | 334 |
| q300: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| half: median passes | 3 | 4 | 4 | 4 | 4 | 4 |
| half: all games together | 195 | 275 | 325 | 334 | 334 | 334 |
| half: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| c23: median passes | 3 | 4 | 4 | 4 | 4 | 4 |
| c23: all games together | 194 | 275 | 308 | 320 | 320 | 320 |
| c23: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q100 over uc | 0.40 [0.38, 0.44] | 0.39 [0.38, 0.44] | 0.40 [0.38, 0.47] | 0.40 [0.38, 0.45] | 0.40 [0.38, 0.45] | 0.40 [0.38, 0.45] |
| over 2 times quicker / slower | 46 / 0 | 45 / 0 | 39 / 0 | 41 / 0 | 41 / 0 | 41 / 0 |
| q100 over q30 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| q100 over q300 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| q100 over half | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| over 2 times quicker / slower | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| q100 over c23 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| over 2 times quicker / slower | 1 / 0 | 1 / 0 | 1 / 1 | 2 / 1 | 2 / 1 | 2 / 1 |
| q30 over uc | 0.40 [0.38, 0.44] | 0.39 [0.38, 0.44] | 0.40 [0.38, 0.47] | 0.40 [0.38, 0.45] | 0.40 [0.38, 0.45] | 0.40 [0.38, 0.45] |
| over 2 times quicker / slower | 46 / 0 | 45 / 0 | 39 / 0 | 41 / 0 | 41 / 0 | 41 / 0 |
| q300 over uc | 0.40 [0.38, 0.44] | 0.39 [0.38, 0.44] | 0.40 [0.38, 0.47] | 0.40 [0.38, 0.45] | 0.40 [0.38, 0.45] | 0.40 [0.38, 0.45] |
| over 2 times quicker / slower | 46 / 0 | 45 / 0 | 39 / 0 | 41 / 0 | 41 / 0 | 41 / 0 |
| half over uc | 0.40 [0.38, 0.44] | 0.40 [0.38, 0.44] | 0.42 [0.38, 0.50] | 0.40 [0.38, 0.46] | 0.40 [0.38, 0.46] | 0.40 [0.38, 0.46] |
| over 2 times quicker / slower | 44 / 0 | 41 / 0 | 37 / 0 | 41 / 0 | 41 / 0 | 41 / 0 |
| c23 over uc | 0.40 [0.38, 0.44] | 0.40 [0.38, 0.44] | 0.41 [0.38, 0.50] | 0.40 [0.38, 0.46] | 0.40 [0.38, 0.46] | 0.40 [0.38, 0.46] |
| over 2 times quicker / slower | 45 / 0 | 41 / 0 | 38 / 0 | 40 / 0 | 40 / 0 | 40 / 0 |

**The main line's sums on `easy`, no verdict of its own.** To 1e-3 over half prediction 1.000 [1.000, 1.000], to 1e-6 over UC 0.400 [0.375, 0.450], not at 1e-10 0 against UC's 0 of 60: YES (parts that hold: (True, True, True), that say no: (False, False, False))

**EASY LINE.** To 1e-10 quiet UC over UC 0.40 [0.38, 0.45], passes more: median -6, largest -1, slower in 0/60 (0%, 0% to 6%): CHEAP

## tables: 30 games

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes | 26 | 51 | 68 | 96 | 128 | 166 |
| uc: all games together | 852 | 1736 | 2562 | 3996 | 5293 | 6432 |
| uc: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q30: median passes | 15 | 32 | 66 | 104 | 136 | 168 |
| q30: all games together | 525 | 1368 | 2161 | 3714 | 5157 | 6353 |
| q30: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q100: median passes | 15 | 30 | 45 | 72 | 95 | 130 |
| q100: all games together | 516 | 1290 | 2092 | 3373 | 4442 | 5672 |
| q100: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q300: median passes | 15 | 30 | 45 | 72 | 95 | 116 |
| q300: all games together | 516 | 1228 | 2351 | 3645 | 5103 | 6338 |
| q300: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| half: median passes | 16 | 34 | 68 | 103 | 145 | 186 |
| half: all games together | 546 | 1520 | 3775 | 8838 | 14201 | 19324 |
| half: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| c23: median passes | 14 | 26 | 36 | 57 | 76 | 102 |
| c23: all games together | 459 | 1111 | 1781 | 2737 | 3621 | 4506 |
| c23: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q100 over uc | 0.57 [0.46, 0.66] | 0.61 [0.56, 0.68] | 0.62 [0.58, 0.72] | 0.66 [0.51, 0.94] | 0.64 [0.55, 0.87] | 0.71 [0.61, 0.97] |
| over 2 times quicker / slower | 11 / 0 | 6 / 1 | 2 / 1 | 8 / 1 | 7 / 1 | 6 / 1 |
| q100 over q30 | 1.00 [1.00, 1.00] | 1.00 [0.94, 1.00] | 0.87 [0.72, 1.00] | 0.77 [0.67, 0.96] | 0.75 [0.64, 0.83] | 0.70 [0.63, 0.95] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 0 / 1 | 2 / 0 | 1 / 0 | 1 / 0 |
| q100 over q300 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| q100 over half | 0.92 [0.82, 1.00] | 0.88 [0.81, 1.00] | 0.78 [0.64, 1.05] | 0.77 [0.50, 0.90] | 0.71 [0.57, 0.87] | 0.67 [0.45, 0.85] |
| over 2 times quicker / slower | 1 / 1 | 2 / 2 | 9 / 2 | 9 / 1 | 9 / 1 | 10 / 1 |
| q100 over c23 | 1.07 [0.95, 1.25] | 1.02 [0.94, 1.30] | 1.32 [0.92, 1.50] | 1.19 [0.89, 1.69] | 1.18 [0.96, 1.94] | 1.18 [0.88, 2.00] |
| over 2 times quicker / slower | 1 / 2 | 0 / 4 | 1 / 4 | 1 / 6 | 1 / 9 | 3 / 9 |
| q30 over uc | 0.57 [0.46, 0.66] | 0.67 [0.59, 0.79] | 0.81 [0.67, 0.93] | 0.88 [0.67, 1.10] | 0.95 [0.73, 1.12] | 0.94 [0.77, 1.19] |
| over 2 times quicker / slower | 11 / 0 | 6 / 1 | 0 / 0 | 2 / 1 | 1 / 1 | 1 / 1 |
| q300 over uc | 0.57 [0.46, 0.66] | 0.61 [0.56, 0.67] | 0.62 [0.57, 0.70] | 0.65 [0.51, 0.85] | 0.63 [0.55, 0.84] | 0.70 [0.54, 0.87] |
| over 2 times quicker / slower | 11 / 0 | 6 / 1 | 2 / 2 | 8 / 2 | 8 / 2 | 7 / 3 |
| half over uc | 0.60 [0.53, 0.67] | 0.70 [0.62, 0.78] | 0.82 [0.70, 1.05] | 0.92 [0.86, 1.35] | 0.99 [0.84, 1.48] | 1.04 [0.91, 1.51] |
| over 2 times quicker / slower | 3 / 0 | 3 / 1 | 3 / 7 | 4 / 7 | 4 / 7 | 4 / 8 |
| c23 over uc | 0.50 [0.46, 0.58] | 0.59 [0.52, 0.63] | 0.60 [0.47, 0.67] | 0.59 [0.43, 0.72] | 0.59 [0.41, 0.75] | 0.63 [0.48, 0.76] |
| over 2 times quicker / slower | 14 / 0 | 8 / 0 | 12 / 1 | 11 / 1 | 13 / 1 | 11 / 1 |

**The main line's sums on `tables`, no verdict of its own.** To 1e-3 over half prediction 0.884 [0.806, 1.000], to 1e-6 over UC 0.655 [0.514, 0.943], not at 1e-10 0 against UC's 0 of 30: YES (parts that hold: (True, True, True), that say no: (False, False, False))

## published: 20 games

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes | 28 | 65 | 94 | 178 | 244 | 280 |
| uc: all games together | 617 | 1297 | 2273 | 6560 | 19216 | 20716 |
| uc: never there | 0 | 0 | 0 | 0 | 1 | 1 |
| q30: median passes | 14 | 38 | 80 | 170 | 201 | 255 |
| q30: all games together | 362 | 880 | 2087 | 6461 | 8511 | 10096 |
| q30: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q100: median passes | 14 | 42 | 74 | 143 | 187 | 244 |
| q100: all games together | 343 | 778 | 1809 | 4654 | 9804 | 11251 |
| q100: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q300: median passes | 14 | 42 | 74 | 180 | 242 | 362 |
| q300: all games together | 343 | 778 | 1886 | 5144 | 15885 | 17203 |
| q300: never there | 0 | 0 | 0 | 0 | 1 | 1 |
| half: median passes | 12 | 45 | 60 | 166 | 200 | 251 |
| half: all games together | 348 | 840 | 2726 | 10167 | 35800 | 38337 |
| half: never there | 0 | 0 | 0 | 0 | 3 | 3 |
| c23: median passes | 12 | 36 | 52 | 83 | 106 | 139 |
| c23: all games together | 323 | 783 | 1652 | 9235 | 30733 | 32858 |
| c23: never there | 0 | 0 | 0 | 0 | 1 | 2 |
| q100 over uc | 0.58 [0.47, 0.60] | 0.55 [0.50, 0.67] | 0.73 [0.63, 0.81] | 0.95 [0.70, 1.15] | 0.87 [0.63, 1.08] | 0.90 [0.65, 1.10] |
| over 2 times quicker / slower | 7 / 0 | 5 / 0 | 2 / 0 | 2 / 2 | 3 / 0 | 3 / 0 |
| q100 over q30 | 1.00 [1.00, 1.00] | 1.00 [0.80, 1.00] | 0.92 [0.73, 1.00] | 0.91 [0.74, 1.21] | 0.97 [0.87, 1.21] | 0.96 [0.82, 1.18] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 0 / 1 | 1 / 0 | 0 / 1 | 0 / 1 |
| q100 over q300 | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.65, 1.16] | 0.95 [0.47, 1.03] | 0.87 [0.57, 1.00] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 1 | 6 / 0 | 3 / 0 |
| q100 over half | 1.00 [1.00, 1.11] | 1.00 [0.96, 1.13] | 0.98 [0.80, 1.35] | 1.00 [0.80, 1.88] | 0.92 [0.43, 1.58] | 0.98 [0.46, 1.41] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 2 / 2 | 4 / 5 | 6 / 4 | 6 / 4 |
| q100 over c23 | 1.11 [1.00, 1.22] | 1.26 [0.89, 1.42] | 1.18 [1.05, 1.56] | 1.48 [1.13, 2.00] | 1.61 [1.00, 2.60] | 1.62 [0.95, 2.36] |
| over 2 times quicker / slower | 0 / 0 | 1 / 0 | 0 / 4 | 1 / 5 | 3 / 7 | 4 / 8 |
| q30 over uc | 0.59 [0.47, 0.64] | 0.59 [0.50, 0.67] | 0.83 [0.72, 0.98] | 0.82 [0.74, 1.04] | 0.86 [0.78, 1.05] | 0.91 [0.80, 1.02] |
| over 2 times quicker / slower | 7 / 0 | 4 / 0 | 1 / 0 | 1 / 2 | 3 / 0 | 2 / 0 |
| q300 over uc | 0.58 [0.47, 0.60] | 0.55 [0.50, 0.67] | 0.71 [0.63, 0.86] | 0.92 [0.71, 1.46] | 0.95 [0.65, 1.33] | 1.03 [0.59, 1.39] |
| over 2 times quicker / slower | 7 / 0 | 5 / 0 | 2 / 1 | 2 / 5 | 3 / 3 | 3 / 3 |
| half over uc | 0.53 [0.44, 0.59] | 0.62 [0.50, 0.71] | 0.67 [0.50, 0.80] | 0.83 [0.50, 1.60] | 0.83 [0.52, 1.27] | 0.91 [0.53, 1.44] |
| over 2 times quicker / slower | 8 / 0 | 5 / 0 | 4 / 2 | 5 / 3 | 4 / 4 | 3 / 4 |
| c23 over uc | 0.50 [0.43, 0.54] | 0.51 [0.39, 0.64] | 0.60 [0.43, 0.67] | 0.62 [0.36, 0.84] | 0.57 [0.36, 0.90] | 0.53 [0.38, 1.00] |
| over 2 times quicker / slower | 10 / 0 | 6 / 0 | 7 / 0 | 6 / 2 | 8 / 2 | 8 / 2 |

**The main line's sums on `published`, no verdict of its own.** To 1e-3 over half prediction 1.000 [0.957, 1.133], to 1e-6 over UC 0.949 [0.695, 1.154], not at 1e-10 0 against UC's 1 of 20: UNDECIDED (parts that hold: (False, False, True), that say no: (False, False, False))

## large: 12 games

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes | 30 | 78 | 272 | 1005 | 1820 | 2334 |
| uc: all games together | 333 | 988 | 3123 | 16762 | 42626 | 50201 |
| uc: never there | 0 | 0 | 0 | 0 | 2 | 3 |
| q100: median passes | 13 | 41 | 194 | 746 | 1724 | 2178 |
| q100: all games together | 148 | 562 | 2459 | 15349 | 41455 | 49002 |
| q100: never there | 0 | 0 | 0 | 0 | 2 | 3 |
| half: median passes | 12 | 46 | 238 | 2259 | 7396 | 9512 |
| half: all games together | 153 | 595 | 2865 | 34824 | 72522 | 78291 |
| half: never there | 0 | 0 | 0 | 2 | 7 | 7 |
| c23: median passes | 12 | 48 | 136 | 969 | 1466 | 1830 |
| c23: all games together | 143 | 587 | 2157 | 15198 | 36119 | 39655 |
| c23: never there | 0 | 0 | 0 | 0 | 2 | 2 |
| q100 over uc | 0.44 [0.41, 0.54] | 0.53 [0.43, 0.63] | 0.75 [0.56, 0.93] | 0.91 [0.74, 1.00] | 0.98 [0.82, 1.05] | 0.98 [0.79, 1.10] |
| over 2 times quicker / slower | 7 / 0 | 6 / 0 | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| q100 over half | 0.98 [0.86, 1.12] | 0.85 [0.81, 1.20] | 0.81 [0.65, 1.05] | 0.43 [0.24, 0.87] | 0.59 [0.19, 1.00] | 0.80 [0.18, 1.00] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 0 / 1 | 8 / 0 | 5 / 0 | 5 / 0 |
| q100 over c23 | 1.00 [0.93, 1.15] | 0.98 [0.78, 1.17] | 1.00 [0.93, 1.27] | 0.93 [0.75, 1.44] | 1.02 [0.87, 1.83] | 1.10 [0.97, 1.79] |
| over 2 times quicker / slower | 0 / 0 | 0 / 0 | 0 / 1 | 1 / 0 | 0 / 1 | 0 / 0 |
| half over uc | 0.47 [0.40, 0.52] | 0.56 [0.47, 0.71] | 0.77 [0.61, 1.21] | 2.11 [1.36, 3.72] | 1.78 [1.00, 4.79] | 1.33 [1.00, 5.01] |
| over 2 times quicker / slower | 7 / 0 | 4 / 0 | 2 / 0 | 1 / 6 | 1 / 5 | 1 / 4 |
| c23 over uc | 0.45 [0.38, 0.54] | 0.54 [0.50, 0.62] | 0.67 [0.52, 0.79] | 0.89 [0.75, 1.21] | 0.80 [0.52, 1.00] | 0.78 [0.53, 1.00] |
| over 2 times quicker / slower | 7 / 0 | 2 / 0 | 2 / 0 | 1 / 0 | 2 / 0 | 2 / 0 |

**The main line's sums on `large`, no verdict of its own.** To 1e-3 over half prediction 0.849 [0.808, 1.205], to 1e-6 over UC 0.910 [0.736, 1.000], not at 1e-10 3 against UC's 3 of 12: UNDECIDED (parts that hold: (False, True, True), that say no: (False, False, False))

## Seconds, one thread, 12 larger trees

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: seconds of all trees together | 0.31 | 0.74 | 1.86 | 5.83 | 12.48 | 15.18 |
| uc: median seconds | 0.005 | 0.018 | 0.053 | 0.266 | 0.434 | 0.554 |
| q100: seconds of all trees together | 0.13 | 0.36 | 1.31 | 5.54 | 13.17 | 15.61 |
| q100: median seconds | 0.003 | 0.010 | 0.046 | 0.161 | 0.412 | 0.538 |
| half: seconds of all trees together | 0.12 | 0.42 | 1.39 | 10.94 | 20.30 | 21.60 |
| half: median seconds | 0.002 | 0.010 | 0.055 | 0.425 | 0.840 | 0.882 |
| c23: seconds of all trees together | 0.11 | 0.39 | 1.16 | 4.93 | 8.39 | 10.06 |
| c23: median seconds | 0.002 | 0.011 | 0.037 | 0.200 | 0.329 | 0.407 |
| q100 over uc, seconds | 0.44 [0.42, 0.55] | 0.53 [0.45, 0.65] | 0.79 [0.57, 0.95] | 0.92 [0.74, 1.03] | 0.99 [0.83, 1.09] | 0.98 [0.81, 1.13] |
| q100 over half, seconds | 1.04 [0.87, 1.07] | 0.84 [0.81, 1.23] | 0.80 [0.65, 1.18] | 0.43 [0.25, 0.97] | 0.62 [0.19, 1.02] | 0.88 [0.18, 1.02] |
| q100 over c23, seconds | 1.08 [0.98, 1.31] | 1.00 [0.82, 1.18] | 1.11 [1.01, 1.24] | 1.04 [0.78, 1.40] | 1.12 [0.86, 1.99] | 1.19 [1.02, 1.89] |
a pass of uc over one of half prediction: 1.02 [0.99, 1.04]
a pass of q100 over one of half prediction: 1.03 [0.98, 1.07]
a pass of half over one of half prediction: 1.00 [1.00, 1.00]
a pass of c23 over one of half prediction: 0.97 [0.93, 1.00]
Tree by tree, passes to 1e-3, 1e-6, 1e-10:
- signal:seed=1051019 (55351 nodes, at most 10000 passes): uc 89, 1778, 7426; q100 42, 1643, 9024; half 63, 2423, never; c23 46, 1725, 5029
- signal:seed=1051352 (20251 nodes, at most 10000 passes): uc 111, 1353, 1997; q100 50, 920, 1811; half 60, 2095, never; c23 56, 1062, 1565
- signal:seed=1051070 (20413 nodes, at most 10000 passes): uc 116, 657, 1228; q100 42, 571, 1170; half 52, 1725, 9024; c23 52, 876, 1353
- duel:seed=1051048 (9838 nodes, at most 10000 passes): uc 34, 448, never; q100 12, 370, never; half 14, 2544, never; c23 11, 759, never
- duel:seed=1051022 (8380 nodes, at most 10000 passes): uc 24, 5623, never; q100 14, 4139, never; half 17, never, never; c23 12, 4562, never
- duel:seed=1051384 (7853 nodes, at most 10000 passes): uc 145, 1643, 5280; q100 153, 1491, 3162; half 127, 6112, never; c23 106, 1996, 3245
- leduc+mistake:100:1:1051491 (13231 nodes, at most 10000 passes): uc 75, 2804, never; q100 48, 4139, never; half 48, 4345, never; c23 46, 2095, 5280
- leduc:bets=1-3+reveal:0.1+dup:2:0.5:1051078 (89087 nodes, at most 3500 passes): uc 159, 1353, 2671; q100 69, 1289, 2544; half 93, never, never; c23 89, 1420, 2095
- liars-dice:sides=4:dice=1-1:wild=0+skew:2:1051336 (8177 nodes, at most 10000 passes): uc 66, 266, 471; q100 40, 266, 517; half 31, 1353, 4139; c23 72, 279, 493
- liars-dice:sides=4:dice=1-1:wild=0+noise:0.3:1051023+skew:1:1051445 (8177 nodes, at most 10000 passes): uc 31, 159, 255; q100 19, 174, 292; half 18, 388, 1170; c23 18, 121, 231
- goofspiel:4:info=winners:payoff=points+reveal:0.7+mistake:100:0.5:1051429 (7633 nodes, at most 10000 passes): uc 57, 517, 517; q100 36, 200, 200; half 28, 231, 231; c23 29, 210, 210
- goofspiel:4:order=random+drop:0.25:1051446 (44835 nodes, at most 1500 passes): uc 81, 161, 353; q100 37, 147, 279; half 44, 106, 220; c23 50, 93, 152

## stuck: 23 games

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes | 12 | 33 | 106 | 2804 | 10001 | 10001 |
| uc: all games together | 336 | 1114 | 4256 | 96995 | 220907 | 230023 |
| uc: never there | 0 | 0 | 0 | 3 | 20 | 23 |
| q100: median passes | 6 | 16 | 75 | 2804 | 10001 | 10001 |
| q100: all games together | 158 | 614 | 3235 | 94447 | 219468 | 230023 |
| q100: never there | 0 | 0 | 0 | 4 | 18 | 23 |
| q100 over uc | 0.44 [0.38, 0.50] | 0.52 [0.47, 0.59] | 0.71 [0.56, 0.83] | 1.00 [0.78, 1.15] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| over 2 times quicker / slower | 15 / 0 | 10 / 0 | 5 / 0 | 3 / 1 | 1 / 1 | 0 / 0 |

**STUCK LINE**, to 1e-06: quiet UC over 2 times slower or never in 1, over 2 times quicker in 3: NO WORSE; ratio 1.00 [0.78, 1.15]
beside it, to 1e-08: quiet UC over 2 times slower or never in 1, over 2 times quicker in 1: NO WORSE; ratio 1.00 [1.00, 1.00]
beside it, to 1e-10: quiet UC over 2 times slower or never in 0, over 2 times quicker in 0: NO WORSE; ratio 1.00 [1.00, 1.00]
- signal:seed=4448 (9745, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 75, 6417, never, never; q100 36, 6417, never, never; error at the end uc 6e-07, q100 5e-07
- signal:seed=3066+noise:0.03:8102 (14257, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 82, 759, never, never; q100 29, 280, never, never; error at the end uc 9e-08, q100 9e-08
- signal:seed=1777+skew:2:8787 (3781, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 101, never, never, never; q100 93, never, never, never; error at the end uc 1e-06, q100 1e-06
- signal:seed=7858 (9745, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 121, 2423, 9024, never; q100 52, 2804, 3942, never; error at the end uc 2e-10, q100 2e-10
- signal:seed=3402 (18901, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 116, 1289, 7073, never; q100 60, 1170, 7426, never; error at the end uc 3e-09, q100 3e-09
- duel:seed=1689 (361, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 23, 8595, never, never; q100 12, never, never, never; error at the end uc 5e-07, q100 4e-06
- duel:seed=8977 (5140, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 47, 2804, never, never; q100 22, never, never, never; error at the end uc 3e-07, q100 1e-06
- duel:seed=9347 (11309, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 13, 1725, 4790, never; q100 7, 1725, 9948, never; error at the end uc 2e-09, q100 9e-09
- duel:seed=3447 (11053, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 22, 1115, never, never; q100 13, 657, 8186, never; error at the end uc 5e-08, q100 8e-09
- duel:seed=5530 (25444, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 139, 2544, never, never; q100 93, 2544, 9948, never; error at the end uc 4e-08, q100 8e-09
- duel:seed=6204 (9325, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 41, 4139, never, never; q100 25, 5821, never, never; error at the end uc 1e-07, q100 1e-07
- duel:seed=7969 (4373, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 25, 6112, never, never; q100 18, 6737, never, never; error at the end uc 6e-07, q100 8e-07
- duel:seed=8831 (9838, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 27, never, never, never; q100 16, 2671, never, never; error at the end uc 1e-06, q100 1e-07
- duel:seed=2768 (172, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 33, 542, never, never; q100 10, 626, never, never; error at the end uc 2e-07, q100 1e-07
- duel:seed=1128 (813, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 35, 9948, never, never; q100 25, 7073, never, never; error at the end uc 4e-07, q100 1e-07
- duel:seed=6572+drop:0.5:8468 (49221, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 13, 597, never, never; q100 6, 759, never, never; error at the end uc 1e-07, q100 1e-07
- duel:seed=5910 (8380, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 39, 4790, never, never; q100 15, 4345, never, never; error at the end uc 1e-07, q100 2e-07
- duel:seed=5787+mistake:100:0.5:6256 (9529, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 3, never, never, never; q100 1, never, never, never; error at the end uc 2e-06, q100 2e-06
- duel:seed=1505 (361, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 16, 835, never, never; q100 9, 175, never, never; error at the end uc 6e-08, q100 6e-08
- duel:seed=1346 (8380, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 22, 5821, never, never; q100 13, 4562, never, never; error at the end uc 3e-07, q100 3e-07
- duel:seed=5067 (361, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 33, 1565, never, never; q100 16, 1170, never, never; error at the end uc 6e-07, q100 6e-07
- duel:seed=3105 (361, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 16, 410, never, never; q100 9, 562, never, never; error at the end uc 2e-08, q100 2e-08
- leduc:cap=1+mistake:15:1:1876 (5071, at most 10000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 72, 4562, never, never; q100 34, 4345, never, never; error at the end uc 6e-07, q100 3e-07

## old: 1 games

| | 1e-02 | 1e-03 | 1e-04 | 1e-06 | 1e-08 | 1e-10 |
|---|---|---|---|---|---|---|
| uc: median passes | 54 | 152 | 166 | 166 | 174 | 210 |
| uc: all games together | 54 | 152 | 166 | 166 | 174 | 210 |
| uc: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q100: median passes | 31 | 69 | 97 | 102 | 153 | 210 |
| q100: all games together | 31 | 69 | 97 | 102 | 153 | 210 |
| q100: never there | 0 | 0 | 0 | 0 | 0 | 0 |
| q100 over uc | 0.57 [0.00, inf] | 0.45 [0.00, inf] | 0.58 [0.00, inf] | 0.61 [0.00, inf] | 0.88 [0.00, inf] | 1.00 [0.00, inf] |
| over 2 times quicker / slower | 0 / 0 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
- goofspiel:5:order=fixed (74157, at most 2000): to 1e-3, 1e-6, 1e-8, 1e-10 uc 152, 166, 174, 210; q100 69, 102, 153, 210; error at the end uc 8e-14, q100 5e-14
