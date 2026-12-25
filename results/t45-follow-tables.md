# Topic 45, follow-ups F2 and F4, tables

Written by `experiments/t45_follow.py tables`; how each number is made is described there.

## F2: is speed enough for the lag? `own` over a table with its step

| Ratio | Value | 90% band, games and seeds | Standard error of ln over seeds alone | Games above 1 | Pairs above 1 | Without the most extreme game | Median over seeds | Verdict by rule |
|---|---|---|---|---|---|---|---|---|
| own / matched table | **0.906** | 0.82 to 1.00 | 0.034 | 2 of 6 | 17 of 48 | 0.873 (35482) | 0.905 | **speed is enough** |

The whole band is below 1: **no**. Seen before the run, read off part 1's two tables: 0.72, by game 0.59 to 0.85 (worked out again here: 0.720, by game 0.59 to 0.85).

| Game | Rate | Rates tried | own's step, 11 to 18 | table's | table / own | own's step, 1 to 8 | table's | table / own | own / matched, level | Pairs above 1 | Seen before |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 40228 | 0.00803 | 2 | 0.0106 | 0.0106 | 0.999 | 0.0107 | 0.0106 | 0.992 | 0.778 | 1 of 8 | 0.79 |
| 84636 | 0.0138 | 3 | 0.0243 | 0.0252 | 1.040 | 0.0253 | 0.0252 | 0.995 | 0.905 | 2 of 8 | 0.62 |
| 35482 | 0.0129 | 3 | 0.0236 | 0.0252 | 1.068 | 0.0246 | 0.0247 | 1.007 | 1.091 | 6 of 8 | 0.85 |
| 92571 | 0.0132 | 3 | 0.0257 | 0.0270 | 1.050 | 0.0251 | 0.0268 | 1.067 | 0.761 | 1 of 8 | 0.59 |
| 62889 | 0.0155 | 3 | 0.0261 | 0.0276 | 1.056 | 0.0266 | 0.0274 | 1.030 | 0.919 | 3 of 8 | 0.67 |
| 23030 | 0.0153 | 3 | 0.0178 | 0.0183 | 1.029 | 0.0175 | 0.0184 | 1.050 | 1.027 | 4 of 8 | 0.85 |

Steps on seeds 1 to 8, table over own, all games: 1.023. Rates within 5% on seeds 11 to 18: 3 of 6.

Runs with a reading that is nan or not positive: 0. Seconds a run: {'own': 8.8, 'table': 5.8}.

## F4: does the exact update jump?

Rule A: from pass 300 on, a level above 3 times the median of the readings in the 50 passes before (7 to 8 readings for the learner, 50 for the exact update). Rule B: a copying period's mean level more than twice that of the period before. Merged as described in `t45_follow.py`.

| What | Runs | A: runs with a jump | A: jumps | A: on games | B: runs with a jump | B: jumps, merged | B: unmerged | B: on games |
|---|---|---|---|---|---|---|---|---|
| exact update, every pass | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| exact update, the learner's passes | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| net | 72 | 4 | 5 | 3 (25286, 45055, 85726) | 12 | 12 | 14 | 6 (25286, 29985, 30423, 35546, 45055, 85726) |
| netmean | 72 | 4 | 4 | 3 (25286, 45055, 85726) | 13 | 13 | 16 | 5 (25286, 30423, 35546, 45055, 85726) |
| netw50 | 72 | 5 | 5 | 3 (25286, 45055, 85726) | 11 | 11 | 15 | 5 (25286, 30423, 35546, 45055, 85726) |

Levels at the passes stored in part 1 (`t45/exact`): 2718 of 2718 the same in all printed digits.

### The exact update's largest rise by game, from pass 300 on

| Game | A: level over the median | at pass | which pass of its copying period | B: period over the one before | Periods |
|---|---|---|---|---|---|
| 68366 | 1.00 | 1000 | 100 | 0.88 | 801 to 900 against 901 to 1000 |
| 65691 | 1.12 | 418 | 18 | 1.01 | 301 to 400 against 401 to 500 |
| 34013 | 1.42 | 316 | 16 | 1.12 | 201 to 300 against 301 to 400 |
| 92021 | 1.36 | 312 | 12 | 1.16 | 201 to 300 against 301 to 400 |
| 66549 | 1.12 | 821 | 21 | 1.08 | 701 to 800 against 801 to 900 |
| 35081 | 1.11 | 411 | 11 | 1.02 | 501 to 600 against 601 to 700 |
| 85726 | 1.35 | 617 | 17 | 1.28 | 501 to 600 against 601 to 700 |
| 45055 | 1.12 | 515 | 15 | 1.02 | 401 to 500 against 501 to 600 |
| 25284 | 1.33 | 414 | 14 | 1.15 | 301 to 400 against 401 to 500 |
| 39499 | 1.16 | 520 | 20 | 1.11 | 401 to 500 against 501 to 600 |
| 25286 | 1.04 | 417 | 17 | 0.98 | 301 to 400 against 401 to 500 |
| 35546 | 1.11 | 411 | 11 | 1.02 | 301 to 400 against 401 to 500 |
| 60568 | 1.22 | 516 | 16 | 1.14 | 401 to 500 against 501 to 600 |
| 39293 | 1.69 | 421 | 21 | 1.55 | 301 to 400 against 401 to 500 |
| 13655 | 1.48 | 721 | 21 | 1.33 | 601 to 700 against 701 to 800 |
| 87111 | 1.59 | 815 | 15 | 1.51 | 701 to 800 against 801 to 900 |
| 30423 | 1.72 | 525 | 25 | 1.70 | 401 to 500 against 501 to 600 |
| 29985 | 1.38 | 714 | 14 | 1.31 | 601 to 700 against 701 to 800 |

### The jumps, by name

| Rule | Variant | Game | Seed | Passes | Passes or periods over the line | Largest factor | Which pass of its copying period |
|---|---|---|---|---|---|---|---|
| A | net | 25286 | 1 | 413 to 427 | 3 | 4.21 at 427 | 27 |
| A | net | 25286 | 4 | 511 to 532 | 4 | 4.46 at 525 | 25 |
| A | net | 45055 | 2 | 406 to 420 | 3 | 3.88 at 413 | 13 |
| A | net | 85726 | 1 | 518 to 525 | 2 | 3.16 at 525 | 25 |
| A | net | 85726 | 1 | 609 to 623 | 3 | 3.29 at 609 | 9 |
| B | net | 25286 | 1 | after 400 | 1 | 3.33 |  |
| B | net | 25286 | 4 | after 500 | 1 | 2.95 |  |
| B | net | 29985 | 4 | after 600 | 1 | 2.11 |  |
| B | net | 30423 | 2 | after 500 | 1 | 2.01 |  |
| B | net | 35546 | 3 | after 500 | 1 | 2.08 |  |
| B | net | 35546 | 4 | after 500 | 1 | 2.28 |  |
| B | net | 45055 | 1 | after 400 | 1 | 2.59 |  |
| B | net | 45055 | 2 | after 400 | 1 | 3.87 |  |
| B | net | 45055 | 3 | after 400 | 1 | 2.95 |  |
| B | net | 45055 | 4 | after 400 | 1 | 2.31 |  |
| B | net | 85726 | 1 | after 500 | 2 | 3.32 |  |
| B | net | 85726 | 4 | after 600 | 2 | 2.62 |  |
| A | netmean | 25286 | 1 | 420 to 427 | 2 | 3.56 at 420 | 20 |
| A | netmean | 45055 | 2 | 413 to 427 | 3 | 3.83 at 413 | 13 |
| A | netmean | 85726 | 1 | 504 to 532 | 5 | 5.47 at 525 | 25 |
| A | netmean | 85726 | 4 | 707 to 721 | 3 | 3.37 at 721 | 21 |
| B | netmean | 25286 | 1 | after 400 | 1 | 2.11 |  |
| B | netmean | 25286 | 4 | after 500 | 1 | 2.37 |  |
| B | netmean | 30423 | 1 | after 500 | 1 | 2.07 |  |
| B | netmean | 30423 | 2 | after 500 | 1 | 2.03 |  |
| B | netmean | 35546 | 2 | after 600 | 1 | 2.41 |  |
| B | netmean | 35546 | 3 | after 500 | 1 | 2.07 |  |
| B | netmean | 45055 | 1 | after 400 | 1 | 2.46 |  |
| B | netmean | 45055 | 2 | after 400 | 1 | 3.41 |  |
| B | netmean | 45055 | 3 | after 400 | 1 | 3.10 |  |
| B | netmean | 45055 | 4 | after 400 | 1 | 2.12 |  |
| B | netmean | 85726 | 1 | after 500 | 2 | 5.50 |  |
| B | netmean | 85726 | 2 | after 600 | 2 | 2.38 |  |
| B | netmean | 85726 | 4 | after 600 | 2 | 3.11 |  |
| A | netw50 | 25286 | 1 | 427 | 1 | 3.14 at 427 | 27 |
| A | netw50 | 25286 | 4 | 455 | 1 | 3.10 at 455 | 55 |
| A | netw50 | 45055 | 2 | 406 to 420 | 3 | 3.43 at 413 | 13 |
| A | netw50 | 45055 | 3 | 420 | 1 | 3.07 at 420 | 20 |
| A | netw50 | 85726 | 1 | 511 to 532 | 4 | 5.58 at 525 | 25 |
| B | netw50 | 25286 | 1 | after 400 | 1 | 2.81 |  |
| B | netw50 | 25286 | 4 | after 400 | 2 | 2.42 |  |
| B | netw50 | 30423 | 2 | after 500 | 1 | 2.03 |  |
| B | netw50 | 35546 | 4 | after 600 | 1 | 2.02 |  |
| B | netw50 | 45055 | 1 | after 300 | 2 | 2.28 |  |
| B | netw50 | 45055 | 2 | after 400 | 1 | 3.34 |  |
| B | netw50 | 45055 | 3 | after 400 | 1 | 3.25 |  |
| B | netw50 | 45055 | 4 | after 300 | 2 | 2.19 |  |
| B | netw50 | 85726 | 1 | after 500 | 2 | 4.57 |  |
| B | netw50 | 85726 | 2 | after 700 | 1 | 2.19 |  |
| B | netw50 | 85726 | 4 | after 700 | 1 | 3.20 |  |

## Parts made twice

- `signal_seed_23030-table0.0153-1-8`: 1208 lines, the same bit for bit without the seconds.
- `signal_seed_68366`: 1000 lines, the same bit for bit without the seconds.

26.6 core-minutes in all.
