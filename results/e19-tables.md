# E19 tables

Written by `analysis/e19.py`. Reads results/e19-*.csv (or .csv.gz) and the E16-E18 runs it compares against, writes results/e19-tables.md and gzips the raw result files. With the cycle records in results/e19-cycles/ (experiments/e19.py records), it first boils their pace products down to results/e19-shrinks.csv (each shrink the pace made inside the windows, with the run of passes in a row it belongs to), results/e19-shrunk.csv (each infoset UNDO has shrunk since its last restart, as the window shows it) and results/e19-focus.csv (infoset 254 of leduc:bets=2-2 at 10,000 under gainp, UNDO and the waits of 10 and 30, and duel:seed=24's four infosets at 10,000 under the wait of 30). shrinks how the pace shrinks inside the long stretches without restarts, and the infosets it has shrunk: how long their g stays below LO, how far their fit of k swings, and how many passes their sums remember; and the infosets the write-up follows (bets=2-2's 254, duel:24's four) probe UNDO with /pacewait:N and UC with its cap lifted where g is below FREE (/pacecap:100:FREE) on the sensitive games, duel:seed=53, leduc:ranks=9+mistake:10:0.5 and goofspiel:6:order=fixed screen the waits and the free caps on the 192 mixed games at 5,000 iterations, half A and half B sets the waits of 10 and 30 passes and the free caps on the 14 hard games (100,000) and E11's 69 stalled games (50,000) fresh the free cap at 0.001 on the 18 fresh big games at their budgets big the same on E11's six big games at E12's budgets gaps where restarts stop and come back under each rule

## How the pace shrinks inside the stretches without restarts

UNDO's shrinks inside each cycle window (`lab cycle`, gainp and UNDO run to the window's start and recorded for it), split by the run of passes in a row the infoset shrank in. Orders: the sum of log10 of the factors.

| Record | Game | Window | Infosets shrunk | Shrinks | Alone | In runs of 2-9 | In runs of 10+ | Orders alone | Orders in runs of 2-9 | Orders in runs of 10+ |
|---|---|---|---|---|---|---|---|---|---|---|
| bets-1500 | `leduc:bets=2-2` | 1,501-1,600 | 1 | 3 | 1 | 2 | 0 | 0.02 | 0.05 | 0.00 |
| bets-3000 | `leduc:bets=2-2` | 3,001-3,100 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| bets-10000 | `leduc:bets=2-2` | 10,001-10,100 | 3 | 14 | 0 | 14 | 0 | 0.00 | 0.36 | 0.00 |
| d24-3000 | `duel:seed=24` | 3,001-3,100 | 1 | 3 | 1 | 2 | 0 | 0.02 | 0.06 | 0.00 |
| d24-12000 | `duel:seed=24` | 12,001-12,100 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| d24-20000 | `duel:seed=24` | 20,001-20,100 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| d51-3000 | `duel:seed=51` | 3,001-3,100 | 6 | 52 | 17 | 35 | 0 | 0.00 | 0.06 | 0.00 |
| d51-6000 | `duel:seed=51` | 6,001-6,100 | 2 | 47 | 11 | 26 | 10 | 0.00 | 0.00 | 0.00 |
| d51-12000 | `duel:seed=51` | 12,001-12,100 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 | 0.00 |
| d51-16000 | `duel:seed=51` | 16,001-16,100 | 1 | 1 | 1 | 0 | 0 | 0.03 | 0.00 | 0.00 |
| r9m-1000 | `leduc:ranks=9+mistake:10:0.5` | 1,001-1,050 | 16 | 231 | 214 | 17 | 0 | 18.64 | 0.52 | 0.00 |
| r9m-4000 | `leduc:ranks=9+mistake:10:0.5` | 4,001-4,050 | 15 | 244 | 236 | 8 | 0 | 7.75 | 0.16 | 0.00 |
| r9m-7000 | `leduc:ranks=9+mistake:10:0.5` | 7,001-7,050 | 7 | 40 | 36 | 4 | 0 | 0.70 | 0.10 | 0.00 |

The infosets UNDO has shrunk since its last restart, at each window's end: those that shrank inside the window and those that did not (medians over the infosets of each group). Low: the share of the window's passes with g below LO (0.1); streak: the longest run of them; k swing: log10 of the largest k over the smallest; memory: the sum of positive regrets over one pass's regret; moving: infosets whose sigma changes by more than 1e-9 a pass.

| Record | Shrank in the window | Infosets | Moving | Orders shrunk | Low | Longest streak | g | k swing | Memory | Movement a pass |
|---|---|---|---|---|---|---|---|---|---|---|
| bets-1500 | yes | 1 | 1 | 0.06 | 0.03 | 2 | 0.34 | 1.04 | 3.29e+04 | 4.5e-05 |
| bets-1500 | no | 37 | 25 | 0.00 | 0.00 | 0 | 0.56 | 0.88 | 11.5 | 7.3e-05 |
| bets-3000 | no | 39 | 27 | 0.00 | 0.00 | 0 | 0.57 | 0.81 | 23.2 | 8.4e-06 |
| bets-10000 | yes | 3 | 3 | 0.36 | 0.04 | 4 | 0.38 | 1.38 | 808 | 0.00037 |
| bets-10000 | no | 39 | 27 | 0.00 | 0.00 | 0 | 0.51 | 0.86 | 10.7 | 0.00014 |
| d24-3000 | yes | 1 | 1 | 0.08 | 0.03 | 2 | 0.39 | 0.93 | 8.33 | 0.00046 |
| d24-3000 | no | 3 | 3 | 0.00 | 0.00 | 0 | 2.4 | 0.35 | 3.59 | 0.00023 |
| d51-3000 | yes | 6 | 6 | 0.06 | 0.15 | 10 | 0.2 | 1.26 | 1 | 2.5e-05 |
| d51-3000 | no | 73 | 34 | 0.00 | 0.00 | 0 | 0.1 | 0.00 | 1.6 | 7.9e-17 |
| d51-6000 | yes | 2 | 2 | 0.00 | 0.55 | 54 | 0.086 | 1.37 | 1 | 2.5e-05 |
| d51-6000 | no | 79 | 40 | 0.00 | 0.00 | 0 | 0.21 | 0.48 | 1.39 | 1.5e-08 |
| d51-12000 | no | 83 | 44 | 0.00 | 0.00 | 0 | 0.17 | 0.57 | 1.33 | 3.6e-08 |
| d51-16000 | yes | 1 | 1 | 0.03 | 0.01 | 1 | 0.42 | 1.07 | 4.47 | 4.3e-08 |
| d51-16000 | no | 86 | 45 | 0.00 | 0.00 | 0 | 0.43 | 0.47 | 1.34 | 2e-09 |
| r9m-1000 | yes | 16 | 16 | 19.15 | 1.00 | 50 | 1.4e-05 | 2.24 | 0.848 | 0.26 |
| r9m-1000 | no | 124 | 51 | 0.00 | 0.00 | 0 | 0.75 | 0.00 | 9.42 | 1.6e-17 |
| r9m-4000 | yes | 15 | 15 | 7.90 | 1.00 | 50 | 4e-09 | 2.24 | 0.9 | 0.24 |
| r9m-4000 | no | 144 | 66 | 0.00 | 0.00 | 0 | 1.2 | 0.00 | 8.21 | 5.8e-17 |
| r9m-7000 | yes | 7 | 7 | 0.79 | 0.10 | 1 | 0.15 | 1.01 | 5.71e+03 | 0.00012 |
| r9m-7000 | no | 217 | 79 | 0.00 | 0.00 | 0 | 0.55 | 0.00 | 7.49 | 0 |

The infosets followed in the write-up, over each window: sigma of the first action (least, most, autocorrelation period), k's range, g's median and range, the prediction scale's median, the sum S of positive regrets and the memory (medians), the movement a pass and the pace product at the window's end.

| Record | Rule | Infoset | Sigma | Period | k | g | Scale | S | Memory | Movement | Product |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bets-10000 | pace undone (UNDO) | 254 | 0.2708 to 0.2950 | 19 | 0.000723 to 0.0173 | 0.226 (0.1 to 1.54) | 1 | 0.0112 | 808 | 0.0015 | 1.27e-06 |
| bets-10000 | gainp | 254 | 0.1346 to 0.1346 |  | 0.00419 to 0.00419 | 0.0413 (0.0413 to 0.0413) | 1 | 0.101 | 6.82e+14 | 5e-15 |  |
| bets-wait-10000 | UNDO, waiting 10 passes | 254 | 0.2836 to 0.3112 | 23 | 0.000528 to 0.0235 | 0.237 (0.0599 to 4.51) | 1 | 0.00526 | 1.05e+03 | 0.0013 | 5.38e-06 |
| bets-wait-10000 | UNDO, waiting 30 passes | 254 | 0.1346 to 0.1346 |  | 0.0363 to 0.0363 | 0.354 (0.354 to 0.354) | 1 | 0.102 | 4.97e+14 | 9.8e-15 | 1 |
| d24-wait-10000 | UNDO, waiting 30 passes | 0 | 0.0000 to 0.0000 |  | 0.334 to 2.07 | 2.38 (1.73 to 10.7) | 0 | 0.193 | 18.2 | 0.00053 | 0.0079 |
| d24-wait-10000 | UNDO, waiting 30 passes | 1 | 0.0002 to 0.0217 | 68 | 0.0371 to 0.578 | 2.84 (1.5 to 23.9) | 0 | 0.0243 | 1.75 | 0.0026 | 1.8e-07 |
| d24-wait-10000 | UNDO, waiting 30 passes | 2 | 0.6093 to 0.6297 | 68 | 0.0272 to 0.0796 | 2.3 (1.51 to 4.45) | 0 | 0.0179 | 1.31 | 0.0019 | 1.33e-09 |
| d24-wait-10000 | UNDO, waiting 30 passes | 3 | 0.0000 to 0.0000 |  | 0.341 to 2.4 | 3.45 (2.31 to 16.2) | 0 | 0.148 | 13.9 | 0.0011 | 0.0524 |
| d24-wait-10000 | gainp | 0 | 0.0000 to 0.0000 |  | 4.81e+04 to 4.81e+04 | 5.67e+05 (5.67e+05 to 5.67e+05) | 0 | 0.0848 | 8.04 | 1.3e-14 |  |
| d24-wait-10000 | gainp | 1 | 0.0138 to 0.0138 |  | 1.76e+05 to 1.76e+05 | 2.66e+06 (2.66e+06 to 2.66e+06) | 0 | 0.0663 | 4.78 | 2.8e-14 |  |
| d24-wait-10000 | gainp | 2 | 0.6164 to 0.6164 |  | 9.05e+04 to 9.05e+04 | 1.01e+06 (1.01e+06 to 1.01e+06) | 0 | 0.0896 | 6.58 | 1.2e-14 |  |
| d24-wait-10000 | gainp | 3 | 0.0000 to 0.0000 |  | 5.77e+04 to 5.77e+04 | 9.16e+05 (9.16e+05 to 9.16e+05) | 0 | 0.063 | 5.96 | 2.6e-14 |  |

## The waits and the free caps on the sensitive games, duel:53 and two big games

| Game | Budget | gainp | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UNDO, held (F 1) | UNDO, waiting 3 passes | UNDO, waiting 10 passes | UNDO, waiting 30 passes | UC, free below 0.001 | UC, free below 0.01 |
|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | 50,000 | -14.54 | -4.96 | -14.85 | -14.88 | -5.10 | -5.18 | -15.00 | -14.85 | -14.85 |
| `duel:seed=24` | 50,000 | -15.00 | -12.38 | -15.00 | -15.00 | -14.74 | -6.63 | -6.99 | -15.00 | -15.00 |
| `signal:seed=554+mistake:30:1:257` | 50,000 | -14.06 | -8.60 | -8.60 | -6.90 | -9.97 | -13.41 | -13.35 | -8.60 | -8.60 |
| `duel:seed=51` | 50,000 | -6.63 | -14.93 | -14.93 | -6.73 | -15.00 | -14.75 | -15.00 | -14.93 | -14.93 |
| `duel:seed=27` | 50,000 | -7.07 | -8.19 | -8.49 | -7.55 | -11.54 | -7.92 | -8.42 | -8.49 | -8.49 |
| `signal:seed=9` | 50,000 | -6.32 | -6.41 | -6.64 | -6.33 | -5.44 | -6.22 | -6.06 | -6.64 | -6.64 |
| `leduc+noise:0.1:953+skew:2:122` | 50,000 | -5.96 | -6.20 | -6.20 | -6.10 | -6.11 | -6.00 | -6.21 | -6.20 | -6.20 |
| `duel:seed=53` | 50,000 | -7.24 | -7.66 | -7.66 | -7.24 | -7.48 | -7.24 | -7.24 | -7.66 | -7.66 |
| `leduc:ranks=9+mistake:10:0.5` | 50,000 | -6.91 | -14.16 | -8.92 | -7.42 | -14.35 | -12.20 | -14.44 | -10.86 | -8.32 |
| `goofspiel:6:order=fixed` | 5,000 | nan | -15.00 | -8.52 | -15.00 | -14.70 | -15.00 | -15.00 | -14.90 | -14.44 |

## Where restarts stop and come back

Every restart (to the average or the extrapolated point), and the longest stretch without one, ending at the restart that closed it.

| Game | Rule | Budget | log10 NashConv at the end | Restarts | Last restart | Longest gap | Restarts at |
|---|---|---|---|---|---|---|---|
| `duel:seed=51` | UC, free below 0.001 | 50,000 | -14.93 | 8 | 20,024 | 18,207 (to 19,999) | 6, 9, 18, 27, 1,792, 19,999, 20,005, 20,024 |
| `duel:seed=51` | UC, free below 0.01 | 50,000 | -14.93 | 8 | 20,024 | 18,207 (to 19,999) | 6, 9, 18, 27, 1,792, 19,999, 20,005, 20,024 |
| `duel:seed=51` | UNDO, waiting 10 passes | 50,000 | -14.75 | 10 | 28,574 | 27,310 (to 28,557) | 6, 9, 18, 27, 760, 1,234, 1,247, 28,557, 28,561, 28,574 |
| `duel:seed=51` | UNDO, waiting 3 passes | 50,000 | -15.00 | 9 | 28,796 | 27,310 (to 28,796) | 6, 9, 18, 27, 760, 1,471, 1,477, 1,486, 28,796 |
| `duel:seed=51` | UNDO, waiting 30 passes | 50,000 | -15.00 | 6 | 42,555 | 42,031 (to 42,555) | 6, 9, 18, 27, 524, 42,555 |
| `duel:seed=51` | gainp | 50,000 | -6.63 | 4 | 27 | 9 (to 18) | 6, 9, 18, 27 |
| `duel:seed=51` | pace undone (UNDO) | 50,000 | -14.93 | 8 | 20,024 | 18,207 (to 19,999) | 6, 9, 18, 27, 1,792, 19,999, 20,005, 20,024 |
| `duel:seed=24` | UC, free below 0.001 | 50,000 | -15.00 | 21 | 18,330 | 8,092 (to 18,330) | 4, 11, 21, 162, 1,228, 1,939, 2,413, 2,419, 2,438, 2,457, 2,668, 3,379, 3,473, 5,871, 5,965, 6,176, 6,387, 6,500, 6,641, 10,238, 18,330 |
| `duel:seed=24` | UC, free below 0.01 | 50,000 | -15.00 | 21 | 18,330 | 8,092 (to 18,330) | 4, 11, 21, 162, 1,228, 1,939, 2,413, 2,419, 2,438, 2,457, 2,668, 3,379, 3,473, 5,871, 5,965, 6,176, 6,387, 6,500, 6,641, 10,238, 18,330 |
| `duel:seed=24` | UNDO, waiting 10 passes | 50,000 | -6.63 | 9 | 20,336 | 18,207 (to 19,968) | 4, 11, 21, 162, 1,761, 19,968, 20,062, 20,125, 20,336 |
| `duel:seed=24` | UNDO, waiting 3 passes | 50,000 | -14.74 | 19 | 28,077 | 14,536 (to 28,077) | 4, 11, 21, 232, 1,298, 4,895, 5,211, 5,922, 8,320, 8,362, 10,760, 10,901, 10,995, 11,311, 11,374, 11,468, 11,942, 13,541, 28,077 |
| `duel:seed=24` | UNDO, waiting 30 passes | 50,000 | -6.99 | 9 | 43,512 | 27,310 (to 43,207) | 4, 11, 21, 162, 3,759, 15,897, 43,207, 43,418, 43,512 |
| `duel:seed=24` | gainp | 50,000 | -15.00 | 17 | 5,016 | 1,540 (to 1,561) | 4, 11, 21, 1,561, 1,877, 2,588, 3,062, 3,378, 3,382, 4,093, 4,567, 4,883, 4,946, 4,948, 5,011, 5,014, 5,016 |
| `duel:seed=24` | pace undone (UNDO) | 50,000 | -12.38 | 14 | 47,720 | 19,806 (to 47,720) | 4, 11, 21, 162, 1,228, 1,939, 3,538, 4,604, 5,315, 6,026, 9,623, 9,665, 27,914, 47,720 |
| `leduc:bets=2-2` | UC, free below 0.001 | 50,000 | -14.85 | 30 | 14,406 | 5,395 (to 6,342) | 6, 42, 70, 281, 309, 351, 825, 853, 947, 6,342, 9,939, 12,337, 13,048, 13,051, 13,064, 13,205, 13,299, 13,435, 13,576, 13,604, 13,698, 13,761, 13,902, 13,944, 13,972, 14,066, 14,129, 14,171, 14,312, 14,406 |
| `leduc:bets=2-2` | UC, free below 0.01 | 50,000 | -14.85 | 30 | 14,406 | 5,395 (to 6,342) | 6, 42, 70, 281, 309, 351, 825, 853, 947, 6,342, 9,939, 12,337, 13,048, 13,051, 13,064, 13,205, 13,299, 13,435, 13,576, 13,604, 13,698, 13,761, 13,902, 13,944, 13,972, 14,066, 14,129, 14,171, 14,312, 14,406 |
| `leduc:bets=2-2` | UNDO, waiting 10 passes | 50,000 | -5.18 | 9 | 1,010 | 474 (to 790) | 6, 23, 42, 253, 316, 790, 853, 916, 1,010 |
| `leduc:bets=2-2` | UNDO, waiting 3 passes | 50,000 | -5.10 | 10 | 1,029 | 316 (to 390) | 6, 10, 32, 74, 390, 432, 643, 959, 987, 1,029 |
| `leduc:bets=2-2` | UNDO, waiting 30 passes | 50,000 | -15.00 | 29 | 3,246 | 474 (to 849) | 6, 23, 42, 136, 347, 375, 849, 943, 1,037, 1,178, 1,319, 1,460, 1,554, 1,648, 1,676, 1,887, 1,981, 2,122, 2,216, 2,279, 2,467, 2,608, 2,671, 2,765, 2,828, 2,870, 3,011, 3,152, 3,246 |
| `leduc:bets=2-2` | gainp | 50,000 | -14.54 | 26 | 4,705 | 1,599 (to 2,852) | 6, 23, 42, 136, 164, 375, 990, 1,018, 1,112, 1,253, 2,852, 2,946, 3,115, 3,368, 3,509, 3,666, 3,760, 3,788, 3,882, 3,976, 4,070, 4,164, 4,206, 4,522, 4,663, 4,705 |
| `leduc:bets=2-2` | pace undone (UNDO) | 50,000 | -4.96 | 9 | 886 | 474 (to 825) | 6, 42, 70, 281, 309, 351, 825, 844, 886 |
| `duel:seed=53` | UC, free below 0.001 | 50,000 | -7.66 | 3 | 34 | 19 (to 34) | 9, 15, 34 |
| `duel:seed=53` | UC, free below 0.01 | 50,000 | -7.66 | 3 | 34 | 19 (to 34) | 9, 15, 34 |
| `duel:seed=53` | UNDO, waiting 10 passes | 50,000 | -7.24 | 3 | 34 | 19 (to 34) | 9, 15, 34 |
| `duel:seed=53` | UNDO, waiting 3 passes | 50,000 | -7.48 | 3 | 34 | 19 (to 34) | 9, 15, 34 |
| `duel:seed=53` | UNDO, waiting 30 passes | 50,000 | -7.24 | 3 | 34 | 19 (to 34) | 9, 15, 34 |
| `leduc:ranks=9+mistake:10:0.5` | UC, free below 0.001 | 50,000 | -10.86 | 17 | 48,972 | 41,059 (to 45,364) | 4, 10, 36, 55, 196, 238, 280, 2,678, 2,706, 4,305, 45,364, 45,838, 46,049, 46,760, 47,471, 48,498, 48,972 |
| `leduc:ranks=9+mistake:10:0.5` | UC, free below 0.01 | 50,000 | -8.32 | 13 | 7,626 | 5,397 (to 5,677) | 4, 10, 36, 55, 196, 238, 280, 5,677, 5,993, 6,204, 6,678, 7,152, 7,626 |
| `leduc:ranks=9+mistake:10:0.5` | UNDO, waiting 10 passes | 50,000 | -12.20 | 24 | 49,111 | 41,439 (to 44,160) | 4, 10, 23, 65, 84, 126, 220, 361, 1,072, 1,078, 2,677, 2,679, 2,721, 44,160, 44,634, 45,108, 45,582, 46,056, 46,530, 47,241, 47,452, 47,926, 48,637, 49,111 |
| `leduc:ranks=9+mistake:10:0.5` | UNDO, waiting 3 passes | 50,000 | -14.35 | 28 | 36,625 | 27,310 (to 29,975) | 4, 10, 23, 65, 126, 220, 536, 555, 1,029, 2,628, 2,637, 2,665, 29,975, 29,978, 29,991, 30,085, 30,559, 31,033, 31,507, 32,218, 32,692, 33,403, 33,544, 34,255, 34,966, 35,440, 35,914, 36,625 |
| `leduc:ranks=9+mistake:10:0.5` | UNDO, waiting 30 passes | 50,000 | -14.44 | 24 | 14,153 | 5,536 (to 6,384) | 4, 10, 23, 65, 107, 170, 233, 707, 848, 6,384, 7,095, 7,306, 8,017, 8,728, 9,202, 9,413, 10,124, 10,835, 11,309, 11,783, 12,494, 12,968, 13,442, 14,153 |
| `leduc:ranks=9+mistake:10:0.5` | pace undone (UNDO) | 50,000 | -14.16 | 27 | 17,696 | 8,092 (to 8,352) | 4, 10, 36, 55, 149, 155, 218, 260, 8,352, 8,493, 9,559, 9,875, 10,349, 10,823, 10,917, 11,391, 11,865, 12,339, 12,813, 13,524, 13,552, 14,263, 14,357, 15,423, 16,489, 16,630, 17,696 |
| `goofspiel:6:order=fixed` | UC, free below 0.001 | 5,000 | -14.90 | 22 | 3,999 | 2,398 (to 3,851) | 13, 19, 28, 75, 182, 507, 526, 554, 582, 676, 704, 732, 826, 1,300, 1,443, 1,449, 1,453, 3,851, 3,945, 3,973, 3,986, 3,999 |
| `goofspiel:6:order=fixed` | UC, free below 0.01 | 5,000 | -14.44 | 19 | 4,348 | 1,108 (to 3,248) | 13, 19, 28, 75, 182, 662, 675, 816, 844, 863, 872, 1,938, 1,980, 1,999, 2,140, 3,248, 4,314, 4,320, 4,348 |
| `goofspiel:6:order=fixed` | UNDO, waiting 10 passes | 5,000 | -15.00 | 22 | 1,329 | 474 (to 645) | 13, 17, 30, 49, 162, 171, 645, 654, 663, 714, 756, 819, 882, 910, 973, 992, 1,086, 1,095, 1,099, 1,193, 1,235, 1,329 |
| `goofspiel:6:order=fixed` | UNDO, waiting 3 passes | 5,000 | -14.70 | 28 | 1,262 | 474 (to 576) | 13, 19, 28, 47, 89, 102, 576, 580, 586, 595, 614, 633, 661, 689, 717, 736, 778, 820, 848, 890, 909, 972, 991, 1,054, 1,117, 1,136, 1,199, 1,262 |
| `goofspiel:6:order=fixed` | UNDO, waiting 30 passes | 5,000 | -15.00 | 20 | 1,467 | 525 (to 574) | 13, 17, 30, 49, 574, 616, 710, 752, 780, 874, 968, 1,062, 1,203, 1,218, 1,260, 1,305, 1,308, 1,449, 1,458, 1,467 |
| `goofspiel:6:order=fixed` | pace undone (UNDO) | 5,000 | -15.00 | 20 | 1,462 | 474 (to 1,400) | 13, 19, 28, 75, 182, 498, 500, 502, 506, 525, 567, 630, 841, 904, 917, 926, 1,400, 1,406, 1,434, 1,462 |

## The waits and the free caps on the 192 mixed games

**At 5,000 iterations, half A** (the screen)

| Rule | Mean log10 | Against gainp | Against pace undone (UNDO) | Against UC (UNDO, pace capped at 100) | 10x behind gainp | 10x behind pace undone (UNDO) | 10x behind UC (UNDO, pace capped at 100) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gain, 0.3 | -13.74 | 1.13 | 1.94 | 2.02 | 2 | 8 | 8 | 96 | 64 |
| gainp | -13.79 | 1 | 1.71 | 1.79 | 0 | 9 | 9 | 96 | 65 |
| pace undone (UNDO) | -14.02 | 0.584 | 1 | 1.04 | 5 | 0 | 1 | 96 | 69 |
| UC (UNDO, pace capped at 100) | -14.04 | 0.56 | 0.959 | 1 | 5 | 0 | 0 | 96 | 70 |
| UNDO, waiting 3 passes | -14.08 | 0.515 | 0.882 | 0.919 | 2 | 1 | 1 | 96 | 65 |
| UNDO, waiting 10 passes | -14.10 | 0.49 | 0.839 | 0.875 | 1 | 1 | 1 | 96 | 66 |
| UNDO, waiting 30 passes | -14.07 | 0.522 | 0.895 | 0.933 | 2 | 3 | 4 | 96 | 66 |
| UNDO, waiting 100 passes | -13.84 | 0.88 | 1.51 | 1.57 | 3 | 7 | 7 | 96 | 65 |
| UC, free below 0.001 | -14.04 | 0.563 | 0.964 | 1.01 | 5 | 0 | 0 | 96 | 70 |
| UC, free below 0.01 | -14.05 | 0.551 | 0.944 | 0.984 | 5 | 0 | 0 | 96 | 70 |

**Half B**

| Rule | Mean log10 | Against gainp | Against pace undone (UNDO) | Against UC (UNDO, pace capped at 100) | 10x behind gainp | 10x behind pace undone (UNDO) | 10x behind UC (UNDO, pace capped at 100) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gain, 0.3 | -13.23 | 0.859 | 2.21 | 2.92 | 3 | 8 | 9 | 96 | 61 |
| gainp | -13.17 | 1 | 2.57 | 3.4 | 0 | 11 | 11 | 96 | 57 |
| pace undone (UNDO) | -13.58 | 0.389 | 1 | 1.32 | 2 | 0 | 3 | 96 | 61 |
| UC (UNDO, pace capped at 100) | -13.70 | 0.294 | 0.755 | 1 | 2 | 0 | 0 | 96 | 61 |
| UNDO, waiting 3 passes | -13.57 | 0.397 | 1.02 | 1.35 | 3 | 3 | 4 | 96 | 62 |
| UNDO, waiting 10 passes | -13.52 | 0.444 | 1.14 | 1.51 | 3 | 4 | 4 | 96 | 64 |
| UNDO, waiting 30 passes | -13.58 | 0.389 | 1 | 1.33 | 1 | 4 | 4 | 96 | 64 |
| UNDO, waiting 100 passes | -13.18 | 0.957 | 2.46 | 3.26 | 4 | 8 | 10 | 96 | 58 |
| UC, free below 0.001 | -13.71 | 0.284 | 0.729 | 0.965 | 2 | 0 | 0 | 96 | 61 |
| UC, free below 0.01 | -13.70 | 0.291 | 0.747 | 0.99 | 2 | 1 | 0 | 96 | 61 |

## The waits and the free caps on the hard and stalled games

**The 14 hard games at 100,000 iterations**

| Rule | Mean log10 | Against gainp | Against pace undone (UNDO) | Against UC (UNDO, pace capped at 100) | 10x behind gainp | 10x behind pace undone (UNDO) | 10x behind UC (UNDO, pace capped at 100) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gainp | -11.69 | 1 | 4.29 | 22.3 | 0 | 3 | 3 | 14 | 0 |
| pace undone (UNDO) | -12.32 | 0.233 | 1 | 5.19 | 1 | 0 | 1 | 14 | 1 |
| UC (UNDO, pace capped at 100) | -13.04 | 0.0449 | 0.193 | 1 | 0 | 0 | 0 | 14 | 1 |
| UNDO, waiting 10 passes | -12.12 | 0.369 | 1.59 | 8.23 | 1 | 1 | 2 | 14 | 0 |
| UNDO, waiting 30 passes | -12.04 | 0.448 | 1.93 | 9.99 | 2 | 3 | 3 | 14 | 1 |
| UC, free below 0.001 | -13.00 | 0.0486 | 0.209 | 1.08 | 0 | 0 | 0 | 14 | 1 |
| UC, free below 0.01 | -13.02 | 0.0463 | 0.199 | 1.03 | 0 | 0 | 0 | 14 | 1 |

| Game | Budget | gainp | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UNDO, waiting 10 passes | UNDO, waiting 30 passes | UC, free below 0.001 | UC, free below 0.01 |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=53` | 100,000 | -7.74 | -15.00 | -15.00 | -7.24 | -7.24 | -15.00 | -15.00 |
| `leduc:cap=1` | 100,000 | -14.29 | -14.33 | -14.53 | -14.44 | -14.55 | -14.53 | -14.53 |
| `leduc+skew:2:883+drop:0.25:838` | 100,000 | -14.93 | -14.40 | -14.40 | -14.60 | -14.61 | -14.40 | -14.40 |
| `signal:seed=30` | 100,000 | -14.09 | -14.93 | -14.91 | -14.82 | -14.71 | -14.42 | -14.26 |
| `leduc:bets=2-2` | 100,000 | -14.76 | -5.23 | -14.84 | -5.32 | -14.80 | -14.84 | -14.84 |
| `signal:seed=34` | 100,000 | -13.77 | -14.02 | -14.02 | -13.77 | -14.35 | -14.02 | -14.02 |
| `leduc+noise:0.1:953+skew:2:122` | 100,000 | -6.13 | -6.20 | -6.28 | -6.23 | -6.27 | -6.28 | -6.28 |
| `duel:seed=27` | 100,000 | -7.38 | -8.44 | -8.84 | -14.25 | -9.02 | -8.84 | -8.84 |
| `signal:seed=9` | 100,000 | -6.45 | -6.62 | -6.39 | -6.54 | -5.26 | -6.39 | -6.39 |
| `signal:seed=63` | 100,000 | -14.30 | -14.67 | -14.67 | -14.41 | -8.95 | -14.67 | -14.67 |
| `signal:seed=5` | 100,000 | -14.17 | -14.88 | -14.88 | -14.24 | -14.38 | -14.88 | -14.88 |
| `duel:seed=51` | 100,000 | -6.69 | -14.93 | -14.93 | -14.75 | -15.00 | -14.93 | -14.93 |
| `signal:seed=890+skew:1:891` | 100,000 | -14.36 | -14.57 | -14.38 | -14.60 | -14.78 | -14.38 | -14.62 |
| `signal:seed=19` | 100,000 | -14.59 | -14.30 | -14.47 | -14.50 | -14.61 | -14.47 | -14.68 |

**E11's 69 stalled games at 50,000 iterations**

| Rule | Mean log10 | Against gainp | Against pace undone (UNDO) | Against UC (UNDO, pace capped at 100) | 10x behind gainp | 10x behind pace undone (UNDO) | 10x behind UC (UNDO, pace capped at 100) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gainp | -14.15 | 1 | 0.899 | 1.36 | 0 | 2 | 3 | 69 | 34 |
| pace undone (UNDO) | -14.11 | 1.11 | 1 | 1.52 | 3 | 0 | 2 | 69 | 34 |
| UC (UNDO, pace capped at 100) | -14.29 | 0.733 | 0.659 | 1 | 1 | 0 | 0 | 69 | 35 |
| UNDO, waiting 10 passes | -14.04 | 1.31 | 1.18 | 1.79 | 2 | 1 | 2 | 69 | 33 |
| UNDO, waiting 30 passes | -14.03 | 1.32 | 1.19 | 1.81 | 3 | 3 | 3 | 69 | 35 |
| UC, free below 0.001 | -14.29 | 0.734 | 0.66 | 1 | 1 | 0 | 0 | 69 | 36 |
| UC, free below 0.01 | -14.29 | 0.736 | 0.661 | 1 | 1 | 0 | 0 | 69 | 36 |

## The free cap on the 18 fresh big games

**At their budgets**

| Rule | Mean log10 | Against gainp | Against pace undone (UNDO) | Against UC (UNDO, pace capped at 100) | 10x behind gainp | 10x behind pace undone (UNDO) | 10x behind UC (UNDO, pace capped at 100) | Games | At the floor |
|---|---|---|---|---|---|---|---|---|---|
| gain, 0.3 | -9.20 | 1.07 | 901 | 447 | 0 | 10 | 9 | 18 | 4 |
| gainp | -9.23 | 1 | 839 | 416 | 0 | 9 | 9 | 18 | 4 |
| pace undone (UNDO) | -12.15 | 0.00119 | 1 | 0.496 | 0 | 0 | 1 | 18 | 4 |
| UC (UNDO, pace capped at 100) | -11.85 | 0.0024 | 2.02 | 1 | 0 | 1 | 0 | 18 | 4 |
| UC, free below 0.001 | -11.99 | 0.00173 | 1.45 | 0.718 | 0 | 1 | 0 | 18 | 6 |

| Game | Budget | gain, 0.3 | gainp | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UC, free below 0.001 |
|---|---|---|---|---|---|---|
| `goofspiel:6:info=winners` | 5,000 | -5.62 | -5.57 | -5.81 | -5.94 | -5.94 |
| `liars-dice:sides=7:wild=0` | 20,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |
| `leduc:ranks=12` | 20,000 | -5.95 | -5.74 | -7.85 | -7.72 | -7.76 |
| `leduc:ranks=7:suits=3` | 50,000 | -7.89 | -7.47 | -14.43 | -14.06 | -14.10 |
| `leduc:ranks=9:bets=3-3` | 50,000 | -14.37 | -15.00 | -14.60 | -14.86 | -15.00 |
| `liars-dice:sides=6:wild=0` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |
| `goofspiel:6:payoff=points` | 5,000 | -4.31 | -3.91 | -13.17 | -13.52 | -13.58 |
| `goofspiel:6:info=winners:payoff=points` | 5,000 | -3.71 | -3.77 | -5.54 | -6.58 | -6.89 |
| `leduc:ranks=5:rounds=3` | 10,000 | -4.00 | -3.95 | -5.23 | -5.65 | -5.67 |
| `leduc:ranks=8:suits=3` | 20,000 | -5.29 | -5.34 | -14.16 | -13.77 | -13.77 |
| `leduc:ranks=6:suits=4` | 20,000 | -5.63 | -5.61 | -14.30 | -13.78 | -13.78 |
| `leduc:ranks=11` | 20,000 | -13.60 | -14.33 | -14.71 | -13.74 | -13.74 |
| `leduc:ranks=11+skew:1` | 20,000 | -5.40 | -5.38 | -6.00 | -5.93 | -5.93 |
| `leduc:ranks=10:independent=1` | 50,000 | -14.42 | -14.43 | -14.59 | -15.00 | -15.00 |
| `leduc:ranks=10:table=7` | 50,000 | -8.68 | -8.85 | -14.17 | -13.79 | -13.79 |
| `leduc:ranks=9+mistake:10:0.5` | 50,000 | -6.64 | -6.91 | -14.16 | -8.92 | -10.86 |
| `liars-dice:dice=1-2:sides=4` | 50,000 | -15.00 | -14.82 | -15.00 | -14.95 | -15.00 |
| `duel:seed=201:stages=4` | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -15.00 |

## The free cap on the six big games

**At their budgets**

| Rule | Mean log10 | Against pace undone (UNDO) | Against UC (UNDO, pace capped at 100) | 10x behind pace undone (UNDO) | 10x behind UC (UNDO, pace capped at 100) | Games | At the floor |
|---|---|---|---|---|---|---|---|
| R/sparse | -10.22 | 412 | 71.6 | 3 | 3 | 6 | 1 |
| gain, 0.3 | -10.59 | 177 | 30.7 | 4 | 4 | 6 | 0 |
| pace undone (UNDO) | -12.84 | 1 | 0.174 | 0 | 1 | 6 | 2 |
| UC (UNDO, pace capped at 100) | -12.08 | 5.76 | 1 | 1 | 0 | 6 | 1 |
| UC, free below 0.001 | -13.60 | 0.174 | 0.0302 | 0 | 0 | 6 | 3 |

| Game | Budget | R/sparse | gain, 0.3 | pace undone (UNDO) | UC (UNDO, pace capped at 100) | UC, free below 0.001 |
|---|---|---|---|---|---|---|
| `liars-dice:sides=8` | 10,000 | -4.97 | -8.18 | -10.16 | -12.21 | -15.00 |
| `goofspiel:6:order=fixed` | 5,000 | -14.90 | -14.95 | -15.00 | -8.52 | -14.90 |
| `leduc:ranks=10` | 50,000 | -6.04 | -14.55 | -14.90 | -14.59 | -14.59 |
| `liars-dice:dice=2-1:sides=4` | 50,000 | -15.00 | -10.57 | -15.00 | -15.00 | -15.00 |
| `leduc:ranks=13` | 20,000 | -5.97 | -6.06 | -7.18 | -7.20 | -7.11 |
| `liars-dice:sides=7` | 20,000 | -14.46 | -9.23 | -14.80 | -14.95 | -15.00 |

