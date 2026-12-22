# Topic 22: settle, then solve

Built by `analysis/t22_tables.py` from `results/t22-*.csv.gz` and the stored runs of topics 03, 09 and 18. Exact: NashConv at most 1e-12 of the payoff range in the full game.

## Checks

- UCF's runs with the pinned binary: 14,100 of 14,100 checkpoints shared with `results/f03-ucf-runs.csv.gz`'s runs have the same NashConv bit for bit (290 runs). The strategies read here have the run's NashConv at that point: largest difference 7.0e-17 of the range, or 1.7e-05 relative above 1e-12.
- LP loops: 1,563 loops, 7,520 solves up to the exact one. Every loop ended exact: True. Solves whose basis could not be refined: 0. Largest entry clipped: 3.6e-14. Largest difference between a loop's value and the full LP's: 2.8e-17 of the range. Largest final NashConv: 1.1e-16.
- Consistency: an exact solution on a set means both sets hold an equilibrium strategy. Exceptions among 531 exact first solves: 0; among 501 exact nearest points: 0. Lowest gap (0 up to rounding): -5.6e-17.
- Double-double NashConv of 406 final strategies (UCF at 5,000, full LP, double oracle): largest 7.0e-17, smallest -3.6e-18; the plans meet their constraints within 2.2e-16.

## The choice on half A

54 combinations of the LP loop, from UCF at 5,000. `Within 5`: share of the 65 runs (13 unsolved games of half A, 5 copies) that are exact after at most five rounds of repair; `first`: share exact at the first solve; `work`: sequences summed over the solves, over the game's, geometric mean over half A's 29 games. Best share 1.000; within 0.02 of it, the least work wins.

| Reader | Threshold | Repair | Fill | Within 5 | First | Median rounds | Work | Within 5, all 29 |
|---|---|---|---|---|---|---|---|---|
| avg100 | 1e-06 | best | run | 1.000 | 0.631 | 0 | 0.97 | 0.931 |
| avg100 | 1e-09 | best | run | 1.000 | 0.631 | 0 | 0.98 | 0.931 |
| union2 | 1e-06 | all | run | 1.000 | 0.615 | 0 | 0.98 | 0.979 |
| union2 | 1e-06 | best | run | 1.000 | 0.615 | 0 | 0.98 | 0.931 |
| avg100 | 1e-09 | all | run | 0.985 | 0.631 | 0 | 0.99 | 0.972 |
| last | 1e-06 | all | run | 0.985 | 0.615 | 0 | 0.99 | 0.972 |
| last | 1e-09 | all | run | 0.985 | 0.615 | 0 | 0.99 | 0.972 |
| union2 | 1e-09 | best | run | 1.000 | 0.615 | 0 | 0.99 | 0.931 |
| union2 | 1e-09 | all | run | 1.000 | 0.615 | 0 | 1.00 | 0.979 |
| last | 1e-09 | best | run | 0.985 | 0.615 | 0 | 1.00 | 0.924 |
| last | 1e-06 | best | run | 0.985 | 0.615 | 0 | 1.00 | 0.924 |
| avg100 | 1e-06 | all | run | 0.969 | 0.631 | 0 | 0.97 | 0.966 |
| ... |  |  |  |  |  |  |  |  |
| union2 | 1e-09 | path | first | 0.723 | 0.615 | 0 | 1.54 | 0.703 |
| avg100 | 1e-06 | path | first | 0.723 | 0.615 | 0 | 1.54 | 0.703 |
| last | 1e-06 | path | first | 0.723 | 0.615 | 0 | 1.54 | 0.703 |

Chosen: `avg100 1e-06 best run`. Exact at the first solve: 0.615 to 0.631 over all combinations.

The nearest point (no repair), and whether both players' sets hold an equilibrium strategy, on the same runs:

| Reader | Threshold | Nearest exact | Both sets hold | Set / game | Nearest exact, all 29 |
|---|---|---|---|---|---|
| last | 1e-06 | 0.646 | 0.846 | 0.483 | 0.834 |
| last | 1e-09 | 0.646 | 0.846 | 0.483 | 0.834 |
| union2 | 1e-06 | 0.646 | 0.862 | 0.483 | 0.834 |
| union2 | 1e-09 | 0.646 | 0.862 | 0.484 | 0.834 |
| avg100 | 1e-06 | 0.631 | 0.954 | 0.485 | 0.828 |
| avg100 | 1e-09 | 0.631 | 0.969 | 0.486 | 0.828 |
| last | 0.001 | 0.462 | 0.615 | 0.477 | 0.559 |
| avg100 | 0.001 | 0.462 | 0.615 | 0.477 | 0.559 |
| union2 | 0.001 | 0.462 | 0.615 | 0.477 | 0.559 |

Chosen: `last 1e-06`.

## P1, P2: the loop from UCF's support

Games of each set that are exact (NashConv at most 1e-12 of the range in the full game), counted as `most copies / every copy (share of single runs)`. `Within 5`: after at most five rounds of adding violated actions. `First`: at the first solve. `Holds`: both players' starting sets hold an equilibrium strategy. `Nearest`: the point nearest to the run on its support, no repair. `Either`: first LP or nearest point. At 20,000 only the games unsolved there were run.

| UCF at | Games | n | Within 5 | First | Holds | Nearest | Either | Most rounds |
|---|---|---|---|---|---|---|---|---|
| 1,000 | all | 58 | 54 / 49 (92%) | 22 / 21 (38%) | 48 / 46 (85%) | 36 / 31 (62%) | 39 / 35 (68%) | 9 |
| 1,000 | unsolved at 1,000 | 48 | 44 / 39 (90%) | 16 / 15 (33%) | 38 / 36 (82%) | 26 / 21 (55%) | 29 / 25 (62%) | 9 |
| 1,000 | unsolved, half A | 27 | 25 / 22 (92%) | 10 / 9 (36%) | 24 / 22 (87%) | 15 / 11 (53%) | 17 / 14 (62%) | 9 |
| 1,000 | unsolved, half B | 21 | 19 / 17 (88%) | 6 / 6 (30%) | 14 / 14 (74%) | 11 / 10 (56%) | 12 / 11 (61%) | 9 |
| 5,000 | all | 58 | 54 / 54 (93%) | 26 / 24 (45%) | 55 / 53 (96%) | 48 / 45 (83%) | 52 / 49 (91%) | 10 |
| 5,000 | unsolved at 5,000 | 24 | 23 / 23 (96%) | 13 / 12 (55%) | 21 / 19 (90%) | 14 / 12 (61%) | 18 / 16 (78%) | 7 |
| 5,000 | unsolved, half A | 13 | 13 / 13 (100%) | 8 / 8 (63%) | 12 / 12 (95%) | 8 / 8 (65%) | 10 / 10 (82%) | 5 |
| 5,000 | unsolved, half B | 11 | 10 / 10 (91%) | 5 / 4 (45%) | 9 / 7 (84%) | 6 / 4 (56%) | 8 / 6 (75%) | 7 |
| 20,000 | unsolved at 20,000 | 11 | 10 / 10 (91%) | 7 / 7 (65%) | 11 / 9 (95%) | 6 / 6 (58%) | 8 / 8 (78%) | 6 |
| 20,000 | unsolved, half A | 5 | 5 / 5 (100%) | 3 / 3 (64%) | 5 / 4 (92%) | 2 / 2 (40%) | 3 / 3 (64%) | 5 |
| 20,000 | unsolved, half B | 6 | 5 / 5 (83%) | 4 / 4 (67%) | 6 / 5 (97%) | 4 / 4 (73%) | 5 / 5 (90%) | 6 |

**P5.** On the games unsolved at 5,000, the first solves that fail: 54 of 120 runs, and in 42 of them (78%) both sets hold an equilibrium strategy. By game (most copies): 11 fail, 8 of them with both sets holding one.

The one-sided solves (each player held to its set, the opponent free; two LPs) give an exact pair on 55 of 58 games and 21 of the 24 from UCF at 5,000 (90% of the 24's runs, half B 9 of 11). The two LPs together have 1.38 times the game's sequences in the median.

The restricted game's *value* equals the game's (within 1e-12) at the first solve in 281 of 290 runs (111 of 120 on the unsolved games), and the solution is exact in 130 (66). Where the value is right and the solution is not, its NashConv has a median of 4.8e-03.

### Sizes (from UCF at 5,000)

Sequences in the LP over the game's (first and last solve), over the final strategies' support, and the size condition (every LP at most 1.25 times that support).

| Games | n | First LP / game | Last LP / game | Final support / game | Largest LP / final support | Break the size condition | Within 5 and size kept | First and size kept | Support above 80% (exact) |
|---|---|---|---|---|---|---|---|---|---|
| all | 58 | 0.42 (0.05 to 1.00) | 0.48 | 0.48 | 1.00 (max 1.53) | 2 | 52 | 26 | 5 (5) |
| unsolved at 5,000 | 24 | 0.37 (0.06 to 1.00) | 0.39 | 0.47 | 0.99 (max 1.20) | 0 | 23 | 13 | 3 (3) |
| unsolved, half A | 13 | 0.38 (0.08 to 1.00) | 0.40 | 0.48 | 1.00 (max 1.20) | 0 | 13 | 8 | 3 (3) |
| unsolved, half B | 11 | 0.33 (0.06 to 0.73) | 0.37 | 0.46 | 0.98 (max 1.12) | 0 | 10 | 5 | 0 (0) |

Against the settled support where topic 09 or 03 recorded one (41 games): UCF's set at 5,000 has 1.00 times its sequences in the median (0.80 to 1.14).

Per game, the 24 (five copies; medians, and counts of copies):

| Game | Half | Sequences | NashConv at 5,000 | First LP | Last LP | Final support | Rounds | First exact | Both hold | Nearest exact |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=10` | A | 142 | 1.3e-09 | 142 | 142 | 122 | 0 (0 to 0) | 5 | 5 | 5 |
| `duel:seed=24` | B | 14 | 1.0e-05 | 10 | 10 | 10 | 0 (0 to 1) | 4 | 4 | 4 |
| `duel:seed=27` | B | 1694 | 1.5e-05 | 1237 | 1238 | 1236 | 1 (0 to 1) | 1 | 1 | 0 |
| `duel:seed=51` | A | 4118 | 5.8e-07 | 346 | 346 | 900 | 0 (0 to 0) | 5 | 5 | 0 |
| `duel:seed=53` | A | 14 | 2.8e-07 | 12 | 12 | 10 | 0 (0 to 0) | 5 | 5 | 0 |
| `duel:seed=55` | A | 440 | 2.1e-07 | 142 | 142 | 123 | 0 (0 to 0) | 5 | 5 | 5 |
| `duel:seed=56` | B | 20 | 3.3e-07 | 14 | 14 | 14 | 0 (0 to 0) | 5 | 5 | 5 |
| `duel:seed=64` | A | 20 | 2.7e-10 | 14 | 14 | 14 | 0 (0 to 0) | 5 | 5 | 5 |
| `duel:seed=65` | A | 494 | 9.9e-13 | 158 | 158 | 133 | 0 (0 to 0) | 5 | 5 | 5 |
| `duel:seed=68` | A | 1886 | 1.4e-10 | 1886 | 1886 | 1886 | 0 (0 to 0) | 5 | 5 | 5 |
| `duel:seed=9` | A | 14 | 9.0e-15 | 14 | 14 | 14 | 0 (0 to 0) | 5 | 5 | 5 |
| `duel:seed=932+reveal:0.7` | B | 1466 | 6.2e-07 | 90 | 90 | 355 | 0 (0 to 0) | 5 | 5 | 5 |
| `leduc+noise:0.1:953+skew:2:122` | B | 674 | 4.1e-05 | 178 | 178 | 305 | 0 (0 to 0) | 5 | 5 | 0 |
| `leduc+skew:2:883+drop:0.25:838` | B | 311 | 2.5e-04 | 63 | 63 | 115 | 0 (0 to 0) | 5 | 5 | 1 |
| `leduc:bets=2-2` | B | 674 | 2.1e-06 | 225 | 250 | 322 | 2 (2 to 2) | 0 | 2 | 2 |
| `signal:seed=19` | A | 1762 | 8.7e-04 | 386 | 390 | 514 | 1 (0 to 2) | 1 | 5 | 0 |
| `signal:seed=30` | B | 418 | 1.6e-04 | 296 | 309 | 276 | 2 (1 to 3) | 0 | 4 | 0 |
| `signal:seed=34` | B | 674 | 1.3e-09 | 279 | 314 | 311 | 2 (2 to 2) | 0 | 5 | 5 |
| `signal:seed=5` | A | 2322 | 2.7e-06 | 389 | 459 | 508 | 3 (3 to 4) | 0 | 5 | 5 |
| `signal:seed=554+mistake:30:1:257` | B | 2602 | 4.0e-07 | 607 | 709 | 721 | 6 (6 to 7) | 0 | 5 | 4 |
| `signal:seed=6` | B | 1322 | 2.0e-11 | 297 | 357 | 445 | 2 (2 to 4) | 0 | 5 | 5 |
| `signal:seed=63` | A | 1472 | 1.3e-04 | 613 | 694 | 711 | 5 (4 to 5) | 0 | 5 | 2 |
| `signal:seed=890+skew:1:891` | A | 1822 | 3.7e-12 | 694 | 730 | 906 | 3 (3 to 3) | 0 | 5 | 5 |
| `signal:seed=9` | A | 2322 | 3.9e-05 | 816 | 871 | 988 | 3 (2 to 3) | 0 | 2 | 0 |

## P3: does the start matter?

Medians over games (UCF: the median copy; random: the median of five sets). `Total`: sequences summed over the solves, over the game's sequences (the full LP is 1).

| Start | Games | First solve exact (runs) | Within 5 (runs) | First LP / game | Rounds, all | the 24 | 24, half B | Total, all | the 24 | 24, half B | Solves, ms (median) | Solves, s (sum) | CFR before, s (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ucf1000` | 58 | 38% | 92% | 0.43 | 1 | 1 | 2 | 1.00 | 1.00 | 1.43 | 11.8 | 1.23 | 22.8 |
| `ucf5000` | 58 | 45% | 93% | 0.42 | 1 | 0 | 1 | 0.93 | 0.80 | 0.73 | 11.1 | 1.07 | 104.1 |
| `ucf20000` | 11 | 65% | 91% | 0.32 | 0 | 0 | 0 | 0.71 | 0.71 | 0.72 | 6.5 | 0.22 | 91.6 |
| `cfr100-average` | 58 | 100% | 100% | 1.00 | 0 | 0 | 0 | 1.00 | 1.00 | 1.00 | 10.0 | 1.18 | 0.8 |
| `cfr100-last` | 58 | 16% | 47% | 0.31 | 6 | 6.5 | 7 | 3.41 | 3.74 | 4.13 | 35.3 | 3.53 | 0.8 |
| `cfr1000-average` | 58 | 100% | 100% | 1.00 | 0 | 0 | 0 | 1.00 | 1.00 | 1.00 | 9.1 | 1.24 | 7.3 |
| `cfr1000-last` | 58 | 10% | 50% | 0.30 | 5.5 | 5.5 | 7 | 2.49 | 2.65 | 3.16 | 32.5 | 3.13 | 7.3 |
| `cfr5000-average` | 58 | 100% | 100% | 1.00 | 0 | 0 | 0 | 1.00 | 1.00 | 1.00 | 9.5 | 1.18 | 36.0 |
| `cfr5000-last` | 58 | 12% | 55% | 0.34 | 5 | 4 | 6 | 2.66 | 2.44 | 3.39 | 30.3 | 3.03 | 36.0 |
| `cfr20000-average` | 58 | 90% | 100% | 1.00 | 0 | 0 | 0 | 1.00 | 1.00 | 1.00 | 9.0 | 1.57 | 143.8 |
| `cfr20000-last` | 58 | 12% | 57% | 0.34 | 5 | 5 | 5 | 2.55 | 2.54 | 2.85 | 28.4 | 2.79 | 143.8 |
| `oracle` | 58 | 0% | 19% | 0.05 | 14 | 16 | 17 | 8.44 | 9.90 | 9.67 | 83.6 | 11.11 | 0.0 |
| `oracle-best` | 58 | 0% | 24% | 0.05 | 10 | 10 | 10 | 6.17 | 6.37 | 6.55 | 71.1 | 7.71 | 0.0 |
| `random` | 58 | 9% | 41% | 0.48 | 6 | 6 | 6 | 5.26 | 5.78 | 6.35 | 45.9 | 6.29 | 0.0 |
| `full` | 58 | 100% | 100% | 1.00 | 0 | 0 | 0 | 1.00 | 1.00 | 1.00 | 9.4 | 1.17 | 0.0 |

**P3a.** Total work from UCF at 5,000 over the total work from the other start, per game: median (quartiles).

| Games | n | Double oracle | Oracle, our repair | Random, same size | CFR 100, average | CFR 100, last | The full LP |
|---|---|---|---|---|---|---|---|
| all 58 | 58 | 0.12 (0.08 to 0.24) | 0.16 (0.09 to 0.30) | 0.20 (0.12 to 0.38) | 0.93 (0.49 to 1.49) | 0.38 (0.23 to 0.55) | 0.93 (0.49 to 1.49) |
| the 24 | 24 | 0.10 (0.06 to 0.22) | 0.16 (0.09 to 0.29) | 0.19 (0.09 to 0.31) | 0.80 (0.42 to 1.35) | 0.27 (0.22 to 0.44) | 0.80 (0.42 to 1.35) |
| 24, half A | 13 | 0.10 (0.07 to 0.21) | 0.16 (0.10 to 0.28) | 0.20 (0.11 to 0.46) | 0.86 (0.45 to 1.00) | 0.27 (0.26 to 0.41) | 0.86 (0.45 to 1.00) |
| 24, half B | 11 | 0.09 (0.06 to 0.22) | 0.13 (0.08 to 0.29) | 0.17 (0.07 to 0.28) | 0.73 (0.48 to 1.38) | 0.28 (0.18 to 0.50) | 0.73 (0.48 to 1.38) |

**P3** as worded, in rounds:

| Games | Against | UCF, median rounds | Other, median rounds | Games at half or less | Fewer rounds | More rounds |
|---|---|---|---|---|---|---|
| all 58 | cfr100-average | 1 | 0 | 26 | 0 | 32 |
| all 58 | cfr100-last | 1 | 6 | 50 | 48 | 2 |
| the 24 | cfr100-average | 0 | 0 | 13 | 0 | 11 |
| the 24 | cfr100-last | 0 | 6.5 | 23 | 21 | 0 |

Seconds: UCF's own solving time to 5,000 is the binary's; plain CFR's is this folder's Python engine.

## How early is the nearest point exact? (P6)

UCF, copy 1; passes, tried at 100, 125, 156, ... `Ratio`: the first of three exact tries in a row, over UCF's own arrival at 1e-13 (both in passes).

| Games | n | First exact, median passes | UCF to 1e-13 | Ratio, median (quartiles) | At most 0.5 | 0.8 or more | Never | UCF's NashConv there | One try, ms |
|---|---|---|---|---|---|---|---|---|---|
| all 58 | 58 | 477 | 3214 | 0.27 (0.13 to 0.59) | 38 | 9 | 3 | 3.0e-05 | 7 |
| half A | 29 | 477 | 4110 | 0.28 (0.13 to 0.65) | 19 | 6 | 2 | 2.2e-05 | 8 |
| half B | 29 | 536 | 1711 | 0.24 (0.15 to 0.59) | 19 | 3 | 1 | 4.3e-05 | 7 |
| unsolved at 1,000 | 48 | 745 | 4406 | 0.35 (0.11 to 0.65) | 29 | 9 | 3 | 5.9e-06 | 8 |
| unsolved at 5,000 | 24 | 2274 | 9723 | 0.43 (0.02 to 0.83) | 12 | 7 | 3 | 4.0e-06 | 8 |
| unsolved at 5,000, half B | 11 | 3553 | 14889 | 0.59 (0.01 to 0.85) | 5 | 3 | 1 | 2.5e-06 | 8 |

Stopping at the *first* exact try (its NashConv certifies it): passes over UCF's own arrival 0.22 in the median; seconds, UCF's passes and all tries counted, 0.36 of UCF's own seconds to 1e-13, and 18 times the full LP's (faster than the full LP on 2 of 56 games).

Never exact three times in a row: `duel:seed=53` (tried to 80,779; exact never), `leduc+noise:0.1:953+skew:2:122` (tried to 80,779; exact never), `signal:seed=9` (tried to 80,779; exact once at 80,779). UCF's copy 1 never reached 1e-13 on `duel:seed=27` (nearest point: 16,941), `leduc+noise:0.1:953+skew:2:122` (nearest point: never), `signal:seed=9` (nearest point: never).

Ratio 0.8 or more: `duel:seed=51` (0.83), `leduc:bets=2-2` (0.91), `leduc:cap=1` (0.87), `signal:seed=19` (0.98), `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (0.98), `signal:seed=30` (0.85).

## Actions left with a gap of zero

For each player, actions its final strategy does not play, at infosets both players' final strategies reach, that tie the best (gap at most 1e-11 of the range): the game's number, median copy. A face, or a missing strict complementarity.

| Final strategies | Games | Neither | Player 1's only | Player 2's only | Both players' | Player 1's actions, summed | Player 2's |
|---|---|---|---|---|---|---|---|
| `ucf5000` | all 58 | 19 | 1 | 1 | 37 | 459 of 4410 | 527 of 4346 |
| `ucf5000` | the 24 | 9 | 1 | 0 | 14 | 187 of 2233 | 217 of 2241 |
| `full` | all 58 | 11 | 3 | 0 | 44 | 980 of 4978 | 1528 of 5362 |
| `full` | the 24 | 6 | 1 | 0 | 17 | 499 of 2673 | 841 of 2900 |

## The ladder

### Leduc by ranks

Seconds are wall clock. `Set`: allowed sequences. `LP`: sequences in the program (dead infosets left out). Full LP: the faster of simplex and interior point.

| Ranks | Sequences | Payoff entries | Full, simplex s | Full, interior s | UCF 1,000 | UCF 5,000 | pdcfr+ 1,000 | pdcfr+ 5,000 | CFR 100 last | Random | Oracle, `best` | Double oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 674 | 1116 | 0.01 | 0.02 | 2 r, 0.02 s | 2 r, 0.02 s | 3 r, 0.03 s | 4 r, 0.03 s | 7 r, 0.06 s | 8 r, 0.08 s | 18 r, 0.13 s | 25 r, 0.18 s |
| 4 | 1178 | 2764 | 0.02 | 0.05 | 9 r, 0.09 s | 7 r, 0.08 s | 6 r, 0.06 s | 5 r, 0.08 s | 11 r, 0.13 s | 8 r, 0.13 s | 17 r, 0.20 s | 25 r, 0.34 s |
| 5 | 1822 | 5500 | 0.05 | 0.09 | 6 r, 0.09 s | 6 r, 0.08 s | 7 r, 0.10 s | 8 r, 0.11 s | 9 r, 0.15 s | 9 r, 0.27 s | 21 r, 0.49 s | 24 r, 0.54 s |
| 6 | 2606 | 9594 | 0.10 | 0.18 | 3 r, 0.08 s | 9 r, 0.22 s | 5 r, 0.12 s | 9 r, 0.20 s | 10 r, 0.30 s | 12 r, 0.76 s | 18 r, 0.69 s | 24 r, 0.86 s |
| 7 | 3530 | 15316 | 0.17 | 0.21 | 9 r, 0.37 s | 9 r, 0.38 s | 8 r, 0.33 s | 9 r, 0.36 s | 11 r, 0.66 s | 10 r, 0.98 s | 19 r, 1.24 s | 24 r, 1.71 s |
| 9 | 5798 | 32724 | 0.50 | 0.56 | 9 r, 0.60 s | 9 r, 0.59 s | 13 r, 0.94 s | 9 r, 0.56 s | 13 r, 1.35 s | 8 r, 1.73 s | 19 r, 3.06 s | 30 r, 5.55 s |
| 12 | 10250 | 77796 | 2.93 | 2.07 | 14 r, 4.67 s | 15 r, 4.09 s | 17 r, 4.67 s | 19 r, 4.86 s | 14 r, 5.24 s | 10 r, 7.42 s | 19 r, 11.42 s | 21 r, 11.66 s |
| 16 | 18146 | 184624 | 10.49 | 4.83 | 12 r, 9.71 s | 12 r, 10.70 s | 19 r, 17.79 s | 7 r, 5.43 s | – | – | 16 r, 24.01 s | 20 r, 33.69 s |
| 20 | 28282 | 360700 | 30.95 | 13.17 | 11 r, 30.89 s | – | 11 r, 25.50 s | 14 r, 29.44 s | – | – | cut after 18 solves, 71.47 s | cut after 19 solves, 68.63 s |
| 30 | 63422 | 1217250 | 300.20 (cut) | 130.71 | – | – | – | – | – | – | – | – |

Sizes: share of the game's sequences.

| Ranks | Full LP's solution plays | UCF 1,000: set | first LP | last LP | UCF 5,000: first LP | last LP | pdcfr+ 5,000: first LP | last LP | its LP entries / full | Oracle, `best`: last LP | Double oracle: last LP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.57 | 0.56 | 0.50 | 0.53 | 0.49 | 0.53 | 0.50 | 0.54 | 0.50 | 0.86 | 0.85 |
| 4 | 0.49 | 0.46 | 0.37 | 0.49 | 0.36 | 0.53 | 0.36 | 0.49 | 0.41 | 0.84 | 0.82 |
| 5 | 0.46 | 0.43 | 0.35 | 0.40 | 0.35 | 0.40 | 0.35 | 0.43 | 0.33 | 0.83 | 0.83 |
| 6 | 0.45 | 0.41 | 0.35 | 0.42 | 0.35 | 0.49 | 0.35 | 0.46 | 0.35 | 0.85 | 0.82 |
| 7 | 0.43 | 0.42 | 0.38 | 0.50 | 0.38 | 0.48 | 0.38 | 0.47 | 0.35 | 0.85 | 0.83 |
| 9 | 0.33 | 0.36 | 0.28 | 0.41 | 0.27 | 0.42 | 0.27 | 0.41 | 0.30 | 0.84 | 0.80 |
| 12 | 0.33 | 0.36 | 0.29 | 0.55 | 0.28 | 0.46 | 0.29 | 0.46 | 0.35 | 0.86 | 0.80 |
| 16 | 0.28 | 0.35 | 0.29 | 0.43 | 0.29 | 0.43 | 0.29 | 0.44 | 0.32 | 0.76 | 0.77 |
| 20 | 0.28 | 0.35 | 0.31 | 0.48 | – | – | 0.26 | 0.47 | 0.35 | – | – |
| 30 | 0.26 | – | – | – | – | – | – | – | – | – | – |

Exponents in the number of ranks (least squares on logs, 95% interval):

| Quantity | All rungs | Larger rungs (6 up) |
|---|---|---|
| Sequences of the game | 1.98 ± 0.01 (R² 1.000, n 10) | 1.98 ± 0.00 (R² 1.000, n 7) |
| Payoff entries | 3.03 ± 0.02 (R² 1.000, n 10) | 3.01 ± 0.01 (R² 1.000, n 7) |
| Entries of the full LP | 2.83 ± 0.04 (R² 1.000, n 10) | 2.88 ± 0.03 (R² 1.000, n 7) |
| Sequences the full LP's solution plays | 1.61 ± 0.07 (R² 0.997, n 10) | 1.63 ± 0.14 (R² 0.994, n 7) |
| Last LP from pdcfr+ at 5,000 | 1.91 ± 0.11 (R² 0.996, n 9) | 1.99 ± 0.17 (R² 0.996, n 6) |
| Entries of that LP | 2.66 ± 0.19 (R² 0.993, n 9) | 2.86 ± 0.19 (R² 0.998, n 6) |
| Last LP from UCF at 1,000 | 1.96 ± 0.17 (R² 0.991, n 9) | 2.04 ± 0.33 (R² 0.987, n 6) |
| Last LP, oracle with `best` | 1.93 ± 0.05 (R² 0.999, n 8) | 1.90 ± 0.16 (R² 0.998, n 5) |
| Full LP, seconds | 4.06 ± 0.31 (R² 0.992, n 10) | 4.36 ± 0.40 (R² 0.994, n 7) |
| Loop from pdcfr+ at 5,000, seconds | 3.50 ± 0.60 (R² 0.965, n 9) | 4.01 ± 1.23 (R² 0.953, n 6) |
| One pdcfr+ pass, sequence form, seconds | 1.37 ± 0.34 (R² 0.930, n 9) | 1.80 ± 0.35 (R² 0.981, n 6) |

The whole cost. UCF's seconds (at 1,000 / 5,000) are the binary's, which walks the tree; beside them the same passes at the matrix engine's speed. `Nearest`: NashConv of the nearest point and its time. `UCF in matrix form, then nearest`: the first of UCF's two stops where the nearest point is exact, its passes at the speed of a plain `pdcfr+` pass (a guess at what UCF would cost there), over the full LP in brackets.

| Ranks | Full LP, s | UCF in matrix form, then nearest, s | UCF, s | UCF's passes, matrix form, s | UCF's NashConv | Nearest, UCF 1,000 | Nearest, UCF 5,000 | pdcfr+ to 5,000, s | Its NashConv | Nearest, pdcfr+ 1,000 | Nearest, pdcfr+ 5,000 | UCF alone to 1e-13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.01 | 0.69 (62.0x) | 0.2 / 1.0 | 0.1 / 0.7 | 5.6e-04 / 7.9e-16 | 3.1e-03, 0.01 s | exact, 0.01 s | 0.8 | 6.7e-04 | 9.7e-02, 0.01 s | 8.6e-05, 0.01 s | 4,870 in 1.0 s |
| 4 | 0.02 | 0.73 (33.7x) | 0.5 / 2.6 | 0.1 / 0.7 | 3.3e-05 / 5.7e-17 | 1.9e-05, 0.01 s | exact, 0.01 s | 0.8 | 1.6e-04 | 8.8e-05, 0.01 s | 3.6e-05, 0.01 s | 2,738 in 1.5 s |
| 5 | 0.05 | 0.86 (16.6x) | 1.1 / 5.1 | 0.2 / 0.9 | 4.8e-06 / 2.4e-17 | 4.7e-07, 0.01 s | exact, 0.01 s | 0.9 | 6.4e-05 | 5.4e-06, 0.02 s | exact, 0.01 s | 2,372 in 2.8 s |
| 6 | 0.10 | 1.02 (10.4x) | 2.0 / 9.4 | 0.2 / 1.0 | 8.9e-06 / 1.3e-13 | 1.1e-06, 0.02 s | exact, 0.01 s | 1.1 | 5.9e-06 | 8.7e-05, 0.02 s | 8.5e-07, 0.02 s | 5,623 in 10.8 s |
| 7 | 0.17 | 1.27 (7.6x) | 4.1 / 17.3 | 0.2 / 1.3 | 2.6e-06 / 5.1e-07 | 1.5e-06, 0.02 s | exact, 0.02 s | 1.3 | 1.3e-04 | 3.8e-06, 0.03 s | 1.5e-07, 0.02 s | 10,001 in 38.7 s |
| 9 | 0.50 | 1.76 (3.5x) | 11.4 / 44.7 | 0.3 / 1.7 | 2.8e-05 / 9.8e-07 | 1.3e-02, 0.04 s | exact, 0.02 s | 1.8 | 1.2e-04 | 3.2e-02, 0.05 s | 2.9e-07, 0.04 s | not by 20,000, 149.3 s |
| 12 | 2.07 | – | 33.3 / 121.3 | 0.5 / 2.8 | 5.4e-05 / 2.0e-07 | 1.1e-02, 0.09 s | 4.8e-07, 0.09 s | 2.9 | 1.5e-05 | 1.3e-03, 0.12 s | 6.6e-05, 0.11 s | – |
| 16 | 4.83 | – | 72.8 / 307.5 | 1.0 / 5.5 | 5.2e-05 / 1.5e-06 | 4.6e-05, 0.21 s | 1.1e-08, 0.28 s | 5.7 | 3.0e-05 | 6.6e-03, 0.28 s | 1.1e-02, 0.27 s | – |
| 20 | 13.17 | – | 170.1 | 1.7 | 8.9e-05 | 2.3e-04, 0.80 s | – | 9.6 | 1.7e-04 | 6.1e-05, 0.80 s | 1.5e-06, 0.88 s | – |

### Liar's dice, one die each, by sides

Seconds are wall clock. `Set`: allowed sequences. `LP`: sequences in the program (dead infosets left out). Full LP: the faster of simplex and interior point.

| Sides | Sequences | Payoff entries | Full, simplex s | Full, interior s | UCF 1,000 | UCF 5,000 | pdcfr+ 1,000 | pdcfr+ 5,000 | CFR 100 last | Random | Oracle, `best` | Double oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 380 | 567 | 0.01 | 0.01 | 0 r, 0.00 s | 0 r, 0.00 s | 0 r, 0.00 s | 0 r, 0.00 s | 1 r, 0.00 s | 11 r, 0.05 s | 10 r, 0.04 s | 12 r, 0.04 s |
| 4 | 2042 | 4080 | 0.03 | 0.06 | 25 r, 0.22 s | 25 r, 0.23 s | 18 r, 0.16 s | 27 r, 0.26 s | 14 r, 0.09 s | 25 r, 0.32 s | 41 r, 0.41 s | 56 r, 0.55 s |
| 5 | 10232 | 25575 | 0.21 | 0.42 | 29 r, 0.62 s | 7 r, 0.06 s | 14 r, 0.18 s | 3 r, 0.03 s | 17 r, 0.22 s | 35 r, 1.93 s | 102 r, 4.94 s | 162 r, 8.37 s |
| 6 | 49142 | 147420 | 1.67 | 5.21 | 18 r, 1.05 s | 27 r, 1.25 s | 27 r, 1.66 s | 33 r, 2.16 s | 55 r, 7.14 s | cut after 96 solves, 60.81 s | cut after 186 solves, 59.67 s | cut after 275 solves, 59.59 s |

Sizes: share of the game's sequences.

| Sides | Full LP's solution plays | UCF 1,000: set | first LP | last LP | UCF 5,000: first LP | last LP | pdcfr+ 5,000: first LP | last LP | its LP entries / full | Oracle, `best`: last LP | Double oracle: last LP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.24 | 0.36 | 0.06 | 0.06 | 0.06 | 0.06 | 0.06 | 0.06 | 0.05 | 0.42 | 0.43 |
| 4 | 0.22 | 0.29 | 0.04 | 0.46 | 0.04 | 0.46 | 0.04 | 0.47 | 0.39 | 0.65 | 0.61 |
| 5 | 0.11 | 0.18 | 0.02 | 0.23 | 0.02 | 0.03 | 0.02 | 0.02 | 0.02 | 0.64 | 0.58 |
| 6 | 0.08 | 0.14 | 0.08 | 0.09 | 0.01 | 0.11 | 0.01 | 0.11 | 0.07 | – | – |

Exponents in the number of sides (least squares on logs, 95% interval):

| Quantity | All rungs | Larger rungs (4 up) |
|---|---|---|
| Sequences of the game | 6.97 ± 1.85 (R² 0.992, n 4) | 7.82 ± 5.01 (R² 0.997, n 3) |
| Payoff entries | 7.98 ± 1.84 (R² 0.994, n 4) | 8.82 ± 5.00 (R² 0.998, n 3) |
| Entries of the full LP | 7.56 ± 1.92 (R² 0.993, n 4) | 8.44 ± 5.18 (R² 0.998, n 3) |
| Sequences the full LP's solution plays | 5.23 ± 1.30 (R² 0.993, n 4) | 5.19 ± 9.79 (R² 0.978, n 3) |
| Last LP from pdcfr+ at 5,000 | 6.51 ± 12.23 (R² 0.724, n 4) | 3.87 ± 82.75 (R² 0.261, n 3) |
| Entries of that LP | 6.65 ± 12.77 (R² 0.715, n 4) | 3.91 ± 86.50 (R² 0.248, n 3) |
| Last LP from UCF at 1,000 | 7.49 ± 7.15 (R² 0.910, n 4) | 3.97 ± 1.48 (R² 0.999, n 3) |
| Last LP, oracle with `best` | 7.27 ± 0.98 (R² 1.000, n 3) | – |
| Full LP, seconds | 7.71 ± 4.92 (R² 0.958, n 4) | 10.06 ± 8.86 (R² 0.995, n 3) |
| Loop from pdcfr+ at 5,000, seconds | 7.58 ± 17.66 (R² 0.630, n 4) | 4.62 ± 125.03 (R² 0.181, n 3) |
| One pdcfr+ pass, sequence form, seconds | 4.23 ± 4.51 (R² 0.891, n 4) | 6.17 ± 16.54 (R² 0.957, n 3) |

The whole cost. UCF's seconds (at 1,000 / 5,000) are the binary's, which walks the tree; beside them the same passes at the matrix engine's speed. `Nearest`: NashConv of the nearest point and its time. `UCF in matrix form, then nearest`: the first of UCF's two stops where the nearest point is exact, its passes at the speed of a plain `pdcfr+` pass (a guess at what UCF would cost there), over the full LP in brackets.

| Sides | Full LP, s | UCF in matrix form, then nearest, s | UCF, s | UCF's passes, matrix form, s | UCF's NashConv | Nearest, UCF 1,000 | Nearest, UCF 5,000 | pdcfr+ to 5,000, s | Its NashConv | Nearest, pdcfr+ 1,000 | Nearest, pdcfr+ 5,000 | UCF alone to 1e-13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.01 | 0.12 (15.7x) | 0.1 / 0.3 | 0.1 / 0.6 | -3.9e-34 / 0.0e+00 | exact, 0.00 s | exact, 0.01 s | 0.6 | 1.4e-17 | exact, 0.01 s | exact, 0.00 s | 27 in 0.0 s |
| 4 | 0.03 | 0.16 (5.6x) | 0.3 / 1.6 | 0.2 / 1.0 | 2.9e-17 / 1.2e-17 | exact, 0.01 s | exact, 0.01 s | 1.0 | 2.1e-17 | exact, 0.01 s | exact, 0.01 s | 563 in 0.2 s |
| 5 | 0.21 | 2.44 (11.7x) | 2.0 / 9.6 | 0.4 / 2.4 | 1.8e-05 / 6.8e-17 | 1.8e-05, 0.01 s | exact, 0.01 s | 2.6 | 2.2e-14 | 1.2e-05, 0.01 s | exact, 0.01 s | – |
| 6 | 1.67 | – | 13.0 / 57.3 | 2.2 / 12.2 | 2.2e-04 / 2.6e-05 | 2.2e-04, 0.02 s | 2.5e-05, 0.02 s | 12.6 | 1.4e-04 | 1.9e-03, 0.03 s | 1.4e-04, 0.02 s | – |

### Plain `pdcfr+` until the nearest point is exact (added after the first rungs)

Everything on the sequence-form engine, so passes, tries and the LP are on one clock. Tries after 200, 250, 313, ... passes, up to 60,000 (30,000 at 30 ranks).

| Game | First exact at pass | pdcfr+'s NashConv there | Nearest point's | Passes, s | Tries, s | Full LP, s | Total over the full LP |
|---|---|---|---|---|---|---|---|
| liars-dice:sides=3:dice=1-1 | 200 | 0.0e+00 | 0.0e+00 | 0.0 | 0.0 | 0.01 | 3.6x |
| liars-dice:sides=4:dice=1-1 | 200 | 3.3e-05 | 0.0e+00 | 0.0 | 0.0 | 0.03 | 1.8x |
| liars-dice:sides=5:dice=1-1 | 763 | 1.0e-04 | 3.9e-17 | 0.4 | 0.1 | 0.21 | 2.3x |
| liars-dice:sides=6:dice=1-1 | not by 52,940 | 3.4e-06 | 3.4e-06 | 138.1 | 0.8 | 1.67 | over 82.9x |
| leduc | 7,105 | 6.6e-06 | 1.6e-17 | 1.0 | 0.2 | 0.01 | 105.6x |
| leduc:ranks=4 | 52,940 | 2.1e-07 | 6.9e-18 | 8.7 | 0.3 | 0.02 | 416.0x |
| leduc:ranks=5 | 1,490 | 8.0e-05 | 1.6e-17 | 0.3 | 0.2 | 0.05 | 9.1x |
| leduc:ranks=6 | 8,882 | 8.4e-07 | 7.5e-18 | 2.0 | 0.4 | 0.10 | 24.2x |
| leduc:ranks=7 | 11,102 | 1.3e-06 | 9.1e-18 | 2.9 | 0.6 | 0.17 | 20.9x |
| leduc:ranks=9 | 11,102 | 5.2e-05 | 7.5e-18 | 4.1 | 0.9 | 0.50 | 9.9x |
| leduc:ranks=12 | not by 52,940 | 3.1e-07 | 9.8e-09 | 31.3 | 3.7 | 2.07 | over 16.9x |
| leduc:ranks=16 | not by 52,940 | 1.6e-06 | 9.4e-09 | 71.2 | 9.6 | 4.83 | over 16.7x |
| leduc:ranks=20 | not by 52,940 | 2.1e-06 | 6.2e-08 | 130.9 | 25.1 | 13.17 | over 11.8x |
| leduc:ranks=30 | not by 27,105 | 7.0e-06 | 3.0e-03 | 171.4 | 123.3 | 130.71 | over 2.3x |

### One-sided solves from UCF's sets

Each player held to its own set with the opponent free: two LPs, whose value says whether the set holds an equilibrium strategy, and whose solutions are one when it does. Loss: value lost by each player, over the range. The seconds include both LPs. `With UCF's passes`: plus the passes at the speed of a plain `pdcfr+` pass in the sequence form.

| Game | Start | Loss, player 1 | Loss, player 2 | The pair is exact | Sequences in the two LPs / game | The two LPs, s | Full LP, s | LPs over full LP | With UCF's passes |
|---|---|---|---|---|---|---|---|---|---|
| leduc | ucf1000 | 1.2e-17 | 1.1e-17 | yes | 1.46 | 0.02 | 0.01 | 1.49 | 13.43 |
| leduc | ucf5000 | 1.2e-17 | 1.1e-17 | yes | 1.44 | 0.02 | 0.01 | 1.47 | 62.78 |
| leduc:ranks=4 | ucf1000 | 0.0e+00 | 1.5e-17 | yes | 1.29 | 0.02 | 0.02 | 1.14 | 7.63 |
| leduc:ranks=4 | ucf5000 | 8.7e-19 | 1.5e-17 | yes | 1.28 | 0.02 | 0.02 | 1.14 | 34.48 |
| leduc:ranks=5 | ucf1000 | 5.2e-18 | 3.5e-18 | yes | 1.26 | 0.06 | 0.05 | 1.13 | 4.19 |
| leduc:ranks=5 | ucf5000 | 5.2e-18 | 3.5e-18 | yes | 1.26 | 0.05 | 0.05 | 0.98 | 17.42 |
| leduc:ranks=6 | ucf1000 | 2.1e-08 | 9.5e-18 | no | 1.26 | 0.07 | 0.10 | 0.73 | 2.67 |
| leduc:ranks=6 | ucf5000 | 6.9e-18 | 9.5e-18 | yes | 1.26 | 0.07 | 0.10 | 0.72 | 10.96 |
| leduc:ranks=7 | ucf1000 | 1.3e-10 | 0.0e+00 | no | 1.31 | 0.12 | 0.17 | 0.69 | 2.05 |
| leduc:ranks=7 | ucf5000 | 1.0e-17 | 3.5e-18 | yes | 1.31 | 0.11 | 0.17 | 0.65 | 8.12 |
| leduc:ranks=9 | ucf1000 | 2.6e-18 | 1.0e-17 | yes | 1.16 | 0.25 | 0.50 | 0.50 | 1.14 |
| leduc:ranks=9 | ucf5000 | 8.7e-19 | 1.1e-17 | yes | 1.15 | 0.21 | 0.50 | 0.41 | 3.87 |
| leduc:ranks=12 | ucf1000 | 1.4e-07 | 4.1e-10 | no | 1.15 | 0.96 | 2.07 | 0.46 | 0.71 |
| leduc:ranks=12 | ucf5000 | 1.2e-17 | 4.3e-18 | yes | 1.14 | 1.03 | 2.07 | 0.50 | 1.83 |
| leduc:ranks=16 | ucf1000 | 1.5e-08 | 9.1e-18 | no | 1.15 | 2.77 | 4.83 | 0.57 | 0.78 |
| leduc:ranks=16 | ucf5000 | 4.3e-18 | 1.1e-17 | yes | 1.14 | 3.03 | 4.83 | 0.63 | 1.76 |
| leduc:ranks=20 | ucf1000 | 2.3e-17 | 6.1e-18 | yes | 1.18 | 7.62 | 13.17 | 0.58 | 0.71 |
| liars-dice:sides=3:dice=1-1 | ucf1000 | 0.0e+00 | 0.0e+00 | yes | 0.91 | 0.01 | 0.01 | 0.98 | 16.13 |
| liars-dice:sides=3:dice=1-1 | ucf5000 | 0.0e+00 | 0.0e+00 | yes | 0.91 | 0.01 | 0.01 | 1.22 | 77.88 |
| liars-dice:sides=4:dice=1-1 | ucf1000 | 6.9e-18 | 1.4e-17 | yes | 0.82 | 0.02 | 0.03 | 0.69 | 6.07 |
| liars-dice:sides=4:dice=1-1 | ucf5000 | 6.9e-18 | 1.4e-17 | yes | 0.82 | 0.02 | 0.03 | 0.69 | 34.87 |
| liars-dice:sides=5:dice=1-1 | ucf1000 | 8.7e-18 | 6.1e-17 | yes | 0.60 | 0.07 | 0.21 | 0.35 | 2.48 |
| liars-dice:sides=5:dice=1-1 | ucf5000 | 8.7e-18 | 4.7e-17 | yes | 0.60 | 0.06 | 0.21 | 0.28 | 11.97 |
| liars-dice:sides=6:dice=1-1 | ucf1000 | 3.3e-17 | 4.0e-17 | yes | 0.62 | 1.06 | 1.67 | 0.63 | 1.97 |
| liars-dice:sides=6:dice=1-1 | ucf5000 | 1.9e-17 | 4.0e-17 | yes | 0.39 | 0.43 | 1.67 | 0.26 | 7.53 |

## P4: constants of the steps

Chosen on 8 other games. Ratio: plain `pdcfr+`'s passes to 1e-13 over the arm's cost (passes plus evaluations), geometric mean; a run cut before it arrived counts as arriving there. `f`: the window's share of the passes since the last jump. `Factor`: a jump must bring NashConv under this times the current one.

| Step | f | Factor | K | Ratio | Range | Arrived | Jumps, median |
|---|---|---|---|---|---|---|---|
| bound | 0.1 | 1 | 20 | 0.96 | 0.87 to 1.08 | 8 of 8 | 7.5 |
| bound | 0.1 | 0.5 | 20 | 0.92 | 0.80 to 1.00 | 8 of 8 | 5.5 |
| bound | 0.5 | 0.5 | 20 | 0.91 | 0.73 to 1.00 | 7 of 8 | 6.5 |
| bound | 0.5 | 1 | 20 | 0.90 | 0.73 to 1.00 | 7 of 8 | 8.5 |
| centre | 0.5 | 0.5 | 20 | 12.93 | 5.74 to 109.41 | 8 of 8 | 19.5 |
| centre | 0.5 | 1 | 20 | 12.92 | 5.72 to 109.41 | 8 of 8 | 24 |
| centre | 0.5 | 1 | 10 | 12.49 | 5.32 to 152.48 | 8 of 8 | 27.5 |
| centre | 0.5 | 0.5 | 10 | 12.18 | 5.33 to 152.48 | 8 of 8 | 21 |
| centre | 0.1 | 1 | 20 | 10.78 | 5.20 to 121.98 | 8 of 8 | 34 |
| centre | 0.1 | 1 | 10 | 9.92 | 4.73 to 152.48 | 8 of 8 | 34.5 |
| centre | 0.1 | 0.5 | 10 | 8.47 | 3.50 to 152.48 | 8 of 8 | 23 |
| centre | 0.1 | 0.5 | 20 | 8.12 | 3.47 to 121.98 | 8 of 8 | 19.5 |
| search | 0.5 | 0.5 | 20 | 0.92 | 0.65 to 1.13 | 6 of 8 | 11 |
| search | 0.1 | 0.5 | 20 | 0.90 | 0.64 to 1.05 | 6 of 8 | 11.5 |
| search | 0.1 | 1 | 20 | 0.82 | 0.66 to 1.05 | 3 of 8 | 230 |
| search | 0.5 | 1 | 20 | 0.78 | 0.54 to 1.07 | 3 of 8 | 97.5 |

Chosen: `bound` f 0.1, factor 1, K 20; `centre` f 0.5, factor 0.5, K 20; `search` f 0.5, factor 0.5, K 20.

## P4, P4a: the seven slow duels

Cost to the first NashConv at or below 1e-13 of the range, in passes plus evaluations for jumps. Plain `pdcfr+`: topic 18's run, or a bound and (in brackets) an estimate from its last 500,000 passes. UCF: median `converged_work` of five copies. The ray runs were cut at half the plain run's arrival where that is measured, else at 500,000.

| Duel | Plain pdcfr+ | UCF | Centre (copies 1, 2) | Nearest point | Ray, `bound` | Ray, `search` | One turn, passes |
|---|---|---|---|---|---|---|---|
| `duel:seed=9` | 1,069,000 | 5,623 | 4,978 / 4,507 (14 jumps) | 202 | not by 535,000 | not by 535,000 | 1,607 |
| `duel:seed=68` | 1,730,000 | 10,000 | 37,052 / 37,052 (9 jumps) | 202 | not by 820,000 | not by 820,000 | 2,429 |
| `duel:seed=10` | 2,206,000 | 10,000 | 23,826 / 19,690 (14 jumps) | 202 | not by 1,060,000 | not by 1,060,000 | 2,358 |
| `duel:seed=64` | over 3,000,000 (4,183,842) | 10,000 | 1,010 / 1,010 (5 jumps) | 202 | not by 500,000 | not by 500,000 | 3,554 |
| `duel:seed=932+reveal:0.7` | over 3,000,000 (11,933,634) | 36,517 | 49,908 / 57,047 (10 jumps) | 202 | not by 500,000 | not by 500,000 | 6,286 |
| `duel:seed=55` | over 3,000,000 (6,981,556) | 23,714 | 54,586 / 48,568 (19 jumps) | 404 | not by 500,000 | not by 500,000 | 4,183 |
| `duel:seed=56` | over 3,000,000 (7,304,768) | 15,399 | 3,147 / 3,147 (6 jumps) | 202 | not by 500,000 | not by 500,000 | 3,844 |

Speed-up, median (range) over the seven, copy 1:

| Step | Over plain (bound) | Over plain (estimate) | Over UCF | Duels at 5x or more | Duels before UCF |
|---|---|---|---|---|---|
| Centre | 92.6 (46.7 to 2970.3) | 214.7 (46.7 to 4142.4) | 0.7 (0.3 to 9.9) | 7 | 3 |
| Nearest point | 10920.8 (5292.1 to 14851.5) | 17281.1 (5292.1 to 59077.4) | 49.5 (27.8 to 180.8) | 7 | 7 |

The ray against the untouched run: NashConv (geometric mean of the readings every 10,000 passes over the last 100,000) and its ratio to plain's at the same passes. 1 means nothing gained.

| Duel | At passes | Plain | `bound`: jumps | NashConv | Ratio | `search`: jumps | NashConv | Ratio |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=9` | 535,000 | 9.3e-10 | 13 | 1.3e-09 | 1.4 | 380 | 8.6e-07 | 9.2e+02 |
| `duel:seed=68` | 820,000 | 3.3e-10 | 0 | 3.3e-10 | 1 | 0 | 3.3e-10 | 1 |
| `duel:seed=10` | 1,060,000 | 9.3e-10 | 0 | 9.3e-10 | 1 | 0 | 9.3e-10 | 1 |
| `duel:seed=64` | 500,000 | 1.0e-08 | 0 | 1.0e-08 | 1 | 2 | 1.2e-08 | 1.2 |
| `duel:seed=932+reveal:0.7` | 500,000 | 2.8e-07 | 3 | 2.5e-07 | 0.88 | 2 | 2.8e-07 | 1 |
| `duel:seed=55` | 500,000 | 1.1e-06 | 6 | 1.4e-06 | 1.2 | 0 | 1.1e-06 | 1 |
| `duel:seed=56` | 500,000 | 7.9e-06 | 0 | 7.9e-06 | 1 | 1 | 4.7e-06 | 0.59 |

Accepted jumps on the seven: NashConv before over after, those that gain 100x or more with their window in turns of the slowest rotation, and the regret sums after over before.

| Step | Jumps | Gain, median | Jumps of 100x or more | Their window, turns | Sums after / before |
|---|---|---|---|---|---|
| centre | 77 | 6.50 | 15 | 0.06 (0.03 to 0.77) | 1.000 |
| bound | 22 | 2.00 | 0 | – | 1.000 |
| search | 385 | 5.49 | 10 | 0.06 (0.06 to 0.08) | 1.000 |

The centre's last jump: `duel:seed=10` at pass 22,770, window 1,164 passes (0.49 turns), 6.1e-13 to 2.4e-13; `duel:seed=55` at pass 54,208, window 2,274 passes (0.54 turns), 2.6e-12 to 7.2e-14; `duel:seed=56` at pass 3,103, window 100 passes (0.03 turns), 3.8e-10 to 4.9e-14; `duel:seed=64` at pass 1,000, window 100 passes (0.03 turns), 2.2e-13 to 3.5e-15; `duel:seed=68` at pass 36,832, window 2,842 passes (1.17 turns), 4.3e-13 to 2.5e-14; `duel:seed=932+reveal:0.7` at pass 49,662, window 4,441 passes (0.71 turns), 1.0e-11 to 2.1e-14; `duel:seed=9` at pass 4,928, window 100 passes (0.06 turns), 4.9e-11 to 9.6e-16.

### The four cycle games

Cost to 1e-13, and the gain over the untouched run of the same copy.

| Game | Copy | Plain pdcfr+ | Ray, `bound` | Ray, `search` | Centre | UCF |
|---|---|---|---|---|---|---|
| `leduc:cap=1` | 1 | 652,400 | not by 800,000 (under 0.82x), 818 jumps | not by 800,000 (under 0.82x), 3430 jumps | 426,474 (1.53x), 2101 jumps | 3,652 |
| `leduc:cap=1` | 2 | 652,400 | 730,800 (0.89x), 773 jumps | not by 800,000 (under 0.82x), 3449 jumps | 399,916 (1.63x), 1972 jumps | 3,652 |
| `leduc+skew:2:883+drop:0.25:838` | 1 | 60,900 | 93,802 (0.65x), 249 jumps | not by 100,000 (under 0.61x), 308 jumps | 50,444 (1.21x), 174 jumps | 8,661 |
| `leduc+skew:2:883+drop:0.25:838` | 2 | 60,900 | 69,682 (0.87x), 219 jumps | not by 100,000 (under 0.61x), 351 jumps | 50,891 (1.20x), 176 jumps | 8,661 |
| `signal:seed=34` | 1 | 261,400 | not by 300,000 (under 0.87x), 926 jumps | not by 300,000 (under 0.87x), 1498 jumps | not by 300,000 (under 0.87x), 1500 jumps | 6,494 |
| `signal:seed=34` | 2 | 261,400 | not by 300,000 (under 0.87x), 1213 jumps | not by 300,000 (under 0.87x), 1498 jumps | not by 300,000 (under 0.87x), 1500 jumps | 6,494 |
| `signal:seed=5` | 1 | 95,200 | not by 130,000 (under 0.73x), 205 jumps | not by 130,000 (under 0.73x), 469 jumps | 63,428 (1.50x), 314 jumps | 6,494 |
| `signal:seed=5` | 2 | 92,300 | not by 130,000 (under 0.71x), 424 jumps | not by 130,000 (under 0.71x), 467 jumps | 64,842 (1.42x), 321 jumps | 6,494 |

Median gain over the eight runs (a run that did not arrive counts as arriving where it stopped): `bound` 0.84, `centre` 1.32, `search` 0.77.

| Step | Jumps | Gain, median | Sums after / before the jump | Sums 1,000 passes later / before |
|---|---|---|---|---|
| bound | 4827 | 2.11 | 1.000 | 1.00 |
| centre | 8058 | 221.98 | 1.000 | 1.02 |
| search | 11470 | 28.28 | 1.000 | 1.00 |

### Where is there a ray?

Plain `pdcfr+` on the 58 games at 2,000, 5,000 and 20,000 passes (readings under 1e-13 left out). `Cosine`: between the drift of the midpoints over two consecutive windows of a tenth of the run. `Straight`: share of the midpoints' movement in the second window that lies on a line. `Midpoint`: NashConv of the last midpoint over the last iterate's. The steps are NashConv over the *better* of iterate and midpoint, so that averaging two iterates is not credited to them: the best of ten steps along the ray, the full step to the bound, and the centre from the last half of the run; in brackets the share of readings at half or less. `Holds`: both players' supports (above 1e-9) hold an equilibrium strategy.

| Readings | n | Games | Cosine | Above 0.9 | Straight | Midpoint | Best ray step | Step to the bound | Centre |
|---|---|---|---|---|---|---|---|---|---|
| settled | 79 | 38 | 0.14 | 15% | 0.11 | 1.00 | 1 (3%) | 1.1e+02 (0%) | 0.00078 (90%) |
| not settled | 78 | 34 | 0.28 | 29% | 0.57 | 0.09 | 1 (6%) | 1.8 (3%) | 1 (38%) |
| support holds | 111 | 51 | 0.26 | 23% | 0.29 | 1.00 | 1 (5%) | 23 (2%) | 0.0065 (74%) |
| support does not hold | 46 | 23 | 0.03 | 22% | 0.47 | 0.09 | 1 (2%) | 2.2 (0%) | 0.9 (41%) |
| cosine and straight above 0.9 | 19 | 13 | 1.00 | 100% | 1.00 | 1.00 | 0.97 (11%) | 2.7 (11%) | 1.5 (16%) |
| the same, not settled | 15 | 10 | 1.00 | 100% | 1.00 | 1.00 | 0.92 (13%) | 0.98 (13%) | 5.2 (7%) |
| at 2,000 | 58 | 58 | 0.26 | 19% | 0.57 | 0.99 | 1 (3%) | 6 (0%) | 0.15 (64%) |
| at 5,000 | 55 | 55 | -0.05 | 22% | 0.34 | 1.00 | 1 (4%) | 6.6 (2%) | 0.11 (65%) |
| at 20,000 | 44 | 44 | 0.27 | 27% | 0.06 | 1.00 | 1 (7%) | 45 (2%) | 0.007 (64%) |

The readings with a straight drift on an unsettled support:

| Game | Passes | NashConv | Midpoint | Best ray step | Step to the bound | Centre | Passes to the bound | Support holds |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | 2,000 | 9.2e-06 | 9.2e-06 | 9.2e-06 | 4.3e-04 | 1.1e-02 | 4,732 | no |
| `duel:seed=51` | 2,000 | 1.6e-05 | 1.6e-05 | 1.6e-05 | 2.5e-05 | 1.6e-03 | 48 | yes |
| `duel:seed=51` | 20,000 | 1.3e-07 | 1.3e-07 | 5.3e-08 | 5.3e-08 | 1.1e-02 | 210,308 | yes |
| `duel:seed=53` | 2,000 | 8.9e-08 | 8.9e-08 | 8.7e-08 | 8.7e-08 | 9.1e-08 | 165,769 | yes |
| `duel:seed=53` | 5,000 | 8.9e-08 | 8.9e-08 | 8.7e-08 | 8.7e-08 | 8.9e-08 | 162,075 | yes |
| `duel:seed=53` | 20,000 | 8.9e-08 | 8.9e-08 | 8.8e-08 | 8.8e-08 | 7.9e-08 | 143,682 | yes |
| `duel:seed=57` | 2,000 | 2.0e-05 | 2.0e-05 | 1.8e-05 | 1.8e-05 | 3.1e-02 | 359 | no |
| `leduc:cap=1` | 5,000 | 2.2e-04 | 1.0e-06 | 9.4e-07 | 2.1e-03 | 2.9e-04 | 20,703 | no |
| `leduc:cap=1` | 20,000 | 1.3e-04 | 6.0e-07 | 5.5e-07 | 2.1e-03 | 2.1e-05 | 18,753 | no |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 20,000 | 3.6e-08 | 3.6e-08 | 1.9e-08 | 1.9e-08 | 1.0e-07 | 3,891 | yes |
| `signal:seed=43` | 2,000 | 5.6e-04 | 4.1e-06 | 3.2e-06 | 3.8e-02 | 5.2e-04 | 126,214 | yes |
| `signal:seed=44` | 20,000 | 1.4e-04 | 6.4e-08 | 6.1e-08 | 1.9e-07 | 2.3e-12 | 20,820 | yes |
| `signal:seed=5` | 20,000 | 2.7e-04 | 2.1e-07 | 3.1e-07 | 3.1e-03 | 1.1e-06 | 849,344 | yes |
| `signal:seed=7` | 2,000 | 1.3e-06 | 1.3e-06 | 1.1e-06 | 1.1e-06 | 1.4e-06 | 704 | yes |
| `signal:seed=7` | 5,000 | 6.5e-07 | 6.5e-07 | 1.7e-09 | 1.7e-09 | 9.7e-07 | 2,773 | yes |
