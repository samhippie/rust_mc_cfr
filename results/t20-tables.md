# Topic 20, first step: `duel:seed=24` and the undo at restarts

Written by `analysis/t20_tables.py`. Solved: 1e-12 in raw NashConv for the better of the answer and the last iterate, at a checkpoint.

## Copies solved on `duel:seed=24`

| Rule | −20..20: by 10,000 | by 50,000 | median answer (log10) | 101..141: by 10,000 | by 50,000 | median answer (log10) |
|---|---|---|---|---|---|---|
| UCF | 1 | 5 of 41 | -9.5 | 3 | 8 of 41 | -9.7 |
| No pace | 40 | 41 of 41 | -15.0 | 41 | 41 of 41 | -15.0 |
| Pace and cap, no undo | 37 | 41 of 41 | -15.1 | 32 | 41 of 41 | -15.1 |
| Undo without its lift | 29 | 41 of 41 | -15.1 | 28 | 41 of 41 | -15.1 |
| Bounded undo: peak | 13 | 38 of 41 | -14.9 | 13 | 38 of 41 | -15.1 |
| Bounded undo: added back | 14 | 38 of 41 | -14.9 | 16 | 39 of 41 | -14.9 |
| UCF, fit keeps reading and skips the restart's move | 2 | 41 of 41 | -14.9 | 2 | 39 of 41 | -14.9 |
| UCF, fit keeps reading | 0 | 38 of 41 | -12.9 | 1 | 37 of 41 | -13.1 |
| UCF, fit skips the restart's move | 4 | 41 of 41 | -15.0 | 7 | 40 of 41 | -15.0 |
| Pace, no cap, no undo | 35 | 39 of 41 | -15.0 | 36 | 40 of 41 | -15.1 |
| Undo, no cap | 5 | 11 of 41 | -9.0 | 0 | 10 of 41 | -9.1 |
| Undo, cap 100 without FREE | 2 | 10 of 41 | -10.1 | 3 | 11 of 41 | -10.0 |
| Undo, cap 10 without FREE | 20 | 41 of 41 | -14.9 | 25 | 41 of 41 | -15.0 |

## F1: the lift against being solved

| Copies | Restarts before | n | solved | largest lifted sum / no-pace sum: solved | unsolved | AUC | 95% |
|---|---|---|---|---|---|---|---|
| old | 15,000 | 41 | 6 | 217 | 596 | 0.829 | 0.66 to 0.97 |
| old | 5,000 | 41 | 6 | 210 | 185 | 0.533 | 0.30 to 0.78 |
| new | 15,000 | 41 | 8 | 86 | 392 | 0.909 | 0.79 to 0.99 |
| new | 5,000 | 41 | 8 | 74 | 210 | 0.799 | 0.63 to 0.94 |

## Question 2: the fit at the end of the unsolved copies

| Copies | unsolved | fits | unchanged for over 1,000 passes | over 10,000 | moving under 1e-9 a pass | median move | last reading on the pass after the last restart | g < 0.1 as read | g < 0.1 with the no-pace k |
|---|---|---|---|---|---|---|---|---|---|
| old | 35 | 140 | 0.91 | 0.81 | 0.91 | 3e-11 | 0.71 | 0.11 | 0.73 |
| new | 33 | 132 | 0.94 | 0.90 | 0.97 | 5e-11 | 0.69 | 0.15 | 0.79 |

## Question 1: cancelling and imposing the lift (copies 101 to 141)

| Run | copies | solved by 10,000 | by 50,000 | median answer (log10) |
|---|---|---|---|---|
| Cancel: UCF's unsolved copies, no lift from their largest on | 33 | 17 | 33 | -15.0 |
| Impose: no lifts but one | 41 | 18 | 41 | -15.1 |

## After a lift of over 5 times (copies 101 to 141)

| Rule | lifts | g < 0.1 at the lift | one pass later | taken back to within 2 times before the next restart | after passes (median) | restarts that undo a shrink (median) | largest sum / no-pace sum (median over time, then copies) |
|---|---|---|---|---|---|---|---|
| UCF | 1319 | 0.89 | 0.58 | 0.67 | 73 | 10 | 236.6 |
| UCF, fit skips the restart's move | 1853 | 0.93 | 0.89 | 0.80 | 16 | 13 | 3.1 |
| Bounded undo: peak | 45 | 0.02 | 0.04 | 0.33 | 100 | 10 | 1.8 |
| Undo without its lift | 0 |  |  |  |  | 4 | 1.5 |

## Question 3: after a restart on the signal game (two copies, restarts from below 1e-4)

| Rule | restarts | from below 1e-4 | orders above the restart point at the next check (median) | at worst before the next restart (median) | best restart point (log10) |
|---|---|---|---|---|---|
| UCF | 33 | 20 | 0.01 | 0.56 | -8.6 |
| No pace | 45 | 29 | 0.01 | 0.24 | -13.2 |
| Pace and cap, no undo | 23 | 9 | 1.47 | 2.02 | -5.9 |
| Bounded undo: peak | 26 | 13 | 0.04 | 1.12 | -8.1 |
| UCF, fit skips the restart's move | 39 | 25 | 0.02 | 0.18 | -13.1 |

## Shrinks that compound over restarts: `leduc:bets=2-2`, five copies at iteration 6,000 (or solved)

| Rule | copy | iteration | restarts that undo a shrink | infosets | net shrink below 1/100 | below 1/1,000 | least | sum below 1/100 of the no-pace sum | least | answer at 50,000 (log10) |
|---|---|---|---|---|---|---|---|---|---|---|
| UCF | 0 | 6000 | 9 | 288 | 0 | 0 | 1.0e-02 | 3 | 5.4e-03 | -14.3 |
| UCF | 1 | 6000 | 7 | 288 | 1 | 0 | 7.8e-03 | 2 | 7.2e-03 | -13.9 |
| UCF | -1 | 6000 | 9 | 288 | 1 | 0 | 3.9e-03 | 3 | 3.7e-03 | -13.8 |
| UCF | 2 | 6000 | 9 | 288 | 1 | 1 | 6.1e-05 | 3 | 6.0e-05 | -14.1 |
| UCF | -2 | 6000 | 9 | 288 | 0 | 0 | 1.0e-02 | 4 | 7.2e-03 | -14.1 |
| Pace and cap, no undo | 0 | 6000 | 0 | 288 | 0 | 0 | 1.0e-02 | 0 | 1.0e-02 | -13.9 |
| Pace and cap, no undo | 1 | 6000 | 0 | 288 | 0 | 0 | 1.0e-02 | 4 | 5.7e-03 | -14.1 |
| Pace and cap, no undo | -1 | 6000 | 0 | 288 | 0 | 0 | 1.0e-02 | 3 | 7.5e-03 | -14.3 |
| Pace and cap, no undo | 2 | 6000 | 0 | 288 | 2 | 0 | 1.3e-03 | 2 | 1.6e-03 | -13.8 |
| Pace and cap, no undo | -2 | 6000 | 0 | 288 | 2 | 1 | 1.1e-04 | 3 | 9.7e-04 | -13.8 |
| Undo without its lift | 0 | 6000 | 12 | 288 | 5 | 1 | 2.4e-04 | 3 | 1.3e-03 | -5.8 |
| Undo without its lift | 1 | 6000 | 10 | 288 | 5 | 0 | 1.4e-03 | 4 | 3.9e-03 | -6.0 |
| Undo without its lift | -1 | 6000 | 10 | 288 | 4 | 1 | 6.3e-04 | 3 | 6.0e-04 | -14.1 |
| Undo without its lift | 2 | 6000 | 9 | 288 | 4 | 3 | 3.9e-04 | 2 | 6.2e-04 | -14.2 |
| Undo without its lift | -2 | 6000 | 11 | 288 | 6 | 4 | 8.4e-05 | 5 | 3.0e-04 | -14.0 |
| Bounded undo: peak | 0 | 6000 | 11 | 288 | 2 | 1 | 9.8e-04 | 3 | 8.3e-04 | -5.9 |
| Bounded undo: peak | 1 | 6000 | 12 | 288 | 3 | 1 | 1.1e-04 | 4 | 8.6e-05 | -5.9 |
| Bounded undo: peak | -1 | 6000 | 10 | 288 | 2 | 0 | 5.8e-03 | 2 | 5.4e-03 | -6.5 |
| Bounded undo: peak | 2 | 6000 | 12 | 288 | 2 | 0 | 1.1e-03 | 0 | 1.0e-02 | -6.6 |
| Bounded undo: peak | -2 | 6000 | 12 | 288 | 4 | 1 | 2.2e-04 | 4 | 2.2e-04 | -7.0 |
| Bounded undo: added back | 0 | 6000 | 9 | 288 | 2 | 1 | 5.9e-04 | 2 | 6.6e-04 | -6.4 |
| Bounded undo: added back | 1 | 5889 | 28 | 288 | 0 | 0 | 1.6e-02 | 0 | 1.9e-02 | -13.9 |
| Bounded undo: added back | -1 | 6000 | 7 | 288 | 3 | 0 | 5.9e-03 | 0 | 1.1e-02 | -14.1 |
| Bounded undo: added back | 2 | 6000 | 11 | 288 | 4 | 0 | 1.2e-03 | 3 | 1.2e-03 | -14.0 |
| Bounded undo: added back | -2 | 5720 | 24 | 288 | 2 | 1 | 8.1e-05 | 3 | 8.5e-05 | -13.8 |

## F3: the games E17's undo was chosen on, and one where it earned its place

log10 of the answer's NashConv at the last checkpoint. `duel:seed=24` on copies 101 to 141, the others on copies 0, ±1, ±2 (0, ±1 for the last).

| Game | Rule | copies | median | range | orders behind UCF | median of the best seen |
|---|---|---|---|---|---|---|
| `duel:seed=24` | UCF | 41 | -9.67 | -15.4 to -7.9 | +0.00 | -9.78 |
| `duel:seed=24` | No pace | 41 | -14.96 | -15.7 to -14.7 | -5.29 | -15.71 |
| `duel:seed=24` | Pace and cap, no undo | 41 | -15.07 | -16.0 to -14.7 | -5.40 | -15.88 |
| `duel:seed=24` | Undo without its lift | 41 | -15.08 | -16.0 to -14.7 | -5.41 | -15.61 |
| `duel:seed=24` | Bounded undo: peak | 41 | -15.07 | -15.7 to -6.6 | -5.40 | -15.70 |
| `duel:seed=24` | Bounded undo: added back | 41 | -14.95 | -15.6 to -6.8 | -5.28 | -15.35 |
| `duel:seed=24` | UCF, fit keeps reading and skips the restart's move | 41 | -14.92 | -15.5 to -8.0 | -5.25 | -15.44 |
| `duel:seed=24` | UCF, fit skips the restart's move | 41 | -14.97 | -15.8 to -8.3 | -5.30 | -15.36 |
| `leduc:bets=2-2` | UCF | 5 | -14.09 | -14.3 to -13.8 | +0.00 | -15.24 |
| `leduc:bets=2-2` | No pace | 5 | -14.02 | -14.1 to -13.8 | +0.08 | -15.24 |
| `leduc:bets=2-2` | Pace and cap, no undo | 5 | -13.88 | -14.3 to -13.8 | +0.21 | -14.63 |
| `leduc:bets=2-2` | Undo without its lift | 5 | -13.96 | -14.2 to -5.8 | +0.13 | -14.24 |
| `leduc:bets=2-2` | Bounded undo: peak | 5 | -6.50 | -7.0 to -5.9 | +7.59 | -6.52 |
| `leduc:bets=2-2` | Bounded undo: added back | 5 | -13.93 | -14.1 to -6.4 | +0.16 | -15.33 |
| `leduc:bets=2-2` | UCF, fit keeps reading and skips the restart's move | 5 | -14.07 | -14.2 to -13.9 | +0.02 | -15.28 |
| `leduc:bets=2-2` | UCF, fit skips the restart's move | 5 | -14.04 | -14.2 to -13.8 | +0.05 | -15.30 |
| `signal:seed=554+...` | UCF | 5 | -8.60 | -13.8 to -6.5 | +0.00 | -8.60 |
| `signal:seed=554+...` | No pace | 5 | -13.40 | -13.7 to -10.1 | -4.80 | -13.58 |
| `signal:seed=554+...` | Pace and cap, no undo | 5 | -6.02 | -13.5 to -5.9 | +2.58 | -6.04 |
| `signal:seed=554+...` | Bounded undo: peak | 5 | -8.11 | -13.5 to -5.9 | +0.49 | -8.66 |
| `signal:seed=554+...` | Bounded undo: added back | 5 | -8.90 | -13.8 to -6.6 | -0.31 | -8.96 |
| `signal:seed=554+...` | UCF, fit keeps reading and skips the restart's move | 5 | -13.26 | -13.5 to -8.6 | -4.66 | -14.48 |
| `signal:seed=554+...` | UCF, fit skips the restart's move | 5 | -13.38 | -13.9 to -5.9 | -4.78 | -14.75 |
| `leduc:ranks=6:suits=4` | UCF | 3 | -13.72 | -13.8 to -13.7 | +0.00 | -13.75 |
| `leduc:ranks=6:suits=4` | Pace and cap, no undo | 3 | -5.64 | -5.6 to -5.6 | +8.08 | -5.67 |
| `leduc:ranks=6:suits=4` | Bounded undo: peak | 3 | -13.17 | -13.7 to -10.6 | +0.56 | -13.17 |
| `leduc:ranks=6:suits=4` | UCF, fit skips the restart's move | 3 | -9.90 | -13.7 to -5.7 | +3.82 | -9.98 |
