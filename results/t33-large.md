# Topic 33: the kick at 1,000 on the four large Leduc games

As topic 20's test of /fitskip (t20_fitskip.py, part `big4`): the same games, copies 11 to 15 (the game scaled by 1 + i 1e-10), a budget every
250 iterations and an end at the first one where the better of the answer and the last iterate is below 1e-12. UCF's runs are topic 20's stored
ones; `table` first checks that every kicked run equals its UCF run bit for bit at the budgets before the kick.

**Same run before the kick?** 80 of 80 budgets reached before iteration 1000 equal UCF's stored runs in every bit (both NashConvs), in 20 runs.

| Game | Solved: kick | UCF | Median score: kick | UCF | Ended at: kick | UCF | Time, kick over UCF |
|---|---|---|---|---|---|---|---|
| `leduc:ranks=6:suits=4` | 5 of 5 | 4 of 5 | -12.0 | -12.0 | 12,000 9,000 9,500 9,750 9,750 | 8,500 9,500 10,000 11,001 30,000 | 0.82 |
| `leduc:ranks=9+mistake:10:0.5` | 1 of 5 | 4 of 5 | -7.4 | -12.0 | 100,000 75,750 100,000 100,000 100,000 | 23,000 50,750 51,250 48,500 100,000 | 1.92 |
| `leduc:ranks=10:independent=1` | 5 of 5 | 5 of 5 | -12.0 | -12.0 | 16,500 13,251 15,250 15,250 14,500 | 7,750 7,500 7,750 7,250 7,750 | 1.96 |
| `leduc:ranks=10:table=7` | 5 of 5 | 4 of 5 | -12.0 | -12.0 | 19,000 18,500 22,001 22,250 21,000 | 13,250 15,250 12,500 24,500 50,000 | 1.03 |

- **K1** fails: the kick's median is at most +4.6 orders behind UCF's (pass line: 3).
- **K2** holds: solved copies, kick 16 of 20, UCF 17.
- **K3** neither way: iterations to the end, kick over UCF, 1.34 (geometric mean over 20 pairs).

Copies not solved: `leduc:ranks=9+mistake:10:0.5` 11: kick 10^-11.7; `leduc:ranks=9+mistake:10:0.5` 13: kick 10^-7.4; `leduc:ranks=9+mistake:10:0.5` 14: kick 10^-6.3; `leduc:ranks=9+mistake:10:0.5` 15: kick 10^-6.8; `leduc:ranks=10:table=7` 15: UCF 10^-7.5; `leduc:ranks=6:suits=4` 15: UCF 10^-7.3; `leduc:ranks=9+mistake:10:0.5` 15: UCF 10^-10.3.
