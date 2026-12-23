# `/fitskip` against UCF

Written by `analysis/t20_fitskip.py`. FITSKIP is `pdcfr+/gainp:10:0.6/fitskip/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`.

## Part 1: the four large games, copies 11 to 15

Score: log10 of the better of the answer and the last iterate at the run's end, 1e-12 at the lowest (runs end there). In brackets the iteration a solved copy ended at.

| Game | Budget | Rule | solved | scores by copy (iteration) | median | FITSKIP's median less UCF's |
|---|---|---|---|---|---|---|
| `leduc:ranks=6:suits=4` | 30,000 | UCF | 4 of 5 | -12.0 (8,500), -12.0 (9,500), -12.0 (10,000), -12.0 (11,001), -7.3 | -12.00 |  |
| `leduc:ranks=6:suits=4` | 30,000 | FITSKIP | 4 of 5 | -12.0 (7,250), -12.0 (8,750), -12.0 (8,750), -12.0 (23,250), -10.2 | -12.00 | +0.00 |
| `leduc:ranks=9+mistake:10:0.5` | 100,000 | UCF | 4 of 5 | -12.0 (23,000), -12.0 (50,750), -12.0 (51,250), -12.0 (48,500), -10.3 | -12.00 |  |
| `leduc:ranks=9+mistake:10:0.5` | 100,000 | FITSKIP | 5 of 5 | -12.0 (35,750), -12.0 (50,500), -12.0 (51,750), -12.0 (49,500), -12.0 (36,000) | -12.00 | +0.00 |
| `leduc:ranks=10:independent=1` | 50,000 | UCF | 5 of 5 | -12.0 (7,750), -12.0 (7,500), -12.0 (7,750), -12.0 (7,250), -12.0 (7,750) | -12.00 |  |
| `leduc:ranks=10:independent=1` | 50,000 | FITSKIP | 1 of 5 | -7.0, -7.2, -7.5, -7.3, -12.0 (8,500) | -7.31 | +4.69 |
| `leduc:ranks=10:table=7` | 50,000 | UCF | 4 of 5 | -12.0 (13,250), -12.0 (15,250), -12.0 (12,500), -12.0 (24,500), -7.5 | -12.00 |  |
| `leduc:ranks=10:table=7` | 50,000 | FITSKIP | 5 of 5 | -12.0 (15,750), -12.0 (14,250), -12.0 (12,000), -12.0 (18,250), -12.0 (20,751) | -12.00 | +0.00 |

Median over the copies of the score at fixed iterations (a solved run keeps -12):

| Game | Rule | 2,500 | 5,000 | 7,500 | 10,000 | 15,000 | 20,000 | 30,000 | 50,000 | 75,000 | 100,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:ranks=6:suits=4` | UCF | -4.9 | -5.5 | -7.0 | -12.0 | -12.0 | -12.0 | -12.0 |  |  |  |
| `leduc:ranks=6:suits=4` | FITSKIP | -4.9 | -6.3 | -9.4 | -12.0 | -12.0 | -12.0 | -12.0 |  |  |  |
| `leduc:ranks=9+mistake:10:0.5` | UCF | -4.5 | -5.2 | -6.0 | -6.5 | -6.8 | -7.1 | -7.6 | -11.5 | -12.0 | -12.0 |
| `leduc:ranks=9+mistake:10:0.5` | FITSKIP | -5.0 | -5.2 | -5.6 | -6.2 | -6.8 | -7.1 | -7.5 | -12.0 | -12.0 | -12.0 |
| `leduc:ranks=10:independent=1` | UCF | -5.2 | -8.6 | -11.9 | -12.0 | -12.0 | -12.0 | -12.0 | -12.0 |  |  |
| `leduc:ranks=10:independent=1` | FITSKIP | -5.1 | -5.6 | -5.8 | -6.1 | -6.4 | -6.6 | -6.9 | -7.3 |  |  |
| `leduc:ranks=10:table=7` | UCF | -4.4 | -5.0 | -5.7 | -6.8 | -11.3 | -12.0 | -12.0 | -12.0 |  |  |
| `leduc:ranks=10:table=7` | FITSKIP | -4.4 | -5.1 | -6.0 | -6.4 | -11.5 | -12.0 | -12.0 | -12.0 |  |  |

