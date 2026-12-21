# Topic 14 follow-up 6: a relative MI floor inside UCF (screen)

Written by `analysis/f14_mirel.py` (data in its docstring). Scores: log10 min(average, last iterate) NashConv at the budget, floored at 2e-15 x range (rel2).

## Half A at 5,000 (MIREL 2 copies, UCF 5)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| MIREL / UCF, half A | 96 | 2.77e+11 | 2.22e+11 to 3.37e+11 | 0% | 0 / 92 | 92 / 92 | 0 / 0 |

Won in every copy: 0; lost in every copy: 92; 10x behind UCF in every copy: 92.

## The two growth games at 50,000 (5 copies each)

| Game | MIREL: lowest / median / highest (copies) | copies at -13 or better | UCF |
|---|---|---|---|
| `leduc+noise:0.1:953+skew:2:122` | -0.24 / 0.01 / 0.06 (5) | 0 of 5 | -6.20 / -6.09 / -5.96 (5) |
| `signal:seed=9` | -0.47 / -0.36 / -0.32 (5) | 0 of 5 | -6.67 / -6.33 / -4.99 (5) |

## The 61 cheaper stalled games at 50,000 (MIREL one copy, UCF 5)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| MIREL / UCF, the 61 | 61 | 5.28e+11 | 3.99e+11 to 7.19e+11 | 0% | 0 / 60 | 60 / 60 | 0 / 0 |

10x behind UCF's worst copy: 60 (`duel:seed=10`, `duel:seed=11`, `duel:seed=24`, `duel:seed=27`, `duel:seed=31`, `duel:seed=32`, `duel:seed=35`, `duel:seed=38`, `duel:seed=383+depth:5`, `duel:seed=4`, `duel:seed=49`, `duel:seed=51`, `duel:seed=55`, `duel:seed=56`, `duel:seed=57`, `duel:seed=62`, `duel:seed=64`, `duel:seed=65`, `duel:seed=68`, `duel:seed=9`, `duel:seed=932+reveal:0.7`, `goofspiel:4:info=winners+drop:0.25:997`, `goofspiel:4:info=winners+mistake:100:1:166`, `kuhn:6+mistake:15:1:308`, `leduc`, `leduc+noise:0.1:953+skew:2:122`, `leduc+reveal:0.1`, `leduc+skew:2:883+drop:0.25:838`, `leduc:bets=2-2`, `leduc:cap=1`, `leduc:ranks=4`, `leduc:ranks=5`, `leduc:suits=3`, `liars-dice:sides=5:dice=1-1:wild=1`, `matrix:seed=27`, `signal:seed=1`, `signal:seed=13`, `signal:seed=14`, `signal:seed=19`, `signal:seed=20`, `signal:seed=22`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, `signal:seed=29`, `signal:seed=30`, `signal:seed=31`, `signal:seed=34`, `signal:seed=37`, `signal:seed=43`, `signal:seed=44`, `signal:seed=48`, `signal:seed=49`, `signal:seed=5`, `signal:seed=533+noise:0.3:898`, `signal:seed=54`, `signal:seed=554+mistake:30:1:257`, `signal:seed=6`, `signal:seed=63`, `signal:seed=7`, `signal:seed=890+skew:1:891`, `signal:seed=9`); of them frozen (under an order of movement from 5,623 to 50,000): 57 (`duel:seed=10`, `duel:seed=11`, `duel:seed=24`, `duel:seed=27`, `duel:seed=31`, `duel:seed=32`, `duel:seed=35`, `duel:seed=38`, `duel:seed=383+depth:5`, `duel:seed=4`, `duel:seed=49`, `duel:seed=51`, `duel:seed=57`, `duel:seed=62`, `duel:seed=64`, `duel:seed=68`, `duel:seed=9`, `duel:seed=932+reveal:0.7`, `goofspiel:4:info=winners+drop:0.25:997`, `goofspiel:4:info=winners+mistake:100:1:166`, `kuhn:6+mistake:15:1:308`, `leduc`, `leduc+noise:0.1:953+skew:2:122`, `leduc+reveal:0.1`, `leduc+skew:2:883+drop:0.25:838`, `leduc:bets=2-2`, `leduc:cap=1`, `leduc:ranks=4`, `leduc:ranks=5`, `leduc:suits=3`, `liars-dice:sides=5:dice=1-1:wild=1`, `matrix:seed=27`, `signal:seed=1`, `signal:seed=13`, `signal:seed=14`, `signal:seed=19`, `signal:seed=20`, `signal:seed=22`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, `signal:seed=29`, `signal:seed=30`, `signal:seed=31`, `signal:seed=34`, `signal:seed=37`, `signal:seed=43`, `signal:seed=44`, `signal:seed=48`, `signal:seed=49`, `signal:seed=5`, `signal:seed=533+noise:0.3:898`, `signal:seed=54`, `signal:seed=554+mistake:30:1:257`, `signal:seed=6`, `signal:seed=63`, `signal:seed=7`, `signal:seed=890+skew:1:891`, `signal:seed=9`). Ahead of UCF's best copy by an order: 0 (none).

## Exploratory: the floor's ETA (one copy, 5,000 iterations)

NashConv in payoff units (average; last iterate in brackets).

| Rule | leduc | signal:seed=9 |
|---|---|---|
| `pcfr+` | 0.00015 (0.021) | 9.2e-05 (0.0084) |
| `pcfr+/mi:local` | 0.053 (0.076) | 0.096 (0.1) |
| `pcfr+/mi:local:rel` | 0.78 (2.4) | 0.41 (0.66) |
| `pcfr+/mi:100:local:rel` | 0.002 (0.0094) | 0.021 (0.023) |
| `pcfr+/mi:10000:local:rel` | 0.00015 (0.021) | 9.1e-05 (0.0081) |
| `UCF` | 1.4e-14 (2.1e-14) | 7.9e-06 (0.00041) |
| `UCF/mi:local:rel` | 1.2 (3.3) | 0.63 (2.7) |
| `UCF/mi:100:local:rel` | 0.0074 (0.25) | 0.017 (0.29) |
| `UCF/mi:10000:local:rel` | 1.6e-05 (0.0034) | 0.00012 (0.002) |

