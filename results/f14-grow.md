# Topic 14 follow-up 4: growth only where the prediction is off

Written by `analysis/f14_grow.py` (data and definitions in its docstring). Scores: log10 min(average, last iterate) NashConv at the budget, floored at 2e-15 x range (rel2). GROWOFF's copies: scaled, precise (`lab run`); UCF's: shifted payoffs, plain (rep-*), and on the heavy 8 the recorded run plus scaled copies.

## E11's stalled games at 50,000

Games with GROWOFF runs: 69 (61 cheaper, 8 heavy).

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| GROWOFF / UCF, all with runs | 69 | 5.49 | 3.32 to 9.02 | 0% | 2 / 7 | 6 / 11 | 2 / 2 |
| GROWOFF / UCF, the 61 | 61 | 5.38 | 3.04 to 9.62 | 0% | 2 / 6 | 5 / 10 | 2 / 2 |
| topic 14's GROW (one run, old binary) / UCF's copies, same games | 69 | 5.98 | 4.66 to 7.84 | 0% | 2 / 13 | 12 / 13 | 2 / 2 |

**GROWOFF 10x behind UCF in every copy: 6** (`duel:seed=35`, `duel:seed=56`, `duel:seed=64`, `duel:seed=68`, `duel:seed=9`, `goofspiel:4:order=random:info=winners:payoff=points`); by medians: 11 (`duel:seed=24`, `duel:seed=35`, `duel:seed=56`, `duel:seed=64`, `duel:seed=68`, `duel:seed=9`, `goofspiel:4:order=random:info=winners:payoff=points`, `leduc+reveal:0.1`, `signal:seed=30`, `signal:seed=34`, `signal:seed=5`).

GROW's one run 10x behind UCF's worst copy: 12; behind UCF's median: 13.

Frozen (10x behind UCF in every copy, and every GROWOFF copy moved less than an order from 5,623 to 50,000): 0 (none); by medians: 1 (`duel:seed=64`).

Movement from 5,623 to 50,000 (orders, per GROWOFF copy) of the games 10x behind by medians: `duel:seed=24` 1.0, 0.8, 1.3, 1.1, 4.1; `duel:seed=35` 2.3, 3.4; `duel:seed=56` 2.6, 3.3; `duel:seed=64` 0.9, 0.8, 0.5, 1.0, 0.3; `duel:seed=68` 2.1, 2.3, 1.8, 1.8, 2.4; `duel:seed=9` 1.5, 1.6, 0.3, 3.0, 2.2; `goofspiel:4:order=random:info=winners:payoff=points` 2.0; `leduc+reveal:0.1` 1.5, 7.2; `signal:seed=30` 7.5, 2.1, 7.3, 2.7, 0.2; `signal:seed=34` 2.4, 2.1, 1.9, 7.7, 3.2; `signal:seed=5` 7.0, 0.0.

**GROW's wins and losses (topic 14) and every game 10x apart by medians**

| Game | GROWOFF: lowest / median / highest (copies) | UCF | GROW (topic 14, one run) | GROWOFF vs UCF |
|---|---|---|---|---|
| `leduc+noise:0.1:953+skew:2:122` | -13.28 / -13.28 / -7.50 (5) | -6.20 / -6.09 / -5.96 (5) | -13.28 | win in every copy |
| `signal:seed=9` | -10.63 / -9.26 / -7.96 (5) | -6.67 / -6.33 / -4.99 (5) | -9.15 | win in every copy |
| `duel:seed=53` | -14.88 / -7.84 / -7.64 (5) | -7.96 / -7.87 / -7.24 (5) | -7.78 | depends on the copy |
| `signal:seed=554+mistake:30:1:257` | -12.92 / -12.92 / -6.95 (5) | -12.92 / -12.92 / -8.44 (5) | -9.20 | depends on the copy |
| `signal:seed=19` | -13.28 / -13.28 / -13.28 (5) | -13.28 / -13.28 / -13.28 (5) | -13.28 | depends on the copy |
| `leduc+reveal:0.1+dup:2:0.5:930` | -13.28 / -13.28 / -13.28 (1) | -13.28 / -13.28 / -13.28 (1) | -10.68 | depends on the copy |
| `signal:seed=30` | -13.62 / -9.35 / -6.71 (5) | -13.62 / -13.62 / -13.62 (5) | -9.71 | depends on the copy |
| `leduc:suits=3` | -13.28 / -13.28 / -8.95 (5) | -13.28 / -13.28 / -13.28 (5) | -9.75 | depends on the copy |
| `leduc+reveal:0.3+reveal:0.1` | -13.28 / -13.28 / -13.28 (1) | -13.28 / -13.28 / -13.28 (1) | -9.39 | depends on the copy |
| `leduc` | -13.28 / -13.28 / -7.59 (5) | -13.28 / -13.28 / -13.28 (5) | -9.08 | depends on the copy |
| `signal:seed=6` | -13.12 / -12.54 / -9.43 (5) | -13.12 / -13.12 / -13.12 (5) | -8.72 | depends on the copy |
| `signal:seed=34` | -13.22 / -7.38 / -6.92 (5) | -13.22 / -13.22 / -13.22 (5) | -7.33 | depends on the copy |
| `goofspiel:4:order=random:info=winners:payoff=points` | -7.04 / -7.04 / -7.04 (1) | -13.49 / -13.49 / -13.49 (3) | -7.27 | loss in every copy |
| `duel:seed=9` | -10.02 / -8.87 / -7.54 (5) | -14.57 / -14.57 / -14.57 (5) | -8.27 | loss in every copy |
| `duel:seed=64` | -8.66 / -8.42 / -7.95 (5) | -14.70 / -14.70 / -14.70 (5) | -7.73 | loss in every copy |
| `duel:seed=68` | -7.50 / -7.31 / -6.96 (5) | -14.40 / -14.40 / -14.40 (5) | -7.57 | loss in every copy |
| `duel:seed=24` | -10.25 / -7.05 / -6.84 (5) | -14.40 / -14.40 / -10.28 (5) | -7.04 | loss in every copy |
| `duel:seed=35` | -8.79 / -8.39 / -7.99 (2) | -14.88 / -14.88 / -14.88 (5) | -14.88 | loss in every copy |
| `duel:seed=56` | -8.34 / -8.11 / -7.87 (2) | -14.88 / -14.88 / -14.88 (5) | -14.88 | loss in every copy |
| `leduc+reveal:0.1` | -13.28 / -10.66 / -8.04 (2) | -13.28 / -13.28 / -13.28 (5) | -13.28 | depends on the copy |
| `signal:seed=5` | -13.40 / -10.73 / -8.06 (2) | -13.40 / -13.40 / -13.40 (5) | -13.40 | depends on the copy |

## GROW like with like (this binary, the same copies as GROWOFF)

GROW rerun on 15 games (results/f14-growref.csv): the 11 GROWOFF ends 10x behind UCF on by medians and GROW's four wins in topic 14, on the copies GROWOFF ran (5 on GROW's wins and losses among the 61, 2 on the other games of the 61, 1 on the heavy game).

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| GROWOFF / GROW, those games | 15 | 1.43 | 0.12 to 16.6 | 40% | 0 / 1 | 0 / 3 | 0 / 1 |
| GROW / UCF, those games | 15 | 878 | 151 to 5.16e+03 | 0% | 1 / 7 | 7 / 10 | 0 / 2 |
| GROWOFF / UCF, those games | 15 | 1.25e+03 | 163 to 9.37e+03 | 0% | 2 / 7 | 6 / 11 | 2 / 2 |

| Game | GROWOFF | GROW | UCF | GROWOFF vs GROW |
|---|---|---|---|---|
| `duel:seed=24` | -10.25 / -7.05 / -6.84 (5) | -9.09 / -6.97 / -6.30 (5) | -14.40 / -14.40 / -10.28 (5) | depends on the copy |
| `duel:seed=35` | -8.79 / -8.39 / -7.99 (2) | -8.73 / -8.32 / -7.91 (2) | -14.88 / -14.88 / -14.88 (5) | depends on the copy |
| `duel:seed=53` | -14.88 / -7.84 / -7.64 (5) | -14.88 / -7.78 / -7.57 (5) | -7.96 / -7.87 / -7.24 (5) | depends on the copy |
| `duel:seed=56` | -8.34 / -8.11 / -7.87 (2) | -9.48 / -8.09 / -6.71 (2) | -14.88 / -14.88 / -14.88 (5) | depends on the copy |
| `duel:seed=64` | -8.66 / -8.42 / -7.95 (5) | -9.20 / -8.18 / -7.97 (5) | -14.70 / -14.70 / -14.70 (5) | depends on the copy |
| `duel:seed=68` | -7.50 / -7.31 / -6.96 (5) | -7.79 / -7.36 / -7.09 (5) | -14.40 / -14.40 / -14.40 (5) | depends on the copy |
| `duel:seed=9` | -10.02 / -8.87 / -7.54 (5) | -14.57 / -9.08 / -8.03 (5) | -14.57 / -14.57 / -14.57 (5) | depends on the copy |
| `goofspiel:4:order=random:info=winners:payoff=points` | -7.04 / -7.04 / -7.04 (1) | -7.27 / -7.27 / -7.27 (1) | -13.49 / -13.49 / -13.49 (3) | loss in every copy |
| `leduc+noise:0.1:953+skew:2:122` | -13.28 / -13.28 / -7.50 (5) | -13.28 / -13.28 / -5.31 (5) | -6.20 / -6.09 / -5.96 (5) | depends on the copy |
| `leduc+reveal:0.1` | -13.28 / -10.66 / -8.04 (2) | -13.28 / -13.28 / -13.28 (2) | -13.28 / -13.28 / -13.28 (5) | depends on the copy |
| `signal:seed=30` | -13.62 / -9.35 / -6.71 (5) | -13.62 / -9.71 / -5.24 (5) | -13.62 / -13.62 / -13.62 (5) | depends on the copy |
| `signal:seed=34` | -13.22 / -7.38 / -6.92 (5) | -10.20 / -8.89 / -7.33 (5) | -13.22 / -13.22 / -13.22 (5) | depends on the copy |
| `signal:seed=5` | -13.40 / -10.73 / -8.06 (2) | -13.40 / -13.40 / -13.40 (2) | -13.40 / -13.40 / -13.40 (5) | depends on the copy |
| `signal:seed=554+mistake:30:1:257` | -12.92 / -12.92 / -6.95 (5) | -9.20 / -8.25 / -7.27 (5) | -12.92 / -12.92 / -8.44 (5) | depends on the copy |
| `signal:seed=9` | -10.63 / -9.26 / -7.96 (5) | -9.65 / -9.15 / -7.21 (5) | -6.67 / -6.33 / -4.99 (5) | depends on the copy |

GROW 10x behind UCF in every copy on these games: 7 (`duel:seed=24`, `duel:seed=35`, `duel:seed=56`, `duel:seed=64`, `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=34`); by medians: 10.

## The 14 hard games at 100,000 (5 copies each)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| GROWOFF / UCF, hard 14 | 14 | 0.336 | 0.0505 to 2.94 | 80% | 2 / 0 | 0 / 0 | 2 / 3 |

| Game | GROWOFF | UCF | GROW (topic 14, one run) | Outcome | GROWOFF copies at the rel2 floor |
|---|---|---|---|---|---|
| `duel:seed=53` | -14.88 / -14.88 / -7.77 (5) | -14.88 / -7.24 / -7.24 (5) | -14.88 | depends on the copy | 4 of 5 |
| `leduc:cap=1` | -13.55 / -13.55 / -13.55 (5) | -13.55 / -13.55 / -13.55 (5) | -13.55 | depends on the copy | 5 of 5 |
| `leduc+skew:2:883+drop:0.25:838` | -13.28 / -13.28 / -13.28 (5) | -13.28 / -13.28 / -13.28 (5) | -13.28 | depends on the copy | 5 of 5 |
| `signal:seed=30` | -13.62 / -13.62 / -6.71 (5) | -13.62 / -13.62 / -13.62 (5) | -9.71 | depends on the copy | 3 of 5 |
| `leduc:bets=2-2` | -13.44 / -13.44 / -13.44 (5) | -13.44 / -13.44 / -13.44 (5) | -13.44 | depends on the copy | 5 of 5 |
| `signal:seed=34` | -13.22 / -13.22 / -8.31 (5) | -13.22 / -13.22 / -13.22 (5) | -9.00 | depends on the copy | 3 of 5 |
| `leduc+noise:0.1:953+skew:2:122` | -13.28 / -13.28 / -7.52 (5) | -6.28 / -6.19 / -5.97 (5) | -13.28 | win in every copy | 3 of 5 |
| `duel:seed=27` | -9.78 / -9.04 / -8.60 (5) | -14.40 / -9.06 / -8.80 (5) | -9.14 | depends on the copy | 0 of 5 |
| `signal:seed=9` | -13.40 / -13.40 / -9.47 (5) | -6.71 / -6.33 / -5.92 (5) | -9.90 | win in every copy | 4 of 5 |
| `signal:seed=63` | -13.44 / -13.44 / -8.92 (5) | -13.44 / -13.44 / -13.44 (5) | -13.44 | depends on the copy | 4 of 5 |
| `signal:seed=5` | -13.40 / -13.40 / -7.60 (5) | -13.40 / -13.40 / -13.40 (5) | -13.40 | depends on the copy | 4 of 5 |
| `duel:seed=51` | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 | depends on the copy | 5 of 5 |
| `signal:seed=890+skew:1:891` | -13.17 / -13.17 / -13.17 (5) | -13.17 / -13.17 / -13.17 (5) | -13.17 | depends on the copy | 5 of 5 |
| `signal:seed=19` | -13.28 / -13.28 / -13.28 (5) | -13.28 / -13.28 / -13.28 (5) | -13.28 | depends on the copy | 5 of 5 |

## The deciding game

- `leduc+noise:0.1:953+skew:2:122` at 50,000: GROWOFF -13.28 / -13.28 / -7.50 (5), 3 of 5 copies at -13 or better; UCF -6.20 / -6.09 / -5.96 (5).
- `leduc+noise:0.1:953+skew:2:122` at 100,000: GROWOFF -13.28 / -13.28 / -7.52 (5), 3 of 5 copies at -13 or better; UCF -6.28 / -6.19 / -5.97 (5).
