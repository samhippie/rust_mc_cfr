# Topic 14 follow-up 2: APCFR+'s alpha in place of the gain's hold on the guess, inside UCF

Written by `analysis/f14_apc.py` (methods in its docstring). Scores: log10 min(average, last iterate) NashConv at the budget, floored at 2e-15 x range (rel2). UCF's copies: shifted payoffs, plain scoring (rep-*) or scaled, precise (f09-sens); APC's: scaled, precise.

## Screen on half A at 5,000

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| APC5 / UCF, half A | 96 | 24.5 | 19.2 to 30.7 | 0% | 0 / 22 | 16 / 19 | 0 / 0 |
| APC9 / UCF, half A | 96 | 23.8 | 19.2 to 28.9 | 0% | 0 / 22 | 18 / 20 | 0 / 0 |

Chosen: **APC9** (lower ratio to UCF on half A).

Diagnostics on half A (one copy each, the game itself): NOGUESS is UCF with the gain's hold on the guess off and nothing in its place (full prediction); APC9-alone is `pdcfr+/apc:9` + T, APCFR+'s alpha without UCF's gain and pace.

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| APC9 / NOGUESS, half A | 96 | 0.212 | 0.198 to 0.227 | 100% | 24 / 3 | 1 / 1 | 11 / 13 |
| NOGUESS / UCF, half A | 96 | 112 | 91.4 to 133 | 0% | 0 / 31 | 29 / 29 | 0 / 0 |
| APC9-alone / UCF, half A | 96 | 2.78 | 2.26 to 3.3 | 0% | 1 / 14 | 9 / 11 | 0 / 1 |
| APC9 / APC9-alone, half A | 96 | 8.56 | 8 to 9.16 | 0% | 2 / 22 | 17 / 17 | 2 / 2 |

## Half B at 5,000 (96 games)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| APC9 / UCF, half B | 96 | 63.4 | 49.3 to 81 | 0% | 0 / 28 | 20 / 24 | 0 / 0 |

Lost in every copy: `duel:seed=24`, `duel:seed=27`, `duel:seed=31`, `duel:seed=35`, `duel:seed=38`, `duel:seed=4`, `duel:seed=51`, `duel:seed=64`, `duel:seed=65`, `duel:seed=9`, `duel:seed=932+reveal:0.7`, `goofspiel:4:order=random:info=winners:payoff=points`, `goofspiel:5:order=fixed:info=winners:payoff=points`, `goofspiel:5:order=fixed:info=winners:payoff=winloss`, `leduc+reveal:0.1+dup:2:0.5:930`, `leduc:cap=1`, `leduc:ranks=4`, `leduc:suits=3`, `signal:seed=20`, `signal:seed=22`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, `signal:seed=29`, `signal:seed=30`, `signal:seed=34`, `signal:seed=44`, `signal:seed=5`, `signal:seed=63`, `signal:seed=890+skew:1:891`; won in every copy: none.

## The sensitive seven at 50,000 (5 copies each, same scales)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| APC9 / UCF, sensitive seven | 7 | 2.97e+04 | 4.08e+03 to 2.62e+05 | 0% | 1 / 5 | 4 / 6 | 0 / 0 |

| Game | APC9: lowest / median / highest (copies) | UCF | Outcome |
|---|---|---|---|
| `leduc:bets=2-2` | -6.61 / -4.45 / -4.24 (5) | -13.44 / -13.44 / -13.44 (5) | loss in every copy |
| `duel:seed=24` | -5.16 / -4.38 / -4.34 (5) | -14.40 / -10.64 / -7.93 (5) | loss in every copy |
| `signal:seed=554+mistake:30:1:257` | -6.80 / -6.19 / -5.87 (5) | -12.92 / -8.60 / -6.52 (5) | depends on the copy |
| `duel:seed=51` | -6.51 / -6.32 / -6.02 (5) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=27` | -5.06 / -4.88 / -4.86 (5) | -11.62 / -8.49 / -8.31 (5) | loss in every copy |
| `signal:seed=9` | -4.73 / -4.51 / -4.44 (5) | -6.64 / -5.89 / -4.86 (5) | loss in every copy |
| `leduc+noise:0.1:953+skew:2:122` | -6.64 / -6.51 / -6.40 (5) | -6.20 / -6.13 / -5.89 (5) | win in every copy |

## The 61 cheaper stalled games at 50,000 (APC one copy, the game itself; UCF 5)

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| APC9 / UCF, the 61 | 61 | 1.61e+04 | 1.21e+04 to 2.19e+04 | 0% | 1 / 36 | 33 / 35 | 0 / 0 |

| Game | APC9 | UCF | Outcome |
|---|---|---|---|
| `duel:seed=10` | -5.26 / -5.26 / -5.26 (1) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=24` | -4.38 / -4.38 / -4.38 (1) | -14.40 / -14.40 / -10.28 (5) | loss in every copy |
| `duel:seed=27` | -5.06 / -5.06 / -5.06 (1) | -14.40 / -8.49 / -7.97 (5) | loss in every copy |
| `duel:seed=31` | -14.23 / -14.23 / -14.23 (1) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=35` | -8.20 / -8.20 / -8.20 (1) | -14.88 / -14.88 / -14.88 (5) | loss in every copy |
| `duel:seed=38` | -12.63 / -12.63 / -12.63 (1) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=51` | -6.37 / -6.37 / -6.37 (1) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=55` | -6.58 / -6.58 / -6.58 (1) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=56` | -5.40 / -5.40 / -5.40 (1) | -14.88 / -14.88 / -14.88 (5) | loss in every copy |
| `duel:seed=64` | -7.29 / -7.29 / -7.29 (1) | -14.70 / -14.70 / -14.70 (5) | loss in every copy |
| `duel:seed=65` | -6.08 / -6.08 / -6.08 (1) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=68` | -6.18 / -6.18 / -6.18 (1) | -14.40 / -14.40 / -14.40 (5) | loss in every copy |
| `duel:seed=9` | -7.72 / -7.72 / -7.72 (1) | -14.57 / -14.57 / -14.57 (5) | loss in every copy |
| `leduc` | -4.30 / -4.30 / -4.30 (1) | -13.28 / -13.28 / -13.28 (5) | loss in every copy |
| `leduc+noise:0.1:953+skew:2:122` | -6.51 / -6.51 / -6.51 (1) | -6.20 / -6.09 / -5.96 (5) | win in every copy |
| `leduc+reveal:0.1` | -6.01 / -6.01 / -6.01 (1) | -13.28 / -13.28 / -13.28 (5) | loss in every copy |
| `leduc:bets=2-2` | -4.45 / -4.45 / -4.45 (1) | -13.44 / -13.44 / -13.44 (5) | loss in every copy |
| `leduc:ranks=4` | -4.72 / -4.72 / -4.72 (1) | -13.28 / -13.28 / -13.28 (5) | loss in every copy |
| `leduc:ranks=5` | -4.62 / -4.62 / -4.62 (1) | -13.28 / -13.28 / -13.28 (5) | loss in every copy |
| `leduc:suits=3` | -4.00 / -4.00 / -4.00 (1) | -13.28 / -13.28 / -13.28 (5) | loss in every copy |
| `signal:seed=1` | -6.58 / -6.58 / -6.58 (1) | -13.70 / -13.70 / -13.70 (5) | loss in every copy |
| `signal:seed=19` | -5.29 / -5.29 / -5.29 (1) | -13.28 / -13.28 / -13.28 (5) | loss in every copy |
| `signal:seed=22` | -6.52 / -6.52 / -6.52 (1) | -13.17 / -13.17 / -13.17 (5) | loss in every copy |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -6.47 / -6.47 / -6.47 (1) | -12.92 / -12.92 / -7.01 (5) | loss in every copy |
| `signal:seed=30` | -5.78 / -5.78 / -5.78 (1) | -13.62 / -13.62 / -13.62 (5) | loss in every copy |
| `signal:seed=34` | -4.32 / -4.32 / -4.32 (1) | -13.22 / -13.22 / -13.22 (5) | loss in every copy |
| `signal:seed=37` | -9.26 / -9.26 / -9.26 (1) | -13.62 / -13.62 / -13.62 (5) | loss in every copy |
| `signal:seed=44` | -7.95 / -7.95 / -7.95 (1) | -13.55 / -13.55 / -13.55 (5) | loss in every copy |
| `signal:seed=48` | -4.13 / -4.13 / -4.13 (1) | -13.55 / -13.55 / -13.55 (5) | loss in every copy |
| `signal:seed=49` | -6.63 / -6.63 / -6.63 (1) | -13.19 / -13.19 / -13.19 (5) | loss in every copy |
| `signal:seed=533+noise:0.3:898` | -5.42 / -5.42 / -5.42 (1) | -13.70 / -13.70 / -13.70 (5) | loss in every copy |
| `signal:seed=54` | -4.58 / -4.58 / -4.58 (1) | -13.44 / -13.44 / -13.44 (5) | loss in every copy |
| `signal:seed=554+mistake:30:1:257` | -6.19 / -6.19 / -6.19 (1) | -12.92 / -12.92 / -8.44 (5) | loss in every copy |
| `signal:seed=6` | -5.16 / -5.16 / -5.16 (1) | -13.12 / -13.12 / -13.12 (5) | loss in every copy |
| `signal:seed=63` | -4.90 / -4.90 / -4.90 (1) | -13.44 / -13.44 / -13.44 (5) | loss in every copy |
| `signal:seed=890+skew:1:891` | -5.49 / -5.49 / -5.49 (1) | -13.17 / -13.17 / -13.17 (5) | loss in every copy |
| `signal:seed=9` | -4.73 / -4.73 / -4.73 (1) | -6.67 / -6.33 / -4.99 (5) | loss in every copy |

## signal:seed=9 at 100,000 (8 copies each; results/f14-sig9-9.csv)

| Rule | lowest / median / highest (copies), rel2 | average alone, rel2 | copies at -7 or better |
|---|---|---|---|
| UCF | -6.63 / -6.28 / -6.07 (8) | -6.63 / -6.28 / -6.07 (8) | 0 of 8 |
| APC9 | -5.86 / -4.69 / -4.52 (8) | -5.86 / -4.69 / -4.52 (8) | 0 of 8 |

APC9 loses in every copy against UCF.

