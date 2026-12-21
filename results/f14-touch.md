# Topic 14 follow-up 4: infosets growth touches early

Written by `experiments/f14_touch.py` (method in its docstring).

| Game | Infosets | Window | UCF lifted / shrunk | GROW grown / lifted / shrunk | GROWOFF grown / lifted / shrunk |
|---|---|---|---|---|---|
| `leduc+noise:0.1:953+skew:2:122` | 288 | 1-50 | 34 / 40 | 15 / 49 / 51 | 11 / 45 / 46 |
| `leduc+noise:0.1:953+skew:2:122` | 288 | 1001-1050 | 0 / 0 | 24 / 0 / 4 | 14 / 39 / 40 |
| `signal:seed=9` | 928 | 1-50 | 77 / 86 | 66 / 138 / 110 | 55 / 129 / 105 |
| `signal:seed=9` | 928 | 1001-1050 | 0 / 2 | 118 / 59 / 51 | 110 / 20 / 44 |
| `duel:seed=53` | 6 | 1-50 | 0 / 0 | 3 / 3 / 0 | 3 / 3 / 0 |
| `duel:seed=53` | 6 | 1001-1050 | 0 / 0 | 1 / 2 / 0 | 1 / 0 / 0 |
| `duel:seed=24` | 4 | 1-50 | 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| `duel:seed=24` | 4 | 1001-1050 | 0 / 0 | 1 / 0 / 0 | 0 / 2 / 0 |
| `duel:seed=64` | 6 | 1-50 | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| `duel:seed=64` | 6 | 1001-1050 | 0 / 0 | 3 / 1 / 0 | 5 / 1 / 1 |
| `leduc` | 288 | 1-50 | 34 / 35 | 10 / 43 / 41 | 5 / 39 / 41 |
| `leduc` | 288 | 1001-1050 | 0 / 1 | 52 / 59 / 13 | 42 / 67 / 68 |
| `signal:seed=19` | 704 | 1-50 | 48 / 75 | 7 / 75 / 79 | 5 / 74 / 79 |
| `signal:seed=19` | 704 | 1001-1050 | 0 / 1 | 28 / 5 / 15 | 26 / 5 / 14 |
| `leduc:suits=3` | 288 | 1-50 | 11 / 14 | 2 / 16 / 16 | 2 / 16 / 16 |
| `leduc:suits=3` | 288 | 1001-1050 | 30 / 13 | 59 / 18 / 29 | 51 / 55 / 72 |
| `leduc:ranks=9+mistake:10:0.5` | 2484 | 1-50 | 74 / 93 | 110 / 184 / 154 | 93 / 146 / 97 |
| `leduc:ranks=9+mistake:10:0.5` | 2484 | 1001-1050 | 0 / 7 | 325 / 48 / 87 | 352 / 469 / 419 |
