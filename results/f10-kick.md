# Topic 10 follow-up 5: cycle attribution by intervention

Written by `analysis/f10_kick.py` (definitions in its docstring) from `results/f10-kick-identity.csv.gz` and `f10-kick-swing.csv.gz`.

## Bit identity

| trajectory | check | passes | rows | largest difference |
|---|---|---|---|---|
| leduc:ranks=9+mistake:10:0.5 | unkicked, run twice | all | 492940 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 0.5 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 0.5: every other infoset at 1000 | 1000 | 7038 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 0.5: its regrets at 1000 over unkicked, largest distance from 0.5 | 1000 | 1 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 0.5 against unkicked | after 1000 | 422520 | 1286 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 0.5 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 0.5: every other infoset at 1000 | 1000 | 7039 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 0.5: its regrets at 1000 over unkicked, largest distance from 0.5 | 1000 | 2 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 0.5 against unkicked | after 1000 | 422520 | 1287.18 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 2 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 2: every other infoset at 1000 | 1000 | 7038 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 2: its regrets at 1000 over unkicked, largest distance from 2 | 1000 | 1 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 2098 by 2 against unkicked | after 1000 | 422520 | 1287.4 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 2 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 2: every other infoset at 1000 | 1000 | 7039 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 2: its regrets at 1000 over unkicked, largest distance from 2 | 1000 | 2 | 0 |
| leduc:ranks=9+mistake:10:0.5 | kick at 307 by 2 against unkicked | after 1000 | 422520 | 1287.28 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | unkicked, run twice | all | 492940 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 0.5 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 0.5: every other infoset at 1000 | 1000 | 7038 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 0.5: its regrets at 1000 over unkicked, largest distance from 0.5 | 1000 | 2 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 0.5 against unkicked | after 1000 | 422520 | 45.8428 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 0.5 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 0.5: every other infoset at 1000 | 1000 | 7039 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 0.5: its regrets at 1000 over unkicked, largest distance from 0.5 | 1000 | 2 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 0.5 against unkicked | after 1000 | 422520 | 53.5806 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 2 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 2: every other infoset at 1000 | 1000 | 7038 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 2: its regrets at 1000 over unkicked, largest distance from 2 | 1000 | 2 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 2098 by 2 against unkicked | after 1000 | 422520 | 471.065 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 2 against unkicked | before 1000 | 63378 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 2: every other infoset at 1000 | 1000 | 7039 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 2: its regrets at 1000 over unkicked, largest distance from 2 | 1000 | 2 | 0 |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | kick at 307 by 2 against unkicked | after 1000 | 422520 | 179.147 |
| leduc:bets=2-2 | unkicked, run twice | all | 47040 | 0 |
| leduc:bets=2-2 | kick at 254 by 0.5 against unkicked | before 10000 | 6048 | 0 |
| leduc:bets=2-2 | kick at 254 by 0.5: every other infoset at 10000 | 10000 | 670 | 0 |
| leduc:bets=2-2 | kick at 254 by 0.5: its regrets at 10000 over unkicked, largest distance from 0.5 | 10000 | 2 | 0 |
| leduc:bets=2-2 | kick at 254 by 0.5 against unkicked | after 10000 | 40320 | 24.8861 |
| leduc:bets=2-2 | kick at 16 by 0.5 against unkicked | before 10000 | 6048 | 0 |
| leduc:bets=2-2 | kick at 16 by 0.5: every other infoset at 10000 | 10000 | 670 | 0 |
| leduc:bets=2-2 | kick at 16 by 0.5: its regrets at 10000 over unkicked, largest distance from 0.5 | 10000 | 2 | 0 |
| leduc:bets=2-2 | kick at 16 by 0.5 against unkicked | after 10000 | 40320 | 45.1337 |
| leduc:bets=2-2 x1.0000000001 | kick at 254 by 0.5 against unkicked | before 10000 | 6048 | 0 |
| leduc:bets=2-2 x1.0000000001 | kick at 254 by 0.5: every other infoset at 10000 | 10000 | 670 | 0 |
| leduc:bets=2-2 x1.0000000001 | kick at 254 by 0.5: its regrets at 10000 over unkicked, largest distance from 0.5 | 10000 | 2 | 0 |
| leduc:bets=2-2 x1.0000000001 | kick at 254 by 0.5 against unkicked | after 10000 | 40320 | 20.1807 |
| leduc:bets=2-2 x1.0000000001 | kick at 16 by 0.5 against unkicked | before 10000 | 6048 | 0 |
| leduc:bets=2-2 x1.0000000001 | kick at 16 by 0.5: every other infoset at 10000 | 10000 | 670 | 0 |
| leduc:bets=2-2 x1.0000000001 | kick at 16 by 0.5: its regrets at 10000 over unkicked, largest distance from 0.5 | 10000 | 2 | 0 |
| leduc:bets=2-2 x1.0000000001 | kick at 16 by 0.5 against unkicked | after 10000 | 40320 | 246.919 |

## Swing over the 50 passes after the kick, kicked over unkicked

| trajectory | kicked, by | named infosets: swing unkicked -> ratio | moving infosets | median ratio | changed 2x or more |
|---|---|---|---|---|---|
| leduc:ranks=9+mistake:10:0.5 | 2098, 0.5 | 2098: 0.043 -> 1.53, 307: 0.49 -> 1.10, 99: 0.52 -> 1.14 | 638 | 1.12 | 22% |
| leduc:ranks=9+mistake:10:0.5 | 307, 0.5 | 2098: 0.043 -> 0.99, 307: 0.49 -> 1.06, 99: 0.52 -> 0.96 | 638 | 1.00 | 8% |
| leduc:ranks=9+mistake:10:0.5 | 2098, 2 | 2098: 0.043 -> 0.58, 307: 0.49 -> 0.91, 99: 0.52 -> 0.89 | 638 | 0.95 | 18% |
| leduc:ranks=9+mistake:10:0.5 | 307, 2 | 2098: 0.043 -> 1.00, 307: 0.49 -> 0.99, 99: 0.52 -> 1.02 | 638 | 0.99 | 7% |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | 2098, 0.5 | 2098: 0.048 -> 1.41, 307: 0.5 -> 1.10, 99: 0.54 -> 1.05 | 693 | 1.29 | 29% |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | 307, 0.5 | 2098: 0.048 -> 0.98, 307: 0.5 -> 1.05, 99: 0.54 -> 0.97 | 693 | 0.99 | 3% |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | 2098, 2 | 2098: 0.048 -> 0.60, 307: 0.5 -> 0.89, 99: 0.54 -> 0.92 | 693 | 0.90 | 12% |
| leduc:ranks=9+mistake:10:0.5 x0.9999999999 | 307, 2 | 2098: 0.048 -> 0.99, 307: 0.5 -> 0.99, 99: 0.54 -> 0.99 | 693 | 1.00 | 4% |
| leduc:bets=2-2 | 254, 0.5 | 254: 0.0013 -> 1.05, 16: 0.00018 -> 0.68 | 57 | 1.00 | 0% |
| leduc:bets=2-2 | 16, 0.5 | 254: 0.0013 -> 0.93, 16: 0.00018 -> 1.14 | 57 | 1.02 | 0% |
| leduc:bets=2-2 x1.0000000001 | 254, 0.5 | 254: 0.0012 -> 1.06, 16: 8.9e-05 -> 1.03 | 57 | 1.04 | 0% |
| leduc:bets=2-2 x1.0000000001 | 16, 0.5 | 254: 0.0012 -> 1.01, 16: 8.9e-05 -> 1.33 | 57 | 1.06 | 0% |

