# Topic 33: one kick on ordinary games

234 games, UCF on 4 copies. Ranges from 0.667 to 200.

## The new games at 20,000: against UCF on copies 3 and 4

| Games | Rule | Ratio, cut at 1e-13 | at 1e-11 | at 2e-15 | Runs solved: it, UCF | Over 10x better / worse | Better / worse in both copies |
|---|---|---|---|---|---|---|---|
| main (194) | UCF, copies 1 and 2 | **0.95 (0.82 to 1.06)** | 0.97 (0.89 to 1.04) | 0.94 (0.79 to 1.09) | 94.6%, 94.3% | 2 / 1 | 2 / 0 |
| main (194) | kick | **0.69 (0.47 to 0.93)** | 0.77 (0.60 to 0.95) | 0.63 (0.40 to 0.93) | 96.6%, 94.3% | 8 / 2 | 6 / 2 |
| main (194) | kick 1000 | **0.69 (0.47 to 0.96)** | 0.77 (0.60 to 0.97) | 0.66 (0.41 to 1.00) | 96.9%, 94.3% | 8 / 2 | 7 / 1 |
| main (194) | late KEEP | **0.76 (0.53 to 1.02)** | 0.83 (0.64 to 1.03) | 0.71 (0.45 to 1.03) | 96.4%, 94.3% | 6 / 3 | 6 / 5 |
| main, not solved by UCF at 5,000 (14) | UCF, copies 1 and 2 | **0.48 (0.07 to 2.41)** | 0.63 (0.19 to 1.73) | 0.41 (0.04 to 3.21) | 25.0%, 21.4% | 2 / 1 | 2 / 0 |
| main, not solved by UCF at 5,000 (14) | kick | **0.01 (0.00 to 0.28)** | 0.03 (0.00 to 0.36) | 0.00 (0.00 to 0.24) | 53.6%, 21.4% | 8 / 2 | 6 / 2 |
| main, not solved by UCF at 5,000 (14) | kick 1000 | **0.01 (0.00 to 0.43)** | 0.03 (0.00 to 0.56) | 0.00 (0.00 to 0.38) | 57.1%, 21.4% | 8 / 2 | 7 / 1 |
| main, not solved by UCF at 5,000 (14) | late KEEP | **0.02 (0.00 to 1.35)** | 0.07 (0.00 to 1.35) | 0.01 (0.00 to 1.43) | 50.0%, 21.4% | 6 / 3 | 6 / 5 |
| other families (40) | UCF, copies 1 and 2 | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 0.97 (0.92 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |
| other families (40) | kick | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |
| other families (40) | kick 1000 | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |
| other families (40) | late KEEP | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |

| Family | UCF, copies 1 and 2 | kick | kick 1000 | late KEEP |
|---|---|---|---|---|
| duel (57) | 0.82 (0.56 to 1.00) | 0.78 (0.40 to 1.23) | 0.72 (0.36 to 1.14) | 0.83 (0.40 to 1.49) |
| signal (80) | 1.00 (1.00 to 1.00) | 0.83 (0.58 to 1.00) | 0.83 (0.58 to 1.00) | 0.83 (0.58 to 1.00) |
| liars-dice (17) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| leduc (40) | 1.03 (0.68 to 1.57) | 0.33 (0.09 to 1.03) | 0.37 (0.10 to 1.36) | 0.48 (0.15 to 1.23) |

UCF, copies 1 and 2: worse on `leduc:cap=1+mistake:100:0.25:4252` +2.5, `leduc:cap=1+mistake:30:0.5:6725` +0.4; better on `duel:seed=8403` -4.5, `leduc:bets=1-3+skew:2:3440+noise:0.1:1113` -2.3.

kick: worse on `leduc:cap=1+mistake:100:0.25:4252` +3.4, `duel:seed=8403` +1.8, `duel:seed=3362` +0.8, `duel:seed=7770` +0.4; better on `duel:seed=1779` -6.6, `signal:seed=2003` -6.3, `leduc:bets=2-2+skew:0.5:9487` -6.2, `leduc:cap=1+noise:0.03:3357` -5.7, `leduc:cap=1+mistake:30:0.5:6725` -5.2, `leduc+skew:2:3876` -3.2.

kick 1000: worse on `leduc:cap=1+mistake:100:0.25:4252` +5.5, `duel:seed=8403` +1.1, `duel:seed=3362` +0.6, `duel:seed=7770` +0.4; better on `duel:seed=1779` -6.6, `signal:seed=2003` -6.3, `leduc:bets=2-2+skew:0.5:9487` -6.2, `leduc:cap=1+noise:0.03:3357` -5.7, `leduc:cap=1+mistake:30:0.5:6725` -5.0, `leduc+skew:2:3876` -3.5.

late KEEP: worse on `duel:seed=8403` +3.4, `leduc:cap=1+mistake:100:0.25:4252` +3.1, `duel:seed=3362` +1.1, `duel:seed=7770` +0.7, `duel:seed=9170` +0.7; better on `duel:seed=1779` -6.6, `signal:seed=2003` -6.3, `leduc:cap=1+noise:0.03:3357` -5.7, `leduc:cap=1+mistake:30:0.5:6725` -5.2, `leduc:bets=2-2+skew:0.5:9487` -4.9, `duel:seed=6012` -3.8.

## The new games at 50,000: against UCF on copies 3 and 4

| Games | Rule | Ratio, cut at 1e-13 | at 1e-11 | at 2e-15 | Runs solved: it, UCF | Over 10x better / worse | Better / worse in both copies |
|---|---|---|---|---|---|---|---|
| main (194) | UCF, copies 1 and 2 | **1.04 (0.99 to 1.12)** | 1.03 (0.99 to 1.08) | 1.06 (0.99 to 1.18) | 96.1%, 96.4% | 0 / 2 | 0 / 0 |
| main (194) | kick | **0.80 (0.60 to 1.00)** | 0.85 (0.71 to 0.98) | 0.76 (0.53 to 1.03) | 97.7%, 96.4% | 6 / 2 | 3 / 2 |
| main (194) | kick 1000 | **0.80 (0.60 to 1.01)** | 0.85 (0.71 to 0.99) | 0.77 (0.53 to 1.05) | 97.7%, 96.4% | 6 / 2 | 4 / 3 |
| main (194) | late KEEP | **0.90 (0.66 to 1.20)** | 0.94 (0.77 to 1.15) | 0.87 (0.59 to 1.26) | 97.2%, 96.4% | 5 / 3 | 3 / 5 |
| main, not solved by UCF at 5,000 (14) | UCF, copies 1 and 2 | **1.68 (0.85 to 4.65)** | 1.46 (0.90 to 2.78) | 2.22 (0.89 to 8.31) | 46.4%, 50.0% | 0 / 2 | 0 / 0 |
| main, not solved by UCF at 5,000 (14) | kick | **0.04 (0.00 to 1.05)** | 0.10 (0.01 to 0.68) | 0.02 (0.00 to 1.53) | 67.9%, 50.0% | 6 / 2 | 3 / 2 |
| main, not solved by UCF at 5,000 (14) | kick 1000 | **0.04 (0.00 to 1.28)** | 0.11 (0.01 to 0.83) | 0.03 (0.00 to 2.24) | 67.9%, 50.0% | 6 / 2 | 4 / 3 |
| main, not solved by UCF at 5,000 (14) | late KEEP | **0.22 (0.00 to 16.42)** | 0.42 (0.03 to 8.29) | 0.14 (0.00 to 30.59) | 60.7%, 50.0% | 5 / 3 | 3 / 5 |
| other families (40) | UCF, copies 1 and 2 | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 0.97 (0.92 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |
| other families (40) | kick | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |
| other families (40) | kick 1000 | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |
| other families (40) | late KEEP | **1.00 (1.00 to 1.00)** | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 100.0%, 100.0% | 0 / 0 | 0 / 0 |

| Family | UCF, copies 1 and 2 | kick | kick 1000 | late KEEP |
|---|---|---|---|---|
| duel (57) | 0.99 (0.96 to 1.03) | 1.13 (0.88 to 1.55) | 1.14 (0.85 to 1.64) | 1.43 (0.85 to 2.88) |
| signal (80) | 1.00 (1.00 to 1.00) | 0.84 (0.60 to 1.00) | 0.84 (0.60 to 1.00) | 0.84 (0.60 to 1.00) |
| liars-dice (17) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) |
| leduc (40) | 1.21 (0.97 to 1.76) | 0.39 (0.14 to 0.86) | 0.39 (0.14 to 0.87) | 0.50 (0.18 to 1.06) |

UCF, copies 1 and 2: worse on `leduc:cap=1+noise:0.03:3357` +2.6, `leduc:cap=1+mistake:30:0.5:6725` +1.1; better on `duel:seed=3362` -0.3.

kick: worse on `duel:seed=8403` +3.0, `duel:seed=3362` +1.6; better on `leduc:bets=2-2+skew:0.5:9487` -6.3, `signal:seed=2003` -6.0, `leduc:cap=1+mistake:30:0.5:6725` -4.5, `leduc+skew:2:3876` -3.1, `leduc:cap=1+noise:0.03:3357` -2.5, `duel:seed=6012` -1.5.

kick 1000: worse on `duel:seed=8403` +3.5, `duel:seed=3362` +1.2, `duel:seed=7770` +0.5; better on `leduc:bets=2-2+skew:0.5:9487` -6.3, `signal:seed=2003` -6.0, `leduc:cap=1+mistake:30:0.5:6725` -4.5, `leduc+skew:2:3876` -3.4, `leduc:cap=1+noise:0.03:3357` -2.5, `duel:seed=6012` -2.0.

late KEEP: worse on `duel:seed=8403` +7.1, `duel:seed=3362` +2.9, `leduc:cap=1+mistake:100:0.25:4252` +1.2, `duel:seed=9170` +0.8, `duel:seed=7770` +0.4; better on `leduc:bets=2-2+skew:0.5:9487` -6.3, `signal:seed=2003` -6.0, `leduc:cap=1+mistake:30:0.5:6725` -4.5, `leduc:cap=1+noise:0.03:3357` -2.5, `duel:seed=6012` -2.4.

## On the way: ratio to UCF on the 194 games, cut at 1e-13

Every arm is UCF itself until its kick or first growth. In brackets the interval over games, then the share of runs solved.

| Iterations | UCF solved | UCF, copies 1 and 2 | kick | kick 1000 | late KEEP |
|---|---|---|---|---|---|
| 1,000 | 79.9% | 0.98 (0.93 to 1.04), 79.9% | 1.00 (1.00 to 1.00), 79.9% | 1.00 (1.00 to 1.00), 79.9% | 1.00 (1.00 to 1.00), 79.9% |
| 2,000 | 86.9% | 0.94 (0.84 to 1.01), 86.9% | 1.00 (1.00 to 1.00), 86.9% | 1.22 (0.96 to 1.58), 84.3% | 1.00 (1.00 to 1.00), 86.9% |
| 3,000 | 89.2% | 0.96 (0.86 to 1.03), 89.4% | 1.00 (1.00 to 1.00), 89.2% | 1.00 (0.72 to 1.44), 87.6% | 1.00 (1.00 to 1.00), 89.2% |
| 5,000 | 91.5% | 0.88 (0.71 to 1.01), 92.8% | 1.00 (1.00 to 1.00), 91.5% | 0.82 (0.55 to 1.16), 92.0% | 1.00 (1.00 to 1.00), 91.5% |
| 7,000 | 92.8% | 0.99 (0.95 to 1.01), 92.8% | 0.84 (0.68 to 0.98), 93.3% | 0.83 (0.59 to 1.11), 92.8% | 0.91 (0.76 to 1.01), 93.3% |
| 10,000 | 93.0% | 1.01 (0.95 to 1.07), 93.0% | 0.77 (0.56 to 0.99), 95.1% | 0.71 (0.49 to 0.98), 95.4% | 0.82 (0.65 to 0.99), 94.1% |
| 14,000 | 93.8% | 0.99 (0.87 to 1.15), 93.6% | 0.68 (0.46 to 0.95), 96.4% | 0.69 (0.46 to 1.00), 96.9% | 0.81 (0.59 to 1.05), 94.8% |
| 20,000 | 94.3% | 0.95 (0.82 to 1.06), 94.6% | 0.69 (0.47 to 0.93), 96.6% | 0.69 (0.47 to 0.96), 96.9% | 0.76 (0.53 to 1.02), 96.4% |
| 35,000 | 95.6% | 1.06 (0.97 to 1.17), 95.4% | 0.80 (0.61 to 1.01), 97.4% | 0.81 (0.61 to 1.03), 97.4% | 0.87 (0.65 to 1.15), 97.2% |
| 50,000 | 96.4% | 1.04 (0.99 to 1.12), 96.1% | 0.80 (0.60 to 1.00), 97.7% | 0.80 (0.60 to 1.01), 97.7% | 0.90 (0.66 to 1.20), 97.2% |

## P4: games where UCF is stuck (above 1e-8 on copies 1 and 2 at 50,000)

7 games.

| Game | UCF, copies 1 and 2 | UCF, copies 3 and 4 | kick | kick 1000 | late KEEP |
|---|---|---|---|---|---|
| `duel:seed=7770` | -7.7, -7.7 | -7.7, -7.4 | -7.7, -7.5 | -6.8, -7.5 | -7.1, -7.4 |
| `duel:seed=9170` | -7.7, -7.6 | -7.6, -7.7 | -7.6, -7.9 | -7.4, -7.4 | -6.5, -7.0 |
| `leduc+skew:2:3876` | -6.9, -7.1 | -6.5, -7.2 | -13.0, -6.9 | -13.0, -7.5 | -6.5, -7.3 |
| `leduc:bets=2-2+skew:0.5:9487` | -6.7, -7.0 | -6.8, -6.6 | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0 |
| `leduc:cap=1+mistake:30:0.5:6725` | -7.1, -7.7 | -7.2, -9.8 | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0 |
| `leduc:cap=1+noise:0.03:3357` | -7.9, -7.9 | -7.9, -13.0 | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=2003` | -7.1, -7.1 | -7.1, -7.0 | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0 |

Orders gained on UCF, median over these games: kick 3.10 (above 0.3 on 5 of 7), kick 1000 3.43 (above 0.3 on 5 of 7), late KEEP 2.54 (above 0.3 on 4 of 7).

## P1 and P3: the two unsolved games, copies 6 to 10, at 50,000

| signal9 | copy 6 | copy 7 | copy 8 | copy 9 | copy 10 | median | solved |
|---|---|---|---|---|---|---|---|
| none | -7.8 | -7.4 | -7.1 | -6.8 | -7.3 | **-7.3** | 0 of 5 |
| kick | -14.7 | -14.7 | -14.7 | -14.7 | -14.7 | **-14.7** | 5 of 5 |
| kick 1000 | -14.7 | -14.7 | -14.7 | -14.7 | -14.7 | **-14.7** | 5 of 5 |
| back | -14.7 | -14.7 | -14.7 | -7.6 | -14.7 | **-14.7** | 4 of 5 |
| back where left | -8.1 | -7.3 | -7.2 | -14.7 | -8.4 | **-8.1** | 1 of 5 |

| leduc+noise | copy 6 | copy 7 | copy 8 | copy 9 | copy 10 | median | solved |
|---|---|---|---|---|---|---|---|
| none | -7.5 | -7.6 | -7.5 | -7.5 | -7.5 | **-7.5** | 0 of 5 |
| kick | -12.0 | -12.2 | -13.7 | -12.0 | -12.5 | **-12.2** | 5 of 5 |
| kick 1000 | -12.6 | -11.3 | -14.7 | -14.3 | -13.9 | **-13.9** | 5 of 5 |
| back | -7.8 | -7.7 | -7.4 | -7.4 | -7.6 | **-7.6** | 0 of 5 |
| back where left | -12.3 | -11.5 | -11.8 | -11.5 | -10.6 | **-11.5** | 4 of 5 |

The infosets' sums over those of the run without a kick (medians over copies): median infoset, [10% to 90%], share below half.

| Game | Rule | At 5,000 (after a kick there) | 6,000 | 6,001 | 7,000 | 10,000 |
|---|---|---|---|---|---|---|
| leduc+noise | back | 10 [10 to 10], 0% | 1 [0.1 to 1], 38% | 1 [0.1 to 1], 38% | 1 [0.38 to 2], 17% | 1 [0.37 to 1.9], 17% |
| leduc+noise | back where left | 10 [10 to 10], 0% | 1 [1 to 1], 0% | 1 [1 to 1], 0% | 1 [1 to 1], 1% | 1 [1 to 2.4], 3% |
| leduc+noise | kick | 10 [10 to 10], 0% | 10 [1 to 10], 7% | 10 [1 to 10], 7% | 10 [1 to 10], 7% | 10 [0.96 to 10], 7% |
| leduc+noise | kick 1000 | 10 [1 to 10], 8% | 10 [1 to 10], 8% | 10 [1 to 10], 8% | 10 [1 to 10], 6% | 10 [1 to 10], 5% |
| signal9 | back | 10 [10 to 10], 0% | 1 [0.1 to 1], 32% | 1 [0.1 to 1], 32% | 1 [0.5 to 2.8], 10% | 1 [0.49 to 3], 10% |
| signal9 | back where left | 10 [10 to 10], 0% | 1 [1 to 1], 0% | 1 [1 to 1], 0% | 1 [1 to 1], 0% | 1 [1 to 1], 0% |
| signal9 | kick | 10 [10 to 10], 0% | 10 [1 to 10], 6% | 10 [1 to 10], 6% | 10 [1 to 10], 6% | 10 [1.6 to 10], 3% |
| signal9 | kick 1000 | 10 [0.99 to 10], 7% | 10 [1 to 10], 7% | 10 [1 to 10], 7% | 10 [1 to 10], 7% | 10 [1 to 10], 6% |

