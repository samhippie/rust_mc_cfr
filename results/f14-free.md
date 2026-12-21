# Topic 14 follow-up 3, first step: where do FREE and the cap act?

Written by `analysis/f14_free.py` from existing rounding copies (see its docstring for files, binaries and scoring). Score: log10 min(average, last iterate) NashConv at the budget; rel2 floor 2e-15 x range, abs floor 1e-15. 'Acts': the two rules' runs differ in at least one copy. 'Matters': scores differ by more than 0.01 in some copy (rel2). 'Every copy': the first rule's worst copy beats the second's best by more than 0.01 (the lab's convention). 'Paired': same-copy differences all of one sign and above 0.01.

| Set | Pair (what differs) | Games | Acts | Matters (rel2) | Wins / losses in every copy (rel2) | (abs) | Paired wins / losses (rel2) | Ratio (rel2) | 5-95% |
|---|---|---|---|---|---|---|---|---|---|
| 192 mixed at 5,000 (5 shifted copies, plain) | UCF/UC (FREE) | 192 | 20 | 8 | 0 / 0 | 0 / 0 | 0 / 0 | 0.978 | 0.799 to 1.2 |
| 192 mixed at 5,000 (5 shifted copies, plain) | UC/UNDO (the cap) | 192 | 36 | 14 | 1 / 0 | 1 / 0 | 1 / 1 | 0.974 | 0.79 to 1.2 |
| 192 mixed at 5,000 (5 shifted copies, plain) | UCF/UNDO (cap and FREE) | 192 | 35 | 14 | 1 / 0 | 1 / 0 | 1 / 1 | 0.952 | 0.777 to 1.17 |
| 14 hard at 100,000 (5 shifted, plain) | UCF/UC (FREE) | 14 | 5 | 2 | 0 / 0 | 0 / 0 | 0 / 0 | 0.995 | 0.125 to 8.03 |
| 14 hard at 100,000 (5 shifted, plain) | UC/UNDO (the cap) | 14 | 10 | 6 | 1 / 0 | 1 / 0 | 1 / 0 | 0.212 | 0.024 to 1.94 |
| 14 hard at 100,000 (5 shifted, plain) | UCF/UNDO (cap and FREE) | 14 | 10 | 6 | 1 / 0 | 1 / 0 | 1 / 0 | 0.211 | 0.0242 to 1.89 |
| 61 stalled at 50,000 (5 shifted, plain) | UCF/UC (FREE) | 61 | 9 | 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0.873 | 0.574 to 1.33 |
| 61 stalled at 50,000 (5 shifted, plain) | UC/UNDO (the cap) | 61 | 23 | 9 | 1 / 0 | 1 / 0 | 1 / 0 | 0.807 | 0.505 to 1.26 |
| 61 stalled at 50,000 (5 shifted, plain) | UCF/UNDO (cap and FREE) | 61 | 23 | 8 | 1 / 0 | 1 / 0 | 1 / 0 | 0.704 | 0.453 to 1.05 |
| 8 heavy stalled at 50,000 (recorded + up to 2 scaled) | UCF/UC (FREE) | 8 | 2 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 | 1 to 1 |
| 8 heavy stalled at 50,000 (recorded + up to 2 scaled) | UC/UNDO (the cap) | 8 | 3 | 0 | 0 / 0 | 0 / 1 | 0 / 0 | 1 | 1 to 1 |
| 8 heavy stalled at 50,000 (recorded + up to 2 scaled) | UCF/UNDO (cap and FREE) | 8 | 3 | 0 | 0 / 0 | 0 / 1 | 0 / 0 | 1 | 1 to 1 |
| big six at E19's budgets (recorded + 2 scaled; leduc:ranks=13 + 2 more) | UCF/UC (FREE) | 6 | 6 | 4 | 0 / 0 | 0 / 0 | 1 / 0 | 0.502 | 0.00982 to 47.3 |
| big six at E19's budgets (recorded + 2 scaled; leduc:ranks=13 + 2 more) | UC/UNDO (the cap) | 6 | 6 | 4 | 0 / 0 | 0 / 0 | 1 / 0 | 0.92 | 0.0282 to 32.5 |
| big six at E19's budgets (recorded + 2 scaled; leduc:ranks=13 + 2 more) | UCF/UNDO (cap and FREE) | 6 | 6 | 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0.462 | 0.0106 to 85.7 |
| sensitive 7 + duel:seed=53 at 50,000 (5 scaled, precise; f09) | UCF/UC (FREE) | 8 | 4 | 2 | 0 / 0 | 0 / 0 | 0 / 0 | 1.1 | 0.092 to 12.8 |
| sensitive 7 + duel:seed=53 at 50,000 (5 scaled, precise; f09) | UC/UNDO (the cap) | 8 | 7 | 7 | 1 / 0 | 1 / 0 | 1 / 0 | 0.102 | 0.00761 to 1.39 |
| sensitive 7 + duel:seed=53 at 50,000 (5 scaled, precise; f09) | UCF/UNDO (cap and FREE) | 8 | 7 | 7 | 1 / 0 | 1 / 0 | 1 / 0 | 0.112 | 0.00788 to 1.73 |

## Games won or lost in every copy, or paired in every copy (rel2)

| Set | Game | Pair | First rule: lowest / median / highest | Second rule | Every copy | Paired |
|---|---|---|---|---|---|---|
| 192 | `duel:seed=27` | UC/UNDO | -6.02 / -5.87 / -5.79 | -6.04 / -5.91 / -5.83 | - | loss |
| 192 | `leduc:bets=2-2` | UC/UNDO | -5.52 / -5.35 / -5.15 | -4.98 / -4.97 / -4.84 | win | win |
| 192 | `duel:seed=27` | UCF/UNDO | -6.02 / -5.87 / -5.79 | -6.04 / -5.91 / -5.83 | - | loss |
| 192 | `leduc:bets=2-2` | UCF/UNDO | -5.40 / -5.32 / -5.25 | -4.98 / -4.97 / -4.84 | win | win |
| hard | `leduc:bets=2-2` | UC/UNDO | -13.44 / -13.44 / -13.44 | -5.23 / -5.17 / -5.14 | win | win |
| hard | `leduc:bets=2-2` | UCF/UNDO | -13.44 / -13.44 / -13.44 | -5.23 / -5.17 / -5.14 | win | win |
| 61 | `leduc:bets=2-2` | UC/UNDO | -13.44 / -13.44 / -7.39 | -5.11 / -5.08 / -4.96 | win | win |
| 61 | `leduc:bets=2-2` | UCF/UNDO | -13.44 / -13.44 / -13.44 | -5.11 / -5.08 / -4.96 | win | win |
| big6 | `liars-dice:sides=8` | UCF/UC | -14.40 / -14.40 / -6.43 | -12.21 / -8.45 / -6.26 | - | win |
| big6 | `leduc:ranks=13` | UC/UNDO | -7.45 / -7.20 / -6.88 | -7.26 / -7.18 / -6.75 | - | win |
| sens8 | `leduc:bets=2-2` | UC/UNDO | -13.44 / -13.44 / -13.44 | -5.08 / -5.06 / -4.96 | win | win |
| sens8 | `leduc:bets=2-2` | UCF/UNDO | -13.44 / -13.44 / -13.44 | -5.08 / -5.06 / -4.96 | win | win |

## Where FREE acts: UCF against UC, games whose runs differ in some copy

| Set | Game | Copies differing / paired | UCF: lowest / median / highest (rel2) | UC | Mean same-copy difference |
|---|---|---|---|---|---|
| 192 | `duel:seed=24` | 4 / 5 | -8.16 / -6.32 / -5.19 | -8.16 / -5.30 / -5.12 | -0.35 |
| 192 | `duel:seed=42` | 4 / 5 | -14.80 / -14.80 / -14.80 | -14.80 / -14.80 / -14.80 | +0.00 |
| 192 | `goofspiel:4:info=winners+reveal:0.3` | 1 / 5 | -14.40 / -14.40 / -14.40 | -14.40 / -14.40 / -14.40 | +0.00 |
| 192 | `goofspiel:5:order=fixed:info=bids:payoff=points` | 4 / 5 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| 192 | `goofspiel:5:order=fixed:info=bids:payoff=winloss` | 1 / 5 | -14.40 / -14.40 / -14.40 | -14.40 / -14.40 / -14.40 | +0.00 |
| 192 | `goofspiel:5:order=fixed:info=winners:payoff=points` | 1 / 5 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| 192 | `goofspiel:5:order=fixed:info=winners:payoff=winloss` | 3 / 5 | -14.40 / -14.40 / -14.40 | -14.40 / -14.40 / -14.40 | +0.00 |
| 192 | `leduc+noise:0.1:953+skew:2:122` | 1 / 5 | -5.48 / -5.45 / -4.97 | -5.46 / -5.31 / -4.97 | -0.03 |
| 192 | `leduc+reveal:0.1+dup:2:0.5:930` | 4 / 5 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| 192 | `leduc:bets=2-2` | 3 / 5 | -5.40 / -5.32 / -5.25 | -5.52 / -5.35 / -5.15 | +0.04 |
| 192 | `leduc:ranks=4` | 1 / 5 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| 192 | `liars-dice:4+mistake:100:0.5:258` | 3 / 5 | -12.40 / -12.40 / -12.40 | -12.40 / -12.40 / -12.40 | +0.00 |
| 192 | `liars-dice:sides=5:dice=1-1:wild=1` | 5 / 5 | -14.40 / -14.40 / -5.86 | -14.40 / -14.40 / -5.73 | +0.03 |
| 192 | `signal:seed=19` | 2 / 5 | -4.26 / -4.21 / -4.04 | -4.26 / -4.22 / -4.18 | +0.04 |
| 192 | `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 3 / 5 | -12.92 / -12.92 / -7.01 | -12.92 / -12.92 / -6.06 | -1.37 |
| 192 | `signal:seed=30` | 2 / 5 | -4.75 / -4.70 / -4.59 | -4.72 / -4.68 / -4.59 | -0.01 |
| 192 | `signal:seed=52` | 2 / 5 | -13.36 / -13.36 / -13.36 | -13.36 / -13.36 / -13.36 | +0.00 |
| 192 | `signal:seed=53` | 4 / 5 | -13.92 / -13.92 / -13.92 | -13.92 / -13.92 / -13.92 | +0.00 |
| 192 | `signal:seed=55` | 1 / 5 | -13.00 / -13.00 / -13.00 | -13.00 / -13.00 / -13.00 | +0.00 |
| 192 | `signal:seed=6` | 1 / 5 | -10.29 / -8.50 / -7.10 | -9.32 / -8.50 / -7.10 | -0.20 |
| hard | `duel:seed=53` | 2 / 5 | -14.88 / -7.24 / -7.24 | -14.88 / -7.32 / -7.24 | +0.02 |
| hard | `leduc+noise:0.1:953+skew:2:122` | 1 / 5 | -6.28 / -6.19 / -5.97 | -6.28 / -6.19 / -5.87 | -0.04 |
| hard | `leduc:bets=2-2` | 3 / 5 | -13.44 / -13.44 / -13.44 | -13.44 / -13.44 / -13.44 | +0.00 |
| hard | `signal:seed=19` | 2 / 5 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| hard | `signal:seed=30` | 5 / 5 | -13.62 / -13.62 / -13.62 | -13.62 / -13.62 / -13.62 | +0.00 |
| 61 | `duel:seed=24` | 4 / 5 | -14.40 / -14.40 / -10.28 | -14.40 / -11.69 / -9.59 | -1.56 |
| 61 | `leduc+noise:0.1:953+skew:2:122` | 1 / 5 | -6.20 / -6.09 / -5.96 | -6.20 / -6.07 / -5.73 | -0.07 |
| 61 | `leduc:bets=2-2` | 3 / 5 | -13.44 / -13.44 / -13.44 | -13.44 / -13.44 / -7.39 | -1.21 |
| 61 | `leduc:ranks=4` | 1 / 5 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| 61 | `liars-dice:sides=5:dice=1-1:wild=1` | 5 / 5 | -14.40 / -14.40 / -14.40 | -14.40 / -14.40 / -10.37 | -0.81 |
| 61 | `signal:seed=19` | 2 / 5 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| 61 | `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 3 / 5 | -12.92 / -12.92 / -7.01 | -12.92 / -12.92 / -7.32 | +0.06 |
| 61 | `signal:seed=30` | 5 / 5 | -13.62 / -13.62 / -13.62 | -13.62 / -13.62 / -13.62 | +0.00 |
| 61 | `signal:seed=6` | 1 / 5 | -13.12 / -13.12 / -13.12 | -13.12 / -13.12 / -13.12 | +0.00 |
| heavy8 | `goofspiel:5:order=fixed:info=bids:payoff=points` | 2 / 3 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| heavy8 | `goofspiel:5:order=fixed:info=winners:payoff=points` | 1 / 3 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| big6 | `goofspiel:6:order=fixed` | 3 / 3 | -14.40 / -14.40 / -14.40 | -14.40 / -14.40 / -8.52 | -1.96 |
| big6 | `leduc:ranks=10` | 1 / 3 | -13.28 / -13.28 / -13.28 | -13.28 / -13.28 / -13.28 | +0.00 |
| big6 | `leduc:ranks=13` | 5 / 5 | -7.11 / -7.07 / -6.52 | -7.45 / -7.20 / -6.88 | +0.19 |
| big6 | `liars-dice:dice=2-1:sides=4` | 3 / 3 | -14.40 / -14.40 / -14.40 | -14.40 / -14.40 / -14.40 | +0.00 |
| big6 | `liars-dice:sides=7` | 3 / 3 | -14.40 / -14.40 / -6.17 | -14.40 / -14.40 / -14.40 | +2.74 |
| big6 | `liars-dice:sides=8` | 3 / 3 | -14.40 / -14.40 / -6.43 | -12.21 / -8.45 / -6.26 | -2.77 |
| sens8 | `duel:seed=24` | 4 / 5 | -14.40 / -10.64 / -7.93 | -14.40 / -9.91 / -9.52 | +0.31 |
| sens8 | `duel:seed=27` | 1 / 5 | -11.62 / -8.49 / -8.31 | -11.68 / -8.49 / -8.31 | +0.01 |
| sens8 | `leduc:bets=2-2` | 3 / 5 | -13.44 / -13.44 / -13.44 | -13.44 / -13.44 / -13.44 | +0.00 |
| sens8 | `signal:seed=554+mistake:30:1:257` | 1 / 5 | -12.92 / -8.60 / -6.52 | -12.92 / -8.60 / -6.52 | +0.00 |

## Where the cap acts: UC against UNDO, games whose scores differ by more than 0.01 in some copy

| Set | Game | Copies differing / paired | UC: lowest / median / highest (rel2) | UNDO | Mean same-copy difference |
|---|---|---|---|---|---|
| 192 | `duel:seed=24` | 5 / 5 | -8.16 / -5.30 / -5.12 | -5.98 / -5.53 / -4.81 | -0.46 |
| 192 | `duel:seed=27` | 5 / 5 | -6.02 / -5.87 / -5.79 | -6.04 / -5.91 / -5.83 | +0.04 |
| 192 | `leduc+noise:0.1:953+skew:2:122` | 3 / 5 | -5.46 / -5.31 / -4.97 | -5.46 / -5.03 / -4.82 | -0.11 |
| 192 | `leduc+reveal:0.1` | 5 / 5 | -13.28 / -13.28 / -10.18 | -13.28 / -13.28 / -8.77 | -0.28 |
| 192 | `leduc:bets=2-2` | 5 / 5 | -5.52 / -5.35 / -5.15 | -4.98 / -4.97 / -4.84 | -0.41 |
| 192 | `liars-dice:sides=5:dice=1-1:wild=1` | 5 / 5 | -14.40 / -14.40 / -5.73 | -14.40 / -14.40 / -6.04 | +0.09 |
| 192 | `signal:seed=19` | 5 / 5 | -4.26 / -4.22 / -4.18 | -4.27 / -4.16 / -3.95 | -0.09 |
| 192 | `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 5 / 5 | -12.92 / -12.92 / -6.06 | -12.92 / -12.92 / -4.74 | -0.60 |
| 192 | `signal:seed=30` | 4 / 5 | -4.72 / -4.68 / -4.59 | -4.77 / -4.67 / -4.60 | -0.01 |
| 192 | `signal:seed=5` | 3 / 5 | -13.17 / -7.59 / -5.79 | -13.25 / -7.59 / -6.01 | -0.26 |
| 192 | `signal:seed=554+mistake:30:1:257` | 2 / 5 | -7.68 / -6.14 / -6.00 | -7.68 / -6.29 / -6.00 | +0.18 |
| 192 | `signal:seed=6` | 5 / 5 | -9.32 / -8.50 / -7.10 | -9.62 / -8.27 / -7.66 | +0.25 |
| 192 | `signal:seed=890+skew:1:891` | 4 / 5 | -12.18 / -10.94 / -9.66 | -11.21 / -10.45 / -9.40 | -0.60 |
| 192 | `signal:seed=9` | 1 / 5 | -5.30 / -5.20 / -5.10 | -5.32 / -5.20 / -5.10 | +0.02 |
| hard | `duel:seed=27` | 5 / 5 | -14.40 / -9.06 / -8.80 | -14.40 / -14.20 / -8.44 | +0.99 |
| hard | `duel:seed=53` | 3 / 5 | -14.88 / -7.32 / -7.24 | -14.88 / -7.35 / -7.24 | +0.01 |
| hard | `leduc+noise:0.1:953+skew:2:122` | 5 / 5 | -6.28 / -6.19 / -5.87 | -6.30 / -6.20 / -5.54 | -0.04 |
| hard | `leduc:bets=2-2` | 5 / 5 | -13.44 / -13.44 / -13.44 | -5.23 / -5.17 / -5.14 | -8.26 |
| hard | `signal:seed=30` | 5 / 5 | -13.62 / -13.62 / -13.62 | -13.62 / -13.62 / -4.69 | -1.79 |
| hard | `signal:seed=9` | 5 / 5 | -6.71 / -6.33 / -5.92 | -6.62 / -6.03 / -5.40 | -0.34 |
| 61 | `duel:seed=24` | 5 / 5 | -14.40 / -11.69 / -9.59 | -14.40 / -9.62 / -8.44 | -0.97 |
| 61 | `duel:seed=27` | 5 / 5 | -14.40 / -8.49 / -7.97 | -14.22 / -11.54 / -8.19 | +1.55 |
| 61 | `leduc+noise:0.1:953+skew:2:122` | 5 / 5 | -6.20 / -6.07 / -5.73 | -6.20 / -6.10 / -5.89 | +0.06 |
| 61 | `leduc:bets=2-2` | 5 / 5 | -13.44 / -13.44 / -7.39 | -5.11 / -5.08 / -4.96 | -7.18 |
| 61 | `liars-dice:sides=5:dice=1-1:wild=1` | 5 / 5 | -14.40 / -14.40 / -10.37 | -14.40 / -14.40 / -14.40 | +0.81 |
| 61 | `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 5 / 5 | -12.92 / -12.92 / -7.32 | -12.92 / -12.92 / -12.92 | +1.12 |
| 61 | `signal:seed=30` | 5 / 5 | -13.62 / -13.62 / -13.62 | -13.62 / -13.62 / -4.69 | -1.79 |
| 61 | `signal:seed=554+mistake:30:1:257` | 2 / 5 | -12.92 / -12.92 / -8.44 | -12.92 / -12.92 / -8.60 | +0.90 |
| 61 | `signal:seed=9` | 5 / 5 | -6.67 / -6.33 / -4.99 | -6.48 / -6.41 / -5.13 | -0.19 |
| big6 | `goofspiel:6:order=fixed` | 3 / 3 | -14.40 / -14.40 / -8.52 | -14.40 / -14.40 / -14.40 | +1.96 |
| big6 | `leduc:ranks=13` | 3 / 3 | -7.45 / -7.20 / -6.88 | -7.26 / -7.18 / -6.75 | -0.24 |
| big6 | `liars-dice:sides=7` | 3 / 3 | -14.40 / -14.40 / -14.40 | -14.40 / -14.40 / -7.14 | -2.42 |
| big6 | `liars-dice:sides=8` | 3 / 3 | -12.21 / -8.45 / -6.26 | -11.14 / -10.16 / -6.59 | +0.32 |
| sens8 | `duel:seed=24` | 5 / 5 | -14.40 / -9.91 / -9.52 | -12.75 / -10.41 / -6.93 | -1.04 |
| sens8 | `duel:seed=27` | 5 / 5 | -11.68 / -8.49 / -8.31 | -14.40 / -8.35 / -8.19 | +1.34 |
| sens8 | `duel:seed=53` | 3 / 5 | -7.97 / -7.61 / -7.24 | -7.97 / -7.44 / -7.24 | -0.03 |
| sens8 | `leduc+noise:0.1:953+skew:2:122` | 5 / 5 | -6.20 / -6.13 / -5.89 | -6.26 / -6.12 / -6.02 | +0.06 |
| sens8 | `leduc:bets=2-2` | 5 / 5 | -13.44 / -13.44 / -13.44 | -5.08 / -5.06 / -4.96 | -8.40 |
| sens8 | `signal:seed=554+mistake:30:1:257` | 2 / 5 | -12.92 / -8.60 / -6.52 | -12.92 / -8.60 / -7.81 | +0.41 |
| sens8 | `signal:seed=9` | 5 / 5 | -6.64 / -5.89 / -4.86 | -6.41 / -5.16 / -5.02 | -0.25 |
