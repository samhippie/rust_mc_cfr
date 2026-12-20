# Topic 11, P3: punishability as the pace's signal

Written by analysis/t11_pace.py from experiments/t11_pace.py's runs. UCF = `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; the swapped rule adds `/pacepun:C` (the pace reads C x punishability x range over the infoset's regret sum in place of the fitted gain over it). 'free': all-free infosets get the flattest value (1e-9 x range), as predeclared; 'nofree': they get no value (added after half A's screen). 'exact': topic 02's exact punishability at the LP's interior equilibrium; 'cheap': the one-pass version at UCF's own answer after 20,000 iterations (`lab punish`). Scores: E9's, 5,000 iterations, floor 1e-15; ratios against UCF's own run with the same settings (results/t11-ucf.csv).

## Half A screen (69 LP games, exact signals)

| rule | games | geo. mean vs UCF | median | 2x worse | 2x better | worst | best | both at 1e-14 or below |
|---|---|---|---|---|---|---|---|---|
| free exact C=0.0885 | 69 | 11.1 | 1 | 12 | 1 | 1.24e+14 | 2.88e-06 | 54 |
| free exact C=0.885 | 69 | 6.96 | 1 | 12 | 1 | 3.41e+13 | 0.0323 | 56 |
| free exact C=8.85 | 69 | 3.78 | 1 | 9 | 1 | 1.32e+13 | 0.0323 | 57 |
| free exact C=88.5 | 69 | 3.22 | 1 | 9 | 1 | 1.45e+13 | 0.0323 | 57 |
| nofree exact C=0.0885 | 69 | 2.91 | 1 | 8 | 0 | 2.66e+12 | 0.601 | 58 |
| nofree exact C=0.885 | 69 | 1.59 | 1 | 8 | 2 | 1.32e+08 | 2e-09 | 59 |
| nofree exact C=8.85 | 69 | 1.18 | 1 | 5 | 3 | 1.37e+06 | 2.79e-08 | 59 |
| nofree exact C=88.5 | 69 | 1.2 | 1 | 5 | 2 | 1.37e+06 | 2.79e-08 | 59 |

## Half B, LP games (67)

| rule | games | geo. mean vs UCF | median | 2x worse | 2x better | worst | best | both at 1e-14 or below |
|---|---|---|---|---|---|---|---|---|
| free cheap C=8.85 | 67 | 11.4 | 1 | 9 | 2 | 2.54e+13 | 0.0313 | 54 |
| free exact C=8.85 | 67 | 5.58 | 1 | 7 | 1 | 2.54e+13 | 0.0313 | 55 |
| nofree cheap C=8.85 | 67 | 1.87 | 1 | 4 | 1 | 7.81e+09 | 0.0313 | 58 |
| nofree exact C=8.85 | 67 | 2.55 | 1 | 5 | 1 | 7.81e+09 | 0.0313 | 57 |
| free exact+cheap C=8.85 | 67 | 5.58 | 1 | 7 | 1 | 2.54e+13 | 0.0313 | 55 |
| nofree exact+cheap C=8.85 | 67 | 2.55 | 1 | 5 | 1 | 7.81e+09 | 0.0313 | 57 |

## Half B, non-LP games (29, cheap signals only)

| rule | games | geo. mean vs UCF | median | 2x worse | 2x better | worst | best | both at 1e-14 or below |
|---|---|---|---|---|---|---|---|---|
| free cheap C=8.85 | 29 | 2.2e+03 | 2.28 | 15 | 0 | 3.07e+12 | 0.945 | 12 |
| free exact C=8.85 | 0 | nan | nan | 0 | 0 | nan | nan | 0 |
| nofree cheap C=8.85 | 29 | 5.14 | 1 | 8 | 1 | 2.64e+06 | 0.0703 | 16 |
| nofree exact C=8.85 | 0 | nan | nan | 0 | 0 | nan | nan | 0 |
| free exact+cheap C=8.85 | 29 | 2.2e+03 | 2.28 | 15 | 0 | 3.07e+12 | 0.945 | 12 |
| nofree exact+cheap C=8.85 | 29 | 5.14 | 1 | 8 | 1 | 2.64e+06 | 0.0703 | 16 |

## Half B, all 96

| rule | games | geo. mean vs UCF | median | 2x worse | 2x better | worst | best | both at 1e-14 or below |
|---|---|---|---|---|---|---|---|---|
| free cheap C=8.85 | 96 | 55.7 | 1 | 24 | 2 | 2.54e+13 | 0.0313 | 66 |
| free exact C=8.85 | 67 | 5.58 | 1 | 7 | 1 | 2.54e+13 | 0.0313 | 55 |
| nofree cheap C=8.85 | 96 | 2.54 | 1 | 12 | 2 | 7.81e+09 | 0.0313 | 74 |
| nofree exact C=8.85 | 67 | 2.55 | 1 | 5 | 1 | 7.81e+09 | 0.0313 | 57 |
| free exact+cheap C=8.85 | 96 | 34 | 1 | 22 | 1 | 2.54e+13 | 0.0313 | 67 |
| nofree exact+cheap C=8.85 | 96 | 3.15 | 1 | 13 | 2 | 7.81e+09 | 0.0313 | 73 |

## The cheap signal

Cheap against exact punishability, half B's LP games (67 games, 3327 infosets measured by both): Spearman +0.952 over the 2822 with both defined (median per game +0.923, 54 games with more than 4); median ratio 1.000, within 2x on 91%. All-free in both: 348; all-free only in the cheap one: 156; only in the exact one: 1. All-free share over all of `lab punish`'s infosets: 50%.

## Fresh six (topic 16's FRESH_SUBSET, at its budgets; better of answer and last iterate)

| game | steps | UCF (punish run) | UCF (E19) | free cheap C=8.85 | nofree cheap C=8.85 | UCF |
|---|---|---|---|---|---|---|
| duel:seed=201:stages=4 | 50000 | 0 | 0 | 0 | 0 | 0 |
| leduc:ranks=11+skew:1 | 20000 | 1.19e-06 | 1.19e-06 | 6.09e-05 | 2.95e-06 | 1.19e-06 |
| leduc:ranks=11 | 20000 | 1.83e-14 | 1.83e-14 | 0.0023 | 4.66e-15 | 1.83e-14 |
| goofspiel:6:info=winners | 5000 | 1.14e-06 | 1.14e-06 | 0.0515 | 1.99e-06 | 1.14e-06 |
| goofspiel:6:info=winners:payoff=points | 5000 | 1.28e-07 | 1.28e-07 | 0.00025 | 0.000187 | 1.28e-07 |
| leduc:ranks=6:suits=4 | 20000 | 1.65e-14 | 1.65e-14 | 9.16e-16 | 2.48e-06 | 1.65e-14 |

Fresh six against UCF: free cheap C=8.85: geometric mean 1.8e+03 over 6 games, worst 1.26e+11, 2x worse 4, 2x better 1; nofree cheap C=8.85: geometric mean 78.9 over 6 games, worst 1.5e+08, 2x worse 3, 2x better 1.

Fresh six against UCF (punish run): free cheap C=8.85: geometric mean 1.8e+03 over 6 games, worst 1.26e+11, 2x worse 4, 2x better 1; nofree cheap C=8.85: geometric mean 78.9 over 6 games, worst 1.5e+08, 2x worse 3, 2x better 1.

Fresh six against UCF (E19): free cheap C=8.85: geometric mean 1.8e+03 over 6 games, worst 1.26e+11, 2x worse 4, 2x better 1; nofree cheap C=8.85: geometric mean 78.9 over 6 games, worst 1.5e+08, 2x worse 3, 2x better 1.
