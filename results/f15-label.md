# Topic 15 follow-up 4: a sensitivity label from rounding copies

Written by `analysis/f15_label.py`. Label: UCF's rounding copies of E11's 69 stalled games at 50,000 (no new runs). - the 61 cheaper games: five shifted copies each (results/rep-stalled61-ucf+uc+undo-1.csv.gz, rule ucf; audit_shift, plain scoring); - the 8 heavy games: the recorded run (results/e19-free-long, analysis/rep2_tables.py recorded()) and the game scaled by 1 +- 1e-10 (results/rep2-stalled8.csv.gz, rep2()): 3 copies on 5 games, only the recorded run on 3 (the re-check's budget ran out). Score: log10 min(average, last iterate) NashConv at 50,000, floored at 2e-15 x range (rel2) or 1e-15 (abs). A game is sensitive if its copies span 3 orders or more (max - min of the scores). P3 (as topic 15 ran it): topic 03's margin delta = min(delta_a, delta_b) at z (results/t03-runs.csv.gz, rule pdcfr+, the 58 LP-solvable stalled games); AUC of a positive having the smaller delta. P5: results/rep-t15-cycle.csv.gz (the fixed-build `lab cycle` under UCF at 5,000, window 10; precise scoring of the cycle's NashConv), reduced as analysis/rep_partb.py t15_p5(): an infoset is near if its near_share >= 0.5; near = their count, near_share = near / infosets; AUC of a positive having the larger value. Prediction (follow-up 4): near_share's AUC >= 0.75 against the new label, and log delta's < 0.65. Against: near_share's AUC under 0.65.

Copies per game: 1 copies on 3 games, 3 copies on 5 games, 5 copies on 61 games.

## The label

| Game | Copies | Span rel2 | Span abs | Lowest / highest rel2 | In E18's seven |
|---|---|---|---|---|---|
| `duel:seed=27` | 5 | 6.43 | 6.62 | -14.40 / -7.97 | yes |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 5 | 5.91 | 7.99 | -12.92 / -7.01 |  |
| `signal:seed=554+mistake:30:1:257` | 5 | 4.48 | 6.56 | -12.92 / -8.44 | yes |
| `duel:seed=24` | 5 | 4.12 | 4.72 | -14.40 / -10.28 | yes |
| `signal:seed=9` | 5 | 1.68 | 1.68 | -6.67 / -4.99 | yes |
| `leduc+noise:0.1:953+skew:2:122` | 5 | 0.24 | 0.24 | -6.20 / -5.96 | yes |
| `duel:seed=51` | 5 | 0.00 | 0.16 | -14.40 / -14.40 | yes |
| `leduc:bets=2-2` | 5 | 0.00 | 0.85 | -13.44 / -13.44 | yes |

(Games with a span of 2 orders or more under either floor, and E18's seven.)

Fewer copies find fewer positives: of the 4 games among the 61 that span 3 orders on their five copies (rel2), a random 3 of the 5 copies still span 3 orders on 68% of them on average, and 2 copies on 43%. So a heavy game with 3 copies is labelled sensitive with about that recall, and the 3 heavy games with one copy can't be labelled at all.

The label doesn't depend on the line between 2 and 4 orders: the same games at 2, 3 and 4 (rel2 and abs). The spans fall into two groups: 4 games at 4.12 or more, the rest at 1.68 or less.

The heavy games: with 3 copies, `goofspiel:4:order=random:info=bids:payoff=points` 0.00, `goofspiel:4:order=random:info=winners:payoff=points` 0.00, `goofspiel:4:order=random:info=winners:payoff=winloss` 0.00, `goofspiel:5:order=fixed:info=bids:payoff=points` 0.00, `goofspiel:5:order=fixed:info=winners:payoff=points` 0.00 (span rel2); with one copy (no label possible), `goofspiel:5:order=fixed:info=winners:payoff=winloss`, `leduc+reveal:0.1+dup:2:0.5:930`, `leduc+reveal:0.3+reveal:0.1`.

## AUCs against the label (3 orders)

near_share and near: AUC of a positive having the larger value; log delta: of a positive having the smaller margin (topic 15's P3 direction). The band is the 5-95% range over 20,000 bootstrap resamples (positives and negatives resampled apart).

| Floor | Set | Measure | Games | Positives | AUC | 5-95% |
|---|---|---|---|---|---|---|
| rel2 | 66 with 3 or more copies | near_share | 66 | 4 | 0.623 | 0.30 to 0.87 |
| rel2 | 66 with 3 or more copies | near | 66 | 4 | 0.593 | 0.29 to 0.84 |
| rel2 | 66 with 3 or more copies | log delta (smaller in positives) | 58 | 4 | 0.657 | 0.38 to 0.88 |
| rel2 | 61 with 5 copies | near_share | 61 | 4 | 0.612 | 0.30 to 0.86 |
| rel2 | 61 with 5 copies | near | 61 | 4 | 0.636 | 0.31 to 0.90 |
| rel2 | 61 with 5 copies | log delta (smaller in positives) | 58 | 4 | 0.657 | 0.38 to 0.88 |
| rel2 | 69 (one-copy games as negatives) | near_share | 69 | 4 | 0.629 | 0.31 to 0.88 |
| rel2 | 69 (one-copy games as negatives) | near | 69 | 4 | 0.573 | 0.28 to 0.82 |
| rel2 | 69 (one-copy games as negatives) | log delta (smaller in positives) | 58 | 4 | 0.657 | 0.38 to 0.88 |
| abs | 66 with 3 or more copies | near_share | 66 | 4 | 0.623 | 0.30 to 0.87 |
| abs | 66 with 3 or more copies | near | 66 | 4 | 0.593 | 0.29 to 0.84 |
| abs | 66 with 3 or more copies | log delta (smaller in positives) | 58 | 4 | 0.657 | 0.38 to 0.88 |
| abs | 61 with 5 copies | near_share | 61 | 4 | 0.612 | 0.30 to 0.86 |
| abs | 61 with 5 copies | near | 61 | 4 | 0.636 | 0.31 to 0.90 |
| abs | 61 with 5 copies | log delta (smaller in positives) | 58 | 4 | 0.657 | 0.38 to 0.88 |
| abs | 69 (one-copy games as negatives) | near_share | 69 | 4 | 0.629 | 0.31 to 0.88 |
| abs | 69 (one-copy games as negatives) | near | 69 | 4 | 0.573 | 0.28 to 0.82 |
| abs | 69 (one-copy games as negatives) | log delta (smaller in positives) | 58 | 4 | 0.657 | 0.38 to 0.88 |

Extra, a wider label: the game spans 3 orders (rel2) on the five copies of any one of UCF, UC and UNDO (the 61): 7 positives (`duel:seed=24`, `duel:seed=27`, `leduc:bets=2-2`, `liars-dice:sides=5:dice=1-1:wild=1`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, `signal:seed=30`, `signal:seed=554+mistake:30:1:257`).

- near_share: AUC 0.607 (0.40 to 0.80), 7 positives of 61
- near: AUC 0.693 (0.49 to 0.87), 7 positives of 61
- log delta (smaller in positives): AUC 0.782 (0.55 to 0.95), 6 positives of 58

For comparison, the same measures against E18's seven (topic 15's original label; fixed-build cycle records):

- near_share: AUC 0.690 (7 positives of 69)
- near: AUC 0.652 (7 positives of 69)
- log delta: AUC 0.768 (7 positives of 58)

## Verdict (rel2, 3-order line, the 66 games with 3 or more copies)

- near_share: AUC 0.623 (0.30 to 0.87), 4 positives of 66.
- log delta: AUC 0.657 (0.38 to 0.88), 4 positives of 58 LP games.
- Prediction (share >= 0.75 and log delta < 0.65): refuted (the against holds).

