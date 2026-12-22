# Topic 11 follow-up 2: punishability as a gate on UCF's pace

Written by analysis/f11_gate.py from experiments/f11_gate.py's runs. UCF = `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; the gated rule adds `/pacegate`, which keeps UCF's fitted gain as the pace's signal but closes some infosets to the pace. (a) closes the infosets whose exact punishability (topic 02, LP interior equilibrium, own reach at least 1e-6) is below the game's median, so the pace acts only above it; (b) closes those above it. Ties at the median and unclassified infosets stay open in both. Half B's 67 LP games at 5,000 iterations. UCF's five shifted copies are the rounding re-check's (results/rep-mixed.csv.gz), checked to reproduce bit for bit (results/f11-ucf-repro.csv). Scores: min(answer, last iterate), plain scoring on both sides (audit_shift), floor 2e-15 x range (rel2) and 1e-15 (abs).

Reproduction check: 10 of 10 recorded UCF copies (duel:seed=65, signal:seed=34) equal this round's audit_shift's bit for bit.

Check: (a) closes no infoset on 3 games (`goofspiel:4:info=winners+drop:0.5:821`, `signal:seed=12`, `signal:seed=65`); there its five copies equal UCF's bit for bit: True.

Check: (b) closes no infoset on 1 games (`liars-dice:sides=2:dice=1-1:wild=0`); there its five copies equal UCF's bit for bit: True.

Check: (a) equals UCF bit for bit in the unshifted copy on all 29 of the 29 games where UCF's pace never shrinks there (results/f11-gate-paced.csv), and on 9 of the other 38; in all five copies on 35 of 67 games.

Check: (b) equals UCF bit for bit in the unshifted copy on all 29 of the 29 games where UCF's pace never shrinks there (results/f11-gate-paced.csv), and on 8 of the other 38; in all five copies on 34 of 67 games.

## Verdict numbers

- On five shifted copies: a / UCF 1.95 (1.42 to 2.63); b / UCF 1.33 (0.9 to 2.04); b / a 0.684 (0.464 to 1.05). By the predeclared rule: **refuted ((b) level with or better than (a))**; within 10% of a threshold: b / UCF.
- On ten copies (five shifted, five shifted on the scaled game): a / UCF 2.02 (1.4 to 2.79); b / UCF 1.29 (0.836 to 1.98); b / a 0.641 (0.422 to 0.981). By the predeclared rule: **refuted ((b) level with or better than (a))**; within 10% of a threshold: b / UCF.

## Five shifted copies

| ratio | floor | games | copies | geo. mean | 5-95% | first ahead in every copy | behind in every copy | tied in every copy | depends on the copy | first 10x behind, every copy | second 10x behind, every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) / UCF | rel2 | 67 | 5 | 1.95 | 1.42 to 2.63 | 1 | 2 | 55 | 9 | 2 | 0 |
| (a) / UCF | abs | 67 | 5 | 2.08 | 1.41 to 3.01 | 1 | 2 | 27 | 37 | 2 | 0 |
| (b) / UCF | rel2 | 67 | 5 | 1.33 | 0.9 to 2.04 | 0 | 1 | 56 | 10 | 1 | 0 |
| (b) / UCF | abs | 67 | 5 | 1.33 | 0.837 to 2.17 | 0 | 1 | 25 | 41 | 1 | 0 |
| (b) / (a) | rel2 | 67 | 5 | 0.684 | 0.464 to 1.05 | 2 | 1 | 54 | 10 | 1 | 1 |
| (b) / (a) | abs | 67 | 5 | 0.638 | 0.405 to 1.05 | 2 | 1 | 26 | 38 | 1 | 1 |

## Ten copies (five shifted, five shifted on the game scaled by 1.0000000001)

| ratio | floor | games | copies | geo. mean | 5-95% | first ahead in every copy | behind in every copy | tied in every copy | depends on the copy | first 10x behind, every copy | second 10x behind, every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) / UCF | rel2 | 67 | 10 | 2.02 | 1.4 to 2.79 | 0 | 2 | 55 | 10 | 1 | 0 |
| (a) / UCF | abs | 67 | 10 | 2.19 | 1.42 to 3.19 | 0 | 2 | 23 | 42 | 1 | 0 |
| (b) / UCF | rel2 | 67 | 10 | 1.29 | 0.836 to 1.98 | 0 | 1 | 56 | 10 | 0 | 0 |
| (b) / UCF | abs | 67 | 10 | 1.31 | 0.793 to 2.14 | 0 | 1 | 21 | 45 | 0 | 0 |
| (b) / (a) | rel2 | 67 | 10 | 0.641 | 0.422 to 0.981 | 1 | 1 | 54 | 11 | 0 | 1 |
| (b) / (a) | abs | 67 | 10 | 0.599 | 0.374 to 0.977 | 1 | 1 | 21 | 44 | 0 | 1 |

## Check: the answer alone (not the better of answer and last iterate), five copies, rel2

| ratio | floor | games | copies | geo. mean | 5-95% | first ahead in every copy | behind in every copy | tied in every copy | depends on the copy | first 10x behind, every copy | second 10x behind, every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) / UCF | answer_rel2 | 67 | 5 | 1.95 | 1.42 to 2.64 | 1 | 2 | 55 | 9 | 2 | 0 |
| (b) / UCF | answer_rel2 | 67 | 5 | 1.34 | 0.898 to 2.07 | 0 | 1 | 56 | 10 | 1 | 0 |
| (b) / (a) | answer_rel2 | 67 | 5 | 0.687 | 0.462 to 1.06 | 2 | 1 | 54 | 10 | 1 | 1 |

## Per-game gaps, five shifted copies, rel2

- **(a) / UCF** (rel2): geometric mean 1.95 over 67 games; 10 games behind and 1 ahead on the mean over copies (|log10 difference| > 0.01), 56 within 0.01.
- Largest gaps with the first rule behind (factor, game, per copy): 6.22e+08 `leduc:cap=1` (behind in every copy); 7.65e+04 `signal:seed=34` (behind in every copy); 477 `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (depends on the copy); 14.5 `leduc:suits=3` (depends on the copy); 8.14 `duel:seed=9` (depends on the copy).
- Largest gaps with the first rule ahead: 0.281 `duel:seed=64` (ahead in every copy).
- Without the 3 games that carry most of it (`leduc:cap=1`, `signal:seed=34`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`; 84% of the summed log difference): 1.11 (0.975 to 1.33) over 64 games.

- **(b) / UCF** (rel2): geometric mean 1.33 over 67 games; 7 games behind and 3 ahead on the mean over copies (|log10 difference| > 0.01), 57 within 0.01.
- Largest gaps with the first rule behind (factor, game, per copy): 1.07e+04 `duel:seed=65` (behind in every copy); 32.8 `duel:seed=38` (depends on the copy); 17.4 `leduc:suits=3` (depends on the copy); 10.3 `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (depends on the copy); 7.6 `duel:seed=9` (depends on the copy).
- Largest gaps with the first rule ahead: 0.61 `duel:seed=56` (depends on the copy); 0.73 `signal:seed=34` (depends on the copy); 0.859 `duel:seed=64` (depends on the copy).
- Without the 3 games that carry most of it (`duel:seed=65`, `duel:seed=38`, `leduc:suits=3`; 81% of the summed log difference): 1.06 (0.746 to 1.55) over 64 games.

- **(b) / (a)** (rel2): geometric mean 0.684 over 67 games; 4 games behind and 8 ahead on the mean over copies (|log10 difference| > 0.01), 55 within 0.01.
- Largest gaps with the first rule behind (factor, game, per copy): 4.62e+03 `duel:seed=65` (behind in every copy); 32.8 `duel:seed=38` (depends on the copy); 3.06 `duel:seed=64` (depends on the copy); 1.2 `leduc:suits=3` (depends on the copy).
- Largest gaps with the first rule ahead: 1.61e-09 `leduc:cap=1` (ahead in every copy); 9.54e-06 `signal:seed=34` (ahead in every copy); 0.0215 `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (depends on the copy); 0.238 `duel:seed=24` (depends on the copy); 0.265 `duel:seed=56` (depends on the copy).
- Without the 3 games that carry most of it (`leduc:cap=1`, `signal:seed=34`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`; 140% of the summed log difference): 1.17 (0.922 to 1.58) over 64 games.

## How much the gate restricts

UCF on the 67 games (unshifted copy, `lab run --diag --diag-every 1`): 4470 infosets, 618 shrunk at least once, 31309 shrink passes in all (0.15% of infoset-passes); UCF's pace shrinks nothing at all on 29 of the games.

| variant | closed infosets | of all infosets | of infosets UCF's pace ever shrinks | of UCF's shrink passes | of UCF's summed log shrink | per game, median share of shrink passes | games where it closes none of UCF's shrinks |
|---|---|---|---|---|---|---|---|
| (a) pace above the median only | 1530 | 34.2% | 42.9% | 32.2% | 36.9% | 41.5% | 38 |
| (b) pace below the median only | 1588 | 35.5% | 31.4% | 29.0% | 16.8% | 27.0% | 36 |

By class:

| class | infosets | ever_shrunk | shrink_passes | log_shrink | shrink passes per infoset | share of shrink passes |
|---|---|---|---|---|---|---|
| above | 1588 | 194 | 9094 | 302.7 | 5.7 | 29.0% |
| below | 1530 | 265 | 10074 | 664.0 | 6.6 | 32.2% |
| lowreach | 93 | 19 | 1204 | 118.8 | 12.9 | 3.8% |
| tie | 328 | 22 | 285 | 14.5 | 0.9 | 0.9% |
| unclassified | 931 | 118 | 10652 | 699.5 | 11.4 | 34.0% |

Classes: above 1588, below 1530, tie 328, lowreach 93 of the infosets topic 02 measured (two actions or more). Games whose median is the all-free value (so (a) closes nothing there): `goofspiel:4:info=winners+drop:0.5:821`, `signal:seed=12`, `signal:seed=65`.
