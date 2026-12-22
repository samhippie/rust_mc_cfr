# Next-rule experiment A: gain and pace on the half-prediction base

Written by `analysis/n16_tables.py`:

```
Runs: experiments/n16_runs.py (results/n16-*.csv(.gz)). Rules (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse):
  STEP4   pdcfr+/guess:cur:1:0.5/restart-avg:0.5/extrapolate:10:10
  RS      pdcfr+ + T (R/sparse)
  UNDO    pdcfr+/gainp:10:0.6/pace:0.1:undo + T
  UCF     pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 + T
  NEW     pdcfr+/guess:cur:1:0.5/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5/extrapolate:10:10 (the guess's
          scale is the smaller of 0.5 and the gain's hold C/g - 1/2, the solver's reading)
  NEWCF   NEW with /pacecap:100:0.001 before the restarts
  NEWX, NEWXCF  the same with /gainp:10:0.6:times (the scale is 0.5 times the hold)

Copies per set (new runs: the game scaled by K = 1 + k 1e-10, k = 0, 1, -1, 2, -2, `lab run --jobs 1`, precise;
reused runs as named, after experiments/n16_runs.py's `check` and `undo61` parts reproduced them with this
binary, results/n16-tables.md "Reproduction"):
  half A at 5,000          NEW, NEWX 5 copies (new; the screen). UCF: the re-check's 5 shifted copies (rep-mixed).
  half B at 5,000          NEW, NEWCF 5 copies (new). STEP4: topic 16's 2 (f16-halfb, precise) + 3 new.
                           UCF, UNDO, R/sparse: the re-check's 5 shifted copies (rep-mixed, audit_shift, plain).
  the 69 at 50,000         NEW, NEWCF 5 copies on the 61, 3 on the heavy 8 (new). STEP4: topic 16's copy (2 on
                           signal:seed=9 and signal:seed=554+mistake:30:1:257; f16-long69, precise) + new ones to 5
                           (3 on the heavy 8). UCF, UNDO, R/sparse as topic 16's ladder assembled them
                           (analysis/f16_ladder.py reused_69(): the re-check's 61 copies, plain; the heavy 8's recorded
                           runs and rep2 copies, plain; topic 15's 5 precise R/sparse copies on the two signal games).
                           NEWX: 5 copies on the 61 only (long69x; NEWXCF not run).
  optional                 R/sparse's three changes from STEP4 alone, 2 copies, on the four stall games (50,000) and
                           half B's three (5,000); /unit:30 on signal:seed=5, 5 copies; NEW, NEWCF, UCF --diag runs
                           (unshifted, plain) on duel:seed=24 and leduc:bets=2-2.
  held-out 20 at 50,000    NEW, NEWCF, UNDO, STEP4 5 copies (new); UCF 5 and R/sparse 2 copies (f16-hor, precise).
  and at 5,623             the same runs' checkpoint at 5,623.

Scores: log10 min(answer, last iterate) NashConv at the budget, floored first: rel2 = 2e-15 x range decides,
abs = 1e-15 alongside (analysis/f16_common.py). Ratios: geometric mean over games of the first arm's NashConv over
the second's, 5-95% band over 20,000 draws of one copy per game and arm (analysis/rep2_tables.py's compare). A game
is won (lost) in every copy when the first arm's worst copy beats (trails) the second's best by more than 0.01; by
medians when the median copies differ by more than 0.01.
```

## Reproduction of the reused copies with this round's binary

| reused source | rule | game | copies | rerun as | same nash_conv and nash_conv_last |
|---|---|---|---|---|---|
| `rep-stalled61-ucf+uc+undo-1.csv` | UCF | `duel:seed=27` | 5 shifts | audit_shift chaos 50000 | True |
| `rep-stalled61-ucf+uc+undo-1.csv` | UNDO | `duel:seed=27` | 5 shifts | audit_shift chaos 50000 | True |
| `rep-mixed.csv` | UCF | `duel:seed=56` | 5 shifts | audit_shift chaos 5000 | True |
| `rep-mixed.csv` | UNDO | `duel:seed=56` | 5 shifts | audit_shift chaos 5000 | True |
| `rep-mixed.csv` | R/sparse | `duel:seed=56` | 5 shifts | audit_shift chaos 5000 | True |
| `rep-stalled61-ucf+uc+undo-1.csv` | UCF | `leduc:bets=2-2` | 5 shifts | audit_shift chaos 50000 | True |
| `rep-stalled61-ucf+uc+undo-1.csv` | UNDO | `leduc:bets=2-2` | 5 shifts | audit_shift chaos 50000 | True |
| `rep-mixed.csv` | UCF | `signal:seed=29` | 5 shifts | audit_shift chaos 5000 | True |
| `rep-mixed.csv` | UNDO | `signal:seed=29` | 5 shifts | audit_shift chaos 5000 | True |
| `rep-mixed.csv` | R/sparse | `signal:seed=29` | 5 shifts | audit_shift chaos 5000 | True |
| rep-stalled61-rs@run (plain lab run) | R/sparse | `duel:seed=27` | scale 1 | lab run --nc plain, final row | True |
| rep-stalled61-rs@run (plain lab run) | R/sparse | `duel:seed=27` | scale 1.0000000001 | lab run --nc plain, final row | True |
| `f16-halfb.csv` | STEP4 | `duel:seed=56` | scale 1 | lab run (precise), every checkpoint (16) | True |
| `f16-halfb.csv` | STEP4 | `duel:seed=56` | scale 1.0000000001 | lab run (precise), every checkpoint (16) | True |
| recorded (e19/e17/e11-long) | UCF | `goofspiel:5:order=fixed:info=winners:payoff=points` | scale 1 | lab run --nc plain, final row | True |
| recorded (e19/e17/e11-long) | UNDO | `goofspiel:5:order=fixed:info=winners:payoff=points` | scale 1 | lab run --nc plain, final row | True |
| recorded (e19/e17/e11-long) | R/sparse | `goofspiel:5:order=fixed:info=winners:payoff=points` | scale 1 | lab run --nc plain, final row | True |
| rep2-stalled8.csv | UCF | `goofspiel:5:order=fixed:info=winners:payoff=points` | scale 1.0000000001 | lab run --nc plain, final row | True |
| rep2-stalled8.csv | UNDO | `goofspiel:5:order=fixed:info=winners:payoff=points` | scale 1.0000000001 | lab run --nc plain, final row | True |
| rep-stalled61-rs@run (plain lab run) | R/sparse | `leduc:bets=2-2` | scale 1 | lab run --nc plain, final row | True |
| rep-stalled61-rs@run (plain lab run) | R/sparse | `leduc:bets=2-2` | scale 1.0000000001 | lab run --nc plain, final row | True |
| `f16-hor.csv` | UCF | `signal:seed=1702` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f16-hor.csv` | R/sparse | `signal:seed=1702` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f16-hor.csv` | UCF | `signal:seed=1702` | scale 1.0000000001 | lab run (precise), every checkpoint (20) | True |
| `f16-hor.csv` | R/sparse | `signal:seed=1702` | scale 1.0000000001 | lab run (precise), every checkpoint (20) | True |
| `f16-halfb.csv` | STEP4 | `signal:seed=29` | scale 1 | lab run (precise), every checkpoint (16) | True |
| `f16-halfb.csv` | STEP4 | `signal:seed=29` | scale 1.0000000001 | lab run (precise), every checkpoint (16) | True |
| `f16-long69.csv` | STEP4 | `signal:seed=554+mistake:30:1:257` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f15-ladder-plain.csv` | R/sparse | `signal:seed=554+mistake:30:1:257` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f15-ladder-plain.csv` | R/sparse | `signal:seed=554+mistake:30:1:257` | scale 1.0000000001 | lab run (precise), every checkpoint (20) | True |
| `f16-long69.csv` | STEP4 | `signal:seed=9` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f15-ladder-plain.csv` | R/sparse | `signal:seed=9` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f16-long69.csv` | STEP4 | `signal:seed=9` | scale 1.0000000001 | lab run (precise), every checkpoint (20) | True |
| `f15-ladder-plain.csv` | R/sparse | `signal:seed=9` | scale 1.0000000001 | lab run (precise), every checkpoint (20) | True |
| `f16-hor.csv` | UCF | `signal:seed=98039` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f16-hor.csv` | R/sparse | `signal:seed=98039` | scale 1 | lab run (precise), every checkpoint (20) | True |
| `f16-hor.csv` | UCF | `signal:seed=98039` | scale 1.0000000001 | lab run (precise), every checkpoint (20) | True |
| `f16-hor.csv` | R/sparse | `signal:seed=98039` | scale 1.0000000001 | lab run (precise), every checkpoint (20) | True |
| `rep-stalled61-ucf+uc+undo-1.csv` | UNDO | every one of the 61 | shift 0 | lab run --nc plain, final row | 61 of 61 |

All reproduced to the last bit: True

UNDO's pace product on the unshifted 61 at 50,000 (`lab run --diag`, every infoset every 1,000 iterations; `results/n16-undo61-pace.csv`), the five lowest:

| game | smallest product | at iteration | samples below 1e-100 | at or below 1e-200 |
|---|---|---|---|---|
| `leduc:bets=2-2` | 1.52e-25 | 49,000 | 0 | 0 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 1.74e-13 | 6,000 | 0 | 0 |
| `signal:seed=19` | 1.4e-07 | 2,000 | 0 | 0 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 1.18e-06 | 1,000 | 0 | 0 |
| `signal:seed=30` | 5.44e-05 | 29,000 | 0 | 0 |

Games with any sample at or below 1e-200 (af0b492's floor): 0 of 61.

## Half A at 5,000: the composition reading

NEW takes the smaller of 0.5 and the gain's hold; NEWX (`/gainp:10:0.6:times`) 0.5 times the hold. Rule fixed before the screen: the product reading is used for the big sweeps only if NEWX / NEW has its whole 5-95% band below 1 (rel2); otherwise min.

| comparison (half A) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| NEWX / NEW | 96 | 1 (0.934-1.09) | 1.06 (0.952-1.19) | 0 / 0 | 7 / 2 | 5; 5 |
| NEW / UCF | 96 | 0.909 (0.737-1.09) | 0.904 (0.715-1.12) | 0 / 2 | 4 / 7 | 5; 5 |
| NEWX / UCF | 96 | 0.909 (0.733-1.1) | 0.958 (0.749-1.2) | 0 / 2 | 4 / 7 | 5; 5 |

- NEWX / NEW (rel2, 96 games, 1): NEWX furthest ahead on `signal:seed=554+mistake:30:1:257` -0.89, `leduc+noise:0.1:953+skew:2:122` -0.14, `signal:seed=9` -0.10; furthest behind on `matrix:seed=4` +0.60, `duel:seed=68` +0.26, `signal:seed=6` +0.10 (orders, mean over copies). Without the 3 games on the ratio's side (`signal:seed=554+mistake:30:1:257`, `leduc+noise:0.1:953+skew:2:122`, `signal:seed=9`; n/a of its log): 1.03 (0.965-1.11).
- NEW / UCF (rel2, 96 games, 0.909): NEW furthest ahead on `liars-dice:sides=5:dice=1-1:wild=1` -3.39, `leduc` -1.93, `leduc+reveal:0.3+reveal:0.1` -1.32; furthest behind on `signal:seed=6` +1.25, `duel:seed=68` +1.08, `duel:seed=10` +0.65 (orders, mean over copies). Without the 3 games on the ratio's side (`liars-dice:sides=5:dice=1-1:wild=1`, `leduc`, `leduc+reveal:0.3+reveal:0.1`; 167% of its log): 1.07 (0.972-1.16).

Chosen: **min** (NEWX / NEW rel2 1 (0.934-1.09)).

## The 69 at 50,000

### all 69

| comparison (all 69) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 69 | 5.99 (4.32-8.06) | 6.6 (4.45-9.37) | 1 / 8 | 1 / 12 | 3-5; 1-5 |
| R/sparse / UCF | 69 | 17.3 (13.5-22.7) | 21.5 (15.4-29) | 0 / 15 | 0 / 16 | 1-5; 1-5 |
| UNDO / UCF | 69 | 1.36 (0.952-2.02) | 1.37 (0.886-2.15) | 0 / 1 | 3 / 2 | 1-5; 1-5 |
| NEW / UCF | 69 | 1.92 (1.33-2.89) | 2.03 (1.3-3.22) | 0 / 2 | 1 / 6 | 3-5; 1-5 |
| NEWCF / UCF | 69 | 1.5 (0.972-2.38) | 1.58 (0.948-2.67) | 0 / 1 | 1 / 5 | 3-5; 1-5 |
| NEWX / UCF | 61 | 1.34 (0.806-2.14) | 1.4 (0.784-2.4) | 0 / 0 | 2 / 4 | 5; 1-5 |
| NEW / STEP4 | 69 | 0.321 (0.23-0.472) | 0.307 (0.21-0.47) | 7 / 3 | 10 / 4 | 3-5; 3-5 |
| NEW / UNDO | 69 | 1.41 (0.921-2.14) | 1.49 (0.927-2.35) | 0 / 1 | 1 / 6 | 3-5; 1-5 |
| NEWCF / NEW | 69 | 0.782 (0.486-1.26) | 0.777 (0.457-1.32) | 2 / 0 | 6 / 1 | 3-5; 3-5 |
| STEP4 / R/sparse | 69 | 0.345 (0.27-0.408) | 0.307 (0.232-0.371) | 10 / 2 | 12 / 3 | 3-5; 1-5 |
| UNDO / R/sparse | 69 | 0.0786 (0.0604-0.111) | 0.0635 (0.0475-0.0918) | 13 / 1 | 16 / 2 | 1-5; 1-5 |
| NEWX / NEW | 61 | 0.691 (0.408-1.09) | 0.689 (0.39-1.14) | 0 / 0 | 5 / 2 | 5; 3-5 |

- NEW / UCF (rel2, 69 games, 1.92): NEW furthest ahead on `duel:seed=27` -3.63, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `leduc+reveal:0.3+reveal:0.1` -0.00; furthest behind on `duel:seed=24` +8.69, `leduc:bets=2-2` +8.46, `goofspiel:4:order=random:info=winners:payoff=points` +2.04 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=24`, `leduc:bets=2-2`, `goofspiel:4:order=random:info=winners:payoff=points`; 98% of its log): 1.01 (0.723-1.45).
- NEWCF / UCF (rel2, 69 games, 1.5): NEWCF furthest ahead on `duel:seed=27` -3.01, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `signal:seed=9` -0.14; furthest behind on `duel:seed=24` +6.15, `goofspiel:4:order=random:info=winners:payoff=points` +3.69, `signal:seed=554+mistake:30:1:257` +1.74 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=24`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`; 95% of its log): 1.02 (0.715-1.53).
- NEWX / UCF (rel2, 61 games, 1.34): NEWX furthest ahead on `duel:seed=27` -2.84, `signal:seed=554+mistake:30:1:257` -1.76, `signal:seed=9` -1.20; furthest behind on `leduc:bets=2-2` +6.60, `duel:seed=24` +5.56, `duel:seed=68` +1.25 (orders, mean over copies). Without the 3 games on the ratio's side (`leduc:bets=2-2`, `duel:seed=24`, `duel:seed=68`; 174% of its log): 0.797 (0.547-1.12).
- STEP4 / UCF (rel2, 69 games, 5.99): STEP4 furthest ahead on `signal:seed=554+mistake:30:1:257` -1.76, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `duel:seed=24` -1.05; furthest behind on `signal:seed=19` +8.16, `leduc:cap=1` +7.94, `signal:seed=30` +7.93 (orders, mean over copies). Without the 3 games on the ratio's side (`signal:seed=19`, `leduc:cap=1`, `signal:seed=30`; 45% of its log): 2.81 (1.99-3.83).
- UNDO / UCF (rel2, 69 games, 1.36): UNDO furthest ahead on `duel:seed=27` -1.55, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `signal:seed=554+mistake:30:1:257` -0.90; furthest behind on `leduc:bets=2-2` +8.39, `duel:seed=24` +2.53, `signal:seed=30` +1.79 (orders, mean over copies). Without the 3 games on the ratio's side (`leduc:bets=2-2`, `duel:seed=24`, `signal:seed=30`; 137% of its log): 0.888 (0.673-1.22).
- NEW / STEP4 (rel2, 69 games, 0.321): NEW furthest ahead on `signal:seed=19` -8.16, `leduc:cap=1` -7.94, `signal:seed=34` -7.78; furthest behind on `duel:seed=24` +9.74, `signal:seed=554+mistake:30:1:257` +3.52, `goofspiel:4:order=random:info=winners:payoff=points` +2.04 (orders, mean over copies). Without the 3 games on the ratio's side (`signal:seed=19`, `leduc:cap=1`, `signal:seed=34`; 70% of its log): 0.7 (0.497-1.05).
- NEW / UNDO (rel2, 69 games, 1.41): NEW furthest ahead on `duel:seed=27` -2.09, `signal:seed=30` -0.34, `leduc+noise:0.1:953+skew:2:122` -0.01; furthest behind on `duel:seed=24` +6.16, `signal:seed=554+mistake:30:1:257` +2.65, `goofspiel:4:order=random:info=winners:payoff=points` +2.04 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=24`, `signal:seed=554+mistake:30:1:257`, `goofspiel:4:order=random:info=winners:payoff=points`; 106% of its log): 0.98 (0.673-1.35).

### the 65 (without the four stall games)

| comparison (the 65 (without the four stall games)) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 65 | 6.06 (4.37-8.34) | 6.64 (4.42-9.4) | 1 / 8 | 1 / 10 | 3-5; 1-5 |
| R/sparse / UCF | 65 | 7.1 (5.44-9.45) | 7.88 (5.55-10.8) | 0 / 11 | 0 / 12 | 1-5; 1-5 |
| UNDO / UCF | 65 | 1.39 (0.947-2.1) | 1.4 (0.886-2.27) | 0 / 1 | 3 / 2 | 1-5; 1-5 |
| NEW / UCF | 65 | 2 (1.35-3.05) | 2.13 (1.33-3.45) | 0 / 2 | 1 / 6 | 3-5; 1-5 |
| NEWCF / UCF | 65 | 1.5 (0.953-2.39) | 1.58 (0.936-2.68) | 0 / 1 | 1 / 5 | 3-5; 1-5 |
| NEWX / UCF | 57 | 1.36 (0.774-2.26) | 1.41 (0.742-2.5) | 0 / 0 | 2 / 4 | 5; 1-5 |
| NEW / STEP4 | 65 | 0.33 (0.232-0.486) | 0.32 (0.217-0.494) | 7 / 3 | 8 / 4 | 3-5; 3-5 |
| NEW / UNDO | 65 | 1.44 (0.917-2.23) | 1.52 (0.923-2.45) | 0 / 1 | 1 / 6 | 3-5; 1-5 |
| NEWCF / NEW | 65 | 0.749 (0.456-1.24) | 0.745 (0.431-1.3) | 2 / 0 | 6 / 1 | 3-5; 3-5 |
| STEP4 / R/sparse | 65 | 0.853 (0.677-0.942) | 0.842 (0.643-0.967) | 6 / 2 | 8 / 3 | 3-5; 1-5 |
| UNDO / R/sparse | 65 | 0.196 (0.147-0.28) | 0.178 (0.13-0.262) | 9 / 1 | 12 / 2 | 1-5; 1-5 |
| NEWX / NEW | 57 | 0.673 (0.379-1.1) | 0.657 (0.353-1.13) | 0 / 0 | 5 / 2 | 5; 3-5 |

- NEW / UCF (rel2, 65 games, 2): NEW furthest ahead on `duel:seed=27` -3.63, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `leduc+reveal:0.3+reveal:0.1` -0.00; furthest behind on `duel:seed=24` +8.69, `leduc:bets=2-2` +8.46, `goofspiel:4:order=random:info=winners:payoff=points` +2.04 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=24`, `leduc:bets=2-2`, `goofspiel:4:order=random:info=winners:payoff=points`; 98% of its log): 1.01 (0.707-1.48).
- NEWCF / UCF (rel2, 65 games, 1.5): NEWCF furthest ahead on `duel:seed=27` -3.01, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `signal:seed=9` -0.14; furthest behind on `duel:seed=24` +6.15, `goofspiel:4:order=random:info=winners:payoff=points` +3.69, `signal:seed=554+mistake:30:1:257` +1.74 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=24`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=554+mistake:30:1:257`; 102% of its log): 0.993 (0.681-1.44).
- NEWX / UCF (rel2, 57 games, 1.36): NEWX furthest ahead on `duel:seed=27` -2.84, `signal:seed=554+mistake:30:1:257` -1.76, `signal:seed=9` -1.20; furthest behind on `leduc:bets=2-2` +6.60, `duel:seed=24` +5.56, `duel:seed=68` +1.25 (orders, mean over copies). Without the 3 games on the ratio's side (`leduc:bets=2-2`, `duel:seed=24`, `duel:seed=68`; 174% of its log): 0.784 (0.525-1.12).
- STEP4 / UCF (rel2, 65 games, 6.06): STEP4 furthest ahead on `signal:seed=554+mistake:30:1:257` -1.76, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `duel:seed=24` -1.05; furthest behind on `signal:seed=19` +8.16, `leduc:cap=1` +7.94, `signal:seed=30` +7.93 (orders, mean over copies). Without the 3 games on the ratio's side (`signal:seed=19`, `leduc:cap=1`, `signal:seed=30`; 47% of its log): 2.71 (1.92-3.78).
- UNDO / UCF (rel2, 65 games, 1.39): UNDO furthest ahead on `duel:seed=27` -1.55, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` -1.18, `signal:seed=554+mistake:30:1:257` -0.90; furthest behind on `leduc:bets=2-2` +8.39, `duel:seed=24` +2.53, `signal:seed=30` +1.79 (orders, mean over copies). Without the 3 games on the ratio's side (`leduc:bets=2-2`, `duel:seed=24`, `signal:seed=30`; 137% of its log): 0.881 (0.655-1.23).
- NEW / STEP4 (rel2, 65 games, 0.33): NEW furthest ahead on `signal:seed=19` -8.16, `leduc:cap=1` -7.94, `signal:seed=34` -7.78; furthest behind on `duel:seed=24` +9.74, `signal:seed=554+mistake:30:1:257` +3.52, `goofspiel:4:order=random:info=winners:payoff=points` +2.04 (orders, mean over copies). Without the 3 games on the ratio's side (`signal:seed=19`, `leduc:cap=1`, `signal:seed=34`; 76% of its log): 0.758 (0.526-1.14).
- NEW / UNDO (rel2, 65 games, 1.44): NEW furthest ahead on `duel:seed=27` -2.09, `signal:seed=30` -0.34, `leduc+noise:0.1:953+skew:2:122` -0.01; furthest behind on `duel:seed=24` +6.16, `signal:seed=554+mistake:30:1:257` +2.65, `goofspiel:4:order=random:info=winners:payoff=points` +2.04 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=24`, `signal:seed=554+mistake:30:1:257`, `goofspiel:4:order=random:info=winners:payoff=points`; 106% of its log): 0.978 (0.656-1.37).

### the four stall games

| comparison (the four stall games) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 4 | 4.85 (1-33.7) | 6.07 (1.04-54.4) | 0 / 0 | 0 / 2 | 5; 5 |
| R/sparse / UCF | 4 | 3.43e+07 (3.37e+07-3.5e+07) | 2.65e+08 (1.58e+08-5.56e+08) | 0 / 4 | 0 / 4 | 2; 5 |
| UNDO / UCF | 4 | 1 (1-1) | 0.892 (0.365-2.14) | 0 / 0 | 0 / 0 | 5; 5 |
| NEW / UCF | 4 | 1 (1-1) | 0.951 (0.457-2.18) | 0 / 0 | 0 / 0 | 5; 5 |
| NEWCF / UCF | 4 | 1.58 (1-9.72) | 1.48 (0.427-19.5) | 0 / 0 | 0 / 0 | 5; 5 |
| NEWX / UCF | 4 | 1 (1-1) | 1.28 (0.598-2.92) | 0 / 0 | 0 / 0 | 5; 5 |
| NEW / STEP4 | 4 | 0.206 (0.0297-1) | 0.157 (0.0182-0.885) | 0 / 0 | 2 / 0 | 5; 5 |
| NEW / UNDO | 4 | 1 (1-1) | 1.07 (0.514-2.42) | 0 / 0 | 0 / 0 | 5; 5 |
| NEWCF / NEW | 4 | 1.58 (1-9.72) | 1.55 (0.483-19.7) | 0 / 0 | 0 / 0 | 5; 5 |
| STEP4 / R/sparse | 4 | 1.41e-07 (2.93e-08-9.87e-07) | 2.29e-08 (4.25e-09-1.86e-07) | 4 / 0 | 4 / 0 | 5; 2 |
| UNDO / R/sparse | 4 | 2.91e-08 (2.86e-08-2.97e-08) | 3.36e-09 (1.66e-09-5.73e-09) | 4 / 0 | 4 / 0 | 5; 2 |
| NEWX / NEW | 4 | 1 (1-1) | 1.34 (0.682-2.59) | 0 / 0 | 0 / 0 | 5; 5 |

### the 61 (without the heavy 8)

| comparison (the 61 (without the heavy 8)) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 61 | 7.57 (5.23-10.6) | 9.02 (5.76-13.4) | 1 / 8 | 1 / 12 | 5; 5 |
| R/sparse / UCF | 61 | 25.2 (19.1-34.2) | 35.1 (24.3-49.4) | 0 / 15 | 0 / 16 | 2-5; 5 |
| UNDO / UCF | 61 | 1.42 (0.944-2.2) | 1.43 (0.885-2.39) | 0 / 1 | 3 / 2 | 5; 5 |
| NEW / UCF | 61 | 1.94 (1.33-2.88) | 2.03 (1.28-3.24) | 0 / 2 | 1 / 6 | 5; 5 |
| NEWCF / UCF | 61 | 1.38 (0.877-2.26) | 1.41 (0.825-2.49) | 0 / 1 | 1 / 4 | 5; 5 |
| NEWX / UCF | 61 | 1.34 (0.806-2.14) | 1.4 (0.784-2.4) | 0 / 0 | 2 / 4 | 5; 5 |
| NEW / STEP4 | 61 | 0.256 (0.184-0.376) | 0.225 (0.156-0.343) | 7 / 3 | 10 / 4 | 5; 5 |
| NEW / UNDO | 61 | 1.36 (0.874-2.08) | 1.42 (0.86-2.27) | 0 / 1 | 1 / 6 | 5; 5 |
| NEWCF / NEW | 61 | 0.712 (0.446-1.17) | 0.694 (0.415-1.2) | 2 / 0 | 6 / 0 | 5; 5 |
| STEP4 / R/sparse | 61 | 0.3 (0.228-0.363) | 0.257 (0.189-0.319) | 10 / 2 | 12 / 3 | 5; 2-5 |
| UNDO / R/sparse | 61 | 0.0563 (0.0417-0.0824) | 0.0409 (0.0294-0.0619) | 13 / 1 | 16 / 2 | 5; 2-5 |
| NEWX / NEW | 61 | 0.691 (0.408-1.09) | 0.689 (0.39-1.14) | 0 / 0 | 5 / 2 | 5; 5 |

- NEWX / NEW (rel2, 61 games, 0.691): NEWX furthest ahead on `signal:seed=554+mistake:30:1:257` -3.52, `duel:seed=24` -3.12, `leduc:bets=2-2` -1.85; furthest behind on `duel:seed=68` +1.25, `duel:seed=27` +0.80, `leduc:suits=3` +0.74 (orders, mean over copies). Without the 3 games on the ratio's side (`signal:seed=554+mistake:30:1:257`, `duel:seed=24`, `leduc:bets=2-2`; 87% of its log): 0.949 (0.63-1.34).
- NEWCF / NEW (rel2, 61 games, 0.712): NEWCF furthest ahead on `leduc:bets=2-2` -6.95, `duel:seed=24` -2.53, `signal:seed=9` -0.63; furthest behind on `signal:seed=890+skew:1:891` +0.79, `duel:seed=27` +0.63, `leduc+noise:0.1:953+skew:2:122` +0.03 (orders, mean over copies). Without the 3 games on the ratio's side (`leduc:bets=2-2`, `duel:seed=24`, `signal:seed=9`; 112% of its log): 1.04 (0.67-1.65).

### Q2: the four stall games, copies at the floor

| game | STEP4: at rel2 floor / copies (abs) | R/sparse: at rel2 floor / copies (abs) | UNDO: at rel2 floor / copies (abs) | UCF: at rel2 floor / copies (abs) | NEW: at rel2 floor / copies (abs) | NEWCF: at rel2 floor / copies (abs) | NEWX: at rel2 floor / copies (abs) |
|---|---|---|---|---|---|---|---|
| `signal:seed=5` | 5 / 5 (3) | 0 / 2 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (1) | 5 / 5 (1) | 5 / 5 (0) |
| `signal:seed=63` | 2 / 5 (0) | 0 / 2 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) |
| `leduc+skew:2:883+drop:0.25:838` | 5 / 5 (3) | 0 / 2 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) |
| `signal:seed=890+skew:1:891` | 1 / 5 (0) | 0 / 2 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 4 / 5 (0) | 5 / 5 (0) |

| game | STEP4: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) | UNDO: lowest / median / highest (copies) | UCF: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) | NEWX: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|---|
| `signal:seed=5` | -13.40 / -13.40 / -13.40 (5) | -5.89 / -5.88 / -5.87 (2) | -13.40 / -13.40 / -13.40 (5) | -13.40 / -13.40 / -13.40 (5) | -13.40 / -13.40 / -13.40 (5) | -13.40 / -13.40 / -13.40 (5) | -13.40 / -13.40 / -13.40 (5) |
| `signal:seed=63` | -13.44 / -13.25 / -9.32 (5) | -6.03 / -6.01 / -6.00 (2) | -13.44 / -13.44 / -13.44 (5) | -13.44 / -13.44 / -13.44 (5) | -13.44 / -13.44 / -13.44 (5) | -13.44 / -13.44 / -13.44 (5) | -13.44 / -13.44 / -13.44 (5) |
| `leduc+skew:2:883+drop:0.25:838` | -13.28 / -13.28 / -13.28 (5) | -6.11 / -6.11 / -6.11 (2) | -13.28 / -13.28 / -13.28 (5) | -13.28 / -13.28 / -13.28 (5) | -13.28 / -13.28 / -13.28 (5) | -13.28 / -13.28 / -13.28 (5) | -13.28 / -13.28 / -13.28 (5) |
| `signal:seed=890+skew:1:891` | -13.17 / -11.28 / -11.16 (5) | -5.15 / -5.15 / -5.14 (2) | -13.17 / -13.17 / -13.17 (5) | -13.17 / -13.17 / -13.17 (5) | -13.17 / -13.17 / -13.17 (5) | -13.17 / -13.17 / -9.22 (5) | -13.17 / -13.17 / -13.17 (5) |

### Q3: `signal:seed=9` and `leduc+noise:0.1:953+skew:2:122`

| game | STEP4: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) | UNDO: lowest / median / highest (copies) | UCF: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) | NEWX: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|---|
| `signal:seed=9` | -7.41 / -7.00 / -6.92 (5) | -7.47 / -6.33 / -6.28 (5) | -6.48 / -6.41 / -5.13 (5) | -6.67 / -6.33 / -4.99 (5) | -6.32 / -5.53 / -5.09 (5) | -6.87 / -6.26 / -5.94 (5) | -13.40 / -5.98 / -5.50 (5) |
| `leduc+noise:0.1:953+skew:2:122` | -5.97 / -5.94 / -5.90 (5) | -5.78 / -5.76 / -5.74 (2) | -6.20 / -6.10 / -5.89 (5) | -6.20 / -6.09 / -5.96 (5) | -6.16 / -6.06 / -6.04 (5) | -6.18 / -6.09 / -5.93 (5) | -6.19 / -6.16 / -6.01 (5) |

- `signal:seed=9`: NEW worst -5.09, best -6.32; UCF worst -4.99, best -6.67: NEW neither (by -1.58 worst-against-best, -0.80 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: NEW worst -6.04, best -6.16; UCF worst -5.96, best -6.20: NEW neither (by -0.17 worst-against-best, -0.03 by medians; rel2)
- `signal:seed=9`: NEWCF worst -5.94, best -6.87; UCF worst -4.99, best -6.67: NEWCF neither (by -0.73 worst-against-best, -0.07 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: NEWCF worst -5.93, best -6.18; UCF worst -5.96, best -6.20: NEWCF neither (by -0.27 worst-against-best, -0.00 by medians; rel2)
- `signal:seed=9`: NEWX worst -5.50, best -13.40; UCF worst -4.99, best -6.67: NEWX neither (by -1.17 worst-against-best, -0.35 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: NEWX worst -6.01, best -6.19; UCF worst -5.96, best -6.20: NEWX neither (by -0.20 worst-against-best, +0.07 by medians; rel2)
- `signal:seed=9`: STEP4 worst -6.92, best -7.41; UCF worst -4.99, best -6.67: STEP4 wins in every copy (by +0.25 worst-against-best, +0.67 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: STEP4 worst -5.90, best -5.97; UCF worst -5.96, best -6.20: STEP4 neither (by -0.30 worst-against-best, -0.15 by medians; rel2)
- `signal:seed=9`: UNDO worst -5.13, best -6.48; UCF worst -4.99, best -6.67: UNDO neither (by -1.53 worst-against-best, +0.08 by medians; rel2)
- `leduc+noise:0.1:953+skew:2:122`: UNDO worst -5.89, best -6.20; UCF worst -5.96, best -6.20: UNDO neither (by -0.32 worst-against-best, +0.01 by medians; rel2)

### Q4: the copy spread (highest minus lowest copy, orders) where the pace is the amplifier

| game | floor | STEP4 | R/sparse | UNDO | UCF | NEW | NEWCF | NEWX |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | rel2 | 0.00 (5) | 0.00 (2) | 5.96 (5) | 4.12 (5) | 0.78 (5) | 3.08 (5) | 9.56 (5) |
| `duel:seed=24` | abs | 0.00 (5) | 0.00 (2) | 6.17 (5) | 4.72 (5) | 0.78 (5) | 3.08 (5) | 9.94 (5) |
| `duel:seed=27` | rel2 | 0.00 (5) | 0.00 (2) | 6.03 (5) | 6.43 (5) | 1.15 (5) | 6.38 (5) | 1.51 (5) |
| `duel:seed=27` | abs | 0.00 (5) | 0.00 (2) | 6.03 (5) | 6.62 (5) | 1.15 (5) | 6.52 (5) | 1.51 (5) |
| `signal:seed=554+mistake:30:1:257` | rel2 | 0.00 (5) | 0.00 (5) | 4.32 (5) | 4.48 (5) | 7.14 (5) | 7.07 (5) | 0.00 (5) |
| `signal:seed=554+mistake:30:1:257` | abs | 0.89 (5) | 0.69 (5) | 6.40 (5) | 6.56 (5) | 7.68 (5) | 7.61 (5) | 0.24 (5) |

| game | STEP4: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) | UNDO: lowest / median / highest (copies) | UCF: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) | NEWX: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|---|
| `duel:seed=24` | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (2) | -14.40 / -9.62 / -8.44 (5) | -14.40 / -14.40 / -10.28 (5) | -4.92 / -4.68 / -4.14 (5) | -9.15 / -6.25 / -6.07 (5) | -14.40 / -5.51 / -4.84 (5) |
| `duel:seed=27` | -7.21 / -7.21 / -7.21 (5) | -7.11 / -7.11 / -7.11 (2) | -14.22 / -11.54 / -8.19 (5) | -14.40 / -8.49 / -7.97 (5) | -13.97 / -13.13 / -12.82 (5) | -14.40 / -13.34 / -8.01 (5) | -13.34 / -12.13 / -11.83 (5) |
| `signal:seed=554+mistake:30:1:257` | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -8.60 (5) | -12.92 / -12.92 / -8.44 (5) | -12.92 / -8.51 / -5.78 (5) | -12.92 / -8.51 / -5.85 (5) | -12.92 / -12.92 / -12.92 (5) |

### Q5: `leduc:bets=2-2`

| game | STEP4: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) | UNDO: lowest / median / highest (copies) | UCF: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) | NEWX: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | -6.51 / -6.47 / -6.31 (5) | -5.72 / -5.66 / -5.60 (2) | -5.11 / -5.08 / -4.96 (5) | -13.44 / -13.44 / -13.44 (5) | -5.29 / -4.94 / -4.86 (5) | -13.44 / -13.44 / -5.91 (5) | -13.44 / -5.27 / -4.85 (5) |
| `leduc:bets=2-2` | 0 / 5 (0) | 0 / 2 (0) | 0 / 5 (0) | 5 / 5 (1) | 0 / 5 (0) | 4 / 5 (0) | 1 / 5 (0) |

- `leduc:bets=2-2`: NEW worst -4.86, best -5.29; UCF worst -13.44, best -13.44: NEW loses in every copy (by -8.58 worst-against-best, -8.50 by medians; rel2)
- `leduc:bets=2-2`: NEWCF worst -5.91, best -13.44; UCF worst -13.44, best -13.44: NEWCF neither (by -7.53 worst-against-best, +0.00 by medians; rel2)
- `leduc:bets=2-2`: NEWX worst -4.85, best -13.44; UCF worst -13.44, best -13.44: NEWX neither (by -8.60 worst-against-best, -8.17 by medians; rel2)

## Half B at 5,000

### all 96

| comparison (all 96) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 96 | 2.93 (2.37-3.63) | 3.05 (2.37-3.89) | 3 / 17 | 3 / 19 | 5; 5 |
| R/sparse / UCF | 96 | 6.69 (5.3-8.75) | 8.26 (6.24-11.2) | 3 / 19 | 3 / 20 | 5; 5 |
| UNDO / UCF | 96 | 1.09 (0.811-1.48) | 1.09 (0.773-1.55) | 0 / 0 | 1 / 4 | 5; 5 |
| NEW / UCF | 96 | 1.87 (1.27-2.7) | 2.08 (1.36-3.12) | 1 / 5 | 5 / 15 | 5; 5 |
| NEWCF / UCF | 96 | 1.55 (1.11-2.15) | 1.72 (1.16-2.51) | 1 / 4 | 5 / 14 | 5; 5 |
| NEW / STEP4 | 96 | 0.639 (0.45-0.876) | 0.684 (0.47-0.966) | 15 / 2 | 19 / 4 | 5; 5 |
| NEW / UNDO | 96 | 1.72 (1.15-2.5) | 1.91 (1.22-2.9) | 1 / 4 | 5 / 15 | 5; 5 |
| NEWCF / NEW | 96 | 0.827 (0.554-1.25) | 0.823 (0.522-1.31) | 0 / 0 | 5 / 3 | 5; 5 |
| STEP4 / R/sparse | 96 | 0.438 (0.355-0.508) | 0.369 (0.291-0.434) | 15 / 2 | 17 / 4 | 5; 5 |

- NEW / UCF (rel2, 96 games, 1.87): NEW furthest ahead on `duel:seed=64` -3.12, `duel:seed=65` -1.78, `duel:seed=27` -0.06; furthest behind on `duel:seed=42` +8.37, `signal:seed=34` +3.74, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` +3.32 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=42`, `signal:seed=34`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`; 59% of its log): 1.3 (1.03-1.69).
- NEWCF / UCF (rel2, 96 games, 1.55): NEWCF furthest ahead on `duel:seed=64` -3.12, `duel:seed=65` -1.78, `duel:seed=27` -0.08; furthest behind on `liars-dice:4+mistake:100:0.5:258` +5.71, `signal:seed=34` +3.74, `leduc:suits=3` +3.30 (orders, mean over copies). Without the 3 games on the ratio's side (`liars-dice:4+mistake:100:0.5:258`, `signal:seed=34`, `leduc:suits=3`; 70% of its log): 1.15 (0.877-1.52).

### 93, without the three stall games

| comparison (93, without the three stall games) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 93 | 2.95 (2.37-3.7) | 3.04 (2.35-3.91) | 3 / 16 | 3 / 18 | 5; 5 |
| R/sparse / UCF | 93 | 3.76 (2.97-4.96) | 4.29 (3.22-5.88) | 3 / 16 | 3 / 17 | 5; 5 |
| UNDO / UCF | 93 | 1.1 (0.808-1.51) | 1.1 (0.77-1.58) | 0 / 0 | 1 / 4 | 5; 5 |
| NEW / UCF | 93 | 1.91 (1.28-2.79) | 2.14 (1.38-3.25) | 1 / 5 | 5 / 15 | 5; 5 |
| NEWCF / UCF | 93 | 1.57 (1.11-2.21) | 1.75 (1.18-2.6) | 1 / 4 | 5 / 14 | 5; 5 |
| NEW / STEP4 | 93 | 0.647 (0.451-0.895) | 0.705 (0.478-1) | 14 / 2 | 18 / 4 | 5; 5 |
| NEW / UNDO | 93 | 1.75 (1.15-2.58) | 1.95 (1.24-3.02) | 1 / 4 | 5 / 15 | 5; 5 |
| NEWCF / NEW | 93 | 0.822 (0.542-1.27) | 0.818 (0.509-1.33) | 0 / 0 | 5 / 3 | 5; 5 |
| STEP4 / R/sparse | 93 | 0.785 (0.631-0.914) | 0.707 (0.555-0.835) | 12 / 2 | 14 / 4 | 5; 5 |

- NEW / UCF (rel2, 93 games, 1.91): NEW furthest ahead on `duel:seed=64` -3.12, `duel:seed=65` -1.78, `duel:seed=27` -0.06; furthest behind on `duel:seed=42` +8.37, `signal:seed=34` +3.74, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` +3.32 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=42`, `signal:seed=34`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`; 59% of its log): 1.32 (1.03-1.71).
- NEWCF / UCF (rel2, 93 games, 1.57): NEWCF furthest ahead on `duel:seed=64` -3.12, `duel:seed=65` -1.78, `duel:seed=27` -0.08; furthest behind on `liars-dice:4+mistake:100:0.5:258` +5.71, `signal:seed=34` +3.74, `leduc:suits=3` +3.30 (orders, mean over copies). Without the 3 games on the ratio's side (`liars-dice:4+mistake:100:0.5:258`, `signal:seed=34`, `leduc:suits=3`; 70% of its log): 1.15 (0.875-1.54).

### the three stall games

| comparison (the three stall games) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 3 | 2.33 (2.33-2.33) | 3.49 (1.88-7.64) | 0 / 1 | 0 / 1 | 5; 5 |
| R/sparse / UCF | 3 | 3.82e+08 (3.72e+08-3.9e+08) | 5.24e+09 (3.25e+09-7.5e+09) | 0 / 3 | 0 / 3 | 5; 5 |
| UNDO / UCF | 3 | 1 (1-1) | 0.98 (0.561-1.76) | 0 / 0 | 0 / 0 | 5; 5 |
| NEW / UCF | 3 | 1 (1-1) | 0.916 (0.55-1.4) | 0 / 0 | 0 / 0 | 5; 5 |
| NEWCF / UCF | 3 | 1 (1-1) | 0.904 (0.529-1.37) | 0 / 0 | 0 / 0 | 5; 5 |
| NEW / STEP4 | 3 | 0.429 (0.428-0.43) | 0.262 (0.131-0.372) | 1 / 0 | 1 / 0 | 5; 5 |
| NEW / UNDO | 3 | 1 (1-1) | 0.935 (0.56-1.42) | 0 / 0 | 0 / 0 | 5; 5 |
| NEWCF / NEW | 3 | 1 (1-1) | 0.987 (0.762-1.25) | 0 / 0 | 0 / 0 | 5; 5 |
| STEP4 / R/sparse | 3 | 6.1e-09 (5.97e-09-6.27e-09) | 6.67e-10 (5.51e-10-1.22e-09) | 3 / 0 | 3 / 0 | 5; 5 |

### The three stall games of half B

| game | STEP4: at rel2 floor / copies (abs) | R/sparse: at rel2 floor / copies (abs) | UNDO: at rel2 floor / copies (abs) | UCF: at rel2 floor / copies (abs) | NEW: at rel2 floor / copies (abs) | NEWCF: at rel2 floor / copies (abs) |
|---|---|---|---|---|---|---|
| `signal:seed=29` | 5 / 5 (5) | 0 / 5 (0) | 5 / 5 (4) | 5 / 5 (3) | 5 / 5 (4) | 5 / 5 (5) |
| `signal:seed=43` | 5 / 5 (2) | 0 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (4) | 5 / 5 (4) |
| `signal:seed=44` | 0 / 5 (0) | 0 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) | 5 / 5 (0) |

| game | STEP4: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) | UNDO: lowest / median / highest (copies) | UCF: lowest / median / highest (copies) | NEW: lowest / median / highest (copies) | NEWCF: lowest / median / highest (copies) |
|---|---|---|---|---|---|---|
| `signal:seed=29` | -13.19 / -13.19 / -13.19 (5) | -5.21 / -5.21 / -5.21 (5) | -13.19 / -13.19 / -13.19 (5) | -13.19 / -13.19 / -13.19 (5) | -13.19 / -13.19 / -13.19 (5) | -13.19 / -13.19 / -13.19 (5) |
| `signal:seed=43` | -13.70 / -13.70 / -13.70 (5) | -4.76 / -4.72 / -4.70 (5) | -13.70 / -13.70 / -13.70 (5) | -13.70 / -13.70 / -13.70 (5) | -13.70 / -13.70 / -13.70 (5) | -13.70 / -13.70 / -13.70 (5) |
| `signal:seed=44` | -12.45 / -12.45 / -12.45 (5) | -4.76 / -4.76 / -4.76 (5) | -13.55 / -13.55 / -13.55 (5) | -13.55 / -13.55 / -13.55 (5) | -13.55 / -13.55 / -13.55 (5) | -13.55 / -13.55 / -13.55 (5) |

## The held-out 20 at 50,000

| comparison (held-out 20 at 50,000) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 20 | 2.12 (1.96-2.21) | 2.1 (1.81-2.42) | 0 / 2 | 0 / 3 | 5; 5 |
| R/sparse / UCF | 20 | 4.32 (2.5-7.28) | 4.49 (2.26-8.9) | 0 / 2 | 0 / 4 | 2; 5 |
| UNDO / UCF | 20 | 0.997 (0.905-1.1) | 0.975 (0.829-1.15) | 0 / 0 | 0 / 1 | 5; 5 |
| NEW / UCF | 20 | 1.84 (1.57-2) | 2 (1.62-2.4) | 1 / 1 | 1 / 2 | 5; 5 |
| NEWCF / UCF | 20 | 1.55 (1.03-2) | 1.62 (1.03-2.24) | 1 / 1 | 1 / 2 | 5; 5 |
| NEW / STEP4 | 20 | 0.87 (0.753-0.922) | 0.953 (0.789-1.1) | 2 / 0 | 3 / 0 | 5; 5 |
| NEWCF / NEW | 20 | 0.84 (0.545-1.16) | 0.811 (0.509-1.15) | 0 / 0 | 1 / 0 | 5; 5 |

Games at the rel2 floor in at least half the copies: STEP4 17, R/sparse 17, UNDO 17, UCF 17, NEW 17, NEWCF 17

- NEW / UCF (rel2, 20 games, 1.84): NEW furthest ahead on `signal:seed=1702` -0.42; furthest behind on `duel:seed=14412` +5.71, `duel:seed=30810+mistake:15:0.25:40638` +0.02 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=14412`, `duel:seed=30810+mistake:15:0.25:40638`, `duel:seed=11830+noise:0.03:37217`; 108% of its log): 0.944 (0.927-0.958).
- NEWCF / UCF (rel2, 20 games, 1.55): NEWCF furthest ahead on `signal:seed=1702` -0.43; furthest behind on `duel:seed=14412` +4.20, `duel:seed=30810+mistake:15:0.25:40638` +0.02 (orders, mean over copies). Without the 3 games on the ratio's side (`duel:seed=14412`, `duel:seed=30810+mistake:15:0.25:40638`, `duel:seed=11830+noise:0.03:37217`; 111% of its log): 0.944 (0.923-0.958).

## The held-out 20 at 5,623

| comparison (held-out 20 at 5,623) | games | rel2 (5-95%) | abs (5-95%) | rel2: ahead / behind in every copy | by medians | copies per game (first; second) |
|---|---|---|---|---|---|---|
| STEP4 / UCF | 20 | 5.46 (3.03-17.2) | 7.33 (3.62-26.6) | 0 / 3 | 0 / 5 | 5; 5 |
| R/sparse / UCF | 20 | 28.8 (27.2-30.6) | 43.6 (37.9-49.4) | 0 / 6 | 1 / 6 | 2; 5 |
| UNDO / UCF | 20 | 1.18 (0.938-2.31) | 1.18 (0.843-2.64) | 0 / 0 | 0 / 0 | 5; 5 |
| NEW / UCF | 20 | 1.21 (0.932-2.65) | 1.41 (0.947-3.53) | 0 / 0 | 2 / 1 | 5; 5 |
| NEWCF / UCF | 20 | 1.8 (0.942-2.96) | 2.15 (0.97-4.03) | 0 / 0 | 2 / 2 | 5; 5 |
| NEW / STEP4 | 20 | 0.221 (0.0595-0.796) | 0.193 (0.0459-0.78) | 3 / 0 | 5 / 0 | 5; 5 |
| NEWCF / NEW | 20 | 1.49 (0.394-2.94) | 1.52 (0.356-3.52) | 0 / 0 | 2 / 1 | 5; 5 |

Games at the rel2 floor in at least half the copies: STEP4 15, R/sparse 13, UNDO 17, UCF 17, NEW 17, NEWCF 16

- NEW / UCF (rel2, 20 games, 1.21): NEW furthest ahead on `duel:seed=14412` -0.10, `signal:seed=1702` -0.09; furthest behind on `liars-dice:4+noise:0.03:99220+noise:0.3:46535` +1.63, `duel:seed=11830+noise:0.03:37217` +0.14, `duel:seed=30810+mistake:15:0.25:40638` +0.05 (orders, mean over copies). Without the 3 games on the ratio's side (`liars-dice:4+noise:0.03:99220+noise:0.3:46535`, `duel:seed=11830+noise:0.03:37217`, `duel:seed=30810+mistake:15:0.25:40638`; 112% of its log): 0.975 (0.921-1.04).
- NEWCF / UCF (rel2, 20 games, 1.8): NEWCF furthest ahead on `signal:seed=1702` -0.12, `duel:seed=14412` -0.10; furthest behind on `liars-dice:4+noise:0.03:99220+noise:0.3:46535` +5.14, `duel:seed=11830+noise:0.03:37217` +0.14, `duel:seed=30810+mistake:15:0.25:40638` +0.05 (orders, mean over copies). Without the 3 games on the ratio's side (`liars-dice:4+noise:0.03:99220+noise:0.3:46535`, `duel:seed=11830+noise:0.03:37217`, `duel:seed=30810+mistake:15:0.25:40638`; 104% of its log): 0.97 (0.919-1.04).

## Optional: R/sparse's three changes from STEP4, one at a time (2 copies)

Each change alone on top of STEP4: full prediction (no `/guess:cur:1:0.5`), `/sparse`, check growth 1.5 (`/restart-avg:0.5:1.5`). R/sparse has all three.

### the four stall games of the 69, 50,000

| game | STEP4: at rel2 floor / copies (abs) | STEP4 full prediction: at rel2 floor / copies (abs) | STEP4 /sparse: at rel2 floor / copies (abs) | STEP4 growth 1.5: at rel2 floor / copies (abs) | R/sparse: at rel2 floor / copies (abs) |
|---|---|---|---|---|---|
| `signal:seed=5` | 5 / 5 (3) | 0 / 2 (0) | 2 / 2 (2) | 2 / 2 (1) | 0 / 2 (0) |
| `signal:seed=63` | 2 / 5 (0) | 0 / 2 (0) | 0 / 2 (0) | 2 / 2 (0) | 0 / 2 (0) |
| `leduc+skew:2:883+drop:0.25:838` | 5 / 5 (3) | 0 / 2 (0) | 2 / 2 (2) | 2 / 2 (2) | 0 / 2 (0) |
| `signal:seed=890+skew:1:891` | 1 / 5 (0) | 0 / 2 (0) | 1 / 2 (0) | 2 / 2 (0) | 0 / 2 (0) |

| game | STEP4: lowest / median / highest (copies) | STEP4 full prediction: lowest / median / highest (copies) | STEP4 /sparse: lowest / median / highest (copies) | STEP4 growth 1.5: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) |
|---|---|---|---|---|---|
| `signal:seed=5` | -13.40 / -13.40 / -13.40 (5) | -5.87 / -5.86 / -5.86 (2) | -13.40 / -13.40 / -13.40 (2) | -13.40 / -13.40 / -13.40 (2) | -5.89 / -5.88 / -5.87 (2) |
| `signal:seed=63` | -13.44 / -13.25 / -9.32 (5) | -5.92 / -5.91 / -5.89 (2) | -7.58 / -7.26 / -6.93 (2) | -13.44 / -13.44 / -13.44 (2) | -6.03 / -6.01 / -6.00 (2) |
| `leduc+skew:2:883+drop:0.25:838` | -13.28 / -13.28 / -13.28 (5) | -6.19 / -6.15 / -6.10 (2) | -13.28 / -13.28 / -13.28 (2) | -13.28 / -13.28 / -13.28 (2) | -6.11 / -6.11 / -6.11 (2) |
| `signal:seed=890+skew:1:891` | -13.17 / -11.28 / -11.16 (5) | -5.11 / -5.11 / -5.11 (2) | -13.17 / -12.41 / -11.65 (2) | -13.17 / -13.17 / -13.17 (2) | -5.15 / -5.15 / -5.14 (2) |

### half B's three stall games, 5,000

| game | STEP4: at rel2 floor / copies (abs) | STEP4 full prediction: at rel2 floor / copies (abs) | STEP4 /sparse: at rel2 floor / copies (abs) | STEP4 growth 1.5: at rel2 floor / copies (abs) | R/sparse: at rel2 floor / copies (abs) |
|---|---|---|---|---|---|
| `signal:seed=29` | 5 / 5 (5) | 0 / 2 (0) | 2 / 2 (1) | 2 / 2 (1) | 0 / 5 (0) |
| `signal:seed=43` | 5 / 5 (2) | 0 / 2 (0) | 2 / 2 (1) | 2 / 2 (2) | 0 / 5 (0) |
| `signal:seed=44` | 0 / 5 (0) | 0 / 2 (0) | 0 / 2 (0) | 0 / 2 (0) | 0 / 5 (0) |

| game | STEP4: lowest / median / highest (copies) | STEP4 full prediction: lowest / median / highest (copies) | STEP4 /sparse: lowest / median / highest (copies) | STEP4 growth 1.5: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) |
|---|---|---|---|---|---|
| `signal:seed=29` | -13.19 / -13.19 / -13.19 (5) | -5.46 / -5.46 / -5.46 (2) | -13.19 / -13.19 / -13.19 (2) | -13.19 / -13.19 / -13.19 (2) | -5.21 / -5.21 / -5.21 (5) |
| `signal:seed=43` | -13.70 / -13.70 / -13.70 (5) | -4.68 / -4.67 / -4.66 (2) | -13.70 / -13.70 / -13.70 (2) | -13.70 / -13.70 / -13.70 (2) | -4.76 / -4.72 / -4.70 (5) |
| `signal:seed=44` | -12.45 / -12.45 / -12.45 (5) | -4.81 / -4.81 / -4.81 (2) | -9.00 / -9.00 / -9.00 (2) | -6.39 / -6.39 / -6.39 (2) | -4.76 / -4.76 / -4.76 (5) |

## Optional: `/unit:30` on `signal:seed=5` with half prediction (topic 09's open question), 5 copies

| game | STEP4: lowest / median / highest (copies) | STEP4 /unit:30: lowest / median / highest (copies) | R/sparse half prediction: lowest / median / highest (copies) | R/sparse half prediction /unit:30: lowest / median / highest (copies) | R/sparse: lowest / median / highest (copies) |
|---|---|---|---|---|---|
| `signal:seed=5` | -13.40 / -13.40 / -13.40 (5) | -10.98 / -10.51 / -8.87 (5) | -13.40 / -13.40 / -13.40 (5) | -13.40 / -6.97 / -5.26 (5) | -5.89 / -5.88 / -5.87 (2) |

| `signal:seed=5` | 5 / 5 (3) | 0 / 5 (0) | 5 / 5 (1) | 1 / 5 (0) | 0 / 2 (0) |

- `signal:seed=5`: STEP4 /unit:30 worst -8.87, best -10.98; STEP4 worst -13.40, best -13.40: STEP4 /unit:30 loses in every copy (by -4.52 worst-against-best, -2.89 by medians; rel2)
- `signal:seed=5`: R/sparse half prediction /unit:30 worst -5.26, best -13.40; R/sparse half prediction worst -13.40, best -13.40: R/sparse half prediction /unit:30 neither (by -8.14 worst-against-best, -6.43 by medians; rel2)

The average's NashConv alone (rel2 floor), lowest / median / highest:
- STEP4: -13.40 / -13.40 / -13.40 (5)
- STEP4 /unit:30: -10.98 / -10.51 / -8.87 (5)
- R/sparse half prediction: -13.40 / -13.40 / -13.40 (5)
- R/sparse half prediction /unit:30: -13.40 / -6.97 / -4.93 (5)
- R/sparse: -5.89 / -5.88 / -5.87 (2)

## NEW's stalls: pace product and guess scale (`lab run --nc plain --diag`, unshifted, every infoset every 1,000 iterations)

`results/n16-diag-pace.csv`. Late = the second half of the run (iterations above 25,000). The scale is the guess's scale after the gain's hold (0 = no guess); g is the gain's fitted k over the positive regret sum.

| game | rule | restarts by 50,000 | smallest pace product (iteration) | late: median pace | late: share of samples below 1e-3 | late: share with scale 0 | late: mean scale | late: median g |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | NEW | 7 | 2.76e-107 (49,000) | 4.34e-38 | 1.00 | 0.64 | 0.122 | 1.83 |
| `duel:seed=24` | NEWCF | 11 | 1.26e-09 (9,000) | 3.91e-05 | 0.94 | 0.25 | 0.321 | 0.511 |
| `duel:seed=24` | UCF | 24 | 0.01 (1,000) | 1 | 0.00 | 1.00 | 0.000 | 794 |
| `leduc:bets=2-2` | NEW | 14 | 3.32e-24 (49,000) | 1 | 0.01 | 0.55 | 0.186 | 1.52 |
| `leduc:bets=2-2` | NEWCF | 37 | 0.01 (11,000) | 1 | 0.00 | 0.55 | 0.197 | 1.61 |
| `leduc:bets=2-2` | UCF | 34 | 0.01 (3,000) | 1 | 0.00 | 0.47 | 0.394 | 1.01 |

## Cost

| part | processes | process-hours |
|---|---|---|
| check | 38 | 0.48 |
| undo61 | 61 | 0.32 |
| screen | 960 | 0.70 |
| halfb | 1248 | 0.80 |
| long69 | 916 | 8.71 |
| heldout | 400 | 0.62 |
| long69x | 305 | 1.65 |
| three4 | 24 | 0.17 |
| three3b | 18 | 0.01 |
| unit30 | 15 | 0.19 |
| diag | 6 | 0.01 |
| all | | 13.66 |

