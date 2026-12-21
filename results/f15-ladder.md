# Which ingredient amplifies rounding? The ladder on the five spreading games

Written by `analysis/f15_ladder.py`. python analysis/f15_ladder.py (writes results/f15-ladder.md and results/f15-ladder.csv) The ladder, cumulative (T = /restart-avg:0.5:1.5/extrapolate:10:10/sparse): 1 pdcfr+ results/f15-ladder-plain.csv 2 pdcfr+ + T (R/sparse) results/f15-ladder-plain.csv 3 pdcfr+/gainp:10:0.6 + T results/f15-ladder-gain.csv 4 pdcfr+/gainp:10:0.6/pace:0.1 + T (pace, no undo) topic 09's results/f09-sens-run-K.csv 5 pdcfr+/gainp:10:0.6/pace:0.1:undo + T (UNDO) topic 09's 6 UNDO with /pacecap:100 (UC) topic 09's 7 UC with /pacecap:100:0.001 (UCF) topic 09's extra: pdcfr+/gainp:10:0.6 without T results/f15-ladder-gain.csv On the five spreading games at 50,000, five copies each: the game scaled by K = 1, 1 +- 1e-10, 1 +- 2e-10 (topic 09's scales), all `lab run --jobs 1`, precise scoring, checkpoints 4 a decade (results/f15-repro.csv shows this round's binary reproduces topic 09's runs bit for bit). Score: log10 min(average, last iterate) NashConv at 50,000 (the last checkpoint at most 5 past it), floored at 2e-15 x range (rel2) and 1e-15 (abs). Spread: highest minus lowest score over the five copies. Classes as the rounding re-check counted them (#28 in the determinism report; analysis/rep_partb.py t15()): with the reference points of topic 15's 30 parameter variants at 50,000 (lowest and highest, abs floor, results/t15-runs.csv), a copy is 'floor' if its abs score is within 1 order of the lowest and that is -12 or below, 'plateau' if within 1 order of the highest (and not floor), 'between' otherwise. The spread "appears" at the first step whose rel2 spread exceeds 2 orders (the prediction's line); 1 order is shown too. Prediction: the spread appears with the pace (step 4 or 5), not with the gain's damping or the restarts. Against: step 3 (+gainp) already spreads by more than 2 orders on at least 3 of the 5.

## Spread over the five copies, per step and game

Spread in orders, rel2 (abs in brackets). Reference points for the classes below, from topic 15's variants (lowest and highest at 50,000, abs): `duel:seed=24` -15.0 and -7.7, `duel:seed=27` -15.0 and -7.8, `leduc:bets=2-2` -15.0 and -6.9, `signal:seed=554+mistake:30:1:257` -14.4 and -6.1, `signal:seed=9` -7.0 and -4.8.

| Step | Rule | leduc 2-2 | duel 27 | duel 24 | signal 554 | signal 9 |
|---|---|---|---|---|---|---|
| 1 | PDCFR+ | **0.37** (0.37) | **0.00** (0.00) | **0.00** (0.00) | **0.07** (0.07) | **0.10** (0.10) |
| 2 | R/sparse | **0.59** (0.59) | **0.00** (0.00) | **0.00** (0.00) | **0.00** (0.69) | **1.19** (1.19) |
| 3 | +gainp | **0.00** (0.43) | **0.35** (0.35) | **0.00** (0.22) | **2.86** (4.01) | **0.66** (0.66) |
| 3x | +gainp, no T | **0.00** (0.61) | **0.01** (0.01) | **0.08** (0.08) | **0.14** (0.14) | **0.50** (0.50) |
| 4 | +pace | **0.18** (0.18) | **6.89** (7.49) | **7.63** (8.23) | **0.25** (0.25) | **0.49** (0.49) |
| 5 | UNDO | **0.12** (0.12) | **6.21** (6.24) | **5.82** (5.82) | **5.11** (6.03) | **1.39** (1.39) |
| 6 | UC | **0.00** (0.32) | **3.37** (3.37) | **4.88** (5.48) | **6.41** (7.32) | **1.78** (1.78) |
| 7 | UCF | **0.00** (0.32) | **3.31** (3.31) | **6.46** (7.07) | **6.41** (7.32) | **1.78** (1.78) |

**Floor / plateau / between** (#28's classes, abs scores):

| Step | Rule | leduc 2-2 | duel 27 | duel 24 | signal 554 | signal 9 |
|---|---|---|---|---|---|---|
| 1 | PDCFR+ | 0/5/0 | 0/5/0 | 0/5/0 | 0/5/0 | 0/0/5 |
| 2 | R/sparse | 0/5/0 | 0/5/0 | 5/0/0 | 5/0/0 | 0/0/5 |
| 3 | +gainp | 5/0/0 | 0/5/0 | 5/0/0 | 3/0/2 | 0/0/5 |
| 3x | +gainp, no T | 2/0/3 | 0/5/0 | 0/5/0 | 0/1/4 | 0/0/5 |
| 4 | +pace | 0/5/0 | 1/4/0 | 4/1/0 | 0/5/0 | 0/5/0 |
| 5 | UNDO | 0/5/0 | 1/3/1 | 0/2/3 | 2/0/3 | 0/4/1 |
| 6 | UC | 5/0/0 | 0/4/1 | 1/0/4 | 1/1/3 | 0/2/3 |
| 7 | UCF | 5/0/0 | 0/4/1 | 1/1/3 | 1/1/3 | 0/2/3 |

**Lowest / median / highest** (rel2):

| Step | Rule | leduc 2-2 | duel 27 | duel 24 | signal 554 | signal 9 |
|---|---|---|---|---|---|---|
| 1 | PDCFR+ | -6.02 / -5.84 / -5.65 | -6.80 / -6.80 / -6.80 | -6.58 / -6.58 / -6.58 | -6.34 / -6.31 / -6.27 | -6.47 / -6.43 / -6.37 |
| 2 | R/sparse | -6.19 / -5.72 / -5.60 | -7.11 / -7.11 / -7.11 | -14.40 / -14.40 / -14.40 | -12.92 / -12.92 / -12.92 | -7.47 / -6.33 / -6.28 |
| 3 | +gainp | -13.44 / -13.44 / -13.44 | -7.24 / -7.07 / -6.90 | -14.40 / -14.40 / -14.40 | -12.92 / -12.92 / -10.06 | -6.66 / -6.32 / -6.00 |
| 3x | +gainp, no T | -13.44 / -13.44 / -13.44 | -7.06 / -7.05 / -7.05 | -6.93 / -6.90 / -6.85 | -7.21 / -7.15 / -7.07 | -6.70 / -6.36 / -6.19 |
| 4 | +pace | -5.14 / -5.06 / -4.97 | -14.40 / -8.40 / -7.51 | -14.40 / -14.40 / -6.77 | -5.51 / -5.45 / -5.26 | -5.33 / -5.08 / -4.85 |
| 5 | UNDO | -5.08 / -5.06 / -4.96 | -14.40 / -8.35 / -8.19 | -12.75 / -10.41 / -6.93 | -12.92 / -8.60 / -7.81 | -6.41 / -5.16 / -5.02 |
| 6 | UC | -13.44 / -13.44 / -13.44 | -11.68 / -8.49 / -8.31 | -14.40 / -9.91 / -9.52 | -12.92 / -8.60 / -6.52 | -6.64 / -5.89 / -4.86 |
| 7 | UCF | -13.44 / -13.44 / -13.44 | -11.62 / -8.49 / -8.31 | -14.40 / -10.64 / -7.93 | -12.92 / -8.60 / -6.52 | -6.64 / -5.89 / -4.86 |

Rule strings: step 1 `pdcfr+`; step 2 `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; step 3 `pdcfr+/gainp:10:0.6/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; step 3x `pdcfr+/gainp:10:0.6`; step 4 `pdcfr+/gainp:10:0.6/pace:0.1/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; step 5 `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; step 6 `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; step 7 `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`.

## The step where the spread first appears (main ladder, steps 1-7)

| Game | First step above 1 order | First step above 2 orders |
|---|---|---|
| `leduc:bets=2-2` | none | none |
| `duel:seed=27` | 4 | 4 |
| `duel:seed=24` | 4 | 4 |
| `signal:seed=554+mistake:30:1:257` | 3 | 3 |
| `signal:seed=9` | 2 | none |

- Step 3 (+gainp) spreads by more than 2 orders on 1 of 5 games (the against needs 3).
- The spread first passes 2 orders at step 4 or 5 on 2 of 5; before the pace (steps 1-3) on 1 (`signal:seed=554+mistake:30:1:257`); never on 2.

## Extra: the gain's damping without restarts (`pdcfr+/gainp:10:0.6`)

| Game | Spread rel2 | Lowest / median / highest |
|---|---|---|
| `leduc:bets=2-2` | 0.00 | -13.44 / -13.44 / -13.44 |
| `duel:seed=27` | 0.01 | -7.06 / -7.05 / -7.05 |
| `duel:seed=24` | 0.08 | -6.93 / -6.90 / -6.85 |
| `signal:seed=554+mistake:30:1:257` | 0.14 | -7.21 / -7.15 / -7.07 |
| `signal:seed=9` | 0.50 | -6.70 / -6.36 / -6.19 |

## Topic 03's note: plain PDCFR+ on `signal:seed=9`

Step 1's five copies at 50,000 (rel2): K = 0.9999999998: -6.43, K = 0.9999999999: -6.45, K = 1: -6.37, K = 1.0000000001: -6.47, K = 1.0000000002: -6.43. Topic 03 saw the K = 1.0000000001 copy converge by 316,228 and K = 1 still at 3e-6 at 1,000,000; a 50,000 budget doesn't reach that horizon.

## Verdict

- Against (step 3 spreads > 2 orders on at least 3 of 5): 1 of 5.
- Prediction (the spread appears with the pace, step 4 or 5): on 2 of 5 games; earlier on 1.
- Verdict: partly: neither as stated.

