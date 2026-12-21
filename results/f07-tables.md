# Topic 07 follow-ups

Written by analysis/f07_tables.py from results/f07-*.csv (experiments/f07_*.py).

## Follow-up 4: opponent coupling weighted by where the error is

Measures at CFR's 100-iteration average (experiments/f07_errweight.py, results/f07-errweight.csv): `O_reach` is topic 07's reach-weighted opponent coupling (recomputed; it matches results/t07-coupling.csv's cfr100_O to 1e-12 relative), `O_err` weights each infoset by delta_I, its share of the best-response gain (the performance-difference term; the shares sum to the profile's NashConv to 8e-14). Outcome: prediction's gain log10 NashConv(plus) / NashConv(pcfr+) at 1,000 full-pass iterations, each run's lower of average and last iterate over the payoff range, floored. Pooled within-family rho: Spearman over the games of their percentile ranks within their family (computed within the half); this is the definition that gives topic 07's +0.25 on all 192.

Check: O_reach, recorded runs, 1e-15 floor, all 192: pooled within-family rho +0.249 (192 games); topic 07 quoted +0.25.

| Outcome runs | floor | measure | pooled within-family: A | B | all 192 | plain Spearman: A | B |
|---|---|---|---|---|---|---|---|
| recorded (t07, plain) | rel2 | O_reach | +0.25 | +0.20 | +0.25 | +0.42 | +0.44 |
| recorded (t07, plain) | rel2 | O_err | +0.25 | +0.23 | +0.24 | +0.17 | +0.26 |
| recorded (t07, plain) | rel2 | S_err | -0.36 | +0.04 | -0.15 | -0.18 | -0.07 |
| recorded (t07, plain) | rel1 | O_reach | +0.25 | +0.20 | +0.25 | +0.42 | +0.44 |
| recorded (t07, plain) | rel1 | O_err | +0.25 | +0.23 | +0.24 | +0.17 | +0.26 |
| recorded (t07, plain) | rel1 | S_err | -0.36 | +0.04 | -0.16 | -0.18 | -0.07 |
| fixed, unscaled (precise) | rel2 | O_reach | +0.25 | +0.20 | +0.25 | +0.42 | +0.44 |
| fixed, unscaled (precise) | rel2 | O_err | +0.25 | +0.23 | +0.24 | +0.17 | +0.26 |
| fixed, unscaled (precise) | rel2 | S_err | -0.36 | +0.04 | -0.15 | -0.18 | -0.07 |
| fixed, unscaled (precise) | rel1 | O_reach | +0.25 | +0.20 | +0.25 | +0.42 | +0.44 |
| fixed, unscaled (precise) | rel1 | O_err | +0.25 | +0.23 | +0.24 | +0.17 | +0.26 |
| fixed, unscaled (precise) | rel1 | S_err | -0.36 | +0.04 | -0.16 | -0.18 | -0.07 |
| fixed, scaled 1.0000000001 (precise) | rel2 | O_reach | +0.27 | +0.19 | +0.26 | +0.42 | +0.44 |
| fixed, scaled 1.0000000001 (precise) | rel2 | O_err | +0.26 | +0.22 | +0.24 | +0.16 | +0.25 |
| fixed, scaled 1.0000000001 (precise) | rel2 | S_err | -0.35 | +0.03 | -0.16 | -0.19 | -0.07 |
| fixed, scaled 1.0000000001 (precise) | rel1 | O_reach | +0.26 | +0.19 | +0.26 | +0.42 | +0.44 |
| fixed, scaled 1.0000000001 (precise) | rel1 | O_err | +0.25 | +0.23 | +0.24 | +0.17 | +0.26 |
| fixed, scaled 1.0000000001 (precise) | rel1 | S_err | -0.36 | +0.03 | -0.16 | -0.19 | -0.07 |

Per family (fixed binary, unscaled, rel2 floor), Spearman of each measure with the gain, all 192 and half B:

| Family | games (B) | O_reach: all | O_err: all | O_reach: B | O_err: B |
|---|---|---|---|---|---|
| duel | 21 | +0.07 | +0.07 | -0.29 | -0.11 |
| goofspiel | 12 | +0.43 | +0.61 | +0.15 | +0.58 |
| kuhn | 10 | +0.20 | +0.15 | +0.42 | +0.31 |
| leduc | 7 | -0.09 | +0.37 | +0.21 | +0.57 |
| liars-dice | 2 | -0.22 | -0.05 |  |  |
| matrix | 10 | -0.09 | -0.19 | -0.20 | -0.21 |
| signal | 33 | +0.51 | +0.32 | +0.44 | +0.22 |

The gain across copies (rel2 floor): fixed unscaled against scaled, |difference| > 0.1 orders on 5 of 192 games (max 5.46); recorded against fixed unscaled, 0 (max 0.01). Concentration: the median game has half its best-response gain on 5.5 infosets (of a median 64 reached). O_err / O_reach: median 1.53.

## Follow-up 3: fast against slow feedback in the pair model

experiments/f07_fastslow.py, results/f07-pair.csv: passes to NashConv <= 1e-12 of the range within 30,000 (else the NashConv reached). `fs`: the scale theta*(g_fast, h_slow) from P2's table, held to [0, 1]; `fs4`: the same up to 4; `g0`: theta*(0, h) (no self term); gainp, theta 1 and theta 0 as topic 07's `Pair`.

| Game | gainp | theta 1 | theta 0 | fs | fs4 | g0 |
|---|---|---|---|---|---|---|
| rare | 325 | 159 | > 30,000 (2e-02) | 1,268 | 1,268 | 46 |
| skew | 240 | 109 | > 30,000 (2e-02) | 776 | 776 | 37 |
| rare2 | > 30,000 (4e-10) | 1,722 | > 30,000 (2e-03) | > 30,000 (4e-08) | > 30,000 (4e-08) | 1,517 |

30 random 2x2 zero-sum games with an interior equilibrium (seeded; gainp stalls on 2): passes over gainp's (a stall counted as 30,001).

| Rule | stalls | geo. mean over gainp | median | more than 1.5x gainp's passes |
|---|---|---|---|---|
| theta 1 | 0 | 0.9 | 0.884 | 9 of 30 |
| fs | 0 | 5.93 | 5.24 | 27 of 30 |
| fs4 | 0 | 5.93 | 5.24 | 27 of 30 |
| g0 | 0 | 0.498 | 0.547 | 4 of 30 |

What `fs` reads (passes 101-400 and every 50th after, median per player): g = k_fast / S, h = c_slow / S, the scale, and g / (h_I h_J (1 + theta_J)), J's latest h and scale.

| Game | player | g | h | scale | g / (h_I h_J (1 + theta_J)) |
|---|---|---|---|---|---|
| rare | P1 | 0.729 | 0.792 | 0.0151 | 1.37 |
| rare | P2 | 0.704 | 0.645 | 0.0278 | 1.37 |
| skew | P1 | 0.574 | 0.761 | 0.0646 | 1.15 |
| skew | P2 | 0.58 | 0.622 | 0.0526 | 1.15 |
| rare2 | P1 | 3.7 | 2.17 | 0 | 1.39 |
| rare2 | P2 | 0.923 | 0.552 | 0.000692 | 0.791 |

## Follow-up 5: P8 on 400-pass windows with the fixed `lab cycle`

experiments/f07_windows.py. UNDO (E19's rule) on `leduc:bets=2-2` and `duel:seed=24`, the unscaled game and a copy scaled by 1.0000000001; 400-pass `lab cycle` windows inside stretches without a restart (results/f07-windows.csv; restarts from results/f07-undo-events.csv).

UNDO's restarts to 50,000 (fixed binary): `duel:seed=24`: 4, 11, 21, 162, 1,228, 1,939, 3,538, 4,604, 5,315, 6,026, 9,623, 9,665, 27,914, 47,720; `duel:seed=24+scale:1.0000000001`: 4, 11, 21, 162, 3,759, 4,825, 5,536, 6,247, 6,958, 7,169, 8,235, 8,551, 8,645; `leduc:bets=2-2`: 6, 42, 70, 281, 309, 351, 825, 844, 886; `leduc:bets=2-2+scale:1.0000000001`: 6, 42, 70, 544, 755, 761, 789, 817, 859.

**Each window against its run** (results/f07-match.csv): the last iterate's NashConv over the range that `lab cycle` prints (4 significant digits) at the window's first and last pass, against `lab run`'s at the matching checkpoint (iterations plus the restart checks made by then), and at the checkpoints one budget unit before and after.

| Game | windows | ends matching | neighbours matching (before, after) |
|---|---|---|---|
| `duel:seed=24` | 20 | 40 of 40 | 7, 3 of 40 each |
| `duel:seed=24+scale:1.0000000001` | 20 | 40 of 40 | 10, 10 of 40 each |
| `leduc:bets=2-2` | 10 | 20 of 20 | 0, 0 of 20 each |
| `leduc:bets=2-2+scale:1.0000000001` | 10 | 20 of 20 | 0, 0 of 20 each |

**The old records, pass for pass** (results/f07-oldmatch.csv; first 100 passes of each):

| Window | first | second | passes | identical | first differing pass | max abs diff, sigma | regret sum |
|---|---|---|---|---|---|---|---|
| bets-1500 | E19 100-pass record | topic 07 400-pass (old lab cycle) | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-1500 | E19 100-pass record | fixed lab cycle | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-1500 | topic 07 400-pass (old lab cycle) | fixed lab cycle | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-3000 | E19 100-pass record | topic 07 400-pass (old lab cycle) | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-3000 | E19 100-pass record | fixed lab cycle | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-3000 | topic 07 400-pass (old lab cycle) | fixed lab cycle | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-10000 | E19 100-pass record | topic 07 400-pass (old lab cycle) | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-10000 | E19 100-pass record | fixed lab cycle | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| bets-10000 | topic 07 400-pass (old lab cycle) | fixed lab cycle | 100 | yes |  | 0.0e+00 | 0.0e+00 |
| d24-3000 | E19 100-pass record | fixed lab cycle | 100 | no | 3,001 | 1.6e-02 | 5.3e-02 |
| d24-12000 | E19 100-pass record | fixed lab cycle | 100 | no | 12,001 | 6.0e-08 | 3.2e+01 |
| d24-20000 | E19 100-pass record | fixed lab cycle | 100 | no | 20,001 | 1.1e-08 | 3.2e+01 |

**P8's measure** (results/f07-p8.csv): per first pass of a run of shrinks with 20 passes either side inside the window, the sum of |dr|^2 over the 20 passes after over the 20 before, at the shrunk infoset (own) and summed over the other player's infosets below it (opponent); baseline: the same at the same infosets' passes without a shrink. Runs: usable (both rises above 0; an infoset with no opponent infoset below it has none) of all first shrinks. R = geometric mean of opponent/own at the shrinks over the baseline's; its 5-95% band draws windows with replacement (20,000 draws).

| Game | copy | windows | runs | opponent rise > own | own rise | opponent rise | opponent / own | baseline: opponent > own | baseline opponent / own | R | R, 5-95% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | unscaled, long stretches | 10 | 51 of 55 | 14 | 8.73 | 2.99 | 0.34 | 48% | 1.02 | 0.34 | 0.17-0.65 |
| `leduc:bets=2-2` | scaled, long stretches | 10 | 87 of 101 | 36 | 2.93 | 1.92 | 0.66 | 48% | 1.00 | 0.65 | 0.48-0.85 |
| `duel:seed=24` | unscaled, long stretches | 10 | 0 | | | | | | | | |
| `duel:seed=24` | scaled, long stretches | 10 | 0 | | | | | | | | |
| `duel:seed=24` | unscaled, early stretches | 10 | 14 of 54 | 6 | 299.94 | 262.42 | 0.87 | 42% | 0.96 | 0.91 | 0.52-1.97 |
| `duel:seed=24` | scaled, early stretches | 10 | 16 of 50 | 7 | 317.96 | 296.36 | 0.93 | 45% | 0.97 | 0.96 | 0.61-1.19 |
| all windows | | 60 | 168 of 260 | 63 | 9.38 | 5.35 | 0.57 | 47% | 1.00 | 0.57 | 0.42-0.76 |
| `leduc:bets=2-2`, unscaled: topic 07's three windows (1,500, 3,000, 10,000) | | 3 | 22 of 22 | 13 | 2.16 | 1.88 | 0.87 | 51% | 1.03 | 0.84 | 0.70-0.98 |
| `leduc:bets=2-2`, unscaled: 5,000-15,000 | | 4 | 14 of 18 | 6 | 2.39 | 1.52 | 0.64 | 51% | 1.00 | 0.64 | 0.49-0.76 |
| `leduc:bets=2-2`, unscaled: 20,000-40,000 | | 4 | 23 of 23 | 1 | 36.69 | 4.77 | 0.13 | 47% | 1.03 | 0.13 | 0.06-0.33 |

Per window (`leduc:bets=2-2`, unscaled): runs, opponent / own at the shrinks, baseline, R.

1500: 6 of 6, 0.66, 1.01, 0.65; 3000: 8 of 8, 1.15, 1.04, 1.11; 5000: 6 of 8, 0.46, 0.94, 0.49; 10000: 8 of 8, 0.81, 1.06, 0.76; 20000: 3 of 3, 0.28, 1.00, 0.28; 25000: 11 of 11, 0.08, 1.06, 0.08; 30000: 3 of 3, 0.03, 1.04, 0.03; 40000: 6 of 6, 0.41, 1.05, 0.39.

## Follow-up 2: a lift at 2098 (`leduc:ranks=9+mistake:10:0.5`)

**The cluster on the fixed binary** (results/f07-cluster.csv): UNDO's 50-pass `lab cycle` windows at 1,000 and 4,000 on the game and two copies scaled by 1 +- 1e-10, run through topic 07's partner attribution (experiments/t07_coupling.py `record_analysis`). Crawl infosets: median g below 1e-3 and mean movement above 0.01 a pass. The unscaled 1,000 window equals E19's record on all 50 passes (results/f07-cluster-e19.txt).

| Window | moving infosets | crawl (player 1, player 2) | player-2 crawlers led by 2098 | 2098: movement | 2098: median g | 2098's partner (R^2) |
|---|---|---|---|---|---|---|
| r9m-1000 | 638 | 12 (4, 8) | 6 of 8 | 0.0431 | 2.76 | 99 (0.66) |
| r9m-4000 | 589 | 10 (4, 6) | 6 of 6 | 0.0258 | 2.33 | 307 (0.74) |
| r9m-s-1000 | 412 | 0 (0, 0) | 0 of 0 | 0.0002 | 0.66 | 307 (0.46) |
| r9m-s-4000 | 395 | 0 (0, 0) | 0 of 0 | 0.0002 | 1.00 | 246 (0.48) |
| r9m-t-1000 | 693 | 7 (5, 2) | 2 of 2 | 0.0480 | 2.96 | 99 (0.65) |
| r9m-t-4000 | 596 | 8 (4, 4) | 4 of 4 | 0.0263 | 2.36 | 307 (0.72) |

**Topic 10's floor at 2098** (results/f07-floor.csv): its median reading g = k/S over the window against what the per-pass fit reads on an infoset moved only by an outside push with the same lag-1 and lag-2 autocorrelations (topic 10's `push_reading`; the push is 2098's instant regret centred over actions, which its own strategy does not enter), at its median scale.

| Window | median g | median scale | push lag-1, lag-2 | floor reading | g / floor | movement a pass |
|---|---|---|---|---|---|---|
| r9m-1000 | 2.76 | 0.00 | -0.996, +0.991 | 2.00 | 1.38 | 0.0422 |
| r9m-4000 | 2.33 | 0.00 | -0.999, +1.000 | 2.00 | 1.17 | 0.0253 |
| r9m-s-1000 | 0.68 | 0.39 | -0.947, +0.946 | 1.11 | 0.61 | 0.0002 |
| r9m-s-4000 | 0.96 | 0.13 | -0.858, +0.999 | 1.52 | 0.63 | 0.0002 |
| r9m-t-1000 | 2.96 | 0.00 | -0.911, +0.825 | 1.91 | 1.55 | 0.0469 |
| r9m-t-4000 | 2.36 | 0.00 | -0.997, +0.995 | 2.00 | 1.18 | 0.0258 |

**Scores** (results/f07-lift.csv): 50,000 iterations, five rounding copies per rule (examples/audit_shift.rs `chaos`: payoffs shifted by 0, 1e-13, 0.0371, -0.2917 and 0.618 x the range; plain scoring, as audit_shift records it). Score: log10 of min(average, last iterate) NashConv; floors 2e-15 x range (-13.28) and 1e-15 x range (-13.59).

Floor 2e-15 x range:

| Rule | shift 0 | 1e-13 | 0.0371 | -0.2917 | 0.618 | median | rule / UCF: all copy pairs (min, median, max) | 5-95% band |
|---|---|---|---|---|---|---|---|---|
| UCF | -10.86 | -8.41 | -13.28 | -13.28 | -13.28 | -13.28 | | |
| UC (no FREE) | -8.92 | -11.49 | -13.28 | -13.28 | -12.78 | -12.78 | 1.33e-05, 1, 2.29e+04 | 1.33e-05-2.29e+04 |
| UCF + MASS | -3.24 | -3.07 | -3.27 | -2.87 | -3.73 | -3.24 | 4.74e+04, 3.56e+09, 2.59e+10 | 1.37e+05-2.59e+10 |
| UC + MASS (no FREE) | -2.74 | -2.45 | -2.98 | -2.39 | -2.34 | -2.45 | 2.68e+05, 2.01e+10, 8.86e+10 | 4.63e+05-8.86e+10 |

Floor 1e-15 x range:

| Rule | shift 0 | 1e-13 | 0.0371 | -0.2917 | 0.618 | median | rule / UCF: all copy pairs (min, median, max) | 5-95% band |
|---|---|---|---|---|---|---|---|---|
| UCF | -10.86 | -8.41 | -13.59 | -13.59 | -13.59 | -13.59 | | |
| UC (no FREE) | -8.92 | -11.49 | -13.59 | -13.59 | -12.78 | -12.78 | 6.65e-06, 1, 4.58e+04 | 6.65e-06-4.58e+04 |
| UCF + MASS | -3.24 | -3.07 | -3.27 | -2.87 | -3.73 | -3.24 | 4.74e+04, 7.12e+09, 5.18e+10 | 1.37e+05-5.18e+10 |
| UC + MASS (no FREE) | -2.74 | -2.45 | -2.98 | -2.39 | -2.34 | -2.45 | 2.68e+05, 4.02e+10, 1.77e+11 | 4.63e+05-1.77e+11 |

UCF's five copies equal results/rep-t14.csv's (the lab's rounding re-check) bit for bit.

**What the lift does** (results/f07-lift-cycle.csv): 50-pass `lab cycle` windows of each rule at 1,000, 2,000, 4,000 and 7,000 on the unscaled game. Jumps: passes where an infoset's positive regret sum grew by more than its positive instant regrets could add (a MASS lift; a pace undo or a restart does it too, which the rules without MASS show). The crawl set is the unscaled UNDO windows' crawl infosets.

| Rule | T | NashConv / range at T | 2098: median g | median scale | movement | jumps | all jumps (infosets) | crawl: median g | above 1e-3 | still crawling |
|---|---|---|---|---|---|---|---|---|---|---|
| UCF | 0 | 4.23e-01 | 0.70 | 0.36 | 0.1245 | 1 | 1774 (1281) | 1.6 | 15 of 15 | 0 |
| UCF | 1,000 | 9.04e-04 | 2.63 | 0.00 | 0.0378 | 0 | 0 (0) | 0.1 | 15 of 15 | 0 |
| UCF | 2,000 | 3.08e-04 | 2.06 | 0.00 | 0.0214 | 0 | 0 (0) | 0.2 | 10 of 15 | 1 |
| UCF | 4,000 | 1.15e-06 | 0.64 | 0.44 | 0.0000 | 0 | 0 (0) | 0.2 | 11 of 15 | 0 |
| UCF | 7,000 | 9.96e-07 | 0.48 | 0.74 | 0.0000 | 0 | 0 (0) | 0.17 | 11 of 15 | 0 |
| UC (no FREE) | 0 | 4.23e-01 | 0.70 | 0.36 | 0.1245 | 1 | 1774 (1281) | 1.6 | 15 of 15 | 0 |
| UC (no FREE) | 1,000 | 2.12e-04 | 2.77 | 0.00 | 0.0239 | 0 | 0 (0) | 0.049 | 9 of 15 | 5 |
| UC (no FREE) | 2,000 | 3.12e-04 | 2.04 | 0.00 | 0.0205 | 0 | 0 (0) | 0.19 | 9 of 15 | 1 |
| UC (no FREE) | 4,000 | 4.95e-06 | 0.58 | 0.53 | 0.0002 | 0 | 0 (0) | 0.1 | 11 of 15 | 0 |
| UC (no FREE) | 7,000 | 7.69e-07 | 0.76 | 0.29 | 0.0000 | 0 | 0 (0) | 0.27 | 11 of 15 | 0 |
| UCF + MASS | 0 | 4.23e-01 | 0.57 | 0.56 | 0.0695 | 3 | 4787 (1946) | 0.43 | 15 of 15 | 0 |
| UCF + MASS | 1,000 | 3.86e-04 | 0.24 | 1.00 | 0.0001 | 1 | 208 (82) | 0.097 | 15 of 15 | 0 |
| UCF + MASS | 2,000 | 4.51e-04 | 0.05 | 1.00 | 0.0000 | 0 | 118 (41) | 0.16 | 15 of 15 | 0 |
| UCF + MASS | 4,000 | 2.45e-04 | 0.01 | 1.00 | 0.0000 | 0 | 58 (40) | 0.1 | 14 of 15 | 0 |
| UCF + MASS | 7,000 | 3.39e-04 | 0.03 | 1.00 | 0.0000 | 0 | 26 (24) | 0.11 | 14 of 15 | 0 |
| UC + MASS (no FREE) | 0 | 4.23e-01 | 0.57 | 0.56 | 0.0695 | 3 | 4787 (1946) | 0.43 | 15 of 15 | 0 |
| UC + MASS (no FREE) | 1,000 | 3.16e-04 | 0.01 | 1.00 | 0.0000 | 0 | 174 (56) | 0.1 | 14 of 15 | 0 |
| UC + MASS (no FREE) | 2,000 | 2.25e-04 | 0.00 | 1.00 | 0.0000 | 0 | 19 (18) | 0.018 | 13 of 15 | 0 |
| UC + MASS (no FREE) | 4,000 | 2.07e-04 | 0.00 | 1.00 | 0.0000 | 0 | 9 (3) | 0.0039 | 10 of 15 | 0 |
| UC + MASS (no FREE) | 7,000 | 2.84e-04 | 0.08 | 1.00 | 0.0000 | 0 | 1 (1) | 0.011 | 9 of 15 | 0 |
