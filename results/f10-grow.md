# Topic 10 follow-up 1: a response test for growth

Written by `analysis/f10_grow.py` (data and definitions in its docstring). Lab scores: log10 min(average, last iterate) NashConv at 50,000, floored at 2e-15 x range (rel2), 5 scaled copies per arm, precise.

## The model

Lifts kept in 10,000 passes, largest over 5 seeds (noise cases: follow-up 1 wants at most 2), and the true g at the end, largest over the seeds (self cases: below the cycle threshold 2 at theta 0 means the cycle is cured; noise and the stable self g 0.5 need no growth). Last column: the median over runs of the test's after / before ratio (a self-caused gain should give 1 / L, the floor 1).

| rule | kept: noise, g 0.001 | kept: noise, g 0.05 | kept: self, g 0.5 | kept: self, g 2.5 | kept: self, g 4 | kept: self, g 8 | final g: self, g 0.5 | final g: self, g 2.5 | final g: self, g 4 | final g: self, g 8 | median after / before (noise, self) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PMU | 560 | 563 | 518 | 523 | 516 | 515 | 1.87e-11 | 8.15e-11 | 1.23e-10 | 2.27e-10 | nan, nan |
| PMU + test (mean, W 10) | 145 | 144 | 155 | 155 | 149 | 140 | 0.000163 | 0.000421 | 0.000291 | 0.00042 | 0.73, 0.77 |
| PMU + test (pooled, W 10) | 269 | 277 | 289 | 297 | 299 | 299 | 9.14e-08 | 9.63e-08 | 8.97e-08 | 9.39e-08 | 0.78, 0.78 |
| GROW by 1.5 | 12 | 12 | 12 | 12 | 12 | 12 | 0.005 | 0.025 | 0.04 | 0.08 | nan, nan |
| GROW by 2 | 7 | 7 | 7 | 7 | 7 | 7 | 0.005 | 0.025 | 0.04 | 0.08 | nan, nan |
| GROW by 3 | 5 | 5 | 5 | 5 | 5 | 5 | 0.005 | 0.025 | 0.04 | 0.08 | nan, nan |
| GROW by 4 | 4 | 4 | 4 | 4 | 4 | 4 | 0.005 | 0.025 | 0.04 | 0.08 | nan, nan |
| GROW by 1.5 + test (mean, W 10, block 10 W) | 12 | 12 | 12 | 12 | 12 | 12 | 0.005 | 0.025 | 0.04 | 0.08 | 0.69, 0.68 |
| GROW by 1.5 + test (mean, W 10, block doubling) | 12 | 12 | 12 | 12 | 12 | 12 | 0.0658 | 0.065 | 0.0694 | 0.312 | 0.80, 0.70 |
| GROW by 1.5 + test (mean, W 20, block 10 W) | 12 | 12 | 12 | 12 | 12 | 12 | 0.005 | 0.025 | 0.04 | 0.08 | 0.86, 0.73 |
| GROW by 1.5 + test (mean, W 20, block doubling) | 12 | 12 | 12 | 12 | 12 | 12 | 0.0988 | 0.494 | 0.351 | 0.312 | 0.72, 0.83 |
| GROW by 1.5 + test (pooled, W 10, block 10 W) | 12 | 12 | 12 | 12 | 12 | 12 | 0.005 | 0.025 | 0.04 | 0.08 | 0.82, 0.83 |
| GROW by 1.5 + test (pooled, W 10, block doubling) | 12 | 12 | 12 | 12 | 12 | 12 | 0.0293 | 0.025 | 0.234 | 0.468 | 0.85, 0.84 |
| GROW by 1.5 + test (pooled, W 20, block 10 W) | 12 | 12 | 12 | 12 | 12 | 12 | 0.005 | 0.025 | 0.04 | 0.08 | 0.94, 0.90 |
| GROW by 1.5 + test (pooled, W 20, block doubling) | 12 | 12 | 12 | 10 | 12 | 12 | 0.0658 | 0.146 | 0.234 | 1.05 | 0.94, 0.94 |
| GROW by 2 + test (mean, W 10, block 10 W) | 7 | 7 | 7 | 7 | 7 | 7 | 0.005 | 0.025 | 0.04 | 0.08 | 0.69, 0.63 |
| GROW by 2 + test (mean, W 10, block doubling) | 7 | 7 | 7 | 7 | 7 | 7 | 0.0312 | 2.5 | 0.04 | 0.08 | 0.65, 0.58 |
| GROW by 2 + test (mean, W 20, block 10 W) | 7 | 7 | 7 | 7 | 7 | 7 | 0.005 | 0.025 | 0.04 | 0.08 | 0.68, 0.73 |
| GROW by 2 + test (mean, W 20, block doubling) | 7 | 7 | 7 | 7 | 7 | 7 | 0.25 | 0.0781 | 2 | 0.08 | 0.70, 0.66 |
| GROW by 2 + test (pooled, W 10, block 10 W) | 7 | 7 | 7 | 7 | 7 | 7 | 0.005 | 0.025 | 0.04 | 0.08 | 0.84, 0.79 |
| GROW by 2 + test (pooled, W 10, block doubling) | 7 | 7 | 7 | 7 | 7 | 7 | 0.125 | 0.312 | 1 | 1 | 0.79, 0.83 |
| GROW by 2 + test (pooled, W 20, block 10 W) | 7 | 7 | 7 | 7 | 7 | 7 | 0.005 | 0.025 | 0.04 | 0.08 | 0.88, 0.86 |
| GROW by 2 + test (pooled, W 20, block doubling) | 4 | 4 | 2 | 4 | 4 | 4 | 0.5 | 1.25 | 1 | 2 | 0.92, 0.88 |
| GROW by 3 + test (mean, W 10, block 10 W) | 5 | 5 | 5 | 5 | 5 | 5 | 0.005 | 0.025 | 0.04 | 0.08 | 0.59, 0.54 |
| GROW by 3 + test (mean, W 10, block doubling) | 5 | 5 | 5 | 5 | 5 | 5 | 0.0185 | 0.025 | 0.444 | 0.889 | 0.62, 0.57 |
| GROW by 3 + test (mean, W 20, block 10 W) | 5 | 5 | 5 | 5 | 5 | 5 | 0.005 | 0.025 | 0.04 | 0.08 | 0.67, 0.63 |
| GROW by 3 + test (mean, W 20, block doubling) | 5 | 3 | 3 | 5 | 5 | 5 | 0.167 | 0.833 | 4 | 2.67 | 0.74, 0.68 |
| GROW by 3 + test (pooled, W 10, block 10 W) | 5 | 5 | 5 | 5 | 5 | 5 | 0.005 | 0.025 | 0.04 | 0.08 | 0.72, 0.62 |
| GROW by 3 + test (pooled, W 10, block doubling) | 3 | 5 | 5 | 5 | 5 | 5 | 0.167 | 0.278 | 0.444 | 0.296 | 0.77, 0.59 |
| GROW by 3 + test (pooled, W 20, block 10 W) | 5 | 5 | 5 | 5 | 5 | 5 | 0.0185 | 0.025 | 0.444 | 0.08 | 0.80, 0.77 |
| GROW by 3 + test (pooled, W 20, block doubling) | 2 | 1 | 2 | 2 | 2 | 3 | 0.5 | 2.5 | 1.33 | 2.67 | 0.76, 0.69 |
| GROW by 4 + test (mean, W 10, block 10 W) | 4 | 4 | 4 | 4 | 4 | 4 | 0.005 | 0.025 | 0.04 | 0.08 | 0.54, 0.49 |
| GROW by 4 + test (mean, W 10, block doubling) | 4 | 4 | 4 | 4 | 4 | 4 | 0.005 | 0.025 | 0.0625 | 0.08 | 0.56, 0.49 |
| GROW by 4 + test (mean, W 20, block 10 W) | 4 | 4 | 4 | 4 | 4 | 4 | 0.005 | 0.025 | 0.04 | 0.08 | 0.61, 0.52 |
| GROW by 4 + test (mean, W 20, block doubling) | 4 | 4 | 4 | 4 | 4 | 4 | 0.125 | 0.625 | 1 | 2 | 0.64, 0.56 |
| GROW by 4 + test (pooled, W 10, block 10 W) | 4 | 4 | 4 | 4 | 4 | 4 | 0.005 | 0.025 | 0.04 | 0.08 | 0.62, 0.55 |
| GROW by 4 + test (pooled, W 10, block doubling) | 2 | 4 | 4 | 4 | 4 | 4 | 0.125 | 0.156 | 0.25 | 2 | 0.68, 0.54 |
| GROW by 4 + test (pooled, W 20, block 10 W) | 4 | 4 | 4 | 4 | 4 | 4 | 0.0312 | 0.625 | 0.25 | 0.5 | 0.74, 0.65 |
| GROW by 4 + test (pooled, W 20, block doubling) | 1 | 1 | 1 | 1 | 3 | 2 | 0.5 | 2.5 | 1 | 2 | 0.70, 0.61 |

## GROW's runs reused from topic 14

| game | checkpoints now | in f14-growref | identical | best NashConv |
|---|---|---|---|---|
| duel:seed=24 | 20 | 20 | True | 9.083e-08 |
| signal:seed=9+scale:1.0000000001 | 20 | 20 | True | 2.657e-10 |

Copies per arm and game: {'GROW': 5, 'GTMEAN': 5, 'GTPOOL': 5, 'UCF': 5} (smallest), {'GROW': 5, 'GTMEAN': 5, 'GTPOOL': 5, 'UCF': 5} (largest).

## Per game (rel2: lowest / median / highest over copies (copies))

| game | UCF | GROW | GTMEAN | GTPOOL |
|---|---|---|---|---|
| signal:seed=9 | -6.64 / -5.89 / -4.86 (5) | -9.65 / -9.15 / -7.21 (5) | -10.55 / -8.72 / -8.05 (5) | -8.37 / -8.27 / -7.42 (5) |
| leduc+noise:0.1:953+skew:2:122 | -6.20 / -6.13 / -5.89 (5) | -13.28 / -13.28 / -5.31 (5) | -12.73 / -9.61 / -8.53 (5) | -10.15 / -8.56 / -7.17 (5) |
| duel:seed=53 | -7.97 / -7.61 / -7.24 (5) | -14.88 / -7.78 / -7.57 (5) | -14.88 / -14.88 / -7.79 (5) | -14.88 / -14.88 / -7.40 (5) |
| duel:seed=64 | -14.70 / -14.70 / -14.70 (5) | -9.20 / -8.18 / -7.97 (5) | -9.65 / -9.52 / -8.02 (5) | -14.70 / -14.70 / -14.70 (5) |
| duel:seed=24 | -14.40 / -10.64 / -7.93 (5) | -9.09 / -6.97 / -6.30 (5) | -10.16 / -9.34 / -6.80 (5) | -12.11 / -9.17 / -6.20 (5) |
| duel:seed=35 | -14.88 / -14.88 / -14.88 (5) | -14.88 / -9.27 / -7.91 (5) | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) |
| duel:seed=56 | -14.88 / -14.88 / -14.88 (5) | -9.48 / -7.96 / -6.71 (5) | -14.88 / -14.88 / -14.88 (5) | -14.88 / -14.88 / -14.88 (5) |
| duel:seed=68 | -14.40 / -14.40 / -14.40 (5) | -7.79 / -7.36 / -7.09 (5) | -8.50 / -8.20 / -7.74 (5) | -14.40 / -14.40 / -14.40 (5) |
| goofspiel:4:order=random:info=winners:payoff=points | -13.49 / -13.49 / -8.81 (5) | -7.62 / -6.74 / -5.63 (5) | -7.28 / -7.00 / -5.29 (5) | -12.83 / -7.83 / -6.83 (5) |
| signal:seed=34 | -13.22 / -13.22 / -13.22 (5) | -10.20 / -8.89 / -7.33 (5) | -12.95 / -11.97 / -10.41 (5) | -9.32 / -8.23 / -7.59 (5) |
| duel:seed=10 | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -11.39 (5) | -14.40 / -14.40 / -14.40 (5) |
| duel:seed=27 | -11.62 / -8.49 / -8.31 (5) | -8.53 / -7.79 / -7.64 (5) | -9.51 / -8.12 / -7.80 (5) | -9.46 / -8.59 / -7.69 (5) |
| duel:seed=55 | -14.40 / -14.40 / -14.36 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) | -14.40 / -14.40 / -14.40 (5) |
| duel:seed=9 | -14.57 / -14.57 / -14.57 (5) | -14.57 / -9.08 / -8.03 (5) | -14.57 / -14.57 / -7.51 (5) | -14.57 / -14.57 / -14.57 (5) |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) | -12.92 / -12.92 / -12.92 (5) |
| signal:seed=554+mistake:30:1:257 | -12.92 / -8.60 / -6.52 (5) | -9.20 / -8.25 / -7.27 (5) | -8.75 / -6.96 / -6.33 (5) | -8.04 / -7.01 / -6.45 (5) |

## Ratios

| Comparison | Games | Ratio (first / second) | 5-95% over copies | Draws with the first ahead | Wins / losses in every copy | First 10x behind: every copy / medians | Second 10x behind: every copy / medians |
|---|---|---|---|---|---|---|---|
| GROW / UCF, the five | 5 | 0.416 | 0.00762 to 37.4 | 65% | 1 / 1 | 1 / 2 | 0 / 2 |
| GTMEAN / UCF, the five | 5 | 0.0693 | 0.00373 to 2.57 | 90% | 2 / 1 | 1 / 2 | 2 / 3 |
| GTPOOL / UCF, the five | 5 | 0.0166 | 0.000871 to 0.721 | 96% | 2 / 0 | 0 / 1 | 0 / 3 |
| GTMEAN / GROW, the five | 5 | 0.167 | 0.00127 to 17 | 72% | 0 / 0 | 0 / 1 | 0 / 3 |
| GTPOOL / GROW, the five | 5 | 0.0399 | 0.000328 to 4.53 | 87% | 1 / 0 | 0 / 1 | 1 / 3 |
| GROW / UCF, topic 14's other GROW losses | 5 | 6.79e+05 | 3.72e+04 to 5.72e+06 | 0% | 0 / 4 | 4 / 5 | 0 / 0 |
| GTMEAN / UCF, topic 14's other GROW losses | 5 | 458 | 50.5 to 1.68e+03 | 0% | 0 / 3 | 2 / 3 | 0 / 0 |
| GTPOOL / UCF, topic 14's other GROW losses | 5 | 61.4 | 8.18 to 275 | 1% | 0 / 1 | 1 / 2 | 0 / 0 |
| GTMEAN / GROW, topic 14's other GROW losses | 5 | 0.000676 | 8.88e-05 to 0.0117 | 100% | 2 / 0 | 0 / 0 | 1 / 3 |
| GTPOOL / GROW, topic 14's other GROW losses | 5 | 9.05e-05 | 4.71e-06 to 0.00212 | 100% | 2 / 0 | 0 / 0 | 2 / 4 |
| GROW / UCF, the ten | 10 | 531 | 46.9 to 6.56e+03 | 0% | 1 / 5 | 5 / 7 | 0 / 2 |
| GTMEAN / UCF, the ten | 10 | 5.64 | 0.998 to 40.4 | 5% | 2 / 4 | 3 / 5 | 2 / 3 |
| GTPOOL / UCF, the ten | 10 | 1.01 | 0.147 to 8.32 | 50% | 2 / 1 | 1 / 3 | 0 / 3 |
| GTMEAN / GROW, the ten | 10 | 0.0106 | 0.000805 to 0.152 | 100% | 2 / 0 | 0 / 1 | 1 / 6 |
| GTPOOL / GROW, the ten | 10 | 0.0019 | 0.000123 to 0.0306 | 100% | 3 / 0 | 0 / 1 | 3 / 7 |
| GROW / UCF, the 12 PMU froze | 12 | 2.94e+03 | 451 to 1.67e+04 | 0% | 0 / 4 | 4 / 7 | 0 / 0 |
| GTMEAN / UCF, the 12 PMU froze | 12 | 154 | 27.2 to 965 | 0% | 0 / 3 | 3 / 5 | 0 / 0 |
| GTPOOL / UCF, the 12 PMU froze | 12 | 5.62 | 1.06 to 28 | 5% | 0 / 0 | 0 / 3 | 0 / 0 |
| GTMEAN / GROW, the 12 PMU froze | 12 | 0.0523 | 0.0107 to 0.338 | 100% | 1 / 0 | 0 / 1 | 1 / 5 |
| GTPOOL / GROW, the 12 PMU froze | 12 | 0.00191 | 0.000411 to 0.00977 | 100% | 3 / 0 | 0 / 1 | 3 / 7 |

Per-game wins and losses over the 16 games against UCF and GROW (in every pairing of copies):

- GTMEAN against UCF: wins `leduc+noise:0.1:953+skew:2:122`, `signal:seed=9`; losses `duel:seed=64`, `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`, `signal:seed=34`; 10x behind in every copy: `duel:seed=64`, `duel:seed=68`, `goofspiel:4:order=random:info=winners:payoff=points`
- GTMEAN against GROW: wins `duel:seed=56`, `signal:seed=34`; losses none; 10x behind in every copy: none
- GTPOOL against UCF: wins `leduc+noise:0.1:953+skew:2:122`, `signal:seed=9`; losses `signal:seed=34`; 10x behind in every copy: `signal:seed=34`
- GTPOOL against GROW: wins `duel:seed=56`, `duel:seed=64`, `duel:seed=68`; losses none; 10x behind in every copy: none

## The two stall games: copies at -13 or below (rel2)

| game | UCF | GROW | GTMEAN | GTPOOL |
|---|---|---|---|---|
| signal:seed=9 | 0 of 5 | 0 of 5 | 0 of 5 | 0 of 5 |
| leduc+noise:0.1:953+skew:2:122 | 0 of 5 | 4 of 5 | 0 of 5 | 0 of 5 |

Solved (3 or more of 5 copies at -13 or below), of the two: UCF 0, GROW 1, GTMEAN 0, GTPOOL 0

## The 12 games PMU froze

Frozen: 10x behind UCF and moving less than an order between 5,623 and 50,000 (every copy / by medians). Movement: rel2 at 5,623 less rel2 at 50,000, per copy (median).

| game | GROW: behind UCF (every / median), movement | GTMEAN: behind UCF (every / median), movement | GTPOOL: behind UCF (every / median), movement |
|---|---|---|---|
| duel:seed=10 | no / no, 8.41 | no / no, 7.58 | no / no, 6.64 |
| duel:seed=24 | no / yes, 1.11 | no / yes, 4.15 | no / yes, 3.14 |
| duel:seed=27 | no / no, 2.37 | no / no, 3.14 | no / no, 3.13 |
| duel:seed=35 | no / yes, 3.51 | no / no, 9.27 | no / no, 8.23 |
| duel:seed=55 | no / no, 8.38 | no / no, 8.13 | no / no, 8.43 |
| duel:seed=56 | yes / yes, 2.44 | no / no, 9.11 | no / no, 9.11 |
| duel:seed=64 | yes / yes, 0.54 | yes / yes, 1.93 | no / no, 6.34 |
| duel:seed=68 | yes / yes, 2.29 | yes / yes, 2.96 | no / no, 8.90 |
| duel:seed=9 | no / yes, 2.07 | no / no, 5.15 | no / no, 7.78 |
| goofspiel:4:order=random:info=winners:payoff=points | yes / yes, 1.60 | yes / yes, 2.03 | no / yes, 2.67 |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | no / no, 0.00 | no / no, 0.00 | no / no, 3.64 |
| signal:seed=554+mistake:30:1:257 | no / no, 2.02 | no / yes, 1.26 | no / yes, 2.05 |

Frozen of the 12 (every copy / by medians): GROW 0 / 1, GTMEAN 0 / 0, GTPOOL 0 / 0

10x behind UCF of the 12, moving or not (every copy / by medians): GROW 4 / 7, GTMEAN 3 / 5, GTPOOL 0 / 3

## How many growths the test keeps

`lab cycle` to 10,000 on the unscaled game (experiments/f10_cycle.py gcount): growths started, kept and undone by then (started less kept less undone are still pending).

| game | arm | grown | kept | undone | kept / decided |
|---|---|---|---|---|---|
| duel:seed=24 | GTMEAN | 92 | 59 | 32 | 0.65 |
| duel:seed=24 | GTPOOL | 49 | 37 | 12 | 0.76 |
| duel:seed=64 | GTMEAN | 50 | 30 | 19 | 0.61 |
| duel:seed=64 | GTPOOL | 50 | 33 | 15 | 0.69 |
| duel:seed=68 | GTMEAN | 17614 | 12292 | 5163 | 0.70 |
| duel:seed=68 | GTPOOL | 10740 | 6186 | 4287 | 0.59 |
| leduc+noise:0.1:953+skew:2:122 | GTMEAN | 568 | 389 | 155 | 0.72 |
| leduc+noise:0.1:953+skew:2:122 | GTPOOL | 551 | 354 | 174 | 0.67 |
| signal:seed=9 | GTMEAN | 4358 | 3088 | 1211 | 0.72 |
| signal:seed=9 | GTPOOL | 2933 | 2278 | 536 | 0.81 |

