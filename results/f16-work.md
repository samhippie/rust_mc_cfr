# Topic 16 follow-up 4: rules at equal work

Written by `analysis/f16_work.py`.     python analysis/f16_work.py        # writes results/f16-work.md

A ratio is the geometric mean over games of the rule's NashConv over the reference's (below 1: the rule is ahead). 'change' is the ratio at equal work over the ratio at the budget: below 1 means the rule gains on the reference when work is equalised. The last column is the median over games of the rule's final work over the reference's.

## Touches are steps

In every row of the four files, touches = 2 x nodes x steps exactly: a full-pass iteration touches every node once per player, `lab run` counts each restart check as an iteration in `steps` (src/lab/runner.rs: the budget loop runs while steps + checks < target), and a check adds two passes' touches (src/lab/solver.rs, renew_exact). So at equal steps every rule has already done equal touches; the per-iteration comparisons of topic 16 were at equal touches all along, and re-scoring at equal touches can only move a ratio by the checkpoint grid's overshoot (a run's last checkpoint can end a few steps past the budget when a restart's checks land there).

- t16-mixed.csv 39936 rows, touches / (2 x nodes x steps) from 1 to 1
- t16-long.csv 8280 rows, touches / (2 x nodes x steps) from 1 to 1
- e19-free-long.csv 2760 rows, touches / (2 x nodes x steps) from 1 to 1
- e11-long.csv 5520 rows, touches / (2 x nodes x steps) from 1 to 1

## Half B of the 192 at 5,000 (results/t16-mixed.csv), against UCF, equal touches, floor rel2

| rule | games | gm ratio vs UCF at the budget | at equal touches | change | median final touches, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/e) | 96 | 27.1 | 27.1 | 1 | 1 |
| Restarted PCFR+ (1/2) | 96 | 39 | 39 | 1 | 1 |
| pdcfr+, half prediction | 96 | 48.6 | 48.6 | 1 | 1 |
| SAPCFR+ with PDCFR+'s discount | 96 | 63.3 | 63.3 | 1 | 1 |
| PDCFR+ | 96 | 75.5 | 75.5 | 1 | 1 |
| PCFR+ | 96 | 102 | 102 | 1 | 1 |
| APCFR+ | 96 | 99.3 | 99.3 | 1 | 1 |
| IR-PCFR+ | 96 | 125 | 125 | 1 | 1 |
| SAPCFR+ | 96 | 131 | 131 | 1 | 1 |
| APDCFR+ | 96 | 8.66e+04 | 8.66e+04 | 1 | 1 |

## Half B of the 192 at 5,000 (results/t16-mixed.csv), against UCF, equal seconds, floor rel2

| rule | games | gm ratio vs UCF at the budget | at equal seconds | change | median final seconds, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/e) | 96 | 27.1 | 7.84 | 0.29 | 0.649 |
| Restarted PCFR+ (1/2) | 96 | 39 | 12.9 | 0.33 | 0.649 |
| pdcfr+, half prediction | 96 | 48.6 | 31 | 0.639 | 0.911 |
| SAPCFR+ with PDCFR+'s discount | 96 | 63.3 | 45.8 | 0.723 | 0.918 |
| PDCFR+ | 96 | 75.5 | 49.1 | 0.65 | 0.903 |
| PCFR+ | 96 | 102 | 34.4 | 0.338 | 0.659 |
| APCFR+ | 96 | 99.3 | 34.4 | 0.347 | 0.679 |
| IR-PCFR+ | 96 | 125 | 147 | 1.18 | 1.11 |
| SAPCFR+ | 96 | 131 | 42.4 | 0.323 | 0.628 |
| APDCFR+ | 96 | 8.66e+04 | 1.26e+05 | 1.45 | 1.12 |

## Half B of the 192 at 5,000 (results/t16-mixed.csv), against UCF, equal touches, floor abs

| rule | games | gm ratio vs UCF at the budget | at equal touches | change | median final touches, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/e) | 96 | 40.4 | 40.4 | 1 | 1 |
| Restarted PCFR+ (1/2) | 96 | 62.4 | 62.4 | 1 | 1 |
| pdcfr+, half prediction | 96 | 79.2 | 79.2 | 1 | 1 |
| SAPCFR+ with PDCFR+'s discount | 96 | 105 | 105 | 1 | 1 |
| PDCFR+ | 96 | 125 | 125 | 1 | 1 |
| PCFR+ | 96 | 168 | 168 | 1 | 1 |
| APCFR+ | 96 | 173 | 173 | 1 | 1 |
| IR-PCFR+ | 96 | 199 | 199 | 1 | 1 |
| SAPCFR+ | 96 | 239 | 239 | 1 | 1 |
| APDCFR+ | 96 | 4.39e+05 | 4.39e+05 | 1 | 1 |

## Half B of the 192 at 5,000 (results/t16-mixed.csv), against UCF, equal seconds, floor abs

| rule | games | gm ratio vs UCF at the budget | at equal seconds | change | median final seconds, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/e) | 96 | 40.4 | 9.41 | 0.233 | 0.649 |
| Restarted PCFR+ (1/2) | 96 | 62.4 | 16.8 | 0.269 | 0.649 |
| pdcfr+, half prediction | 96 | 79.2 | 47.5 | 0.599 | 0.911 |
| SAPCFR+ with PDCFR+'s discount | 96 | 105 | 72.3 | 0.686 | 0.918 |
| PDCFR+ | 96 | 125 | 75.8 | 0.608 | 0.903 |
| PCFR+ | 96 | 168 | 45.3 | 0.269 | 0.659 |
| APCFR+ | 96 | 173 | 49.9 | 0.288 | 0.679 |
| IR-PCFR+ | 96 | 199 | 243 | 1.22 | 1.11 |
| SAPCFR+ | 96 | 239 | 61.7 | 0.258 | 0.628 |
| APDCFR+ | 96 | 4.39e+05 | 6.45e+05 | 1.47 | 1.12 |

## Half B, against PCFR+, equal seconds, floor rel2

| rule | games | gm ratio vs PCFR+ at the budget | at equal seconds | change | median final seconds, rule over PCFR+ |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/e) | 96 | 0.266 | 0.231 | 0.87 | 1.01 |
| Restarted PCFR+ (1/2) | 96 | 0.384 | 0.275 | 0.716 | 0.988 |
| pdcfr+, half prediction | 96 | 0.477 | 1.02 | 2.13 | 1.38 |
| SAPCFR+ with PDCFR+'s discount | 96 | 0.622 | 1.17 | 1.88 | 1.37 |
| PDCFR+ | 96 | 0.742 | 1.75 | 2.36 | 1.36 |
| UCF | 96 | 0.00983 | 0.0291 | 2.96 | 1.52 |
| APCFR+ | 96 | 0.976 | 1.12 | 1.15 | 1.05 |
| IR-PCFR+ | 96 | 1.23 | 5.16 | 4.21 | 1.6 |
| SAPCFR+ | 96 | 1.29 | 1.21 | 0.937 | 0.992 |

## The 69 stalled at 50,000 (t16-long, e19-free-long, e11-long), against UCF, equal touches, floor rel2

| rule | games | gm ratio vs UCF at the budget | at equal touches | change | median final touches, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/2) | 69 | 33.7 | 33.7 | 1 | 1 |
| Restarted PCFR+ (1/e) | 69 | 45.9 | 45.9 | 1 | 1 |
| SAPCFR+ with PDCFR+'s discount | 69 | 1.25e+03 | 1.25e+03 | 1 | 1 |
| PDCFR+ | 69 | 2.13e+03 | 2.13e+03 | 1 | 1 |
| APCFR+ | 69 | 4.28e+03 | 4.28e+03 | 1 | 1 |
| SAPCFR+ | 69 | 7.89e+03 | 7.89e+03 | 1 | 1 |
| IR-PCFR+ | 69 | 1.65e+04 | 1.65e+04 | 1 | 1 |
| PCFR+ | 69 | 4.78e+03 | 4.78e+03 | 1 | 1 |

## The 69 stalled at 50,000 (t16-long, e19-free-long, e11-long), against UCF, equal seconds, floor rel2

| rule | games | gm ratio vs UCF at the budget | at equal seconds | change | median final seconds, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/2) | 69 | 33.7 | 33.8 | 1 | 0.786 |
| Restarted PCFR+ (1/e) | 69 | 45.9 | 44.5 | 0.97 | 0.806 |
| SAPCFR+ with PDCFR+'s discount | 69 | 1.25e+03 | 2.14e+03 | 1.71 | 0.977 |
| PDCFR+ | 69 | 2.13e+03 | 2.75e+03 | 1.29 | 0.886 |
| APCFR+ | 69 | 4.28e+03 | 4.99e+03 | 1.17 | 0.815 |
| SAPCFR+ | 69 | 7.89e+03 | 8.65e+03 | 1.1 | 0.756 |
| IR-PCFR+ | 69 | 1.65e+04 | 3.04e+04 | 1.84 | 1.13 |
| PCFR+ | 69 | 4.78e+03 | 3.29e+03 | 0.688 | 0.68 |

## The 69 stalled at 50,000 (t16-long, e19-free-long, e11-long), against UCF, equal touches, floor abs

| rule | games | gm ratio vs UCF at the budget | at equal touches | change | median final touches, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/2) | 69 | 54.3 | 54.3 | 1 | 1 |
| Restarted PCFR+ (1/e) | 69 | 77.9 | 77.9 | 1 | 1 |
| SAPCFR+ with PDCFR+'s discount | 69 | 4.23e+03 | 4.23e+03 | 1 | 1 |
| PDCFR+ | 69 | 6.62e+03 | 6.62e+03 | 1 | 1 |
| APCFR+ | 69 | 1.81e+04 | 1.81e+04 | 1 | 1 |
| SAPCFR+ | 69 | 3.59e+04 | 3.59e+04 | 1 | 1 |
| IR-PCFR+ | 69 | 7.17e+04 | 7.17e+04 | 1 | 1 |
| PCFR+ | 69 | 1.97e+04 | 1.97e+04 | 1 | 1 |

## The 69 stalled at 50,000 (t16-long, e19-free-long, e11-long), against UCF, equal seconds, floor abs

| rule | games | gm ratio vs UCF at the budget | at equal seconds | change | median final seconds, rule over UCF |
|---|---|---|---|---|---|
| Restarted PCFR+ (1/2) | 69 | 54.3 | 57 | 1.05 | 0.786 |
| Restarted PCFR+ (1/e) | 69 | 77.9 | 75.3 | 0.966 | 0.806 |
| SAPCFR+ with PDCFR+'s discount | 69 | 4.23e+03 | 8.32e+03 | 1.97 | 0.977 |
| PDCFR+ | 69 | 6.62e+03 | 9.26e+03 | 1.4 | 0.886 |
| APCFR+ | 69 | 1.81e+04 | 2.16e+04 | 1.19 | 0.815 |
| SAPCFR+ | 69 | 3.59e+04 | 4.11e+04 | 1.14 | 0.756 |
| IR-PCFR+ | 69 | 7.17e+04 | 1.58e+05 | 2.21 | 1.13 |
| PCFR+ | 69 | 1.97e+04 | 1.32e+04 | 0.667 | 0.68 |

## Time per step on the 69 (seconds at the last checkpoint over steps)

| rule | games | median over games of UCF's seconds per step over the rule's | 10th-90th percentile |
|---|---|---|---|
| Restarted PCFR+ (1/2) | 69 | 1.27 | 0.663-1.97 |
| Restarted PCFR+ (1/e) | 69 | 1.24 | 0.67-1.87 |
| SAPCFR+ with PDCFR+'s discount | 69 | 1.02 | 0.653-1.16 |
| PDCFR+ | 69 | 1.13 | 0.692-1.41 |
| APCFR+ | 69 | 1.23 | 0.667-1.96 |
| SAPCFR+ | 69 | 1.32 | 0.673-2.01 |
| IR-PCFR+ | 69 | 0.886 | 0.608-1.23 |
| PCFR+ | 69 | 1.47 | 0.751-2.56 |

## Restarted PCFR+ (1/2) on the 69 from follow-up 1's runs (results/f16-long69.csv), against E19's UCF

Each copy (the game scaled by K) against E19's single UCF run on the unscaled game; pinned binary, --jobs 1, no event log, precise scoring on this side (plain on UCF's). Ratios per copy.

| copy K | floor | games | gm ratio at the budget | at equal touches | at equal seconds |
|---|---|---|---|---|---|
| 0.9999999998 | rel2 | 2 | 0.00584 | 0.00584 | 0.0187 |
| 0.9999999998 | abs | 2 | 0.00273 | 0.00273 | 0.0103 |
| 0.9999999999 | rel2 | 2 | 0.00615 | 0.00615 | 0.0292 |
| 0.9999999999 | abs | 2 | 0.00278 | 0.00278 | 0.0163 |
| 1 | rel2 | 69 | 33.7 | 33.7 | 34 |
| 1 | abs | 69 | 54.3 | 54.3 | 56.6 |
| 1.0000000001 | rel2 | 69 | 30.7 | 30.7 | 31.3 |
| 1.0000000001 | abs | 69 | 55.8 | 55.8 | 57.2 |
| 1.0000000002 | rel2 | 2 | 0.00709 | 0.00709 | 0.021 |
| 1.0000000002 | abs | 2 | 0.00417 | 0.00417 | 0.0126 |

## Verdict line

- UCF's lead over Restarted PCFR+ (1/2) on the 69 (69 games), floor abs: 54.3x at the budget, 57x at equal seconds: it shrinks by a factor 0.952
- UCF's lead over Restarted PCFR+ (1/2) on the 69 (69 games), floor abs: 54.3x at the budget, 54.3x at equal touches: it shrinks by a factor 1
- UCF's lead over Restarted PCFR+ (1/2) on the 69 (69 games), floor rel2: 33.7x at the budget, 33.8x at equal seconds: it shrinks by a factor 0.999
- UCF's lead over Restarted PCFR+ (1/2) on the 69 (69 games), floor rel2: 33.7x at the budget, 33.7x at equal touches: it shrinks by a factor 1

