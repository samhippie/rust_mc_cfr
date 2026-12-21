# Topic 15 follow-up 2: do UCF's parameters predict the outcome?

Written by `analysis/f15_params.py` from results/t15-ens.csv.gz and t15-runs.csv.gz (topic 15's 30 variants of UCF per game, old binary, plain scoring). Data: topic 15's ensemble, results/t15-ens.csv(.gz) (30 variants of UCF per game; variant 0 is UCF, variants 1-29 draw C, LO and CAP within +-10% and take the extrapolation's spacing S from 9, 10, 11 in turn: experiments/t15_sensitive.py variants()). Outcome: the score at 50,000, log10 min(average, last iterate) NashConv, floored at 2e-15 x range (rel2) and at 1e-15 (abs). Second outcome (extra, not in the prediction): T, the first checkpoint below 1e-12 to 150,000 (results/t15-runs.csv), censored runs ranked last. Tests per game (the five games with a spread above 1 order): Spearman of the score with C, LO and CAP over the 30 variants; Kruskal-Wallis of the score across the three spacings (S = 9: 10 runs, 10: 11, 11: 9). Prediction (follow-up 2): no parameter reaches |rho| >= 0.4 on any of the five and no spacing group differs at p < 0.05. Against: |rho| >= 0.5 on at least 2 games.

## Spearman of the score at 50,000 with each parameter, and Kruskal-Wallis across the spacings

| Game | Floor | Spread (orders) | rho C (p) | rho LO (p) | rho CAP (p) | KW p (S) | median S=9 / 10 / 11 |
|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | rel2 | 6.57 | +0.30 (0.10) | +0.01 (0.96) | +0.25 (0.18) | 0.08 | -13.44 / -13.44 / -13.44 |
| `duel:seed=27` | rel2 | 6.61 | -0.04 (0.83) | +0.45 (0.01) | +0.18 (0.35) | 0.57 | -8.48 / -8.43 / -8.44 |
| `duel:seed=24` | rel2 | 6.70 | +0.05 (0.80) | +0.17 (0.36) | +0.12 (0.54) | 0.64 | -9.49 / -9.17 / -9.96 |
| `signal:seed=554+mistake:30:1:257` | rel2 | 6.82 | -0.09 (0.62) | -0.09 (0.63) | +0.20 (0.28) | 0.55 | -12.92 / -12.92 / -12.92 |
| `signal:seed=9` | rel2 | 2.17 | +0.02 (0.92) | +0.10 (0.61) | +0.01 (0.97) | 0.57 | -6.19 / -6.03 / -6.02 |
| `leduc:bets=2-2` | abs | 8.13 | +0.23 (0.22) | +0.01 (0.94) | +0.02 (0.92) | 0.57 | -14.70 / -14.81 / -14.82 |
| `duel:seed=27` | abs | 7.21 | -0.04 (0.83) | +0.45 (0.01) | +0.18 (0.35) | 0.56 | -8.48 / -8.43 / -8.44 |
| `duel:seed=24` | abs | 7.30 | +0.05 (0.80) | +0.17 (0.36) | +0.12 (0.54) | 0.64 | -9.49 / -9.17 / -9.96 |
| `signal:seed=554+mistake:30:1:257` | abs | 8.33 | -0.24 (0.20) | +0.01 (0.94) | +0.12 (0.54) | 0.79 | -13.58 / -13.43 / -13.61 |
| `signal:seed=9` | abs | 2.17 | +0.02 (0.92) | +0.10 (0.61) | +0.01 (0.97) | 0.57 | -6.19 / -6.03 / -6.02 |

Floor rel2: 1 of the 15 correlations reach |rho| >= 0.4 (by chance with 30 runs: 0.029 each, 0.44 expected of 15); games with some |rho| >= 0.5: 0; spacing groups differing at p < 0.05: 0 of 5. Largest |rho|: 0.45.

## Extra: the same against T (first checkpoint below 1e-12 to 150,000, censored runs last)

| Game | rho C | rho LO | rho CAP | KW p (S) |
|---|---|---|---|---|
| `leduc:bets=2-2` | +0.15 | +0.11 | -0.15 | 0.93 |
| `duel:seed=27` | -0.28 | +0.14 | -0.04 | 0.75 |
| `duel:seed=24` | +0.09 | +0.08 | +0.23 | 0.69 |
| `signal:seed=554+mistake:30:1:257` | -0.04 | -0.02 | +0.17 | 0.36 |
| `signal:seed=9` | +nan | +nan | +nan | nan |

## The plateau runs on `leduc:bets=2-2`

Plateau (within 1 order of the highest score, abs floor): variants 3, 9, 12, 14 with spacings 11, 11, 11, 10 (S = 9, 10, 11 hold 10, 11, 9 of the 30 runs). 3 of the 4 share S = 11; the chance that 3 or more of 4 runs drawn at random share some spacing is 0.29 (that they share S = 11 in particular: 0.069).

## Two leads checked on rounding copies (runs)

### `leduc:bets=2-2`: do the plateau variants stay on the plateau?

Score at 50,000 (rel2; the floor is -13.44); 'old' is topic 15's run (old binary, plain scoring).

| Variant | C, LO, CAP, S | Old | K = 1 | K = 1.0000000001 | K = 0.9999999999 | K = 1.0000000002 | K = 0.9999999998 | Copies at the floor |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.6455, 0.1036, 107.1, 11 | -7.03 | -7.03 | -13.44 | -13.44 | -13.44 | -13.44 | 4 of 5 |
| 9 | 0.5904, 0.09158, 101.3, 11 | -6.87 | -6.87 | -13.44 | -13.44 | -13.44 | -6.88 | 3 of 5 |
| 12 | 0.6594, 0.09981, 108.9, 11 | -7.01 | -7.01 | -7.06 | -13.44 | -7.07 | -7.12 | 1 of 5 |
| 14 | 0.6526, 0.1038, 104.4, 10 | -7.52 | -7.52 | -13.44 | -13.44 | -13.44 | -13.44 | 4 of 5 |
| 6 | 0.5674, 0.1072, 107.5, 11 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | 5 of 5 |
| 15 | 0.5744, 0.0999, 107.7, 11 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | 5 of 5 |
| 1 | 0.6558, 0.09023, 104.7, 9 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | 5 of 5 |
| 2 | 0.559, 0.1097, 90.34, 10 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | -13.44 | 5 of 5 |

- The K = 1 copy on this binary lands in the same class (floor or not) as topic 15's run for all 8 variants: True.
- On the other four copies: the plateau variants miss the floor in 4 of 16, the floor variants in 0 of 16 (Fisher one-sided p = 0.051). UCF itself (variant 0) reaches the floor on all 5 of the same copies (topic 09's runs, results/f15-ladder.md step 7).

### `duel:seed=27`: does LO move the outcome? (rho +0.45 over the variants)

| LO | Copies | Median | Lowest / highest | Below -11 |
|---|---|---|---|---|
| 0.09 | 10 | -8.54 | -14.14 / -8.15 | 1 |
| 0.1 | 10 | -8.45 | -14.14 / -7.88 | 2 |
| 0.11 | 10 | -8.43 | -8.59 / -7.84 | 0 |

- Spearman of the score with LO over the 30 runs: +0.37 (p = 0.04); LO = 0.09 against 0.11 (Mann-Whitney, 10 and 10): p = 0.05; medians -8.54 and -8.43.
- LO = 0.1 on the five copies k = 0, +-1, +-2 equals topic 09's UCF runs at 50,000 bit for bit: True.

## Verdict

- Prediction (no |rho| >= 0.4, no spacing group at p < 0.05): 1 correlations at |rho| >= 0.4, 0 spacing tests at p < 0.05 -> mixed: neither the prediction nor its against holds.
- Against (|rho| >= 0.5 on at least 2 games): 0 games.

