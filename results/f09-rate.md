# Topic 09 follow-up 3: what sets the rate after settlement

Written by analysis/f09_rate.py (definitions in its docstring).

Settled supports (results/f09-restricted.csv, 39 stalled LP games): fully mixed 4; restricted value gap to the game's value at most 1.9e-05 of the range; equal to the interior equilibrium's support size on 10 games, smaller on 29, larger on 0.
log10(restricted / face sharpness): median +0.00; equal within 0.01 on 22.

## Spearman with iterations per decade

Positive = slower where sharpness is lower (1/sharpness) or the sums are larger (size).

| Source | n | 1/face | 1/restricted | size (mean mass / range) | size_cf (median mass / cf reach / range) | held (passes' worth) | 1/restricted, half A | half B | 1/face, half A | half B |
|---|---|---|---|---|---|---|---|---|---|---|
| recorded (t09-p1) | 34 | +0.58 | +0.60 |  |  |  | +0.71 (n 14) | +0.59 (n 20) | +0.68 (n 14) | +0.61 (n 20) |
| fixed binary, unscaled | 34 | +0.58 | +0.59 | -0.35 | +0.29 | +0.36 | +0.71 (n 14) | +0.58 (n 20) | +0.68 (n 14) | +0.60 (n 20) |
| fixed binary, scaled 1.0000000001 | 34 | +0.57 | +0.58 | -0.39 | +0.32 | +0.32 | +0.72 (n 14) | +0.59 (n 20) | +0.71 (n 14) | +0.63 (n 20) |

## OLS of log10 iterations per decade

In sample over all games; out of sample: fitted on one half (A or B of the 192) and scored on the other.

| Source | Predictors | n | R^2 in sample | R^2 on B (fit on A) | R^2 on A (fit on B) | Coefficients |
|---|---|---|---|---|---|---|
| fixed binary, unscaled | face | 34 | 0.25 | -0.82 | -0.11 | const +0.76, face -0.30 |
| fixed binary, unscaled | restricted | 34 | 0.27 | -0.82 | -0.06 | const +0.81, restricted -0.30 |
| fixed binary, unscaled | size | 34 | 0.13 | -0.30 | -0.16 | const +1.40, size -0.34 |
| fixed binary, unscaled | restricted + size | 34 | 0.28 | -0.82 | -0.05 | const +0.79, restricted -0.27, size -0.08 |
| fixed binary, unscaled | face + size | 34 | 0.25 | -0.81 | -0.13 | const +0.75, face -0.28, size -0.07 |
| fixed binary, unscaled | restricted + size_cf | 33 | 0.36 | -0.96 | 0.06 | const +0.79, restricted -0.38, size_cf +0.39 |
| fixed binary, unscaled | restricted + held | 34 | 0.38 | -1.31 | -0.07 | const +0.76, restricted -0.27, held +0.07 |
| fixed binary, unscaled | restricted + size + fully mixed | 34 | 0.29 | -3.52 | -0.12 | const +0.79, restricted -0.26, size -0.10, fully_mixed +0.14 |
| fixed binary, scaled 1.0000000001 | face | 34 | 0.23 | -1.11 | -0.20 | const +0.77, face -0.30 |
| fixed binary, scaled 1.0000000001 | restricted | 34 | 0.26 | -1.11 | -0.15 | const +0.83, restricted -0.30 |
| fixed binary, scaled 1.0000000001 | size | 34 | 0.13 | -0.50 | -0.22 | const +1.39, size -0.35 |
| fixed binary, scaled 1.0000000001 | restricted + size | 34 | 0.26 | -1.07 | -0.14 | const +0.79, restricted -0.26, size -0.10 |
| fixed binary, scaled 1.0000000001 | face + size | 34 | 0.24 | -1.06 | -0.24 | const +0.77, face -0.26, size -0.10 |
| fixed binary, scaled 1.0000000001 | restricted + size_cf | 33 | 0.36 | -1.08 | -0.01 | const +0.81, restricted -0.38, size_cf +0.44 |
| fixed binary, scaled 1.0000000001 | restricted + held | 34 | 0.37 | -1.61 | -0.23 | const +0.78, restricted -0.27, held +0.08 |
| fixed binary, scaled 1.0000000001 | restricted + size + fully mixed | 34 | 0.27 | -4.13 | -0.24 | const +0.79, restricted -0.25, size -0.11, fully_mixed +0.07 |

## Beyond sharpness and size

- fixed binary, unscaled: residual of log per-decade (after restricted + size), fully mixed games (n 4) median -0.23, others (n 30) -0.11; Spearman of the residual with log delta_a -0.24 (n 30); raw per-decade, fully mixed median 89 against 78.
- fixed binary, scaled 1.0000000001: residual of log per-decade (after restricted + size), fully mixed games (n 4) median -0.36, others (n 30) -0.06; Spearman of the residual with log delta_a -0.24 (n 30); raw per-decade, fully mixed median 70 against 85.

## Topic 03's drift duels (pdcfr+ without restarts; linear rate after settlement)

Spearman of the rate (decades per 100,000 iterations) with restricted sharpness: +0.29 (n 7).

| Duel | Rate | Support P1 / P2 of sequences | Fully mixed | Restricted sharpness | Face sharpness | delta_a | Restricted value gap |
|---|---|---|---|---|---|---|---|
| `duel:seed=9` | 0.66 | 7 / 7 of 7 / 7 | True | 3.54e-05 | 3.54e-05 | inf | 0.0e+00 |
| `duel:seed=68` | 0.47 | 943 / 943 of 943 / 943 | True | 1.45e-05 | nan | inf | 0.0e+00 |
| `duel:seed=10` | 0.34 | 71 / 71 of 71 / 71 | True | 0.000124 | 0.000124 | inf | 0.0e+00 |
| `duel:seed=55` | 0.19 | 71 / 71 of 220 / 220 | False | 4.24e-05 | 4.24e-05 | 0.0012 | 1.1e-16 |
| `duel:seed=64` | 0.14 | 7 / 7 of 10 / 10 | False | 1.26e-05 | 1.26e-05 | 0.00049 | 0.0e+00 |
| `duel:seed=932+reveal:0.7` | 0.12 | 93 / 357 of 397 / 1069 | False | 2.02e-05 | nan | 0.00014 | 2.8e-17 |
| `duel:seed=56` | 0.11 | 7 / 7 of 10 / 10 | False | 1.85e-05 | 1.85e-05 | 0.00074 | 0.0e+00 |

