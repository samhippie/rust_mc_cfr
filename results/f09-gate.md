# Topic 09 follow-up 2: support gates for big games

Written by analysis/f09_gate.py (definitions in its docstring).

## Half B at 5,000 (two copies)

| Comparison | Floor | Games | Unshifted, unscaled copy | Mean over copies | 5-95% over copies | Draws with the first rule ahead | Wins in every copy | Loses in every copy | Ties in every copy | Depends on the copy | First 10x behind in every copy | Second 10x behind in every copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| share gate (1%, 1e-6) / /stable:30 | rel2 | 96 | 1.05 | 1.06 | 1.01-1.12 | 1% | 4 | 5 | 78 | 9 | 1 | 0 |
| share gate (1%, 1e-6) / /stable:30 | abs | 96 | 1.06 | 1.05 | 0.986-1.12 | 11% | 5 | 6 | 68 | 17 | 1 | 0 |
| coarse gate (strict, 1e-3) / /stable:30 | rel2 | 96 | 0.982 | 1.01 | 0.977-1.04 | 33% | 5 | 4 | 80 | 7 | 1 | 0 |
| coarse gate (strict, 1e-3) / /stable:30 | abs | 96 | 0.909 | 0.95 | 0.905-0.996 | 96% | 8 | 4 | 70 | 14 | 1 | 0 |
| /stable:30 / /warmup:100 | rel2 | 96 | 0.903 | 0.876 | 0.835-0.918 | 100% | 6 | 5 | 75 | 10 | 2 | 2 |
| /stable:30 / /warmup:100 | abs | 96 | 0.974 | 0.917 | 0.864-0.974 | 99% | 8 | 7 | 62 | 19 | 2 | 2 |
| share gate (1%, 1e-6) / /warmup:100 | rel2 | 96 | 0.952 | 0.931 | 0.874-0.991 | 98% | 8 | 4 | 75 | 9 | 2 | 2 |
| share gate (1%, 1e-6) / /warmup:100 | abs | 96 | 1.03 | 0.963 | 0.899-1.03 | 80% | 10 | 5 | 60 | 21 | 2 | 2 |
| coarse gate (strict, 1e-3) / /warmup:100 | rel2 | 96 | 0.887 | 0.884 | 0.844-0.927 | 100% | 8 | 5 | 75 | 8 | 2 | 3 |
| coarse gate (strict, 1e-3) / /warmup:100 | abs | 96 | 0.886 | 0.871 | 0.825-0.919 | 100% | 11 | 6 | 63 | 16 | 2 | 3 |
| share gate (1%, 1e-6) / R/sparse | rel2 | 96 | 0.679 | 0.689 | 0.657-0.722 | 100% | 11 | 4 | 75 | 6 | 1 | 4 |
| share gate (1%, 1e-6) / R/sparse | abs | 96 | 0.704 | 0.693 | 0.655-0.733 | 100% | 14 | 6 | 59 | 17 | 1 | 4 |
| coarse gate (strict, 1e-3) / R/sparse | rel2 | 96 | 0.633 | 0.654 | 0.635-0.674 | 100% | 12 | 3 | 77 | 4 | 0 | 5 |
| coarse gate (strict, 1e-3) / R/sparse | abs | 96 | 0.606 | 0.627 | 0.605-0.65 | 100% | 17 | 3 | 65 | 11 | 0 | 5 |
| /stable:30 / R/sparse | rel2 | 96 | 0.644 | 0.648 | 0.628-0.668 | 100% | 13 | 4 | 75 | 4 | 1 | 5 |
| /stable:30 / R/sparse | abs | 96 | 0.667 | 0.66 | 0.632-0.689 | 100% | 15 | 6 | 60 | 15 | 1 | 5 |
| /warmup:100 / R/sparse | rel2 | 96 | 0.713 | 0.74 | 0.708-0.773 | 100% | 12 | 3 | 73 | 8 | 1 | 5 |
| /warmup:100 / R/sparse | abs | 96 | 0.685 | 0.72 | 0.685-0.756 | 100% | 14 | 5 | 59 | 18 | 1 | 5 |

**E12's three early-restart losses** (log10 NashConv over the range at 5,000, floored at 2e-15; the two copies)

| Rule | `liars-dice:sides=5:dice=1-1:wild=1` | `signal:seed=4` | `signal:seed=43` |
|---|---|---|---|
| R/sparse | -5.86, -5.84 | -5.81, -5.81 | -5.71, -5.72 |
| /warmup:100 | -14.70, -14.70 | -12.12, -9.80 | -12.04, -11.33 |
| /stable:30 | -14.70, -14.70 | -14.70, -14.70 | -13.41, -12.99 |
| share gate (1%, 1e-6) | -14.70, -14.70 | -14.70, -14.70 | -11.89, -13.26 |
| coarse gate (strict, 1e-3) | -14.70, -14.70 | -14.70, -14.70 | -12.62, -11.97 |

First restart iteration on those games (copies 1, 1.0000000001):

| Rule | `liars-dice:sides=5:dice=1-1:wild=1` | `signal:seed=4` | `signal:seed=43` |
|---|---|---|---|
| R/sparse | 9, 9 | 6, 6 | 4, 4 |
| /warmup:100 | 303, 303 | 101, 101 | 112, 112 |
| /stable:30 | 362, 362 | 2745, 2745 | 4206, 4220 |
| share gate (1%, 1e-6) | 301, 301 | 310, 310 | 115, 115 |
| coarse gate (strict, 1e-3) | 408, 408 | 2590, 2590 | 4242, 4256 |

Half B: 96 games; E12's three: `liars-dice:sides=5:dice=1-1:wild=1` in half A, `signal:seed=4` in half A, `signal:seed=43` in half B.

## The seven big games (t09's P3 set) at their budgets

log10 NashConv in payoff units floored at 1e-15, as t09's P3 table and the follow-up's thresholds (in square brackets: over the range, floored at 2e-15). Recorded single runs for the first three rules (as t09's table); new gates: copy 1 (and 1.0000000001 where run), with the number of restarts and the first restart's iteration in round brackets.

| Game | Budget | R/sparse | /warmup:100 | /stable:30 | share gate | coarse gate |
|---|---|---|---|---|---|---|
| `leduc:ranks=9:bets=3-3` | 50,000 | -14.58 [-14.70] | -14.95 [-14.70] | -7.27 [-8.68] | -7.24 [-8.65] (4, 2112); -7.24 [-8.65] (4, 2112) | -7.06 [-8.48] (4, 3687); -7.06 [-8.48] (4, 3687) |
| `leduc:ranks=12` | 20,000 | -5.35 [-6.77] | -5.65 [-7.07] | -5.36 [-6.77] | -5.30 [-6.72] (4, 435) | -5.53 [-6.95] (2, 5818) |
| `liars-dice:sides=6:wild=0` | 50,000 | -15.00 [-14.70] | -15.00 [-14.70] | -15.00 [-14.70] | -15.00 [-14.70] (0, none) | -15.00 [-14.70] (1, 50) |
| `goofspiel:6:info=winners` | 5,000 | -4.61 [-4.91] | -4.62 [-4.93] | -4.66 [-4.96] | -4.62 [-4.92] (8, 471) | -4.61 [-4.91] (2, 2917) |
| `leduc:ranks=6:suits=4` | 20,000 | -5.56 [-6.98] | -5.61 [-7.02] | -5.66 [-7.08] | -5.63 [-7.04] (7, 3172) | -5.69 [-7.10] (5, 4879) |
| `leduc:ranks=11+skew:1` | 20,000 | -5.19 [-6.61] | -5.25 [-6.67] | -5.10 [-6.51] | -5.10 [-6.51] (0, none) | -5.10 [-6.51] (0, none) |
| `goofspiel:6:order=fixed` | 5,000 | -14.90 [-14.70] | -11.91 [-12.21] | -15.00 [-14.70] | -5.45 [-5.75] (7, 101) | -13.09 [-13.39] (18, 781) |

- share gate (1%, 1e-6) (copy 1) against R/sparse (recorded), abs, the 7 games: geometric mean ratio 256.
- share gate (1%, 1e-6) (copy 1) against /warmup:100 (recorded), abs, the 7 games: geometric mean ratio 124.
- share gate (1%, 1e-6) (copy 1) against /stable:30 (recorded), abs, the 7 games: geometric mean ratio 24.4.
- share gate (1%, 1e-6) (copy 1) against R/sparse (recorded), rel2, the 7 games: geometric mean ratio 142.
- share gate (1%, 1e-6) (copy 1) against /warmup:100 (recorded), rel2, the 7 games: geometric mean ratio 71.8.
- share gate (1%, 1e-6) (copy 1) against /stable:30 (recorded), rel2, the 7 games: geometric mean ratio 20.
- coarse gate (strict, 1e-3) (copy 1) against R/sparse (recorded), abs, the 7 games: geometric mean ratio 20.1.
- coarse gate (strict, 1e-3) (copy 1) against /warmup:100 (recorded), abs, the 7 games: geometric mean ratio 9.74.
- coarse gate (strict, 1e-3) (copy 1) against /stable:30 (recorded), abs, the 7 games: geometric mean ratio 1.91.
- coarse gate (strict, 1e-3) (copy 1) against R/sparse (recorded), rel2, the 7 games: geometric mean ratio 11.1.
- coarse gate (strict, 1e-3) (copy 1) against /warmup:100 (recorded), rel2, the 7 games: geometric mean ratio 5.63.
- coarse gate (strict, 1e-3) (copy 1) against /stable:30 (recorded), rel2, the 7 games: geometric mean ratio 1.57.

