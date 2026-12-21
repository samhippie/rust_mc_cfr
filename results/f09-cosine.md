# Topic 09 follow-up 5: small sums at restarts

Written by analysis/f09_cosine.py (definitions in its docstring).

## 1. The small-sum gains over five copies (results/f09-unit.csv)

log10 NashConv over the range at 50,000, floored at 2e-15 (in brackets: log10 NashConv floored at 1e-15 in payoff units).

| Game | Rule | 1 | 1.0000000001 | 0.9999999999 | 1.0000000002 | 0.9999999998 | Against R/sparse: mean difference (5-95%) | Ahead in every copy |
|---|---|---|---|---|---|---|---|---|
| `leduc:bets=2-2` | R/sparse | -6.85 (-5.60) | -6.98 (-5.72) | -6.88 (-5.62) | -6.99 (-5.73) | -7.44 (-6.19) | | |
| `leduc:bets=2-2` | /unit:3 | -9.44 (-8.19) | -8.19 (-6.93) | -6.87 (-5.61) | -8.17 (-6.92) | -7.91 (-6.65) | -1.09 (-2.56 to +0.12) | False |
| `leduc:bets=2-2` | /unit:10 | -6.69 (-5.43) | -6.76 (-5.50) | -6.05 (-4.79) | -6.69 (-5.43) | -6.56 (-5.30) | +0.48 (+0.12 to +0.94) | False |
| `leduc:bets=2-2` | /unit:30 | -7.11 (-5.85) | -5.80 (-4.55) | -6.21 (-4.96) | -5.87 (-4.62) | -7.24 (-5.99) | +0.58 (-0.36 to +1.57) | False |
| `signal:seed=5` | R/sparse | -7.18 (-5.87) | -7.19 (-5.89) | -7.18 (-5.87) | -7.18 (-5.88) | -7.18 (-5.88) | | |
| `signal:seed=5` | /unit:3 | -10.06 (-8.75) | -5.40 (-4.10) | -5.92 (-4.62) | -8.83 (-7.53) | -10.48 (-9.18) | -0.96 (-3.31 to +1.78) | False |
| `signal:seed=5` | /unit:10 | -10.60 (-9.29) | -6.22 (-4.92) | -12.59 (-11.29) | -11.73 (-10.43) | -8.41 (-7.11) | -2.73 (-5.42 to +0.96) | False |
| `signal:seed=5` | /unit:30 | -12.07 (-10.77) | -8.69 (-7.39) | -10.16 (-8.86) | -12.67 (-11.37) | -13.24 (-11.94) | -4.18 (-6.06 to -1.50) | True |

## 2. What the restarts keep (results/f09-cosine.csv; per restart the reach-weighted median over infosets)

Records against their runs (results/f09-cos-match.csv): 17 of 20 window ends match the run's checkpoint T + c(T) to 4 significant digits; the checkpoints one unit before and after match 0 and 0. The other 3 lie past the run's last check (it had stopped checking at its floor), where c(T) misses the last event's own checks; 3 of them match 2-3 units later (column past_match_offsets).

| Game | Role | Restarts | cos_kept: median (range) | cos_before: median | log10 held: median (range) | log10 move: median |
|---|---|---|---|---|---|---|
| `signal:seed=5` | winner | 11 | +0.024 (-0.015 to +0.051) | +0.024 | 2.35 (0.70 to 3.19) | -1.90 |
| `leduc:bets=2-2` | winner | 8 | +0.024 (-0.000 to +0.109) | +0.049 | 2.12 (0.81 to 5.71) | -1.00 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | control | 8 | +0.000 (+0.000 to +0.000) | +0.000 | -0.38 (-0.42 to -0.07) | 2.38 |
| `leduc:ranks=4` | control | 28 | +0.000 (-0.000 to +0.018) | +0.000 | 7.46 (0.74 to 15.45) | -6.16 |
| `signal:seed=44` | control | 22 | +0.000 (-0.001 to +0.475) | +0.000 | 6.40 (0.63 to 14.90) | -5.18 |

- winners: median over restarts of cos_kept +0.024, of cos_before +0.031, of log10 held 2.35, of log10 move -1.16 (19 restarts).
- controls: median over restarts of cos_kept +0.000, of cos_before +0.000, of log10 held 4.61, of log10 move -3.80 (58 restarts).

