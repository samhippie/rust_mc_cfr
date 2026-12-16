# E10: restarts from the average and from an extrapolation, full passes

192 games with mixed equilibria, a budget of 5,000 iterations; a restart rule's NashConv checks count as iterations. A run scores the lower NashConv of its answer (its average, or its last restart point if that is better) and its last iterate, floored at 1e-15. Ratios are of NashConv, rule over reference; "ahead" and "behind" count games more than 2% apart.

`pcfr+` and `pdcfr+` rerun: 6144 of 6144 checkpoints bit-identical to E9's.

**Every rule, mean log10 NashConv** (the lowest on half A at 5,000 is reported on half B: among the first round's variants, and among both rounds')

| Rule | Round | Half A, 5,000 | Half B, 5,000 | Half A, 1,000 | Half B, 1,000 |
|---|---|---|---|---|---|
| `pcfr+/restart-avg:0.5/extrapolate:10:10` | 1 | -12.66 | -12.56 | -10.46 | -10.27 |
| `pcfr+/restart-avg:0.2/extrapolate:10:10` | 1 | -12.63 | -12.51 | -10.85 | -10.80 |
| `pcfr+/restart-avg:0.8/extrapolate:10:10` | 1 | -12.30 | -12.44 | -9.87 | -9.39 |
| `pcfr+/restart-avg:0.5/extrapolate:5:10` | 1 | -12.64 | -12.42 | -10.45 | -10.19 |
| `pcfr+/restart-avg:0.5/extrapolate:20:10` (chosen in round 1) | 1 | -12.72 | -12.60 | -10.44 | -10.22 |
| `pcfr+/restart-avg:0.5/extrapolate:10:3` | 1 | -12.71 | -12.45 | -11.03 | -10.53 |
| `pcfr+/restart-avg:0.5/extrapolate:10:30` | 1 | -12.64 | -12.46 | -10.00 | -9.91 |
| `pcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 2 | -12.57 | -12.50 | -11.14 | -10.83 |
| `pcfr+/restart-avg:0.5:2/extrapolate:10:10` | 2 | -12.58 | -12.59 | -11.08 | -10.94 |
| `pcfr+/restart-avg:0.5/extrapolate:10:10/observe` | 2 | -12.00 | -11.71 | -9.26 | -9.07 |
| `pcfr+/restart-avg:0.5:1.5/extrapolate:10:10/observe` | 2 | -12.02 | -11.76 | -9.65 | -9.55 |
| `pdcfr+/restart-avg:0.5/extrapolate:10:10/observe` | 2 | -12.33 | -11.79 | -9.67 | -9.03 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/observe` | 2 | -12.36 | -11.84 | -10.24 | -9.72 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` (chosen over both) | 2 | -12.80 | -12.74 | -10.95 | -11.09 |
| `pcfr+/restart-avg:0.5` | other | -12.38 | -11.91 | -9.89 | -9.54 |
| `pdcfr+/restart-avg:0.5` | other | -12.33 | -12.15 | -10.10 | -9.79 |
| `pdcfr+/restart-avg:0.5/extrapolate:10:10` | other | -12.51 | -12.64 | -10.53 | -10.49 |
| `pcfr+` | reference | -11.78 | -11.48 | -9.86 | -9.57 |
| `pdcfr+` | reference | -12.16 | -11.61 | -10.59 | -9.81 |

**`pcfr+/restart-avg:0.5/extrapolate:20:10` against `pdcfr+`, half B, 5,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.102 | 1 | 25% | 23% | 4.85e+08 | 9.32e-11 | 55, 62 |
| without the games developed on | 94 | 0.148 | 1 | 23% | 23% | 4.85e+08 | 9.32e-11 | 55, 60 |
| where `pdcfr+` stops short of the floor | 38 | 0.00185 | 0.552 | 55% | 42% | 407 | 9.32e-11 | 0, 11 |
| at most 400 sequences a player | 67 | 0.0777 | 1 | 24% | 18% | 4.85e+08 | 9.32e-11 | 43, 51 |
| larger | 29 | 0.193 | 1 | 28% | 34% | 407 | 8.08e-08 | 12, 11 |

**`pcfr+/restart-avg:0.5/extrapolate:20:10` against `pcfr+`, half B, 5,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.0757 | 1 | 24% | 19% | 4.85e+08 | 5.53e-11 | 58, 62 |
| without the games developed on | 94 | 0.107 | 1 | 22% | 19% | 4.85e+08 | 5.53e-11 | 58, 60 |
| where `pdcfr+` stops short of the floor | 38 | 0.00158 | 0.854 | 55% | 34% | 3.54 | 5.53e-11 | 2, 11 |
| at most 400 sequences a player | 67 | 0.0858 | 1 | 22% | 13% | 4.85e+08 | 1.36e-10 | 46, 51 |
| larger | 29 | 0.0567 | 1 | 28% | 31% | 3.34 | 5.53e-11 | 12, 11 |

**`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` against `pdcfr+`, half B, 5,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.0743 | 1 | 29% | 11% | 221 | 2.02e-10 | 55, 70 |
| without the games developed on | 94 | 0.107 | 1 | 28% | 12% | 221 | 4.34e-10 | 55, 68 |
| where `pdcfr+` stops short of the floor | 38 | 0.00144 | 0.107 | 66% | 29% | 221 | 2.02e-10 | 0, 12 |
| at most 400 sequences a player | 67 | 0.0578 | 1 | 28% | 7% | 221 | 2.02e-10 | 43, 55 |
| larger | 29 | 0.133 | 1 | 31% | 21% | 11.3 | 1.03e-07 | 12, 15 |

**`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` against `pcfr+`, half B, 5,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.055 | 1 | 31% | 8% | 1.39 | 6.61e-12 | 58, 70 |
| without the games developed on | 94 | 0.0773 | 1 | 30% | 9% | 1.39 | 6.61e-12 | 58, 68 |
| where `pdcfr+` stops short of the floor | 38 | 0.00123 | 0.413 | 74% | 21% | 1.39 | 6.61e-12 | 2, 12 |
| at most 400 sequences a player | 67 | 0.0637 | 1 | 28% | 3% | 1.39 | 2.62e-10 | 46, 55 |
| larger | 29 | 0.039 | 1 | 38% | 21% | 1.34 | 6.61e-12 | 12, 15 |

**`pcfr+/restart-avg:0.5` against `pdcfr+`, half B, 5,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.501 | 1 | 22% | 24% | 4.85e+08 | 2.9e-09 | 55, 58 |
| without the games developed on | 94 | 0.499 | 1 | 21% | 23% | 4.85e+08 | 2.9e-09 | 55, 58 |
| where `pdcfr+` stops short of the floor | 38 | 0.0888 | 1.01 | 47% | 45% | 395 | 2.9e-09 | 0, 6 |
| at most 400 sequences a player | 67 | 0.634 | 1 | 19% | 19% | 4.85e+08 | 2.9e-09 | 43, 46 |
| larger | 29 | 0.29 | 1 | 28% | 34% | 395 | 8.59e-07 | 12, 12 |

**`pcfr+/restart-avg:0.5` against `pcfr+`, half B, 5,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.37 | 1 | 23% | 18% | 4.85e+08 | 4.97e-09 | 58, 58 |
| without the games developed on | 94 | 0.361 | 1 | 22% | 17% | 4.85e+08 | 4.97e-09 | 58, 58 |
| where `pdcfr+` stops short of the floor | 38 | 0.0759 | 0.96 | 53% | 32% | 6.68 | 8.43e-09 | 2, 6 |
| at most 400 sequences a player | 67 | 0.7 | 1 | 19% | 13% | 4.85e+08 | 8.43e-09 | 46, 46 |
| larger | 29 | 0.085 | 1 | 31% | 28% | 2.57 | 4.97e-09 | 12, 12 |

**`pcfr+/restart-avg:0.5/extrapolate:20:10` against `pdcfr+`, half B, 1,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.392 | 1 | 23% | 48% | 5.12e+04 | 3.44e-11 | 42, 32 |
| without the games developed on | 94 | 0.432 | 1 | 21% | 49% | 5.12e+04 | 3.44e-11 | 42, 32 |
| where `pdcfr+` stops short of the floor | 38 | 0.0697 | 1.49 | 39% | 58% | 248 | 3.44e-11 | 0, 3 |
| at most 400 sequences a player | 67 | 0.198 | 1 | 25% | 37% | 975 | 3.44e-11 | 35, 28 |
| larger | 29 | 1.9 | 2.47 | 17% | 72% | 5.12e+04 | 8.03e-07 | 7, 4 |

**`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` against `pdcfr+`, half B, 1,000 iterations**

| Games | Number | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor (reference, rule) |
|---|---|---|---|---|---|---|---|---|
| half B | 96 | 0.053 | 1 | 33% | 28% | 55.9 | 3.44e-11 | 42, 44 |
| without the games developed on | 94 | 0.0621 | 1 | 32% | 29% | 55.9 | 3.44e-11 | 42, 44 |
| where `pdcfr+` stops short of the floor | 38 | 0.012 | 0.985 | 50% | 45% | 4.93 | 3.44e-11 | 0, 4 |
| at most 400 sequences a player | 67 | 0.041 | 1 | 33% | 19% | 55.9 | 3.44e-11 | 35, 36 |
| larger | 29 | 0.0959 | 1 | 34% | 48% | 36.3 | 2.71e-10 | 7, 8 |

**By the equilibrium's sharpness** (all games with an LP; share at the floor and median log10 NashConv)

| Quarter | Games | `pdcfr+` at the floor | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` at the floor | `pdcfr+` median | `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` median |
|---|---|---|---|---|---|
| flattest quarter | 34 | 21% | 32% | -5.6 | -7.5 |
| third | 34 | 68% | 82% | -15.0 | -15.0 |
| second | 34 | 88% | 97% | -15.0 | -15.0 |
| sharpest quarter | 34 | 94% | 100% | -15.0 | -15.0 |

**Where `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` loses most to `pdcfr+` on half B** (log10 NashConv: rule, reference)

- `signal:seed=43`: -4.6, -7.0
- `signal:seed=29`: -5.0, -6.0
- `duel:seed=49`: -7.4, -8.4
- `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`: -4.1, -4.5
- `leduc:ranks=4`: -4.6, -4.9
