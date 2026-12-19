# Topic 05: is relevant hidden information the source of difficulty?

Written by analysis/t05_hidden.py from experiments/t05_hidden.py's results. Definitions in the module docstring, fixed before the results were looked at.

## P1. Dose-response along information ladders

Each ladder is a chain of levels, each refining the one before for both players (same tree, finer infosets). Level 0 is the original game. Columns: total sequences; sharpness (analysis/sharpness.py); E12's margin (smallest shortfall of an unplayed action at the LP vertex; ties within 1e-11 counted); G at the root (G_min, WHAT = all, both players summed) and at the last decisions (e1; players with one decision a path left out); reach-weighted local EVPI at star_int; share of mixed reached infosets at star_int; degenerate = `cfr`'s last iterate below 1e-12 at 5,000 (E4); NashConv over the range, better of average and last iterate, at 5,000 iterations for `pdcfr+` and R/sparse; the sampled default with /predict (geometric mean over 8 seeds at 1e8 nodes).

### poker: `leduc` (primary)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `leduc` | 674 | 2.7e-05 | 4.1e-06 (60) | 1.05e-01 | 7.55e-02 | 2.44e-02 | 0.57 | no | 5.2e-06 | 5.9e-06 | 3.2e-04 |
| 1 | `…+refine:2:e1:chance` | 3449 | 1.9e-05 | 2.1e-05 (1118) | 4.60e-02 | 1.25e-02 | 1.33e-02 | 0.39 | no | 2.7e-09 | 1.4e-17 | 1.1e-04 |
| 2 | `…+refine:2:0:chance` | 4748 | 1.3e-04 | 1.3e-04 (995) | 2.72e-02 | 1.92e-02 | 9.89e-03 | 0.32 | no | 1.1e-17 | 3.2e-17 | 4.7e-05 |
| 3 | `…+refine:2:0:chance+refine:1:e1:chance` | 7523 | 4.8e-04 | 2.6e-04 (1210) | 7.69e-03 | 4.27e-18 | 2.69e-03 | 0.43 | yes | 0.0e+00 | -2.1e-18 | 3.3e-194 |
| 4 | `…+refine:2:0:chance+refine:1:0:chance` | 8822 | 3.2e-04 | 6.4e-04 (1394) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.63 | yes | 0.0e+00 | 0.0e+00 | 3.8e-302 |

### poker: `leduc:cap=1` (replicate)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `leduc:cap=1` | 242 | 2.6e-05 | 5.3e-06 (11) | 1.17e-01 | 7.05e-02 | 2.30e-02 | 0.61 | no | 1.2e-06 | 5.5e-06 | 1.8e-04 |
| 1 | `…+refine:2:e1:chance` | 1574 | 7.0e-05 | 3.9e-05 (589) | 5.11e-02 | 3.40e-02 | 1.69e-02 | 0.56 | no | 2.8e-08 | 1.5e-07 | 1.2e-04 |
| 2 | `…+refine:2:0:chance` | 1682 | 2.4e-04 | 2.4e-04 (432) | 4.52e-02 | 3.57e-02 | 2.15e-02 | 0.31 | no | 7.9e-18 | 5.2e-17 | 8.1e-05 |
| 3 | `…+refine:2:0:chance+refine:1:e1:chance` | 2348 | 8.9e-04 | 1.2e-03 (533) | 9.52e-03 | 1.59e-17 | 3.65e-03 | 0.28 | yes | -4.0e-18 | -4.0e-18 | 7.1e-302 |
| 4 | `…+refine:2:0:chance+refine:1:0:chance` | 3122 | 6.0e-04 | 1.2e-03 (585) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.42 | yes | 0.0e+00 | 0.0e+00 | 6.7e-231 |

### signal: `signal:seed=12` (primary)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `signal:seed=12` | 310 | 1.5e-03 | 1.5e-03 (51) | 8.18e-02 | 0.00e+00 | 1.97e-02 | 0.38 | no | -3.8e-18 | -4.4e-18 | 6.4e-05 |
| 1 | `…+refine:2:e1:chance` | 3210 | 2.5e-04 | 2.5e-04 (453) | 4.09e-02 | 0.00e+00 | 1.10e-02 | 0.19 | yes | -1.6e-18 | -5.0e-18 | 2.5e-84 |
| 2 | `…+refine:2:0:chance` | 4566 | 9.1e-04 | 1.1e-03 (1304) | 4.09e-02 | 4.09e-02 | 1.44e-02 | 0.30 | yes | -1.5e-17 | -2.5e-17 | 5.8e-265 |
| 3 | `…+refine:2:0:chance+refine:1:e1:chance` | 7466 | 3.8e-04 | 1.1e-03 (1261) | 0.00e+00 | 0.00e+00 | 1.29e-04 | 0.47 | yes | 0.0e+00 | 0.0e+00 | 2.2e-54 |
| 4 | `…+refine:2:0:chance+refine:1:0:chance` | 8822 | 3.8e-04 | 1.1e-03 (1484) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.53 | yes | 0.0e+00 | 0.0e+00 | 8.5e-18 |

### signal: `signal:seed=38` (replicate)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `signal:seed=38` | 310 | 2.1e-03 | 9.3e-03 (42) | 1.85e-02 | 0.00e+00 | 1.15e-02 | 0.47 | no | 3.1e-18 | 3.1e-18 | 1.9e-118 |
| 1 | `…+refine:2:e1:chance` | 810 | 2.3e-03 | 2.3e-03 (100) | 1.85e-02 | 0.00e+00 | 7.74e-03 | 0.43 | yes | 3.1e-18 | 3.1e-18 | 1.0e-53 |
| 2 | `…+refine:2:0:chance` | 1080 | 2.3e-03 | 2.3e-03 (172) | 9.26e-03 | 6.17e-18 | 3.86e-03 | 0.53 | yes | 0.0e+00 | 0.0e+00 | 5.6e-302 |
| 3 | `…+refine:2:0:chance+refine:1:e1:chance` | 1580 | 2.3e-03 | 1.9e-03 (221) | 9.26e-03 | 0.00e+00 | 3.82e-03 | 0.51 | yes | 3.1e-18 | 0.0e+00 | 5.6e-302 |
| 4 | `…+refine:2:0:chance+refine:1:0:chance` | 1850 | 2.3e-03 | 2.3e-03 (274) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.60 | yes | 3.1e-18 | -4.6e-18 | 5.6e-302 |

### dice: `ld-1-2` (primary)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `liars-dice:sides=2:dice=1-2:wild=0:deal=separate` | 317 | 1.2e-01 | 1.2e-01 (55) | 5.00e-01 | 0.00e+00 | 3.26e-01 | 0.43 | no | 0.0e+00 | 6.6e-17 | 2.5e-04 |
| 1 | `liars-dice:sides=2:dice=1-2:wild=0:deal=separate+refine:1:1:c2` | 421 | 6.2e-02 | 6.2e-02 (50) | 5.00e-01 | 0.00e+00 | 3.47e-01 | 0.47 | no | 9.0e-17 | 1.1e-16 | 5.4e-04 |
| 2 | `liars-dice:sides=2:dice=1-2:wild=0:deal=separate+refine:1:0:c2` | 443 | 1.2e-01 | 1.2e-01 (61) | 5.00e-01 | 0.00e+00 | 3.46e-01 | 0.50 | no | 3.1e-17 | 3.5e-17 | 6.0e-04 |
| 3 | `liars-dice:sides=2:dice=1-2:wild=0:deal=separate+refine:1:0:c2.3` | 695 | 1.2e-01 | 1.2e-01 (71) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.23 | yes | 0.0e+00 | 0.0e+00 | 3.3e-158 |
| 4 | `liars-dice:sides=2:dice=1-2:wild=0:deal=separate+refine:1:0:c2.3+refine:2:0:c1` | 881 | 1.2e-01 | 1.2e-01 (117) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.23 | yes | 0.0e+00 | 0.0e+00 | 2.0e-265 |

### dice: `ld-2-1` (replicate)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `liars-dice:sides=2:dice=2-1:wild=0:deal=separate` | 317 | 1.2e-01 | 1.2e-01 (56) | 8.75e-01 | 0.00e+00 | 3.37e-01 | 0.38 | no | 0.0e+00 | 5.6e-17 | 2.9e-04 |
| 1 | `liars-dice:sides=2:dice=2-1:wild=0:deal=separate+refine:2:1:c1` | 381 | 6.2e-02 | 1.2e-01 (51) | 8.75e-01 | 0.00e+00 | 3.31e-01 | 0.39 | no | 5.6e-17 | 1.4e-17 | 2.9e-04 |
| 2 | `liars-dice:sides=2:dice=2-1:wild=0:deal=separate+refine:2:0:c1` | 441 | 1.2e-01 | 1.2e-01 (80) | 5.00e-01 | 0.00e+00 | 3.52e-01 | 0.50 | no | 4.7e-17 | 4.7e-17 | 6.0e-04 |
| 3 | `liars-dice:sides=2:dice=2-1:wild=0:deal=separate+refine:2:0:c1.2` | 689 | 1.2e-01 | 1.2e-01 (161) | 5.00e-01 | 0.00e+00 | 2.12e-01 | 0.52 | yes | 0.0e+00 | 0.0e+00 | 1.3e-265 |
| 4 | `liars-dice:sides=2:dice=2-1:wild=0:deal=separate+refine:2:0:c1.2+refine:1:0:c3` | 878 | 1.2e-01 | 1.2e-01 (155) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.37 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |

### goofspiel: `goofspiel:4:info=winners` (primary)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `goofspiel:4:info=winners` | 926 | 5.6e-02 | 7.1e-02 (34) | 5.00e-01 | 0.00e+00 | 2.93e-02 | 0.50 | no | 5.0e-17 | 8.5e-17 | 4.9e-04 |
| 1 | `…+refine:2:0:past` | 1380 | 2.8e-02 | 2.5e-01 (32) | 5.00e-01 | 0.00e+00 | 1.89e-02 | 0.50 | no | 4.1e-18 | 1.9e-16 | 6.3e-04 |
| 2 | `…+refine:2:0:past+refine:1:0:all` | 1834 | 7.8e-02 | 5.0e-01 (47) | 5.00e-01 | 0.00e+00 | 0.00e+00 | 0.00 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |
| 3 | `…+refine:2:0:past+refine:1:0:all+refine:2:e1:all` | 2122 | 5.6e-02 | 2.5e-01 (68) | 5.00e-01 | 0.00e+00 | 0.00e+00 | 0.22 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |
| 4 | `…+refine:1:0:all+refine:2:0:all` | 2230 | 5.0e-01 | 5.0e-01 (78) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.83 | yes | 5.6e-17 | -5.6e-17 | 3.8e-158 |

### goofspiel: `goofspiel:4:info=winners+drop:0.25:997` (replicate)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `goofspiel:4:info=winners+drop:0.25:997` | 703 | 5.5e-03 | 1.2e-02 (33) | 5.37e-01 | 1.71e-01 | 4.78e-02 | 0.67 | no | 6.4e-13 | 6.8e-17 | 6.0e-04 |
| 1 | `…+refine:2:0:past` | 996 | 1.1e-02 | 2.2e-02 (52) | 5.65e-01 | 1.74e-01 | 5.27e-02 | 0.68 | no | 2.8e-17 | 6.2e-17 | 8.5e-04 |
| 2 | `…+refine:2:0:past+refine:1:0:all` | 1292 | 7.9e-02 | 2.5e-01 (39) | 0.00e+00 | 0.00e+00 | 3.68e-03 | 0.27 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |
| 3 | `…+refine:2:0:past+refine:1:0:all+refine:2:e1:all` | 1420 | 1.0e-01 | 2.5e-01 (51) | 0.00e+00 | 0.00e+00 | 2.23e-03 | 0.18 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |
| 4 | `…+refine:1:0:all+refine:2:0:all` | 1545 | 5.0e-01 | 5.0e-01 (58) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.10 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |

### duel: `duel:seed=57` (primary)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `duel:seed=57:see=0` | 86 | 1.4e-05 | 4.9e-06 (2) | 1.39e-01 | 8.21e-02 | 3.74e-02 | 0.61 | no | 1.9e-06 | 2.0e-06 | 9.0e-05 |
| 1 | `…` | 158 | 1.6e-05 | 1.7e-06 (0) | 1.43e-01 | 8.44e-02 | 3.77e-02 | 0.69 | no | 1.7e-07 | 3.3e-08 | 1.1e-04 |
| 2 | `…+refine:2:0:chance` | 314 | 1.1e-05 | 3.1e-07 (0) | 1.43e-01 | 8.42e-02 | 3.48e-02 | 0.90 | no | 4.2e-06 | 4.1e-06 | 1.9e-04 |
| 3 | `…+refine:2:0:chance+refine:1:0:chance` | 470 | 1.8e-05 | – (0) | 3.82e-02 | 1.93e-02 | 9.64e-03 | 1.00 | no | 1.1e-16 | 4.6e-16 | 1.6e-04 |
| 4 | `…+refine:1:0:chance+refine:2:0:all` | 704 | 1.7e-04 | 1.7e-04 (145) | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.00 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |

### duel: `duel:seed=4` (replicate)

| Level | Game | Seqs | Sharpness | Margin (ties) | G root | G last decisions | EVPI | Mixed share | Degenerate | `pdcfr+` | R/sparse | Sampled |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | `duel:seed=4:see=0` | 58 | 5.4e-05 | – (4) | 1.52e-02 | 7.60e-03 | 3.88e-03 | 1.00 | no | 4.9e-07 | 3.0e-07 | 1.0e-05 |
| 1 | `…` | 106 | 2.0e-05 | – (0) | 1.52e-02 | 7.60e-03 | 3.80e-03 | 1.00 | no | 3.1e-12 | 1.2e-16 | 1.2e-05 |
| 2 | `…+refine:2:0:chance` | 158 | 3.2e-05 | 8.2e-06 (0) | 1.78e-02 | 8.92e-03 | 4.45e-03 | 0.99 | no | 3.9e-17 | 2.3e-17 | 1.7e-05 |
| 3 | `…+refine:2:0:chance+refine:1:0:chance` | 210 | 3.5e-05 | – (0) | 1.52e-02 | 7.58e-03 | 3.79e-03 | 1.00 | no | 1.8e-16 | 1.8e-16 | 1.3e-05 |
| 4 | `…+refine:1:0:chance+refine:2:0:all` | 314 | 5.9e-04 | 2.0e-04 (58) | -3.47e-18 | -3.47e-18 | 0.00e+00 | 0.03 | yes | 0.0e+00 | 0.0e+00 | 5.0e-301 |

### Verdicts per ladder

Monotone: at most one wrong-way step beyond 0.3 decades and a net change of at least 1 decade the right way (strict: no wrong-way step). NashConv at or below 1e-13 of the range counts as solved (values clamped there); 'floor' = already solved at level 0, so NashConv cannot fall (untestable). Net change in decades in brackets; Spearman of level against the outcome after it. 'Without the end' drops the last (perfect-information) level.

| Family | Instance | Sharpness | `pdcfr+` | R/sparse | Sampled | Sharpness, without the end | `pdcfr+`, without the end | G falls | Margin rises |
|---|---|---|---|---|---|---|---|---|---|
| poker | `leduc` (primary) | strict (+1.1; ρ +0.80) | strict (+7.7; ρ -0.89) | strict (+7.8; ρ -0.71) | strict (+9.5; ρ -0.97) | strict (+1.2) | strict (+7.7) | strict (+11.0; ρ -1.00) | strict (+2.2; ρ +1.00) |
| poker | `leduc:cap=1` | strict (+1.4; ρ +0.90) | strict (+7.1; ρ -0.89) | strict (+7.7; ρ -0.89) | strict (+9.3; ρ -0.97) | strict (+1.5) | strict (+7.1) | strict (+11.1; ρ -1.00) | strict (+2.4; ρ +0.97) |
| signal | `signal:seed=12` (primary) | no (-0.6; ρ -0.30) | floor (+0.0; ρ –) | floor (+0.0; ρ –) | strict (+8.8; ρ -0.71) | no (-0.6) | floor (+0.0) | strict (+10.9; ρ -0.87) | no (-0.1; ρ -0.22) |
| signal | `signal:seed=38` | no (+0.1; ρ +0.56) | floor (+0.0; ρ –) | floor (+0.0; ρ –) | floor (+0.0; ρ –) | no (+0.1) | floor (+0.0) | strict (+10.3; ρ -0.97) | no (-0.6; ρ -0.67) |
| dice | `ld-1-2` (primary) | no (-0.0; ρ -0.26) | floor (+0.0; ρ –) | floor (+0.0; ρ –) | yes (+9.4; ρ -0.56) | no (-0.0) | floor (+0.0) | strict (+11.7; ρ -0.87) | no (+0.0; ρ +0.35) |
| dice | `ld-2-1` | no (+0.0; ρ +0.37) | floor (+0.0; ρ –) | floor (+0.0; ρ –) | yes (+9.5; ρ -0.56) | no (+0.0) | floor (+0.0) | strict (+11.9; ρ -0.95) | no (+0.0; ρ –) |
| goofspiel | `goofspiel:4:info=winners` (primary) | no (+1.0; ρ +0.80) | floor (+0.0; ρ –) | floor (+0.0; ρ –) | strict (+9.7; ρ -0.78) | no (+0.0) | floor (+0.0) | strict (+11.7; ρ -0.89) | no (+0.8; ρ +0.62) |
| goofspiel | `goofspiel:4:info=winners+drop:0.25:997` | strict (+2.0; ρ +1.00) | no (+0.8; ρ -0.71) | floor (+0.0; ρ –) | strict (+9.8; ρ -0.78) | strict (+1.3) | no (+0.8) | strict (+11.7; ρ -0.78) | strict (+1.6; ρ +0.97) |
| duel | `duel:seed=57` (primary) | strict (+1.1; ρ +0.70) | yes (+7.3; ρ -0.67) | yes (+7.3; ρ -0.67) | strict (+9.0; ρ -0.10) | no (+0.1) | yes (+7.3) | strict (+11.1; ρ -0.60) | no (+1.5; ρ +0.20) |
| duel | `duel:seed=4` | yes (+1.0; ρ +0.40) | strict (+6.7; ρ -0.89) | strict (+6.5; ρ -0.71) | strict (+8.0; ρ -0.10) | no (-0.2) | strict (+6.7) | strict (+10.2; ρ -0.70) | missing (+nan; ρ –) |

**Primary instances monotone in both sharpness and `pdcfr+`: 2 of 5 families** (poker, duel). Replicates: 2 of 5 (poker, duel).

- sharpness, primary instances: no 3, strict 2
- `pdcfr+`, primary instances: floor 3, strict 1, yes 1
- R/sparse, primary instances: floor 3, strict 1, yes 1
- sampled, primary instances: strict 4, yes 1

**Where each ladder turns degenerate** (first level with a pure equilibrium by E4's test; the last level is perfect information):

- `leduc`: level 3 of 4
- `leduc:cap=1`: level 3 of 4
- `signal:seed=12`: level 1 of 4
- `signal:seed=38`: level 1 of 4
- `ld-1-2`: level 3 of 4
- `ld-2-1`: level 3 of 4
- `goofspiel:4:info=winners`: level 2 of 4
- `goofspiel:4:info=winners+drop:0.25:997`: level 2 of 4
- `duel:seed=57`: level 4 of 4
- `duel:seed=4`: level 4 of 4

**Along the mixed levels only** (levels before the first degenerate one; log10 change from level 0 to the last mixed level, and the number of wrong-way steps beyond 0.3 decades):

| Instance | Mixed levels | Sharpness | `pdcfr+` | Sampled | G root |
|---|---|---|---|---|---|
| `leduc` | 3 | +0.68 (0) | -7.72 (0) | -0.83 (0) | -0.58 (0) |
| `leduc:cap=1` | 3 | +0.97 (0) | -7.07 (0) | -0.36 (0) | -0.41 (0) |
| `signal:seed=12` | 1 | – | – | – | – |
| `signal:seed=38` | 1 | – | – | – | – |
| `ld-1-2` | 3 | +0.00 (1) | +0.00 (0) | +0.37 (1) | +0.00 (0) |
| `ld-2-1` | 3 | +0.00 (1) | +0.00 (0) | +0.31 (1) | -0.24 (0) |
| `goofspiel:4:info=winners` | 2 | -0.30 (1) | +0.00 (0) | +0.10 (0) | -0.00 (0) |
| `goofspiel:4:info=winners+drop:0.25:997` | 2 | +0.30 (0) | -0.81 (0) | +0.16 (0) | +0.02 (0) |
| `duel:seed=57` | 4 | +0.09 (0) | -7.29 (1) | +0.26 (0) | -0.56 (0) |
| `duel:seed=4` | 4 | -0.18 (1) | -6.69 (0) | +0.11 (0) | -0.00 (0) |

Pooled over all levels: Spearman of log sharpness with the sampled default's log NashConv is +0.53 on the 26 mixed levels and – on the 24 degenerate ones. Median sharpness: mixed levels 1.8e-04, degenerate levels 2.3e-03.

## P2. Relevant hidden information against sharpness, across the 136

Per game: the reach-weighted mean local EVPI at the interior equilibrium (P2's measure), at the LP vertex, and topic 04's G_min at the root (WHAT = all, both players summed), all over the range. Spearman with log sharpness, and partial Spearman given log total sequences (size). Also against E9's `pdcfr+` NashConv at 5,000 (lower is better, so a predictor of difficulty correlates negatively with sharpness and positively with NashConv).

| Measure | Set | Games | ρ with log sharpness | Partial (size) | ρ with `pdcfr+` | Partial (size) | ρ with size |
|---|---|---|---|---|---|---|---|
| EVPI, reach-weighted, star_int (P2) | all 136 | 136 | +0.49 | +0.42 | -0.16 | -0.06 | -0.29 |
| EVPI, reach-weighted, star_int (P2) | half A | 69 | +0.45 | +0.35 | -0.06 | +0.12 | -0.29 |
| EVPI, reach-weighted, star_int (P2) | half B | 67 | +0.53 | +0.47 | -0.24 | -0.21 | -0.29 |
| EVPI, reach-weighted, vertex | all 136 | 136 | +0.51 | +0.44 | -0.16 | -0.07 | -0.28 |
| EVPI, reach-weighted, vertex | half A | 69 | +0.44 | +0.35 | -0.03 | +0.14 | -0.28 |
| EVPI, reach-weighted, vertex | half B | 67 | +0.58 | +0.53 | -0.27 | -0.24 | -0.28 |
| G_min at the root, both players | all 136 | 136 | +0.36 | +0.43 | +0.05 | +0.05 | +0.00 |
| G_min at the root, both players | half A | 69 | +0.24 | +0.35 | +0.22 | +0.25 | +0.01 |
| G_min at the root, both players | half B | 67 | +0.47 | +0.51 | -0.10 | -0.10 | -0.01 |
| G_min at the root, `chance` only | all 136 | 136 | -0.20 | +0.06 | +0.08 | -0.08 | +0.42 |
| G_min at the root, `chance` only | half A | 69 | -0.28 | +0.04 | +0.22 | -0.01 | +0.43 |
| G_min at the root, `chance` only | half B | 67 | -0.11 | +0.10 | -0.08 | -0.15 | +0.42 |
| G_min at the root, `past` only | all 136 | 136 | -0.17 | +0.11 | +0.08 | -0.09 | +0.44 |
| G_min at the root, `past` only | half A | 69 | -0.23 | +0.15 | +0.22 | -0.03 | +0.47 |
| G_min at the root, `past` only | half B | 67 | -0.11 | +0.10 | -0.08 | -0.16 | +0.42 |

**By family** (EVPI at star_int against log sharpness; partial given size):

| Family | Games | ρ | Partial |
|---|---|---|---|
| classic | 10 | +0.67 | +0.50 |
| dice | 2 | – | – |
| duel | 29 | +0.12 | +0.10 |
| matrix | 19 | +0.01 | -0.00 |
| signal | 44 | +0.41 | -0.40 |
| transformed | 32 | +0.24 | +0.18 |

**Within families** (percentiles inside each family with ≥ 5 games, pooled; family composition removed):

- all (134 games): EVPI with log sharpness +0.27, partial given size +0.13; with `pdcfr+` -0.07; G_min at the root with log sharpness +0.10
- half B (66 games): EVPI with log sharpness +0.24, partial given size +0.12; with `pdcfr+` -0.07; G_min at the root with log sharpness +0.15

| Family | Games | Median EVPI | Median log10 sharpness | Median log10 `pdcfr+` NashConv |
|---|---|---|---|---|
| classic | 10 | 5.36e-02 | -2.83 | -15.4 |
| dice | 2 | 3.32e-01 | -0.75 | -15.7 |
| duel | 29 | 1.23e-02 | -4.05 | -10.4 |
| matrix | 19 | 8.32e-02 | -1.86 | -14.6 |
| signal | 44 | 4.03e-02 | -3.15 | -13.5 |
| transformed | 32 | 2.20e-02 | -3.43 | -14.9 |

**Beyond sharpness:** partial Spearman of EVPI (star_int) with `pdcfr+`'s NashConv given log sharpness and size (ranks regressed on both):

- all 136: +0.27 (136 games)
- half B: +0.15 (67 games)

**The near-tie margin** (E12's: smallest shortfall above 1e-11 of an unplayed action at the LP vertex, over the range; 8 games have none and are left out):

| Measure | Set | Games | ρ with log margin | Partial (size) | Margin with log sharpness |
|---|---|---|---|---|---|
| EVPI, star_int | all 136 | 128 | +0.39 | +0.25 | +0.90 |
| EVPI, star_int | half B | 63 | +0.43 | +0.30 | +0.88 |
| G_min at the root | all 136 | 128 | +0.26 | +0.31 | +0.90 |
| G_min at the root | half B | 63 | +0.39 | +0.44 | +0.88 |

## P3. Is flatness where the information matters?

Topic 02's infosets at star_int with two or more actions: 7498; 900 have only free directions (no punishability), 718 have no local EVPI (the opponent never reaches them). Per game: the least punishable 10% (rounded up) against all, by median local EVPI (topic 04, star_int). 'Higher' needs the low group's median above the overall median by more than 1e-12; ties counted apart. ρ: Spearman of punishability with EVPI within the game (negative = flatter infosets have more relevance).

| Infosets | Set | Games | Higher | Equal | Lower | Median ρ (games with ≥ 10) | Median share with EVPI = 0 |
|---|---|---|---|---|---|---|---|
| defined | all | 136 | 60% (82) | 10% | 30% | -0.19 | 0.38 |
| defined | ≥ 10 infosets | 94 | 66% (62) | 12% | 22% | -0.19 | 0.36 |
| defined | half B | 67 | 60% (40) | 10% | 30% | -0.24 | 0.36 |
| free as flattest | all | 136 | 53% (72) | 15% | 32% | -0.12 | 0.40 |
| free as flattest | ≥ 10 infosets | 95 | 55% (52) | 20% | 25% | -0.12 | 0.36 |
| free as flattest | half B | 67 | 51% (34) | 15% | 34% | -0.13 | 0.37 |

| Quarter of sharpness (defined) | Games | Higher | Equal | Median ρ |
|---|---|---|---|---|
| flattest | 34 | 47% | 6% | -0.10 |
| second | 34 | 50% | 18% | -0.12 |
| third | 34 | 82% | 9% | -0.32 |
| sharpest | 34 | 62% | 6% | -0.31 |

Pooled within-game percentiles (punishability against EVPI): Spearman -0.12 over 6598 infosets.

## P4. Simultaneity against private state

Games with private state and simultaneous moves: the 136's duels and Goofspiels with info=winners, plus goofspiel:4:info=winners. Revealed: GAME+refine:1:0:all+refine:2:0:past (all private state to both players, simultaneity kept; see experiments/t05_hidden.py). Every decision in these games is simultaneous, so all of their mixing is at simultaneous decisions. Games where the revealed partition equals the original have no private state and are left out of the summary.

Partition checks (revealed against info=bids / see=1 with types shown): 25 of 25 identical.

| Game | Infosets (orig → revealed) | Mixed infosets at star_int (orig → revealed) | Degenerate (orig, revealed) | Sharpness (orig → revealed) | Ratio | `pdcfr+` (orig → revealed) |
|---|---|---|---|---|---|---|
| `duel:seed=12` | 2 → 2 | 2 of 2 → 2 of 2 | no, no | 5.8e-02 → 5.8e-02 | 1.00 | 3.5e-17 → 3.5e-17 |
| `duel:seed=11` | 4 → 8 | 4 of 4 → 8 of 8 | no, no | 7.6e-04 → 8.2e-03 | 10.76 | 1.8e-05 → 4.6e-17 |
| `duel:seed=14` | 2 → 2 | 2 of 2 → 2 of 2 | no, no | 4.2e-02 → 4.2e-02 | 1.00 | 5.2e-18 → 5.2e-18 |
| `duel:seed=16` | 4 → 8 | 2 of 4 → 8 of 8 | no, no | 6.2e-03 → 1.8e-02 | 2.97 | 2.8e-17 → 9.0e-17 |
| `duel:seed=19` | 2 → 2 | 2 of 2 → 2 of 2 | no, no | 7.1e-03 → 7.1e-03 | 1.00 | 1.0e-17 → 1.0e-17 |
| `duel:seed=2` | 4 → 8 | 2 of 4 → 8 of 8 | no, no | 5.2e-04 → 4.4e-03 | 8.39 | 4.2e-17 → 8.3e-17 |
| `duel:seed=24` | 4 → 8 | 4 of 4 → 8 of 8 | no, no | 6.9e-05 → 2.3e-03 | 33.35 | 2.5e-06 → 1.7e-17 |
| `duel:seed=22` | 26 → 26 | 26 of 26 → 26 of 26 | no, no | 8.0e-05 → 8.0e-05 | 1.00 | 4.9e-16 → 4.9e-16 |
| `duel:seed=34` | 2 → 2 | 2 of 2 → 2 of 2 | no, no | 1.3e-02 → 1.3e-02 | 1.00 | 0.0e+00 → 0.0e+00 |
| `duel:seed=35` | 6 → 18 | 6 of 6 → 18 of 18 | no, no | 8.2e-05 → 1.1e-04 | 1.38 | 8.2e-08 → 1.6e-17 |
| `duel:seed=31` | 20 → 56 | 14 of 14 → 26 of 26 | no, no | 4.5e-04 → 4.4e-04 | 0.98 | 5.4e-12 → 8.3e-17 |
| `duel:seed=383+depth:5` | 4 → 8 | 4 of 4 → 8 of 8 | no, no | 4.2e-04 → 4.5e-03 | 10.56 | 2.6e-07 → 0.0e+00 |
| `duel:seed=10` | 70 → 250 | 70 of 70 → 250 of 250 | no, no | 1.2e-04 → 5.3e-05 | 0.43 | 5.6e-06 → 8.3e-17 |
| `duel:seed=41` | 2 → 2 | 2 of 2 → 2 of 2 | no, no | 1.0e-02 → 1.0e-02 | 1.00 | 0.0e+00 → 0.0e+00 |
| `duel:seed=42` | 6 → 18 | 4 of 6 → 18 of 18 | no, no | 4.1e-05 → 4.8e-05 | 1.18 | -3.5e-17 → 3.4e-07 |
| `duel:seed=44` | 4 → 8 | 2 of 4 → 8 of 8 | no, no | 2.9e-04 → 2.5e-04 | 0.87 | 8.3e-17 → 8.3e-17 |
| `duel:seed=4` | 52 → 104 | 52 of 52 → 104 of 104 | no, no | 2.0e-05 → 3.5e-05 | 1.74 | 3.1e-12 → 1.8e-16 |
| `duel:seed=53` | 6 → 18 | 6 of 6 → 18 of 18 | no, no | 8.9e-05 → 4.5e-04 | 5.05 | 8.9e-08 → 4.2e-17 |
| `duel:seed=56` | 6 → 18 | 6 of 6 → 18 of 18 | no, no | 1.8e-05 → 1.8e-04 | 10.01 | 1.6e-05 → 2.1e-17 |
| `duel:seed=57` | 78 → 234 | 44 of 64 → 234 of 234 | no, no | 1.6e-05 → 1.8e-05 | 1.11 | 1.7e-07 → 1.1e-16 |
| `duel:seed=62` | 20 → 56 | 14 of 14 → 26 of 26 | no, no | 1.1e-03 → 9.5e-04 | 0.90 | 1.3e-12 → 5.6e-17 |
| `duel:seed=63` | 6 → 18 | 5 of 6 → 18 of 18 | no, no | 4.8e-05 → 1.9e-03 | 39.48 | 1.0e-17 → 3.1e-17 |
| `duel:seed=64` | 6 → 18 | 6 of 6 → 18 of 18 | no, no | 1.3e-05 → 8.7e-05 | 6.88 | 2.7e-08 → -1.0e-17 |
| `duel:seed=38` | 112 → 224 | 52 of 52 → 104 of 104 | no, no | 5.8e-05 → 1.7e-04 | 3.00 | 3.4e-07 → 7.5e-17 |
| `duel:seed=67` | 2 → 2 | 2 of 2 → 2 of 2 | no, no | 5.2e-03 → 5.2e-03 | 1.00 | 1.4e-17 → 1.4e-17 |
| `duel:seed=55` | 146 → 1190 | 70 of 70 → 250 of 250 | no, no | 4.2e-05 → 3.4e-05 | 0.80 | 5.8e-06 → 1.3e-16 |
| `duel:seed=70` | 26 → 26 | 26 of 26 → 26 of 26 | no, no | 2.0e-04 → 2.0e-04 | 1.00 | 6.9e-17 → 6.9e-17 |
| `duel:seed=9` | 6 → 18 | 6 of 6 → 18 of 18 | no, no | 3.5e-05 → 7.6e-05 | 2.15 | 4.4e-07 → 1.7e-16 |
| `duel:seed=903+drop:0.5:854` | 2 → 2 | 2 of 2 → 2 of 2 | no, no | 1.4e-02 → 1.4e-02 | 1.00 | 6.9e-18 → 6.9e-18 |
| `duel:seed=65` | 164 → 1352 | 78 of 78 → 291 of 294 | no, no | 7.0e-05 → 3.1e-05 | 0.44 | 2.9e-06 → 3.1e-16 |
| `goofspiel:4:info=winners+drop:0.25:997` | 566 → 1044 | 28 of 42 → 3 of 11 | no, yes | 5.5e-03 → 7.9e-02 | 14.41 | 6.4e-13 → 0.0e+00 |
| `goofspiel:4:info=winners+drop:0.5:821` | 427 → 720 | 5 of 10 → 5 of 10 | no, no | 1.5e-01 → 1.5e-01 | 1.03 | 8.6e-18 → 2.7e-12 |
| `duel:seed=69` | 314 → 314 | 314 of 314 → 314 of 314 | no, no | 1.8e-05 → 1.8e-05 | 1.00 | 1.2e-16 → 1.2e-16 |
| `goofspiel:4:info=winners` | 738 → 1474 | 14 of 28 → 0 of 6 | no, yes | 5.6e-02 → 7.8e-02 | 1.41 | 5.0e-17 → 0.0e+00 |

**Of 24 mixed games with private state:** 22 stay mixed after the reveal; sharpness ratio median 1.95 (10–90%: 0.82–13.31); within 3× in 14; both (P4's condition) in 13 (54%). No private state: 10 games.

**`pdcfr+` at 5,000:** 17 of the 24 are short of 1e-13 in the original; after the reveal 17 of those reach it (median log10 change -9.4). Among those 17, the sharpness ratio is within 3× in 9. Sharper after the reveal (ratio > 1.1): 17; flatter (< 0.9): 5.

## P5. refine against reveal:P under outcome sampling

E3's sampled setting: plain MCCFR (`cfr`, batch 1) and `dcfr:2:0.5:1` (batch 1,000), os:0.6/predict, 1e8 nodes, seeds 1–8; NashConv of the average over the range (E3's score), geometric mean over seeds, with a 95% bootstrap interval for plain MCCFR's ratio to the base game (paired by seed). 'G left' is the remaining clairvoyant gain at the root (both players, G_min) over the base game's: 1 − P for reveal:P, measured for refine. 'Infosets' is the tree's count (`lab info`).

### `leduc`

| Game | Kind | Infosets | G left | Plain MCCFR | × base (95%) | `dcfr:2:0.5:1` | dcfr / plain | E3's plain MCCFR | E3's ratio |
|---|---|---|---|---|---|---|---|---|---|
| `leduc` | base | 288 | 1.00 | 4.86e-04 | 1.00 (1.00–1.00) | 3.54e-04 | 0.73 | 5.04e-04 | 0.67 |
| `…+reveal:0.1` | reveal | 4068 | 0.90 | 1.14e-03 | 2.35 (2.14–2.64) | 4.21e-04 | 0.37 | 1.13e-03 | 0.37 |
| `…+reveal:0.3` | reveal | 4068 | 0.70 | 1.07e-03 | 2.20 (1.93–2.51) | 3.34e-04 | 0.31 | 1.04e-03 | 0.32 |
| `…+reveal:0.5` | reveal | 4068 | 0.50 | 9.50e-04 | 1.95 (1.74–2.20) | 2.76e-04 | 0.29 | 9.62e-04 | 0.29 |
| `…+reveal:0.7` | reveal | 4068 | 0.30 | 8.75e-04 | 1.80 (1.65–1.97) | 2.22e-04 | 0.25 | 8.69e-04 | 0.26 |
| `…+reveal:0.9` | reveal | 4068 | 0.10 | 7.43e-04 | 1.53 (1.35–1.73) | 1.29e-04 | 0.17 | 7.35e-04 | 0.18 |
| `…+reveal:1` | reveal | 4068 | 0.00 | 4.84e-04 | 1.00 (0.92–1.09) | 2.62e-06 | 0.01 | – | – |
| `…+refine:2:e1:chance` | refine | 1398 | 0.44 | 3.02e-04 | 0.62 (0.54–0.73) | 1.44e-04 | 0.48 | – | – |
| `…+refine:2:0:chance` | refine | 2034 | 0.26 | 2.71e-04 | 0.56 (0.48–0.65) | 6.43e-05 | 0.24 | – | – |
| `…+refine:2:0:chance+refine:1:e1:chance` | refine | 3144 | 0.07 | 2.58e-04 | 0.53 (0.47–0.63) | 9.85e-07 | 0.00 | – | – |
| `…+refine:2:0:chance+refine:1:0:chance` | refine | 3780 | 0.00 | 4.51e-04 | 0.93 (0.87–1.00) | 1.90e-06 | 0.00 | – | – |

### `leduc:cap=1`

| Game | Kind | Infosets | G left | Plain MCCFR | × base (95%) | `dcfr:2:0.5:1` | dcfr / plain | E3's plain MCCFR | E3's ratio |
|---|---|---|---|---|---|---|---|---|---|
| `leduc:cap=1` | base | 120 | 1.00 | 3.45e-04 | 1.00 (1.00–1.00) | 2.65e-04 | 0.77 | – | – |
| `…+refine:2:e1:chance` | refine | 786 | 0.44 | 1.75e-04 | 0.51 (0.43–0.59) | 1.18e-04 | 0.67 | – | – |
| `…+refine:2:0:chance` | refine | 840 | 0.39 | 1.59e-04 | 0.46 (0.41–0.52) | 1.59e-04 | 1.00 | – | – |
| `…+refine:2:0:chance+refine:1:e1:chance` | refine | 1173 | 0.08 | 6.14e-05 | 0.18 (0.15–0.21) | 4.83e-08 | 0.00 | – | – |
| `…+refine:2:0:chance+refine:1:0:chance` | refine | 1560 | 0.00 | 9.57e-05 | 0.28 (0.25–0.30) | 9.58e-08 | 0.00 | – | – |
| `…+reveal:0.1` | reveal | 1680 | 0.90 | 4.67e-04 | 1.35 (1.13–1.59) | 2.68e-04 | 0.57 | – | – |
| `…+reveal:0.5` | reveal | 1680 | 0.50 | 4.27e-04 | 1.24 (1.08–1.40) | 1.92e-04 | 0.45 | – | – |
| `…+reveal:0.9` | reveal | 1680 | 0.10 | 2.40e-04 | 0.69 (0.61–0.82) | 1.08e-04 | 0.45 | – | – |

G_min at the root, both players: Leduc 0.1047, leduc+reveal:0.5 0.0523 (ratio 0.5000; `gcheck`).

**Sample allocation in reveal:P** (Leduc, plain MCCFR): the reveal games' NashConv predicted from the hidden branch (Leduc) at (1 − P) × 1e8 nodes and the revealed branch (leduc+reveal:1) at P × 1e8 nodes, weighted (1 − P) and P, against the measured value.

| P | Predicted | Measured | Measured / predicted | Revealed branch's share of the predicted NashConv |
|---|---|---|---|---|
| 0.1 | 1.01e-03 | 1.14e-03 | 1.13 | 54% |
| 0.3 | 9.32e-04 | 1.07e-03 | 1.15 | 54% |
| 0.5 | 8.85e-04 | 9.50e-04 | 1.07 | 56% |
| 0.7 | 8.00e-04 | 8.75e-04 | 1.09 | 61% |
| 0.9 | 7.03e-04 | 7.43e-04 | 1.06 | 69% |
