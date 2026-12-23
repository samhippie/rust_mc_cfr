# Topic 27: sampling noise as a design tool

## P1: the probe against the exact ratio at the strategy it holds

| Game | Exact noise ratio at CFR-100's current strategy | at the held strategy | Probe, 10^7 samples | Probe over exact (8 seeds) | without the first 10^6 | Probe over exact without a baseline | Exact variance in histories expected under 10 times | under once |
|---|---|---|---|---|---|---|---|---|
| `leduc:ranks=6` | 2,843 | 1,057 | 1,238 | **1.17** (1.12 to 1.22) | 1.05 | 0.17 | 0% | 0% |
| `leduc:ranks=8` | 4,320 | 1,578 | 2,225 | **1.40** (1.26 to 1.52) | 1.20 | 0.22 | 4% | 0% |
| `liars-dice:sides=4:dice=1-1:wild=1` | 677 | 314 | 321 | **1.02** (1.01 to 1.07) | 1.01 | 0.27 | 0% | 0% |
| `liars-dice:sides=5:dice=1-1:wild=1` | 1,400 | 1,347 | 1,686 | **1.27** (1.21 to 1.42) | 1.22 | 0.37 | 12% | 2% |
| `liars-dice:sides=6:dice=1-1:wild=1` | 3,429 | 5,846 | 12,808 | **2.08** (1.82 to 2.32) | 1.99 | 0.61 | 43% | 19% |
| `goofspiel:4:order=random:info=bids:payoff=points` | 479 | 387 | 391 | **1.01** (1.01 to 1.02) | 1.00 | 0.12 | 0% | 0% |

Windows ten times longer, probe over exact (median of 8 seeds):

| Game | 10^7 | 3x10^7 | 10^8 | only from 3x10^7 to 10^8 |
|---|---|---|---|---|
| `liars-dice:sides=6:dice=1-1:wild=1` | 2.08 | 1.74 | 1.47 | 1.37 |
| `leduc:ranks=8` | 1.40 | 1.14 | 1.04 | 1.00 |

## P2: the best exploration rates

Gain: variance times nodes per traversal at 0.6 over the same at the best rates.

The 192 mixed games:

| Variance | Median gain | 10 to 90% | Games at 1.5 or more | Rates of 0.1 or more | Best single rate | Its share of the gain (P2b), games | Any distribution |
|---|---|---|---|---|---|---|---|
| **own reach squared, perfect baseline** | 1.18 | 1.00 to 1.65 | 14% | 1.16 | 1.17 (rate 0.01) | 95% of 144 | 1.24 |
| own reach squared, no baseline | 1.24 | 1.09 to 1.55 | 15% | 1.24 | 1.05 (rate 0.81) | 36% of 187 | 1.35 |
| unweighted, perfect baseline | 1.18 | 1.00 to 1.48 | 9% | 1.17 | 1.05 (rate 0.78) | 40% of 143 | 1.34 |
| unweighted, no baseline | 1.33 | 1.12 to 1.68 | 21% | 1.33 | 1.19 (rate 0.95) | 81% of 190 | 1.50 |
| own reach squared, perfect baseline, at CFR's current strategy | 1.18 | 1.00 to 1.61 | 13% | 1.17 | 1.09 (rate 0.12) | 66% of 143 | 1.25 |

Half B:

| Variance | Median gain | 10 to 90% | Games at 1.5 or more | Rates of 0.1 or more | Best single rate | Its share of the gain (P2b), games | Any distribution |
|---|---|---|---|---|---|---|---|
| **own reach squared, perfect baseline** | 1.18 | 1.00 to 1.64 | 15% | 1.17 | 1.18 (rate 0.01) | 96% of 72 | 1.26 |
| own reach squared, no baseline | 1.23 | 1.09 to 1.55 | 19% | 1.22 | 1.05 (rate 0.80) | 36% of 95 | 1.29 |
| unweighted, perfect baseline | 1.17 | 1.00 to 1.48 | 9% | 1.17 | 1.05 (rate 0.82) | 40% of 71 | 1.31 |
| unweighted, no baseline | 1.31 | 1.12 to 1.71 | 21% | 1.31 | 1.19 (rate 0.94) | 82% of 96 | 1.46 |
| own reach squared, perfect baseline, at CFR's current strategy | 1.19 | 1.00 to 1.63 | 14% | 1.18 | 1.10 (rate 0.10) | 66% of 72 | 1.25 |

All 276:

| Variance | Median gain | 10 to 90% | Games at 1.5 or more | Rates of 0.1 or more | Best single rate | Its share of the gain (P2b), games | Any distribution |
|---|---|---|---|---|---|---|---|
| **own reach squared, perfect baseline** | 1.21 | 1.00 to 2.00 | 18% | 1.19 | 1.19 (rate 0.01) | 97% of 207 | 1.26 |
| own reach squared, no baseline | 1.23 | 1.06 to 1.55 | 14% | 1.23 | 1.07 (rate 0.82) | 41% of 264 | 1.30 |
| unweighted, perfect baseline | 1.16 | 1.00 to 1.45 | 7% | 1.14 | 1.05 (rate 0.79) | 49% of 205 | 1.28 |
| unweighted, no baseline | 1.32 | 1.10 to 1.64 | 21% | 1.32 | 1.19 (rate 0.95) | 89% of 274 | 1.49 |
| own reach squared, perfect baseline, at CFR's current strategy | 1.20 | 1.00 to 1.99 | 18% | 1.18 | 1.10 (rate 0.05) | 80% of 206 | 1.27 |

The average's best rates used at CFR's current strategy (192 games): median gain 1.00, quarter of the games under 0.44, worse than 0.6 on 46%.

Largest difference between the three starts, in logs: 1e-05. Largest relative gap to topic 08's totals at 0.6: 5e-14.

## P4: evenly spread chance draws

The paper's games and budgets, 200 seeds (exploitability; the paper has 27.6% and 24.6%):

| Game | Draws | Exploitability, `es` | with even draws | Lower by (90%) |
|---|---|---|---|---|
| `kuhn:3` | `es+even` | 0.00313 | 0.00193 | **38.2%** (34.4% to 41.9%) |
| `kuhn:3` | `es+even:each` | 0.00313 | 0.00202 | **35.5%** (31.6% to 39.2%) |
| `leduc:ranks=3` | `es+even` | 0.07590 | 0.05607 | **26.1%** (24.8% to 27.5%) |
| `leduc:ranks=3` | `es+even:each` | 0.07590 | 0.03872 | **49.0%** (48.0% to 49.9%) |

The paper's liar's dice (1x6), 32 seeds, NashConv (geometric mean):

| Nodes | `es` | `es+even` over `es` | `es+even:each` over `es` |
|---|---|---|---|
| 150,000 | 0.996 | 0.96 | 0.97 |
| 1,000,000 | 0.382 | 0.92 | 0.90 |
| 10,000,000 | 0.088 | 0.84 | 0.84 |

### Half B: 80 games, `cfr`, 10^7 nodes

| Draws | Gain over `es`, geometric mean (90%) | Median | Games worse than `es` | Worst ratio | Spearman of the gain with chance's share | unweighted share | share at the current strategy | visits per chance node | nodes |
|---|---|---|---|---|---|---|---|---|---|
| `es+even` | 1.49 (1.38 to 1.59) | 1.47 | 4 | 3.46 | -0.18 | +0.04 | -0.09 | +0.66 | -0.49 |
| `es+even:each` | 2.31 (2.17 to 2.47) | 2.26 | 0 | 0.93 | +0.77 | +0.76 | +0.78 | -0.15 | -0.13 |

| Draws | Prediction of the ratio | Within 1.2x (P4b) | Median measured over predicted | Mean error, logs |
|---|---|---|---|---|
| `es+even` | with CFR's floor | 15% | 1.46 | 0.84 |
| `es+even` | bare | 15% | 1.46 | 0.84 |
| `es+even` | one number for all (0.68) | 54% | 1.00 | 0.26 |
| `es+even:each` | with CFR's floor | 46% | 0.99 | 0.43 |
| `es+even:each` | bare | 46% | 0.99 | 0.43 |
| `es+even:each` | one number for all (0.44) | 44% | 1.00 | 0.28 |

| Family | Games | Chance's share | Visits per chance node | Predicted ratio | `es+even` | `es+even:each` |
|---|---|---|---|---|---|---|
| dice | 2 | 0.48 | 572,497 | 0.72 | 0.81 | 0.81 |
| duel | 21 | 0.99 | 8,838 | 0.11 | 0.73 | 0.28 |
| goofspiel | 6 | 0.59 | 110 | 0.64 | 0.97 | 0.75 |
| poker | 18 | 0.70 | 1,332,293 | 0.55 | 0.57 | 0.48 |
| signal | 33 | 0.74 | 11,841 | 0.51 | 0.67 | 0.48 |

`+even:each` over `+even`: gain 1.55 (1.41 to 1.72), ahead on 61 of 80. Full CFR's NashConv over `es`'s: median 0.004, largest 0.06.

### Half A (T3b): 78 games, `cfr`, 10^7 nodes

| Draws | Gain over `es`, geometric mean (90%) | Median | Games worse than `es` | Worst ratio | Spearman of the gain with chance's share | unweighted share | share at the current strategy | visits per chance node | nodes |
|---|---|---|---|---|---|---|---|---|---|
| `es+even` | 1.40 (1.26 to 1.54) | 1.45 | 6 | 20.78 | -0.23 | +0.01 | -0.10 | +0.56 | -0.35 |
| `es+even:each` | 2.28 (2.11 to 2.45) | 2.13 | 0 | 0.97 | +0.68 | +0.69 | +0.74 | -0.07 | -0.33 |

| Draws | Prediction of the ratio | Within 1.2x (P4b) | Median measured over predicted | Mean error, logs |
|---|---|---|---|---|
| `es+even` | with CFR's floor | 19% | 1.37 | 0.75 |
| `es+even` | bare | 19% | 1.37 | 0.76 |
| `es+even` | one number for all (0.69) | 54% | 1.00 | 0.29 |
| `es+even:each` | with CFR's floor | 37% | 0.97 | 0.38 |
| `es+even:each` | bare | 37% | 0.97 | 0.38 |
| `es+even:each` | one number for all (0.47) | 36% | 1.00 | 0.33 |

| Family | Games | Chance's share | Visits per chance node | Predicted ratio | `es+even` | `es+even:each` |
|---|---|---|---|---|---|---|
| dice | 7 | 0.56 | 222,924 | 0.66 | 0.79 | 0.72 |
| duel | 18 | 0.99 | 80,296 | 0.11 | 0.73 | 0.27 |
| goofspiel | 3 | 0.35 | 32 | 0.81 | 0.99 | 0.81 |
| poker | 17 | 0.74 | 39,891 | 0.51 | 0.67 | 0.55 |
| signal | 33 | 0.70 | 59,457 | 0.55 | 0.67 | 0.49 |

`+even:each` over `+even`: gain 1.62 (1.45 to 1.84), ahead on 61 of 78. Full CFR's NashConv over `es`'s: median 0.007, largest 0.46.

### T1, T3a: the squared error of the mean regrets over 10^5 traversals with uniform play held, over its exact value

| Draws | Error over `es`'s, median | Exact 1 - c, median | Measured over exact, median | 10% | 90% | largest |
|---|---|---|---|---|---|---|
| `es+even` | 0.682 | 0.632 | **1.15** | 0.82 | 106.67 | 1141.23 |
| `es+even:each` | 0.586 | 0.632 | **0.98** | 0.82 | 1.19 | 4.10 |

`es` itself over the exact variance: median 1.01 (0.82 to 1.26, 16 seeds).

### T4: the same at the strategy held after 10^5 traversals, with longer windows (median of 8 seeds)

| Game | Draws | 10^5 | 10^6 | 10^7 |
|---|---|---|---|---|
| `duel:seed=24` | `es` | 1.4e-04 | 9.4e-06 | 1.7e-06 |
| `duel:seed=24` | `es+even` | 1.7e-04 | 8.4e-05 | 4.3e-05 |
| `duel:seed=24` | `es+even:each` | 6.8e-07 | 7.7e-08 | 4.5e-09 |
| `duel:seed=383+depth:5` | `es` | 1.9e-05 | 5.4e-06 | 1.3e-07 |
| `duel:seed=383+depth:5` | `es+even` | 2.1e-04 | 6.4e-05 | 1.6e-05 |
| `duel:seed=383+depth:5` | `es+even:each` | 2.7e-07 | 2.4e-08 | 2.5e-09 |

### T2: larger batches, half B, 16 seeds

| Batch | Draws | Games | Gain (90%) | Worst ratio | Median measured over predicted | Within 1.2x | Full CFR over `es`, median |
|---|---|---|---|---|---|---|---|
| 1 | `es+even` | 80 | 1.49 (1.38 to 1.59) | 3.46 | 1.46 | 15% | 0.00 |
| 1 | `es+even:each` | 80 | 2.31 (2.17 to 2.47) | 0.93 | 0.99 | 46% | 0.00 |
| 30 | `es+even` | 79 | 1.48 (1.37 to 1.60) | 3.55 | 1.45 | 18% | 0.06 |
| 30 | `es+even:each` | 79 | 2.34 (2.19 to 2.50) | 0.93 | 0.97 | 44% | 0.06 |
| 300 | `es+even` | 65 | 1.46 (1.34 to 1.58) | 3.55 | 1.16 | 25% | 0.35 |
| 300 | `es+even:each` | 65 | 2.45 (2.28 to 2.63) | 0.87 | 0.81 | 25% | 0.35 |

### P4c: the lab's sampled rule, `dcfr:2:0.5:1` with `os:0.6/predict`, batches of 1,000, 16 seeds

| Games | Draws | Number | Gain (90%) | Median | Worse | Worst ratio | Median gain by family |
|---|---|---|---|---|---|---|---|
| Half B | `os:0.6+even/predict` | 80 | 1.42 (1.34 to 1.51) | 1.29 | 5 | 1.36 | dice 0.98, duel 1.10, goofspiel 1.07, poker 1.80, signal 1.36 |
| Half B | `os:0.6+even:each/predict` | 80 | 1.50 (1.42 to 1.58) | 1.44 | 5 | 1.27 | dice 1.02, duel 1.15, goofspiel 1.11, poker 1.90, signal 1.71 |
| Half A | `os:0.6+even/predict` | 78 | 1.37 (1.24 to 1.50) | 1.33 | 13 | 16.53 | dice 0.94, duel 1.03, goofspiel 1.07, poker 1.81, signal 1.49 |
| Half A | `os:0.6+even:each/predict` | 78 | 1.51 (1.40 to 1.63) | 1.52 | 12 | 2.11 | dice 0.92, duel 1.09, goofspiel 1.13, poker 1.58, signal 1.72 |

