# E9: stabilised predictive RM+ and greedy weights, full passes

192 games with mixed equilibria, 5,000 iterations. A run scores the lower NashConv of its average and its last iterate, floored at 1e-15. Ratios are to the rule each modifier changes; "ahead" and "behind" count games more than 2% apart.

E4's three predictive rules rerun: 768 of 768 runs bit-identical to E4's.

**K chosen on half A, reported on half B** (and on B's games where `pdcfr+` stops short of the floor)

| Modifier | Chosen | Half A | Half B: geo. mean | Median | Ahead | Behind | Worst | Best | B, stuck games | B, neither at the floor | B, at the floor (base, modifier) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pdcfr+/chop | `pdcfr+/chop:0.01` | 1.09 | 0.93 | 1.00 | 7% | 8% | 33.75 | 0.00 | 0.83 (38 games) | 1.08 (40 games) | 55, 56 |
| pdcfr+/restart | `pdcfr+/restart:0.01` | 0.98 | 1.51 | 1.00 | 9% | 10% | 980082430992.05 | 0.00 | 1.36 (38 games) | 1.73 (40 games) | 55, 55 |
| pcfr+/chop | `pcfr+/chop:0.1` | 0.95 | 1.11 | 1.00 | 10% | 8% | 143630.73 | 0.26 | 1.29 (38 games) | 1.30 (38 games) | 58, 58 |
| pcfr+/restart | `pcfr+/restart:0.01` | 0.87 | 0.98 | 1.00 | 5% | 3% | 3.08 | 0.18 | 0.94 (38 games) | 0.96 (38 games) | 58, 58 |
| greedy | `cfr/sim/greedy:0.5` | 0.79 | 0.80 | 0.90 | 69% | 16% | 2.35 | 0.14 | 0.88 (38 games) | 0.80 (96 games) | 0, 0 |

**Every rule on all games** (ratio to `pdcfr+`, and games at the floor)

| Rule | Geo. mean | Median | Ahead | Behind | Worst | Best | At the floor | Neither at the floor |
|---|---|---|---|---|---|---|---|---|
| `pdcfr+` | 1.00 | 1.00 | 0% | 0% | 1.00 | 1.00 | 118 | 1.00 (74) |
| `pcfr+` | 1.80 | 1.00 | 17% | 23% | 18423412111.83 | 0.00 | 118 | 4.15 (68) |
| `dcfr:3:0.5:4/predict` | 2.80 | 1.00 | 21% | 21% | 14361312603.17 | 0.00 | 111 | 3.22 (70) |
| `pdcfr+/chop:0.01` | 1.01 | 1.00 | 8% | 10% | 11205.20 | 0.00 | 118 | 1.03 (73) |
| `pdcfr+/chop:0.1` | 1.56 | 1.00 | 10% | 18% | 2125340182.50 | 0.00 | 114 | 1.70 (70) |
| `pdcfr+/restart:0.01` | 1.22 | 1.00 | 13% | 10% | 980082430992.05 | 0.00 | 118 | 1.36 (71) |
| `pdcfr+/restart:0.1` | 2.86 | 1.00 | 11% | 21% | 1887662704015.14 | 0.00 | 115 | 3.91 (67) |
| `pcfr+/chop:0.01` | 1.79 | 1.00 | 17% | 23% | 18424099073.97 | 0.00 | 118 | 4.16 (68) |
| `pcfr+/chop:0.1` | 1.84 | 1.00 | 16% | 23% | 405498006201.93 | 0.00 | 118 | 3.01 (69) |
| `pcfr+/restart:0.01` | 1.66 | 1.00 | 17% | 24% | 31276399883.12 | 0.00 | 118 | 3.27 (68) |
| `pcfr+/restart:0.1` | 2.51 | 1.00 | 16% | 26% | 3083934954382.23 | 0.00 | 115 | 2.32 (69) |
| `cfr` | 644967274.92 | 359569750858.05 | 0% | 100% | 22691706531956.64 | 1.69 | 0 | 9270.08 (74) |
| `cfr/sim` | 3899901715.11 | 2610403195850.85 | 0% | 99% | 114445530643284.19 | 1.00 | 1 | 57973.49 (74) |
| `cfr/sim/greedy` | 3286357523.81 | 1704978390315.54 | 0% | 99% | 124859473083266.58 | 1.00 | 1 | 53511.65 (74) |
| `cfr/sim/greedy:0.5` | 3102226917.79 | 1340098450653.25 | 0% | 99% | 112172948558810.14 | 1.00 | 1 | 51420.36 (74) |

**Median log10 score by family**

| Rule | classic | dice | duel | goofspiel | matrix | signal | transformed |
|---|---|---|---|---|---|---|---|
| `pdcfr+` | -10.0 | -15.0 | -11.0 | -8.9 | -15.0 | -15.0 | -15.0 |
| `pcfr+` | -9.8 | -15.0 | -12.3 | -10.3 | -15.0 | -15.0 | -15.0 |
| `dcfr:3:0.5:4/predict` | -10.6 | -15.0 | -11.8 | -9.6 | -15.0 | -14.7 | -15.0 |
| `pdcfr+/chop:0.01` | -10.0 | -15.0 | -11.2 | -7.4 | -15.0 | -15.0 | -15.0 |
| `pdcfr+/chop:0.1` | -10.1 | -15.0 | -11.2 | -10.3 | -15.0 | -15.0 | -15.0 |
| `pdcfr+/restart:0.01` | -10.0 | -15.0 | -11.2 | -8.1 | -15.0 | -15.0 | -15.0 |
| `pdcfr+/restart:0.1` | -9.9 | -15.0 | -11.2 | -8.9 | -15.0 | -15.0 | -15.0 |
| `pcfr+/chop:0.01` | -9.8 | -15.0 | -12.3 | -10.3 | -15.0 | -15.0 | -15.0 |
| `pcfr+/chop:0.1` | -9.8 | -15.0 | -12.3 | -7.5 | -15.0 | -15.0 | -15.0 |
| `pcfr+/restart:0.01` | -9.8 | -15.0 | -12.3 | -6.3 | -15.0 | -15.0 | -15.0 |
| `pcfr+/restart:0.1` | -9.9 | -15.0 | -12.3 | -11.1 | -15.0 | -15.0 | -15.0 |
| `cfr` | -2.8 | -3.2 | -4.1 | -2.3 | -3.1 | -2.8 | -2.8 |
| `cfr/sim` | -2.0 | -1.9 | -2.9 | -1.5 | -1.9 | -2.0 | -2.1 |
| `cfr/sim/greedy` | -2.0 | -2.0 | -3.0 | -1.5 | -1.9 | -2.1 | -2.3 |
| `cfr/sim/greedy:0.5` | -2.0 | -2.0 | -3.1 | -1.5 | -2.0 | -2.1 | -2.3 |
