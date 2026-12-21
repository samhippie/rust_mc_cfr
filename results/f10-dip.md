# Topic 10 follow-up 4: the dip's partner on leduc:bets=2-2

Written by `analysis/f10_dip.py` (definitions in its docstring) from `results/f10-dip-repro.csv.gz` and `f10-dip-pairs.csv.gz`.

## Reproduction

| check | rows (first) | rows (second) | in common | largest difference |
|---|---|---|---|---|
| E19 cycle-bets-10000 against now, UNDO | 67200 | 67200 | 67200 | 0 |
| E19 cycle-bets-10000 against now, gainp | 67200 | 67200 | 67200 | 0 |
| E19 cycle-bets-10000 (UNDO) against the new 400-pass window's first 100 | 67200 | 67200 | 67200 | 0 |

## Infoset 254 and its partner (400-pass UNDO windows at 10,000)

| | unscaled | x1.0000000001 |
|---|---|---|
| partner (best R^2 by attribution) | 16 | 16 |
| R^2 of 254's regret change on the partner's part | 0.411 | 0.102 |
| opponent infosets with a nonzero part (infoset:R^2) | 1:-0.039 16:0.411 144:-0.111 | 1:-0.063 16:0.102 144:-0.206 |
| best pair of them, R^2 of their summed parts | 16+144, 0.516 | 1+144, 0.348 |
| R^2 of all their parts summed | 0.99997 | 0.99997 |
| 254's own (downstream) share of its regret change | 3.6e-05 | 2.8e-05 |
| partner's best partner, R^2 | 240, 0.009 | 240, 0.009 |
| partner's R^2 on 254 | -0.224 | -1.879 |
| signed slope, 254's regret (action 0) per unit of the partner's share | -0.02883 | -0.03085 |
| signed slope, partner's regret (action 0) per unit of 254's share | 0.001762 | 0.001802 |
| S, 254 / partner (median) | 0.004856 / 0.02324 | 0.004371 / 0.02364 |
| h(254 <- partner) = q s / S | -4.936 | -5.952 |
| h(partner <- 254) | 0.06507 | 0.06541 |
| h = sqrt(-h1 h2) | 0.5667 | 0.624 |
| period, 2 pi / arccos(1 - h^2/2) (theta 0) | 10.9 | 9.9 |
| theta, 254 / partner (median) | 1.000 / 0.183 | 0.795 / 0.206 |
| period with those thetas (linear map), modulus | 11.0, 0.792 | 9.9, 0.783 |
| observed period of 254's share: median spacing of maxima with prominence >= 5% of the range (the maxima: positions in the window) | 55.5 (20 43 95 156 215) | 64.0 (32 96 156 220) |
| observed period of 254's share: zero crossings / autocorrelation peak | 41.0 / 58 | 42.0 / 62 |
| observed period of the partner's share | 38.4 / 23 | 62.7 / 63 |
| 254's share, low to high | 0.2276 to 0.2950 | 0.1850 to 0.2532 |
| 254's k, max / min over the window | 46.2 | 268.0 |
| topic 07's cross gain (RMS ratio / S), 254 <- partner / partner <- 254 | 4.51 / 0.0635 | 5.21 / 0.0638 |

