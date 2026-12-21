# Topic 10 follow-up 2: E18's g about 2 at theta 0 on signal:seed=9

Written by `analysis/f10_lifts.py` (definitions in its docstring) from `results/f10-e18-repro.csv.gz`, `f10-e18-infosets.csv.gz`, `f10-pmu-lifts.csv.gz` and `f10-pmu-infosets.csv.gz`.

## E18's window reproduced

| rule | rows (E18) | rows (now) | in common | largest difference |
|---|---|---|---|---|
| gainp | 232000 | 232000 | 232000 | 0 |
| UNDO | 232000 | 232000 | 232000 | 0 |

## E18's moving infosets (20,000 + 100)

| rule | theta | infosets | g_run (running clipped k / S), median (IQR) | pooled fit / S, median (IQR) | push floor, median | c1, median | pooled within 25% of 1 | pooled within 25% of 2 |
|---|---|---|---|---|---|---|---|---|
| gainp | 0 | 149 | 2 (1.69 to 2.42) | 1.33 (1.07 to 1.5) | 1.3 | -0.30 | 30% | 27% |
| gainp | above 0 | 26 | 0.781 (0.393 to 0.976) | 0.421 (0.245 to 0.588) | 0.483 | 0.49 | 15% | 0% |
| UNDO | 0 | 147 | 2.02 (1.66 to 2.45) | 1.25 (1.03 to 1.4) | 1.25 | -0.25 | 39% | 13% |
| UNDO | above 0 | 28 | 0.82 (0.592 to 1.11) | 0.369 (0.273 to 0.753) | 0.421 | 0.51 | 29% | 0% |

Topic 10's model (`results/t10-noise.csv`, white push, theta 0): running clipped k / S 1.93 to 2.02, pooled 1.00 to 1.14.

## PMU's lifts (new windows, 100 passes each)

| copy | window | lifts | lifted infosets | lifts per lifted infoset, median (max) | L, median (90th pct) | lifts with L >= 1.5 |
|---|---|---|---|---|---|---|
| unscaled | 2000 | 767 | 96 | 4 (58) | 1.029 (1.218) | 36 |
| unscaled | 10000 | 778 | 101 | 5 (47) | 1.027 (1.235) | 44 |
| unscaled | 20000 | 415 | 67 | 4 (38) | 1.032 (1.248) | 25 |
| x1.0000000001 | 2000 | 978 | 131 | 5 (47) | 1.032 (1.352) | 68 |
| x1.0000000001 | 10000 | 854 | 121 | 4 (61) | 1.035 (1.344) | 58 |
| x1.0000000001 | 20000 | 641 | 98 | 4 (29) | 1.031 (1.272) | 37 |

**Follow-up 2's test** (lifts with 20 passes on both sides in the window): after / before within 20% of 1 in 56% of 2672 lifts (median after / before 1.010; median 1 / L 0.972). Lifts with L >= 1.5: 10% of 168 return (median after / before 17.730, median 1 / L 0.534).

For the lifts with L >= 1.5, the reading after over the reading that triggered the lift (g_pre = 1.2 L): median 0.259, against 1 / L 0.534; the reading after itself: median 0.622 (IQR 0.211 to 0.934); the reading before: median 0.014, zero in 48% (the infoset's k was 0 over most of the 20 passes before: it had not moved).

| copy | window | lifts tested | returns | median after / before | median 1 / L | L >= 1.5: tested, return |
|---|---|---|---|---|---|---|
| unscaled | 2000 | 455 | 61% | 1.003 | 0.974 | 25, 4% |
| unscaled | 10000 | 475 | 64% | 1.026 | 0.974 | 23, 13% |
| unscaled | 20000 | 295 | 45% | 0.968 | 0.974 | 15, 0% |
| x1.0000000001 | 2000 | 576 | 54% | 1.001 | 0.973 | 43, 21% |
| x1.0000000001 | 10000 | 504 | 53% | 1.024 | 0.971 | 35, 6% |
| x1.0000000001 | 20000 | 367 | 54% | 1.036 | 0.966 | 27, 4% |

## Per lifted infoset: does k grow with S?

Slope of log k on log S over each window's 100 passes, for infosets lifted at least 3 times with S spanning at least 1.2x (1: k proportional to S, the floor; 0: k independent of S). theta = 0: the median scale below 1e-9. Moving: the strategy moved more than 1e-9 on 10 or more passes.

| copy | window | infosets | of them moving | slope, median (IQR) | slope above 0.5 | pooled fit / S, median (moving) | push floor, median (moving) | theta = 0 |
|---|---|---|---|---|---|---|---|---|
| unscaled | 2000 | 64 | 40 | 1.15 (0.70 to 1.83) | 80% | 0.842 | 0.698 | 2% |
| unscaled | 10000 | 64 | 0 | 1.15 (0.75 to 1.86) | 81% | nan | nan | 0% |
| unscaled | 20000 | 43 | 0 | -0.00 (-0.01 to 0.01) | 2% | nan | nan | 0% |
| x1.0000000001 | 2000 | 84 | 49 | 1.14 (0.78 to 1.68) | 81% | 0.76 | 0.67 | 0% |
| x1.0000000001 | 10000 | 71 | 42 | 1.23 (0.33 to 1.91) | 70% | 0.753 | 0.64 | 1% |
| x1.0000000001 | 20000 | 61 | 28 | 1.27 (0.17 to 1.81) | 70% | 0.675 | 0.673 | 0% |

Moving ones only: 159 infoset-windows, slope median 1.04, above 0.5 in 62%.


All windows: 387 infoset-windows, slope median 1.10, above 0.5 in 68%; pooled fit / S median 0.758 (all lifted infoset-windows: 0.716).

