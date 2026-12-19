# Topic 12: where hidden information matters in pokesim's endgames

Written by `analysis/t12_endgames.py` from `results/t12-endgames/` (see `experiments/t12_endgames.py`).

| Game | nodes | infosets | team pairs | work | iterations | restarts | train s | NashConv | value (P1) | peak private MB | infosets reached by both |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e2 | 8,514,516 | 120,607 | 9 | 3000 | 2903 | 12 | 449.44 | 1.66e-16 | -0.338504 | 1277 | 705 |
| e7 | 1,462,436 | 154,938 | 2 | 3000 | 2991 | 3 | 80.85 | 0.00e+00 | +0.315921 | 325 | 154938 |
| e8 | 19,119,734 | 1,489,078 | 6 | 3000 | 2877 | 9 | 1121.3 | 2.09e-06 | -0.157509 | 2963 | 1489078 |
| e9 | 17,828,202 | 1,451,952 | 1 | 3000 | 2657 | 24 | 1193.06 | 2.09e-14 | +0.064609 | 3628 | 4952 |
| e10 | 8,454,509 | 991,951 | 3 | 3000 | 2869 | 11 | 549.2 | 3.53e-06 | -0.139406 | 1602 | 12158 |

### G by depth


**e2** (8,514,516 nodes, 120,607 infosets, 9 team pairs; strategy NashConv 1.66e-16 after 3000 work; value -0.3385 for P1). G over the range, by depth (After D: shown from the player's (D+1)th decision on; eH: at its last H):

| P1 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0.012 | 0 | 0 | 0 | 0 | 0 |
| chance | 0.012 | 0 | 0 | 0 | 0 | 0 |
| current | 0.023 | 1.02e-03 | 0 | 0 | 0 | 1.02e-03 |
| team+current | 0.030 | 1.02e-03 | 0 | 0 | 0 | 1.02e-03 |
| chance+past | 0.012 | 0 | 0 | 0 | 0 | 0 |
| all | 0.030 | 1.02e-03 | 0 | 0 | 0 | 1.02e-03 |

| P2 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 4.95e-03 | 3.99e-04 | 0 | 0 | 0 | 3.99e-04 |
| chance | 4.95e-03 | 3.99e-04 | 0 | 0 | 0 | 3.99e-04 |
| current | 6.57e-03 | 1.72e-03 | 3e-17 | 0 | 3e-17 | 1.72e-03 |
| team+current | 0.010 | 2.11e-03 | 3e-17 | 0 | 3e-17 | 2.11e-03 |
| chance+past | 0.010 | 2.11e-03 | 3e-17 | 0 | 3e-17 | 2.11e-03 |
| all | 0.010 | 2.11e-03 | 3e-17 | 0 | 3e-17 | 2.11e-03 |


**e7** (1,462,436 nodes, 154,938 infosets, 2 team pairs; strategy NashConv 0.00e+00 after 3000 work; value +0.3159 for P1). G over the range, by depth (After D: shown from the player's (D+1)th decision on; eH: at its last H):

| P1 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0 | 0 | 0 | 0 | 0 | 0 |
| chance | 0 | 0 | 0 | 0 | 0 | 0 |
| current | 0 | 0 | 0 | 0 | 0 | 0 |
| team+current | 0 | 0 | 0 | 0 | 0 | 0 |
| chance+past | 0 | 0 | 0 | 0 | 0 | 0 |
| all | 0 | 0 | 0 | 0 | 0 | 0 |

| P2 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0 | 0 | 0 | 0 | 0 | 0 |
| chance | 0 | 0 | 0 | 0 | 0 | 0 |
| current | 0 | 0 | 0 | 0 | 0 | 0 |
| team+current | 0 | 0 | 0 | 0 | 0 | 0 |
| chance+past | 0 | 0 | 0 | 0 | 0 | 0 |
| all | 0 | 0 | 0 | 0 | 0 | 0 |


**e8** (19,119,734 nodes, 1,489,078 infosets, 6 team pairs; strategy NashConv 2.09e-06 after 3000 work; value -0.1575 for P1). G over the range, by depth (After D: shown from the player's (D+1)th decision on; eH: at its last H):

| P1 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0.031 | 0.022 | 3.76e-03 | 0 | 3.76e-03 | 0.022 |
| chance | 0.031 | 0.022 | 3.85e-03 | 0 | 3.85e-03 | 0.022 |
| current | 0.079 | 0.059 | 0.032 | 0 | 0.032 | 0.059 |
| team+current | 0.103 | 0.064 | 0.034 | 0 | 0.034 | 0.064 |
| chance+past | 0.031 | 0.022 | 3.85e-03 | 0 | 3.85e-03 | 0.022 |
| all | 0.103 | 0.064 | 0.034 | 0 | 0.034 | 0.064 |

| P2 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 3.19e-05 | 3.19e-05 | 3.18e-05 | 0 | 3.18e-05 | 3.19e-05 |
| chance | 3.19e-05 | 3.19e-05 | 3.18e-05 | 0 | 3.18e-05 | 3.19e-05 |
| current | 2.97e-03 | 2.97e-03 | 5.70e-04 | 0 | 5.70e-04 | 2.97e-03 |
| team+current | 2.97e-03 | 2.97e-03 | 5.70e-04 | 0 | 5.70e-04 | 2.97e-03 |
| chance+past | 2.97e-03 | 2.97e-03 | 5.70e-04 | 0 | 5.70e-04 | 2.97e-03 |
| all | 2.97e-03 | 2.97e-03 | 5.70e-04 | 0 | 5.70e-04 | 2.97e-03 |


**e9** (17,828,202 nodes, 1,451,952 infosets, 1 team pairs; strategy NashConv 2.09e-14 after 3000 work; value +0.0646 for P1). G over the range, by depth (After D: shown from the player's (D+1)th decision on; eH: at its last H):

| P1 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0 | 0 | 0 | 0 | 0 | 0 |
| chance | 0 | 0 | 0 | 0 | 0 | 0 |
| current | 0.021 | 0.013 | 0.011 | 0 | 0.011 | 0.013 |
| team+current | 0.021 | 0.013 | 0.011 | 0 | 0.011 | 0.013 |
| chance+past | 0 | 0 | 0 | 0 | 0 | 0 |
| all | 0.021 | 0.013 | 0.011 | 0 | 0.011 | 0.013 |

| P2 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0 | 0 | 0 | 0 | 0 | 0 |
| chance | 0 | 0 | 0 | 0 | 0 | 0 |
| current | 0.080 | 0.019 | 0.018 | 0 | 0.018 | 0.019 |
| team+current | 0.080 | 0.019 | 0.018 | 0 | 0.018 | 0.019 |
| chance+past | 0.080 | 0.019 | 0.018 | 0 | 0.018 | 0.019 |
| all | 0.080 | 0.019 | 0.018 | 0 | 0.018 | 0.019 |


**e10** (8,454,509 nodes, 991,951 infosets, 3 team pairs; strategy NashConv 3.53e-06 after 3000 work; value -0.1394 for P1). G over the range, by depth (After D: shown from the player's (D+1)th decision on; eH: at its last H):

| P1 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0.072 | 8.92e-03 | 8.91e-03 | 0 | 8.91e-03 | 8.92e-03 |
| chance | 0.072 | 8.92e-03 | 8.91e-03 | 0 | 8.91e-03 | 8.92e-03 |
| current | 0.120 | 0.078 | 0.018 | 0 | 0.018 | 0.078 |
| team+current | 0.121 | 0.079 | 0.028 | 0 | 0.028 | 0.079 |
| chance+past | 0.072 | 8.92e-03 | 8.91e-03 | 0 | 8.91e-03 | 8.92e-03 |
| all | 0.121 | 0.079 | 0.028 | 0 | 0.028 | 0.079 |

| P2 | 0 | 1 | 2 | 3 | e1 | e2 |
|---|---|---|---|---|---|---|
| team | 0 | 0 | 0 | 0 | 0 | 0 |
| chance | 0 | 0 | 0 | 0 | 0 | 0 |
| current | 0.145 | 0.071 | 0.024 | 0 | 0.024 | 0.071 |
| team+current | 0.145 | 0.071 | 0.024 | 0 | 0.024 | 0.071 |
| chance+past | 0.145 | 0.071 | 0.024 | 0 | 0.024 | 0.071 |
| all | 0.145 | 0.071 | 0.024 | 0 | 0.024 | 0.071 |


### P1 and P2: G for the team against G for the current move

G over the range at the root (After 0) and after one and two own decisions; ratio = G(current) / G(team); values under the strategy's NashConv / range are marked (·) as within solver tolerance.

| Game | P | team 0 | team 1 | team 2 | chance 0 | current 0 | current 1 | current 2 | all 0 | ratio 0 | ratio 1 | ratio 2 | min ratio over D (G(team) above tolerance) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e2 | 1 | 0.012 | 0 (·) | 0 (·) | 0.012 | 0.023 | 1.02e-03 | 0 (·) | 0.030 | 1.944 |  |  | 1.944 |
| e2 | 2 | 4.95e-03 | 3.99e-04 | 0 (·) | 4.95e-03 | 6.57e-03 | 1.72e-03 | 3e-17 (·) | 0.010 | 1.327 | 4.304 |  | 1.327 |
| e7 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |
| e7 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |  |  |  |
| e8 | 1 | 0.031 | 0.022 | 3.76e-03 | 0.031 | 0.079 | 0.059 | 0.032 | 0.103 | 2.559 | 2.677 | 8.432 | 2.559 |
| e8 | 2 | 3.19e-05 | 3.19e-05 | 3.18e-05 | 3.19e-05 | 2.97e-03 | 2.97e-03 | 5.70e-04 | 2.97e-03 | 93.178 | 93.175 | 17.900 | 17.900 |
| e9 | 1 | 0 (·) | 0 (·) | 0 (·) | 0 (·) | 0.021 | 0.013 | 0.011 | 0.021 |  |  |  |  |
| e9 | 2 | 0 (·) | 0 (·) | 0 (·) | 0 (·) | 0.080 | 0.019 | 0.018 | 0.080 |  |  |  |  |
| e10 | 1 | 0.072 | 8.92e-03 | 8.91e-03 | 0.072 | 0.120 | 0.078 | 0.018 | 0.121 | 1.666 | 8.767 | 2.061 | 1.666 |
| e10 | 2 | 0 (·) | 0 (·) | 0 (·) | 0 (·) | 0.145 | 0.071 | 0.024 | 0.145 |  |  |  |  |

### Per infoset: belief entropy and local values of information (P4, EVPI)

Decisions (two or more actions) reached by both players at the strategy, weighted by reach (own x chance's and the opponent's). Effective worlds = exp(entropy). `team` worlds are team pairs, `chance` worlds the full hidden chance state, `histories` every history in the infoset (for P2 these include P1's choice this turn). EVPI is per unit of the infoset's cf reach, over the range; 'mass' is the reach-weighted sum.

| Game | P | decisions | share of reach with < 2 team worlds | mean team worlds | share < 2 chance worlds | mean chance worlds | mean history worlds | EVPI mass: team | chance | current | all | top 10% of decisions hold (current) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e2 | 1 | 241 | 0.248 | 2.52 | 0.248 | 2.52 | 2.52 | 0.012 | 0.012 | 0.022 | 0.030 | 1.00 |
| e2 | 2 | 464 | 0.660 | 1.92 | 0.660 | 1.92 | 2.26 | 4.95e-03 | 4.95e-03 | 7.65e-03 | 0.011 | 1.00 |
| e2 | both | 705 | 0.454 | 2.22 | 0.454 | 2.22 | 2.39 | 0.017 | 0.017 | 0.029 | 0.041 | 1.00 |
| e7 | 1 | 17,968 | 1.000 | 1.00 | 1.000 | 1.00 | 1.00 | 0 | 5e-59 | 2e-21 | 2e-21 | 1.00 |
| e7 | 2 | 3,983 | 1.000 | 1.81 | 1.000 | 1.81 | 4.80 | 9e-19 | 9e-19 | 4e-18 | 5e-19 | 1.00 |
| e7 | both | 21,951 | 1.000 | 1.37 | 1.000 | 1.37 | 2.72 | 9e-19 | 9e-19 | 4e-18 | 5e-19 | 1.00 |
| e8 | 1 | 45,452 | 0.348 | 2.36 | 0.153 | 2.69 | 2.69 | 0.028 | 0.028 | 0.051 | 0.060 | 1.00 |
| e8 | 2 | 44,333 | 1.000 | 1.96 | 1.000 | 1.96 | 1.98 | 2.12e-05 | 2.12e-05 | 3.30e-04 | 3.30e-04 | 1.00 |
| e8 | both | 89,785 | 0.674 | 2.16 | 0.577 | 2.32 | 2.34 | 0.028 | 0.028 | 0.052 | 0.060 | 1.00 |
| e9 | 1 | 1,020 | 1.000 | 1.00 | 1.000 | 1.00 | 1.00 | 0 | 0 | 0.012 | 0.012 | 1.00 |
| e9 | 2 | 777 | 1.000 | 1.00 | 1.000 | 1.00 | 1.54 | 0 | 0 | 0.079 | 0.079 | 1.00 |
| e9 | both | 1,797 | 1.000 | 1.00 | 1.000 | 1.00 | 1.27 | 0 | 0 | 0.091 | 0.091 | 1.00 |
| e10 | 1 | 1,042 | 0.238 | 2.42 | 0.238 | 2.42 | 2.48 | 0.066 | 0.066 | 0.138 | 0.144 | 0.99 |
| e10 | 2 | 2,251 | 1.000 | 1.00 | 1.000 | 1.00 | 1.52 | 0 | 1e-32 | 0.122 | 0.122 | 1.00 |
| e10 | both | 3,293 | 0.619 | 1.71 | 0.619 | 1.71 | 2.00 | 0.066 | 0.066 | 0.259 | 0.266 | 1.00 |

By own decision depth (reach-weighted means over the decisions at that depth; EVPI over the range):

| Game | P | depth | decisions | summed reach | team worlds | EVPI team | EVPI chance | EVPI current | EVPI all |
|---|---|---|---|---|---|---|---|---|---|
| e2 | 1 | 0 | 3 | 1.000 | 2.73 | 0.012 | 0.012 | 0.022 | 0.030 |
| e2 | 1 | 1 | 42 | 1.000 | 2.65 | 4e-18 | 4e-18 | 0 | 4e-18 |
| e2 | 1 | 2 | 196 | 0.944 | 2.15 | 2e-19 | 2e-19 | 0 | 6e-19 |
| e2 | 2 | 0 | 3 | 1.000 | 2.97 | 4.55e-03 | 4.55e-03 | 6.21e-03 | 9.46e-03 |
| e2 | 2 | 1 | 84 | 1.000 | 1.63 | 3.99e-04 | 3.99e-04 | 1.43e-03 | 1.83e-03 |
| e2 | 2 | 2 | 377 | 0.944 | 1.11 | 7e-19 | 7e-19 | 5e-17 | 5e-17 |
| e7 | 1 | 0 | 2 | 1.000 | 1.00 | 0 | 0 | 0 | 0 |
| e7 | 1 | 1 | 488 | 1.000 | 1.00 | 0 | 0 | 3e-23 | 3e-23 |
| e7 | 1 | 2 | 17,478 | 0.966 | 1.00 | 0 | 5e-59 | 2e-21 | 2e-21 |
| e7 | 2 | 0 | 1 | 1.000 | 2.00 | 0 | 0 | 0 | 0 |
| e7 | 2 | 1 | 259 | 1.000 | 2.00 | 9e-19 | 9e-19 | 2e-22 | 2e-22 |
| e7 | 2 | 2 | 3,723 | 0.450 | 1.00 | 4e-37 | 1e-34 | 9e-18 | 1e-18 |
| e8 | 1 | 0 | 2 | 1.000 | 2.70 | 0.013 | 0.013 | 0.014 | 0.023 |
| e8 | 1 | 1 | 322 | 1.000 | 2.66 | 0.015 | 0.015 | 0.015 | 0.015 |
| e8 | 1 | 2 | 45,128 | 1.000 | 1.70 | 1.21e-04 | 1.21e-04 | 0.022 | 0.022 |
| e8 | 2 | 0 | 3 | 1.000 | 1.96 | 3e-18 | 3e-18 | 2.60e-08 | 3.66e-08 |
| e8 | 2 | 1 | 355 | 1.000 | 1.96 | 4.04e-08 | 4.04e-08 | 4.20e-08 | 4.20e-08 |
| e8 | 2 | 2 | 43,975 | 1.000 | 1.96 | 2.12e-05 | 2.12e-05 | 3.30e-04 | 3.30e-04 |
| e9 | 1 | 0 | 1 | 1.000 | 1.00 | 0 | 0 | 6.40e-03 | 6.40e-03 |
| e9 | 1 | 1 | 54 | 1.000 | 1.00 | 0 | 0 | 1.55e-03 | 1.55e-03 |
| e9 | 1 | 2 | 965 | 1.000 | 1.00 | 0 | 0 | 3.83e-03 | 3.83e-03 |
| e9 | 2 | 0 | 1 | 1.000 | 1.00 | 0 | 0 | 0.071 | 0.071 |
| e9 | 2 | 1 | 46 | 1.000 | 1.00 | 0 | 0 | 2.31e-03 | 2.31e-03 |
| e9 | 2 | 2 | 730 | 1.000 | 1.00 | 0 | 0 | 5.28e-03 | 5.28e-03 |
| e10 | 1 | 0 | 1 | 1.000 | 2.70 | 0.062 | 0.062 | 0.094 | 0.094 |
| e10 | 1 | 1 | 38 | 1.000 | 2.30 | 1.28e-03 | 1.28e-03 | 0.028 | 0.028 |
| e10 | 1 | 2 | 1,003 | 0.992 | 2.26 | 3.00e-03 | 3.00e-03 | 0.016 | 0.022 |
| e10 | 2 | 0 | 3 | 1.000 | 1.00 | 0 | 0 | 0.092 | 0.092 |
| e10 | 2 | 1 | 88 | 1.000 | 1.00 | 0 | 0 | 0.021 | 0.021 |
| e10 | 2 | 2 | 2,160 | 0.992 | 1.00 | 0 | 1e-32 | 8.79e-03 | 8.79e-03 |

### P3: e10's crawlers and cyclers (E16) against local relevance

E16 recorded 227 drifting infosets (dense numbers, tree walked on 2 threads); classed: other 213, cycler 11, crawler 3. At this topic's strategy 217 of them are reached by both players; player and action count disagree for 0 (0 means the numbering matches).

Per class (median over the class's infosets reached by both; EVPI over the range; pct = percentile among the same player's reached decisions, ties split):

| Class | n | reached | EVPI team | EVPI current | EVPI all | pct team | pct current | team worlds | share with EVPI current > EVPI team |
|---|---|---|---|---|---|---|---|---|---|
| crawler | 3 | 3 | 0.015 | 0.015 | 0.015 | 1.00 | 0.77 | 2.95 | 0.33 |
| cycler | 11 | 10 | 0 | 0.014 | 0.014 | 0.50 | 0.73 | 1.00 | 1.00 |
| other | 213 | 204 | 0 | 0.036 | 0.036 | 0.50 | 0.92 | 1.00 | 1.00 |
| all 227 | 227 | 217 | 0 | 0.035 | 0.035 | 0.50 | 0.92 | 1.00 | 0.99 |
| (all decisions reached by both, reach-weighted means) | 3,293 | | 0.011 | 0.043 | 0.044 | | | 1.71 | 0.61 |

The crawlers and cyclers one by one:

| infoset | P | class | E16 cf reach | E16 own reach | reach now | depth | team worlds | EVPI team | EVPI current | EVPI all | pct team | pct current |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 365710 | 1 | crawler | 0.227 | 0.314 | 0.072 | 2 | 2.95 | 0.015 | 0.015 | 0.015 | 1.00 | 0.77 |
| 365676 | 1 | crawler | 0.189 | 0.314 | 0.060 | 2 | 2.95 | 0.015 | 0.015 | 0.015 | 1.00 | 0.76 |
| 365642 | 1 | crawler | 0.189 | 0.314 | 0.060 | 2 | 2.95 | 0.015 | 0.015 | 0.015 | 1.00 | 0.77 |
| 70108 | 1 | cycler | 1.95e-03 | 0.686 | 1.33e-03 | 1 | 1.06 | 7.60e-05 | 0.035 | 0.035 | 0.90 | 0.94 |
| 55912 | 1 | cycler | 1.95e-03 | 0.686 | 1.33e-03 | 1 | 1.06 | 2.51e-05 | 0.036 | 0.036 | 0.85 | 0.95 |
| 50928 | 2 | cycler | 1.71e-03 | 0.647 | 1.10e-03 | 1 | 1.00 | 0 | 1.37e-03 | 1.37e-03 | 0.50 | 0.72 |
| 429429 | 2 | cycler | 1.03e-03 | 5.76e-03 | 1.46e-05 | 1 | 1.00 | 0 | 1.85e-03 | 1.85e-03 | 0.50 | 0.73 |
| 55913 | 2 | cycler | 2.06e-03 | 0.647 | 1.32e-03 | 1 | 1.00 | 0 | 9.26e-04 | 9.26e-04 | 0.50 | 0.72 |
| 421217 | 2 | cycler | 1.03e-03 | 5.76e-03 | 1.46e-05 | 1 | 1.00 | 0 | 9.26e-04 | 9.26e-04 | 0.50 | 0.72 |
| 51359 | 1 | cycler | 1.19e-04 | 0.669 | 8.01e-05 | 2 | 1.03 | 5.66e-04 | 0.014 | 0.014 | 0.94 | 0.72 |
| 51360 | 2 | cycler | 3.91e-04 | 0.202 | 7.98e-05 | 2 | 1.00 | 0 | 0.039 | 0.039 | 0.50 | 0.92 |
| 51394 | 1 | cycler | 1.19e-04 | 0.669 | 8.01e-05 | 2 | 1.03 | 5.80e-04 | 0.014 | 0.014 | 0.94 | 0.73 |
| 51395 | 2 | cycler | 3.91e-04 | 0.202 | 7.98e-05 | 2 | 1.00 | 0 | 0.040 | 0.040 | 0.50 | 0.92 |
| 58293 | 1 | cycler | 0 | 4.23e-03 | not reached by both | | | | | | | |
