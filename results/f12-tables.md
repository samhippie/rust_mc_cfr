# Topic 12's follow-ups: tables

Written by `analysis/f12_endgames.py` from `results/f12-endgames/` (see `experiments/f12_endgames.py`). G and EVPI over the payoff range (2).


## Follow-up 1: G at several near-equilibria of e8 and e10

Strategies (32-bit files, reloaded; NashConv as the reveal pass measures it, value for P1):

| Game | label | how it was made | work | NashConv | value | mixture of (NashConv each) |
|---|---|---|---|---|---|---|
| e8 | t12 | E17 rule (pdcfr+, restarts, gainp 10:0.6, pace 0.1:undo), 3,000 work (topic 12's) | 3000 | 2.09e-06 | -0.157509 |  |
| e8 | R | pdcfr+ with restarts, 900 s on 4 threads (pokesim's study, 2026-12-17) | 579 | 1.36e-05 | -0.157509 |  |
| e8 | R25 | pdcfr+ with restarts, prediction x0.25, 900 s on 4 threads (pokesim's study) | 574 | 8.72e-06 | -0.157509 |  |
| e8 | w6000 | E17 rule, 6,000 work | 6000 | 3.07e-07 | -0.157509 |  |
| e8 | ucf | UCF (E17 rule + pace cap 100:0.001), 3,000 work | 3000 | 3.29e-06 | -0.157509 |  |
| e8 | plain | pdcfr+, no restarts, 3,000 work | 3000 | 2.33e-06 | -0.157509 |  |
| e8 | mean | mixture |  | 4.03e-06 | -0.157509 | 2.095e-6;1.362e-5;8.716e-6;3.070e-7;3.289e-6;2.330e-6 |
| e10 | t12 | E17 rule (pdcfr+, restarts, gainp 10:0.6, pace 0.1:undo), 3,000 work (topic 12's) | 3000 | 3.52e-06 | -0.139406 |  |
| e10 | R | pdcfr+ with restarts, 900 s on 4 threads (pokesim's study, 2026-12-17) | 1404 | 1.25e-05 | -0.139409 |  |
| e10 | R25 | pdcfr+ with restarts, prediction x0.25, 900 s on 4 threads (pokesim's study) | 1018 | 1.20e-05 | -0.139409 |  |
| e10 | w6000 | E17 rule, 6,000 work | 6000 | 1.29e-09 | -0.139405 |  |
| e10 | plain | pdcfr+, no restarts, 3,000 work | 3000 | 9.72e-06 | -0.139408 |  |
| e10 | e16 | E16's drift run redone: pdcfr+, prediction x0.25, no restarts, 1,000 iterations | 1000 | 1.19e-05 | -0.139409 |  |
| e10 | mean | mixture |  | 8.25e-06 | -0.139407 | 3.521e-6;1.250e-5;1.200e-5;1.293e-9;9.720e-6;1.185e-5 |

Topic 12's strategy reloaded from its 32-bit file against topic 12's in-process (64-bit) numbers: 144 cells, largest |difference in G_range| 5.17e-09 (median 3.5e-10).


**e8, P1**: G over the range (columns: kind and D, shown from the (D+1)th own decision on).

| label | team 0 | team 1 | team 2 | current 0 | current 1 | current 2 | all 0 | chance 0 |
|---|---|---|---|---|---|---|---|---|
| t12 | 0.031 | 0.022 | 3.76e-03 | 0.079 | 0.059 | 0.032 | 0.103 | 0.031 |
| R | 0.030 | 0.022 | 2.92e-03 | 0.076 | 0.058 | 0.031 | 0.101 | 0.030 |
| R25 | 0.026 | 0.019 | 3.55e-03 | 0.081 | 0.056 | 0.026 | 0.099 | 0.026 |
| w6000 | 0.032 | 0.022 | 3.89e-03 | 0.080 | 0.059 | 0.032 | 0.103 | 0.032 |
| ucf | 0.032 | 0.022 | 4.03e-03 | 0.080 | 0.060 | 0.032 | 0.104 | 0.032 |
| plain | 0.033 | 0.022 | 2.31e-03 | 0.091 | 0.058 | 0.030 | 0.102 | 0.033 |
| mean | 0.029 | 0.021 | 2.51e-03 | 0.081 | 0.057 | 0.028 | 0.101 | 0.029 |
| **min, base** | 0.026 | 0.019 | 2.31e-03 | 0.076 | 0.056 | 0.026 | 0.099 | 0.026 |
| **max, base** | 0.033 | 0.022 | 4.03e-03 | 0.091 | 0.060 | 0.032 | 0.104 | 0.033 |
| **min, all** | 0.026 | 0.019 | 2.31e-03 | 0.076 | 0.056 | 0.026 | 0.099 | 0.026 |
| **max/min, base** | 1.258 | 1.149 | 1.746 | 1.196 | 1.066 | 1.251 | 1.044 | 1.257 |

**e8, P2**: G over the range (columns: kind and D, shown from the (D+1)th own decision on).

| label | team 0 | team 1 | team 2 | current 0 | current 1 | current 2 | all 0 | chance 0 |
|---|---|---|---|---|---|---|---|---|
| t12 | 3.19e-05 | 3.19e-05 | 3.18e-05 | 2.97e-03 | 2.97e-03 | 5.70e-04 | 2.97e-03 | 3.19e-05 |
| R | 2.01e-05 | 2.00e-05 | 2.00e-05 | 2.95e-03 | 2.95e-03 | 5.67e-04 | 2.95e-03 | 2.01e-05 |
| R25 | 2.08e-05 | 2.07e-05 | 2.00e-05 | 0.030 | 0.030 | 2.04e-03 | 0.030 | 2.08e-05 |
| w6000 | 3.19e-05 | 3.19e-05 | 3.19e-05 | 2.97e-03 | 2.97e-03 | 5.70e-04 | 2.97e-03 | 3.19e-05 |
| ucf | 2.80e-05 | 2.78e-05 | 2.78e-05 | 2.97e-03 | 2.97e-03 | 5.70e-04 | 2.97e-03 | 2.80e-05 |
| plain | 7.01e-05 | 7.01e-05 | 2.00e-05 | 2.69e-03 | 2.69e-03 | 5.78e-04 | 3.97e-03 | 7.01e-05 |
| mean | 2.42e-05 | 2.42e-05 | 2.41e-05 | 2.91e-03 | 2.90e-03 | 5.69e-04 | 2.91e-03 | 2.42e-05 |
| **min, base** | 2.01e-05 | 2.00e-05 | 2.00e-05 | 2.69e-03 | 2.69e-03 | 5.67e-04 | 2.95e-03 | 2.01e-05 |
| **max, base** | 7.01e-05 | 7.01e-05 | 3.19e-05 | 0.030 | 0.030 | 2.04e-03 | 0.030 | 7.01e-05 |
| **min, all** | 2.01e-05 | 2.00e-05 | 2.00e-05 | 2.69e-03 | 2.69e-03 | 5.67e-04 | 2.91e-03 | 2.01e-05 |
| **max/min, base** | 3.482 | 3.500 | 1.593 | 11.058 | 11.056 | 3.602 | 10.077 | 3.482 |

**e10, P1**: G over the range (columns: kind and D, shown from the (D+1)th own decision on).

| label | team 0 | team 1 | team 2 | current 0 | current 1 | current 2 | all 0 | chance 0 |
|---|---|---|---|---|---|---|---|---|
| t12 | 0.072 | 8.92e-03 | 8.91e-03 | 0.120 | 0.078 | 0.018 | 0.121 | 0.072 |
| R | 0.067 | 8.98e-03 | 8.90e-03 | 0.121 | 0.078 | 0.018 | 0.121 | 0.067 |
| R25 | 0.073 | 8.91e-03 | 8.90e-03 | 0.120 | 0.078 | 0.018 | 0.121 | 0.073 |
| w6000 | 0.072 | 8.90e-03 | 8.89e-03 | 0.120 | 0.078 | 0.018 | 0.121 | 0.072 |
| plain | 0.071 | 8.90e-03 | 8.90e-03 | 0.120 | 0.078 | 0.018 | 0.120 | 0.071 |
| e16 | 0.073 | 8.90e-03 | 8.90e-03 | 0.120 | 0.078 | 0.018 | 0.120 | 0.073 |
| mean | 0.071 | 8.91e-03 | 8.90e-03 | 0.120 | 0.078 | 0.018 | 0.120 | 0.071 |
| **min, base** | 0.067 | 8.90e-03 | 8.89e-03 | 0.120 | 0.078 | 0.018 | 0.120 | 0.067 |
| **max, base** | 0.073 | 8.98e-03 | 8.91e-03 | 0.121 | 0.078 | 0.018 | 0.121 | 0.073 |
| **min, all** | 0.067 | 8.90e-03 | 8.89e-03 | 0.120 | 0.078 | 0.018 | 0.120 | 0.067 |
| **max/min, base** | 1.089 | 1.009 | 1.002 | 1.003 | 1.001 | 1.006 | 1.009 | 1.089 |

**e10, P2**: G over the range (columns: kind and D, shown from the (D+1)th own decision on).

| label | team 0 | team 1 | team 2 | current 0 | current 1 | current 2 | all 0 | chance 0 |
|---|---|---|---|---|---|---|---|---|
| t12 | 0 | 0 | 0 | 0.145 | 0.071 | 0.024 | 0.145 | 0 |
| R | 0 | 0 | 0 | 0.145 | 0.070 | 0.024 | 0.145 | 0 |
| R25 | 0 | 0 | 0 | 0.145 | 0.070 | 0.024 | 0.145 | 0 |
| w6000 | 0 | 0 | 0 | 0.145 | 0.071 | 0.024 | 0.145 | 0 |
| plain | 0 | 0 | 0 | 0.145 | 0.070 | 0.024 | 0.145 | 0 |
| e16 | 0 | 0 | 0 | 0.145 | 0.070 | 0.024 | 0.145 | 0 |
| mean | 0 | 0 | 0 | 0.145 | 0.070 | 0.024 | 0.145 | 0 |
| **min, base** | 0 | 0 | 0 | 0.145 | 0.070 | 0.024 | 0.145 | 0 |
| **max, base** | 0 | 0 | 0 | 0.145 | 0.071 | 0.024 | 0.145 | 0 |
| **min, all** | 0 | 0 | 0 | 0.145 | 0.070 | 0.024 | 0.145 | 0 |
| **max/min, base** |  |  |  | 1.005 | 1.013 | 1.027 | 1.005 |  |

### P2 re-read: G(current) / G(team) at each strategy

Ratios at D = 0, 1, 2 where G(team) is above 1e-5 of the range (else blank); the last column is the least ratio over D.

| Game | P | label | ratio 0 | ratio 1 | ratio 2 | min over D |
|---|---|---|---|---|---|---|
| e8 | 1 | t12 | 2.559 | 2.677 | 8.432 | 2.559 |
| e8 | 1 | R | 2.541 | 2.654 | 10.593 | 2.541 |
| e8 | 1 | R25 | 3.085 | 2.895 | 7.228 | 2.895 |
| e8 | 1 | w6000 | 2.527 | 2.679 | 8.197 | 2.527 |
| e8 | 1 | ucf | 2.548 | 2.695 | 7.956 | 2.548 |
| e8 | 1 | plain | 2.748 | 2.647 | 13.155 | 2.647 |
| e8 | 1 | mean | 2.810 | 2.714 | 11.290 | 2.714 |
| e8 | 2 | t12 | 93.178 | 93.175 | 17.900 | 17.900 |
| e8 | 2 | R | 146.698 | 147.440 | 28.300 | 28.300 |
| e8 | 2 | R25 | 1.43e+03 | 1.44e+03 | 101.942 | 101.942 |
| e8 | 2 | w6000 | 92.956 | 92.951 | 17.861 | 17.861 |
| e8 | 2 | ucf | 106.198 | 106.746 | 20.525 | 20.525 |
| e8 | 2 | plain | 38.389 | 38.389 | 28.848 | 28.848 |
| e8 | 2 | mean | 120.179 | 120.157 | 23.589 | 23.589 |
| e10 | 1 | t12 | 1.666 | 8.767 | 2.061 | 1.666 |
| e10 | 1 | R | 1.796 | 8.712 | 2.070 | 1.796 |
| e10 | 1 | R25 | 1.650 | 8.775 | 2.062 | 1.650 |
| e10 | 1 | w6000 | 1.669 | 8.782 | 2.062 | 1.669 |
| e10 | 1 | plain | 1.703 | 8.793 | 2.071 | 1.703 |
| e10 | 1 | e16 | 1.645 | 8.784 | 2.062 | 1.645 |
| e10 | 1 | mean | 1.687 | 8.773 | 2.065 | 1.687 |
| e10 | 2 | t12 |  |  |  |  |
| e10 | 2 | R |  |  |  |  |
| e10 | 2 | R25 |  |  |  |  |
| e10 | 2 | w6000 |  |  |  |  |
| e10 | 2 | plain |  |  |  |  |
| e10 | 2 | e16 |  |  |  |  |
| e10 | 2 | mean |  |  |  |  |

### P4 re-read: belief worlds and team EVPI at each strategy

Decisions reached by both, reach-weighted (topic 12's P4 and by-depth tables). worlds = exp(entropy over team pairs).

| Game | P | label | share of reach with < 2 team worlds | mean team worlds | team worlds d0 / d1 / d2 | EVPI team d0 / d1 / d2 | EVPI current d0 / d1 / d2 | EVPI team mass |
|---|---|---|---|---|---|---|---|---|
| e8 | 1 | t12 | 0.348 | 2.36 | 2.70 / 2.66 / 1.70 | 0.013 / 0.015 / 1.21e-04 | 0.014 / 0.015 / 0.022 | 0.028 |
| e8 | 2 | t12 | 1.000 | 1.96 | 1.96 / 1.96 / 1.96 | 7e-18 / 4.04e-08 / 2.12e-05 | 2.61e-08 / 4.20e-08 / 3.30e-04 | 2.12e-05 |
| e8 | 1 | R | 0.351 | 2.35 | 2.70 / 2.65 / 1.69 | 9.48e-03 / 0.015 / 9.35e-05 | 0.014 / 0.015 / 0.021 | 0.025 |
| e8 | 2 | R | 1.000 | 1.96 | 1.96 / 1.96 / 1.96 | 1.55e-11 / 6.19e-11 / 2.01e-05 | 1.71e-10 / 7.79e-11 / 3.35e-04 | 2.01e-05 |
| e8 | 1 | R25 | 0.365 | 2.34 | 2.70 / 2.64 / 1.68 | 9.04e-03 / 0.015 / 9.50e-05 | 0.010 / 0.015 / 0.021 | 0.024 |
| e8 | 2 | R25 | 1.000 | 1.96 | 1.96 / 1.96 / 1.96 | 3e-18 / 8.91e-07 / 2.01e-05 | 9.45e-07 / 9.11e-07 / 3.46e-04 | 2.10e-05 |
| e8 | 1 | w6000 | 0.349 | 2.36 | 2.70 / 2.66 / 1.70 | 0.012 / 0.015 / 1.31e-04 | 0.014 / 0.015 / 0.022 | 0.028 |
| e8 | 2 | w6000 | 1.000 | 1.96 | 1.96 / 1.96 / 1.96 | 2.92e-09 / 6.70e-08 / 2.12e-05 | 5.79e-08 / 6.95e-08 / 3.29e-04 | 2.13e-05 |
| e8 | 1 | ucf | 0.349 | 2.36 | 2.70 / 2.66 / 1.70 | 0.012 / 0.015 / 1.18e-04 | 0.015 / 0.015 / 0.022 | 0.028 |
| e8 | 2 | ucf | 1.000 | 1.96 | 1.96 / 1.96 / 1.96 | 0 / 2.11e-07 / 2.12e-05 | 1.74e-07 / 2.18e-07 / 3.30e-04 | 2.14e-05 |
| e8 | 1 | plain | 0.347 | 2.35 | 2.70 / 2.64 / 1.69 | 9.08e-03 / 0.015 / 9.08e-05 | 0.015 / 0.015 / 0.022 | 0.024 |
| e8 | 2 | plain | 1.000 | 1.96 | 1.96 / 1.96 / 1.96 | 3e-18 / 2e-15 / 2.00e-05 | 7e-13 / 3e-15 / 3.44e-04 | 2.00e-05 |
| e8 | 1 | mean | 0.356 | 2.35 | 2.70 / 2.66 / 1.70 | 0.011 / 0.015 / 9.68e-05 | 0.014 / 0.015 / 0.022 | 0.026 |
| e8 | 2 | mean | 1.000 | 1.96 | 1.96 / 1.96 / 1.96 | 0 / 2.07e-07 / 2.03e-05 | 1.99e-07 / 2.15e-07 / 3.36e-04 | 2.05e-05 |
| e10 | 1 | t12 | 0.238 | 2.42 | 2.70 / 2.30 / 2.26 | 0.062 / 1.28e-03 / 3.00e-03 | 0.094 / 0.028 / 0.016 | 0.066 |
| e10 | 2 | t12 | 1.000 | 1.00 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 | 0.092 / 0.021 / 8.79e-03 | 0 |
| e10 | 1 | R | 0.238 | 2.46 | 2.70 / 2.36 / 2.32 | 0.056 / 4.84e-04 / 3.53e-03 | 0.095 / 0.027 / 0.016 | 0.060 |
| e10 | 2 | R | 1.000 | 1.00 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 | 0.092 / 0.021 / 8.63e-03 | 0 |
| e10 | 1 | R25 | 0.238 | 2.41 | 2.70 / 2.29 / 2.25 | 0.062 / 4.21e-04 / 2.91e-03 | 0.094 / 0.027 / 0.016 | 0.066 |
| e10 | 2 | R25 | 1.000 | 1.00 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 | 0.092 / 0.021 / 8.81e-03 | 0 |
| e10 | 1 | w6000 | 0.238 | 2.42 | 2.70 / 2.30 / 2.26 | 0.062 / 1.25e-03 / 3.00e-03 | 0.094 / 0.028 / 0.016 | 0.066 |
| e10 | 2 | w6000 | 1.000 | 1.00 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 | 0.092 / 0.021 / 8.78e-03 | 0 |
| e10 | 1 | plain | 0.238 | 2.43 | 2.70 / 2.32 / 2.28 | 0.060 / 3.34e-04 / 3.14e-03 | 0.094 / 0.027 / 0.016 | 0.064 |
| e10 | 2 | plain | 1.000 | 1.00 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 | 0.092 / 0.021 / 8.74e-03 | 0 |
| e10 | 1 | e16 | 0.238 | 2.41 | 2.70 / 2.28 / 2.25 | 0.063 / 4.10e-04 / 2.88e-03 | 0.094 / 0.027 / 0.016 | 0.066 |
| e10 | 2 | e16 | 1.000 | 1.00 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 | 0.092 / 0.021 / 8.81e-03 | 0 |
| e10 | 1 | mean | 0.238 | 2.43 | 2.70 / 2.31 / 2.27 | 0.061 / 2.88e-04 / 3.07e-03 | 0.094 / 0.027 / 0.016 | 0.064 |
| e10 | 2 | mean | 1.000 | 1.00 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 | 0.092 / 0.021 / 8.76e-03 | 0 |

### P3 re-read: E16's crawlers and cyclers at each strategy, joined on keys

Keys: the unlabelled and the labelled 2-thread builds number e10's 991,951 infosets identically; topic 12's per-infoset file (its own binary, labelled, 2 threads) agrees on id, key, player and action count for 12,158 of its 12,158 rows; E16's 227 drifting infosets get keys with player and action count agreeing for 227.

Per class and strategy (medians over the class's infosets reached by both; pct = percentile among the same player's decisions with reach (own x cf) above 1e-6):

| label | class | reached | EVPI team | EVPI current | pct team | pct current | team worlds |
|---|---|---|---|---|---|---|---|
| t12 | crawler | 3 of 3 | 0.015 | 0.015 | 1.00 | 0.73 | 2.95 |
| t12 | cycler | 10 of 11 | 0 | 0.014 | 0.50 | 0.68 | 1.00 |
| t12 | other | 204 of 213 | 0 | 0.036 | 0.50 | 0.88 | 1.00 |
| R | crawler | 3 of 3 | 0.015 | 0.015 | 1.00 | 0.73 | 2.97 |
| R | cycler | 11 of 11 | 0 | 0.014 | 0.50 | 0.69 | 1.00 |
| R | other | 213 of 213 | 0 | 0.033 | 0.50 | 0.89 | 1.00 |
| R25 | crawler | 3 of 3 | 0.015 | 0.015 | 1.00 | 0.73 | 2.95 |
| R25 | cycler | 11 of 11 | 0 | 0.014 | 0.50 | 0.69 | 1.00 |
| R25 | other | 213 of 213 | 0 | 0.033 | 0.50 | 0.88 | 1.00 |
| w6000 | crawler | 3 of 3 | 0.015 | 0.015 | 1.00 | 0.73 | 2.95 |
| w6000 | cycler | 10 of 11 | 0 | 0.014 | 0.50 | 0.69 | 1.00 |
| w6000 | other | 204 of 213 | 0 | 0.036 | 0.50 | 0.88 | 1.00 |
| plain | crawler | 3 of 3 | 0.015 | 0.015 | 1.00 | 0.72 | 2.96 |
| plain | cycler | 11 of 11 | 0 | 0.014 | 0.50 | 0.67 | 1.00 |
| plain | other | 213 of 213 | 0 | 0.033 | 0.50 | 0.88 | 1.00 |
| e16 | crawler | 3 of 3 | 0.015 | 0.015 | 1.00 | 0.72 | 2.95 |
| e16 | cycler | 11 of 11 | 0 | 0.014 | 0.50 | 0.68 | 1.00 |
| e16 | other | 213 of 213 | 0 | 0.033 | 0.50 | 0.88 | 1.00 |
| mean | crawler | 3 of 3 | 0.015 | 0.015 | 1.00 | 0.73 | 2.96 |
| mean | cycler | 11 of 11 | 0 | 0.014 | 0.50 | 0.68 | 1.00 |
| mean | other | 213 of 213 | 0 | 0.033 | 0.50 | 0.88 | 1.00 |

The three crawlers, one by one (EVPI team over the range; reach = own x cf):

| infoset | t12 EVPI team | R EVPI team | R25 EVPI team | w6000 EVPI team | plain EVPI team | e16 EVPI team | mean EVPI team | max/min | t12 reach | R reach | R25 reach | w6000 reach | plain reach | e16 reach | mean reach |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 365642 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 1.002 | 0.060 | 0.059 | 0.059 | 0.060 | 0.059 | 0.059 | 0.059 |
| 365676 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 1.002 | 0.060 | 0.059 | 0.059 | 0.060 | 0.059 | 0.059 | 0.059 |
| 365710 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 0.015 | 1.002 | 0.072 | 0.071 | 0.071 | 0.072 | 0.071 | 0.071 | 0.071 |

## Follow-up 3 (answered by topic 05's follow-up): Δv against G

Δv for P1 (results/f05-endgames-dv.csv, column dv_range) = 0.00338 of the range. G(team, 0) for e10's P1: topic 12's 0.0722, least over the base strategies 0.0671, least over all strategies and mixtures 0.0671 (R). Δv/G = 0.047 at topic 12's strategy, 0.050 against the base strategies' least, 0.050 against the G_min proxy.


## Follow-up 5: e2v2 as one number

Tree sizes from pokesim's full-width study logs (D:\claud-ssd-scratch\pokesim-strategy\fullwidth\runs\GAME-R.txt): e7 1,462,436 nodes / 154,938 infosets, e8 19,119,734 nodes / 1,489,078 infosets, e9 17,828,202 nodes / 1,451,952 infosets, e10 8,454,509 nodes / 991,951 infosets; sum 46,864,881 / 4,087,919. e2v2: 46,864,879 / 4,087,919.

Values for P1 at topic 12's strategies: e7 +0.315921, e8 -0.157509, e9 +0.064609, e10 -0.139406; their mean +0.020904; e2v2's composed strategy (pokesim's e2v2-composed-check.txt) +0.020898.

G for e2v2 = the mean over e7-e10 (G over the range). e7 and e9 from topic 12 (exact or at NashConv 0 / 2e-14); e8 and e10 at topic 12's strategy and as the least over follow-up 1's strategies and mixtures:

| P | kind | D | e7 | e8 (t12) | e8 (min) | e9 | e10 (t12) | e10 (min) | e2v2 at t12 | e2v2, min proxy |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | team | 0 | 0 | 0.031 | 0.026 | 0 | 0.072 | 0.067 | 0.026 | 0.023 |
| 1 | team | 1 | 0 | 0.022 | 0.019 | 0 | 8.92e-03 | 8.90e-03 | 7.77e-03 | 7.05e-03 |
| 1 | team | 2 | 0 | 3.76e-03 | 2.31e-03 | 0 | 8.91e-03 | 8.89e-03 | 3.17e-03 | 2.80e-03 |
| 1 | current | 0 | 0 | 0.079 | 0.076 | 0.021 | 0.120 | 0.120 | 0.055 | 0.054 |
| 1 | current | 1 | 0 | 0.059 | 0.056 | 0.013 | 0.078 | 0.078 | 0.038 | 0.037 |
| 1 | current | 2 | 0 | 0.032 | 0.026 | 0.011 | 0.018 | 0.018 | 0.015 | 0.014 |
| 1 | all | 0 | 0 | 0.103 | 0.099 | 0.021 | 0.121 | 0.120 | 0.061 | 0.060 |
| 1 | all | 1 | 0 | 0.064 | 0.058 | 0.013 | 0.079 | 0.078 | 0.039 | 0.037 |
| 1 | all | 2 | 0 | 0.034 | 0.028 | 0.011 | 0.028 | 0.028 | 0.018 | 0.017 |
| 2 | team | 0 | 0 | 3.19e-05 | 2.01e-05 | 0 | 0 | 0 | 7.96e-06 | 5.04e-06 |
| 2 | team | 1 | 0 | 3.19e-05 | 2.00e-05 | 0 | 0 | 0 | 7.96e-06 | 5.01e-06 |
| 2 | team | 2 | 0 | 3.18e-05 | 2.00e-05 | 0 | 0 | 0 | 7.96e-06 | 5.01e-06 |
| 2 | current | 0 | 0 | 2.97e-03 | 2.69e-03 | 0.080 | 0.145 | 0.145 | 0.057 | 0.057 |
| 2 | current | 1 | 0 | 2.97e-03 | 2.69e-03 | 0.019 | 0.071 | 0.070 | 0.023 | 0.023 |
| 2 | current | 2 | 0 | 5.70e-04 | 5.67e-04 | 0.018 | 0.024 | 0.024 | 0.011 | 0.010 |
| 2 | all | 0 | 0 | 2.97e-03 | 2.91e-03 | 0.080 | 0.145 | 0.145 | 0.057 | 0.057 |
| 2 | all | 1 | 0 | 2.97e-03 | 2.69e-03 | 0.019 | 0.071 | 0.070 | 0.023 | 0.023 |
| 2 | all | 2 | 0 | 5.70e-04 | 5.67e-04 | 0.018 | 0.024 | 0.024 | 0.011 | 0.010 |

## Follow-up 2: e10's root by team world

P1's first decision (one infoset, three histories: Swampert's fourth move). q = P1's value (payoffs in [-1, 1]) of each root action in each world with the strategy played below; clair = the same with P1's best response knowing the world from the root on; plain BR = P1's plain best response. Shares and G over the range.


**e16**: σ's mix at the root: Hydro Pump 0.686, switch to Jolteon 0.314. Uninformed best action under σ below: switch to Jolteon (gap to the next: 3.3e-07). Local EVPI 0.0627; knowing only Protect or not: 0.0627; G(team, 0) 0.0731; reveal report's G(team, 0) 0.146226, here 0.146226; plain BR -0.139397, here -0.139397; per-infoset file's EVPI team at the root 0.062725 (over the range), here 0.062725.

| world | p | q: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | clair best | G share | plain BR's value | clair value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Protect | 0.545 | -0.0774 | -0.2696 | -0.0975 | -0.2506 | -0.3074 | Hydro Pump | 1.000 | 1.000 | 0.314 | -0.0715 | -0.1833 | -0.0911 | -0.1367 | -0.3069 | Hydro Pump | 0.887 | -0.3093 | -0.0715 |
| Refresh | 0.273 | -0.2132 | -0.4028 | -0.2749 | -0.4026 | +0.0688 | switch to Jolteon | 0.000 | 0.000 | 0.421 | -0.2129 | -0.4019 | -0.2741 | -0.4015 | +0.0700 | switch to Jolteon | 0.013 | +0.0632 | +0.0700 |
| Ice Beam | 0.182 | -0.2148 | -0.4042 | -0.2766 | -0.4042 | +0.0521 | switch to Jolteon | 0.000 | 0.000 | 0.265 | -0.2148 | -0.4041 | -0.2759 | -0.4041 | +0.1469 | switch to Jolteon | 0.100 | +0.0665 | +0.1469 |

Plain best response's root action: switch to Jolteon; its root actions' values (deal-weighted, best response below): switch to Jolteon -0.139397, Hydro Pump -0.139409, HP Flying -0.174944.

**mean**: σ's mix at the root: Hydro Pump 0.685, switch to Jolteon 0.315. Uninformed best action under σ below: switch to Jolteon (gap to the next: 1.7e-06). Local EVPI 0.0610; knowing only Protect or not: 0.0610; G(team, 0) 0.0714; reveal report's G(team, 0) 0.142713, here 0.142713; plain BR -0.139400, here -0.139400; per-infoset file's EVPI team at the root 0.060989 (over the range), here 0.060989.

| world | p | q: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | clair best | G share | plain BR's value | clair value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Protect | 0.545 | -0.0796 | -0.2429 | -0.0984 | -0.2163 | -0.3032 | Hydro Pump | 1.000 | 1.000 | 0.315 | -0.0731 | -0.1906 | -0.0929 | -0.1686 | -0.3021 | Hydro Pump | 0.885 | -0.3046 | -0.0731 |
| Refresh | 0.273 | -0.2089 | -0.3882 | -0.2703 | -0.3972 | +0.0576 | switch to Jolteon | 0.000 | 0.000 | 0.409 | -0.2076 | -0.3855 | -0.2695 | -0.3953 | +0.0607 | switch to Jolteon | 0.013 | +0.0540 | +0.0607 |
| Ice Beam | 0.182 | -0.2146 | -0.3939 | -0.2764 | -0.4040 | +0.0564 | switch to Jolteon | 0.000 | 0.000 | 0.277 | -0.2146 | -0.3926 | -0.2758 | -0.4039 | +0.1466 | switch to Jolteon | 0.102 | +0.0662 | +0.1466 |

Plain best response's root action: switch to Jolteon; its root actions' values (deal-weighted, best response below): switch to Jolteon -0.139400, Hydro Pump -0.139408, HP Flying -0.174792.

**plain**: σ's mix at the root: Hydro Pump 0.686, switch to Jolteon 0.314. Uninformed best action under σ below: switch to Jolteon (gap to the next: 4.1e-07). Local EVPI 0.0602; knowing only Protect or not: 0.0602; G(team, 0) 0.0707; reveal report's G(team, 0) 0.141371, here 0.141371; plain BR -0.139399, here -0.139399; per-infoset file's EVPI team at the root 0.060202 (over the range), here 0.060202.

| world | p | q: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | clair best | G share | plain BR's value | clair value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Protect | 0.545 | -0.0804 | -0.2623 | -0.0998 | -0.2288 | -0.3011 | Hydro Pump | 1.000 | 1.000 | 0.314 | -0.0737 | -0.1828 | -0.0963 | -0.1440 | -0.3003 | Hydro Pump | 0.884 | -0.3028 | -0.0737 |
| Refresh | 0.273 | -0.2072 | -0.3949 | -0.2683 | -0.3952 | +0.0545 | switch to Jolteon | 0.000 | 0.000 | 0.406 | -0.2055 | -0.3908 | -0.2675 | -0.3914 | +0.0568 | switch to Jolteon | 0.013 | +0.0501 | +0.0568 |
| Ice Beam | 0.182 | -0.2148 | -0.4018 | -0.2766 | -0.4042 | +0.0549 | switch to Jolteon | 0.000 | 0.000 | 0.279 | -0.2148 | -0.4013 | -0.2759 | -0.4041 | +0.1469 | switch to Jolteon | 0.103 | +0.0665 | +0.1469 |

Plain best response's root action: switch to Jolteon; its root actions' values (deal-weighted, best response below): switch to Jolteon -0.139399, Hydro Pump -0.139408, HP Flying -0.176256.

**R**: σ's mix at the root: Hydro Pump 0.686, switch to Jolteon 0.314. Uninformed best action under σ below: switch to Jolteon (gap to the next: 3.1e-07). Local EVPI 0.0562; knowing only Protect or not: 0.0562; G(team, 0) 0.0671; reveal report's G(team, 0) 0.134280, here 0.134280; plain BR -0.139397, here -0.139397; per-infoset file's EVPI team at the root 0.056166 (over the range), here 0.056166.

| world | p | q: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | clair best | G share | plain BR's value | clair value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Protect | 0.545 | -0.0849 | -0.2336 | -0.1042 | -0.2198 | -0.2908 | Hydro Pump | 1.000 | 1.000 | 0.314 | -0.0771 | -0.2122 | -0.1010 | -0.1821 | -0.2903 | Hydro Pump | 0.878 | -0.2932 | -0.0771 |
| Refresh | 0.273 | -0.1982 | -0.3764 | -0.2586 | -0.3841 | +0.0361 | switch to Jolteon | 0.000 | 0.000 | 0.390 | -0.1944 | -0.3725 | -0.2576 | -0.3798 | +0.0375 | switch to Jolteon | 0.013 | +0.0308 | +0.0375 |
| Ice Beam | 0.182 | -0.2148 | -0.3932 | -0.2766 | -0.4042 | +0.0516 | switch to Jolteon | 0.000 | 0.000 | 0.296 | -0.2148 | -0.3915 | -0.2759 | -0.4041 | +0.1469 | switch to Jolteon | 0.109 | +0.0665 | +0.1469 |

Plain best response's root action: switch to Jolteon; its root actions' values (deal-weighted, best response below): switch to Jolteon -0.139397, Hydro Pump -0.139409, HP Flying -0.176393.

**R25**: σ's mix at the root: Hydro Pump 0.686, switch to Jolteon 0.314. Uninformed best action under σ below: switch to Jolteon (gap to the next: 3.7e-07). Local EVPI 0.0625; knowing only Protect or not: 0.0625; G(team, 0) 0.0729; reveal report's G(team, 0) 0.145808, here 0.145808; plain BR -0.139397, here -0.139397; per-infoset file's EVPI team at the root 0.062484 (over the range), here 0.062484.

| world | p | q: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | clair best | G share | plain BR's value | clair value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Protect | 0.545 | -0.0776 | -0.2440 | -0.0964 | -0.2026 | -0.3067 | Hydro Pump | 1.000 | 1.000 | 0.314 | -0.0717 | -0.2004 | -0.0906 | -0.1825 | -0.3063 | Hydro Pump | 0.887 | -0.3088 | -0.0717 |
| Refresh | 0.273 | -0.2127 | -0.4022 | -0.2744 | -0.4016 | +0.0677 | switch to Jolteon | 0.000 | 0.000 | 0.420 | -0.2122 | -0.4016 | -0.2737 | -0.4013 | +0.0689 | switch to Jolteon | 0.013 | +0.0620 | +0.0689 |
| Ice Beam | 0.182 | -0.2148 | -0.4042 | -0.2766 | -0.4042 | +0.0519 | switch to Jolteon | 0.000 | 0.000 | 0.266 | -0.2148 | -0.4041 | -0.2760 | -0.4041 | +0.1469 | switch to Jolteon | 0.100 | +0.0665 | +0.1469 |

Plain best response's root action: switch to Jolteon; its root actions' values (deal-weighted, best response below): switch to Jolteon -0.139397, Hydro Pump -0.139409, HP Flying -0.174557.

**t12**: σ's mix at the root: Hydro Pump 0.684, switch to Jolteon 0.316. Uninformed best action under σ below: switch to Jolteon (gap to the next: 1.4e-06). Local EVPI 0.0622; knowing only Protect or not: 0.0622; G(team, 0) 0.0722; reveal report's G(team, 0) 0.144425, here 0.144425; plain BR -0.139403, here -0.139403; per-infoset file's EVPI team at the root 0.062170 (over the range), here 0.062170.

| world | p | q: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | clair best | G share | plain BR's value | clair value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Protect | 0.545 | -0.0785 | -0.1820 | -0.0875 | -0.1819 | -0.3065 | Hydro Pump | 1.000 | 1.000 | 0.316 | -0.0723 | -0.1820 | -0.0873 | -0.1819 | -0.3044 | Hydro Pump | 0.886 | -0.3069 | -0.0723 |
| Refresh | 0.273 | -0.2110 | -0.3732 | -0.2725 | -0.3992 | +0.0594 | switch to Jolteon | 0.000 | 0.000 | 0.406 | -0.2101 | -0.3729 | -0.2716 | -0.3988 | +0.0651 | switch to Jolteon | 0.013 | +0.0582 | +0.0651 |
| Ice Beam | 0.182 | -0.2148 | -0.3778 | -0.2763 | -0.4041 | +0.0635 | switch to Jolteon | 0.000 | 0.000 | 0.279 | -0.2148 | -0.3778 | -0.2759 | -0.4041 | +0.1469 | switch to Jolteon | 0.101 | +0.0665 | +0.1469 |

Plain best response's root action: switch to Jolteon; its root actions' values (deal-weighted, best response below): switch to Jolteon -0.139403, Hydro Pump -0.139406, HP Flying -0.172270.

**w6000**: σ's mix at the root: Hydro Pump 0.684, switch to Jolteon 0.316. Uninformed best action under σ below: Hydro Pump (gap to the next: 3.9e-10). Local EVPI 0.0622; knowing only Protect or not: 0.0622; G(team, 0) 0.0721; reveal report's G(team, 0) 0.144204, here 0.144204; plain BR -0.139405, here -0.139405; per-infoset file's EVPI team at the root 0.062173 (over the range), here 0.062173.

| world | p | q: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: Hydro Pump | Earthquake | HP Flying | Dragon Dance | switch to Jolteon | clair best | G share | plain BR's value | clair value |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Protect | 0.545 | -0.0786 | -0.1821 | -0.0876 | -0.1820 | -0.3066 | Hydro Pump | 0.000 | 1.000 | 0.316 | -0.0724 | -0.1821 | -0.0874 | -0.1820 | -0.3041 | Hydro Pump | 0.880 | -0.3050 | -0.0724 |
| Refresh | 0.273 | -0.2113 | -0.3736 | -0.2729 | -0.3996 | +0.0591 | switch to Jolteon | 0.593 | 0.000 | 0.406 | -0.2105 | -0.3733 | -0.2720 | -0.3992 | +0.0658 | switch to Jolteon | 0.004 | +0.0637 | +0.0658 |
| Ice Beam | 0.182 | -0.2139 | -0.3769 | -0.2754 | -0.4030 | +0.0643 | switch to Jolteon | 0.407 | 0.000 | 0.278 | -0.2137 | -0.3768 | -0.2749 | -0.4029 | +0.1449 | switch to Jolteon | 0.116 | +0.0527 | +0.1449 |

Plain best response's root action: switch to Jolteon; its root actions' values (deal-weighted, best response below): switch to Jolteon -0.139405, Hydro Pump -0.139405, HP Flying -0.172277.

### E16's crawlers and cyclers: the strategies' own play there

Action probabilities (pokesim's order at the infoset) at each strategy, with the infoset's EVPI team (over the range) and own reach; infosets matched on keys.

| infoset | class | P | label | own reach | cf reach | EVPI team | probabilities |
|---|---|---|---|---|---|---|---|
| 365642 | crawler | 1 | e16 | 0.314 | 0.189 | 0.015 | 0.000 0.180 0.410 0.000 0.410 |
| 365642 | crawler | 1 | mean | 0.315 | 0.189 | 0.015 | 0.000 0.441 0.280 0.000 0.280 |
| 365642 | crawler | 1 | plain | 0.314 | 0.189 | 0.015 | 0.000 0.338 0.331 0.000 0.331 |
| 365642 | crawler | 1 | R | 0.314 | 0.189 | 0.015 | 0.000 0.150 0.425 0.000 0.425 |
| 365642 | crawler | 1 | R25 | 0.314 | 0.189 | 0.015 | 0.000 0.164 0.418 0.000 0.418 |
| 365642 | crawler | 1 | t12 | 0.316 | 0.189 | 0.015 | 0.000 0.827 0.086 0.000 0.086 |
| 365642 | crawler | 1 | w6000 | 0.316 | 0.189 | 0.015 | 0.000 0.979 0.010 0.000 0.010 |
| 365676 | crawler | 1 | e16 | 0.314 | 0.189 | 0.015 | 0.000 0.180 0.410 0.000 0.410 |
| 365676 | crawler | 1 | mean | 0.315 | 0.189 | 0.015 | 0.000 0.441 0.280 0.000 0.280 |
| 365676 | crawler | 1 | plain | 0.314 | 0.189 | 0.015 | 0.000 0.338 0.331 0.000 0.331 |
| 365676 | crawler | 1 | R | 0.314 | 0.189 | 0.015 | 0.000 0.150 0.425 0.000 0.425 |
| 365676 | crawler | 1 | R25 | 0.314 | 0.189 | 0.015 | 0.000 0.164 0.418 0.000 0.418 |
| 365676 | crawler | 1 | t12 | 0.316 | 0.189 | 0.015 | 0.000 0.828 0.086 0.000 0.086 |
| 365676 | crawler | 1 | w6000 | 0.316 | 0.189 | 0.015 | 0.000 0.980 0.010 0.000 0.010 |
| 365710 | crawler | 1 | e16 | 0.314 | 0.227 | 0.015 | 0.000 0.180 0.410 0.000 0.410 |
| 365710 | crawler | 1 | mean | 0.315 | 0.227 | 0.015 | 0.000 0.441 0.280 0.000 0.280 |
| 365710 | crawler | 1 | plain | 0.314 | 0.227 | 0.015 | 0.000 0.338 0.331 0.000 0.331 |
| 365710 | crawler | 1 | R | 0.314 | 0.227 | 0.015 | 0.000 0.150 0.425 0.000 0.425 |
| 365710 | crawler | 1 | R25 | 0.314 | 0.227 | 0.015 | 0.000 0.164 0.418 0.000 0.418 |
| 365710 | crawler | 1 | t12 | 0.316 | 0.227 | 0.015 | 0.000 0.827 0.086 0.000 0.086 |
| 365710 | crawler | 1 | w6000 | 0.316 | 0.227 | 0.015 | 0.000 0.979 0.010 0.000 0.010 |
| 51359 | cycler | 1 | e16 | 0.668 | 1.20e-04 | 2.40e-04 | 0.000 0.206 0.356 0.000 0.438 |
| 51359 | cycler | 1 | mean | 0.667 | 1.20e-04 | 1.70e-03 | 0.000 0.182 0.379 0.000 0.438 |
| 51359 | cycler | 1 | plain | 0.668 | 1.20e-04 | 2.37e-03 | 0.000 0.233 0.329 0.000 0.438 |
| 51359 | cycler | 1 | R | 0.668 | 1.20e-04 | 6.22e-03 | 0.000 0.103 0.458 0.000 0.438 |
| 51359 | cycler | 1 | R25 | 0.668 | 1.20e-04 | 1.50e-04 | 0.000 0.232 0.330 0.000 0.438 |
| 51359 | cycler | 1 | t12 | 0.666 | 1.20e-04 | 5.66e-04 | 0.000 0.160 0.401 0.000 0.438 |
| 51359 | cycler | 1 | w6000 | 0.666 | 1.20e-04 | 6.20e-04 | 0.000 0.160 0.401 0.000 0.438 |
| 51394 | cycler | 1 | e16 | 0.668 | 1.20e-04 | 2.46e-04 | 0.000 0.200 0.350 0.000 0.451 |
| 51394 | cycler | 1 | mean | 0.667 | 1.20e-04 | 1.74e-03 | 0.000 0.184 0.365 0.000 0.451 |
| 51394 | cycler | 1 | plain | 0.668 | 1.20e-04 | 2.43e-03 | 0.000 0.225 0.325 0.000 0.451 |
| 51394 | cycler | 1 | R | 0.668 | 1.20e-04 | 6.38e-03 | 0.000 0.108 0.441 0.000 0.451 |
| 51394 | cycler | 1 | R25 | 0.668 | 1.20e-04 | 1.54e-04 | 0.000 0.209 0.340 0.000 0.451 |
| 51394 | cycler | 1 | t12 | 0.666 | 1.20e-04 | 5.80e-04 | 0.000 0.181 0.368 0.000 0.451 |
| 51394 | cycler | 1 | w6000 | 0.666 | 1.20e-04 | 6.35e-04 | 0.000 0.181 0.368 0.000 0.451 |
| 55912 | cycler | 1 | e16 | 0.686 | 1.95e-03 | 4.51e-06 | 0.994 0.000 0.000 0.000 0.006 |
| 55912 | cycler | 1 | mean | 0.685 | 1.95e-03 | 0 | 0.994 0.000 0.000 0.000 0.006 |
| 55912 | cycler | 1 | plain | 0.686 | 1.95e-03 | 3.79e-05 | 0.994 0.000 0.000 0.000 0.006 |
| 55912 | cycler | 1 | R | 0.686 | 1.95e-03 | 2.56e-12 | 0.994 0.000 0.000 0.000 0.006 |
| 55912 | cycler | 1 | R25 | 0.686 | 1.95e-03 | 6.09e-06 | 0.994 0.000 0.000 0.000 0.006 |
| 55912 | cycler | 1 | t12 | 0.684 | 1.95e-03 | 2.51e-05 | 0.994 0.000 0.000 0.000 0.006 |
| 55912 | cycler | 1 | w6000 | 0.684 | 1.95e-03 | 3.61e-05 | 0.994 0.000 0.000 0.000 0.006 |
| 58293 | cycler | 1 | e16 | 3.87e-03 | 2.52e-06 | 0 | 0.000 0.000 0.166 0.669 0.166 |
| 58293 | cycler | 1 | mean | 3.88e-03 | 1.12e-06 | 0 | 0.000 0.000 0.170 0.661 0.170 |
| 58293 | cycler | 1 | plain | 3.88e-03 | 2.16e-06 | 0 | 0.000 0.000 0.180 0.639 0.180 |
| 58293 | cycler | 1 | R | 3.89e-03 | 2.04e-06 | 3.87e-05 | 0.000 0.000 0.154 0.692 0.154 |
| 58293 | cycler | 1 | R25 | 3.88e-03 | 3.10e-11 | 6.01e-08 | 0.000 0.000 0.168 0.664 0.168 |
| 58293 | cycler | 1 | t12 |  |  |  | 0.000 0.000 0.175 0.651 0.175 |
| 58293 | cycler | 1 | w6000 |  |  |  | 0.000 0.000 0.175 0.651 0.175 |
| 70108 | cycler | 1 | e16 | 0.686 | 1.95e-03 | 0 | 0.989 0.000 0.000 0.000 0.011 |
| 70108 | cycler | 1 | mean | 0.685 | 1.95e-03 | 3.30e-05 | 0.989 0.000 0.000 0.000 0.011 |
| 70108 | cycler | 1 | plain | 0.686 | 1.95e-03 | 6.33e-06 | 0.989 0.000 0.000 0.000 0.011 |
| 70108 | cycler | 1 | R | 0.686 | 1.95e-03 | 2.46e-05 | 0.989 0.000 0.000 0.000 0.011 |
| 70108 | cycler | 1 | R25 | 0.686 | 1.95e-03 | 1.65e-05 | 0.989 0.000 0.000 0.000 0.011 |
| 70108 | cycler | 1 | t12 | 0.684 | 1.95e-03 | 7.60e-05 | 0.989 0.000 0.000 0.000 0.011 |
| 70108 | cycler | 1 | w6000 | 0.684 | 1.95e-03 | 8.68e-05 | 0.989 0.000 0.000 0.000 0.011 |
| 50928 | cycler | 2 | e16 | 0.647 | 1.71e-03 | 0 | 0.501 0.000 0.000 0.182 0.317 |
| 50928 | cycler | 2 | mean | 0.639 | 1.71e-03 | 0 | 0.502 0.000 0.000 0.180 0.318 |
| 50928 | cycler | 2 | plain | 0.636 | 1.71e-03 | 0 | 0.501 0.000 0.000 0.181 0.318 |
| 50928 | cycler | 2 | R | 0.619 | 1.71e-03 | 0 | 0.503 0.000 0.000 0.179 0.318 |
| 50928 | cycler | 2 | R25 | 0.646 | 1.71e-03 | 0 | 0.501 0.000 0.000 0.181 0.318 |
| 50928 | cycler | 2 | t12 | 0.643 | 1.71e-03 | 0 | 0.503 0.000 0.000 0.178 0.318 |
| 50928 | cycler | 2 | w6000 | 0.642 | 1.71e-03 | 0 | 0.503 0.000 0.000 0.178 0.318 |
| 51360 | cycler | 2 | e16 | 0.205 | 3.91e-04 | 0 | 0.000 0.096 0.000 0.904 0.000 |
| 51360 | cycler | 2 | mean | 0.203 | 3.91e-04 | 0 | 0.000 0.086 0.000 0.914 0.000 |
| 51360 | cycler | 2 | plain | 0.202 | 3.91e-04 | 0 | 0.000 0.082 0.000 0.918 0.000 |
| 51360 | cycler | 2 | R | 0.197 | 3.91e-04 | 0 | 0.000 0.056 0.000 0.944 0.000 |
| 51360 | cycler | 2 | R25 | 0.205 | 3.91e-04 | 0 | 0.000 0.096 0.000 0.904 0.000 |
| 51360 | cycler | 2 | t12 | 0.205 | 3.90e-04 | 0 | 0.000 0.093 0.000 0.907 0.000 |
| 51360 | cycler | 2 | w6000 | 0.205 | 3.90e-04 | 0 | 0.000 0.093 0.000 0.907 0.000 |
| 51395 | cycler | 2 | e16 | 0.205 | 3.91e-04 | 0 | 0.000 0.093 0.000 0.907 0.000 |
| 51395 | cycler | 2 | mean | 0.203 | 3.91e-04 | 0 | 0.000 0.084 0.000 0.916 0.000 |
| 51395 | cycler | 2 | plain | 0.202 | 3.91e-04 | 0 | 0.000 0.080 0.000 0.920 0.000 |
| 51395 | cycler | 2 | R | 0.197 | 3.91e-04 | 0 | 0.000 0.054 0.000 0.946 0.000 |
| 51395 | cycler | 2 | R25 | 0.205 | 3.91e-04 | 0 | 0.000 0.094 0.000 0.906 0.000 |
| 51395 | cycler | 2 | t12 | 0.205 | 3.90e-04 | 0 | 0.000 0.091 0.000 0.909 0.000 |
| 51395 | cycler | 2 | w6000 | 0.205 | 3.90e-04 | 0 | 0.000 0.091 0.000 0.909 0.000 |
| 55913 | cycler | 2 | e16 | 0.647 | 2.06e-03 | 0 | 0.474 0.000 0.000 0.524 0.001 |
| 55913 | cycler | 2 | mean | 0.639 | 2.05e-03 | 0 | 0.475 0.000 0.000 0.525 0.001 |
| 55913 | cycler | 2 | plain | 0.636 | 2.05e-03 | 0 | 0.474 0.000 0.000 0.525 0.001 |
| 55913 | cycler | 2 | R | 0.619 | 2.06e-03 | 0 | 0.475 0.000 0.000 0.524 0.001 |
| 55913 | cycler | 2 | R25 | 0.646 | 2.06e-03 | 0 | 0.475 0.000 0.000 0.525 0.000 |
| 55913 | cycler | 2 | t12 | 0.643 | 2.05e-03 | 0 | 0.475 0.000 0.000 0.525 0.000 |
| 55913 | cycler | 2 | w6000 | 0.642 | 2.05e-03 | 0 | 0.475 0.000 0.000 0.525 0.000 |
| 421217 | cycler | 2 | e16 | 5.75e-03 | 1.03e-03 | 0 | 0.482 0.000 0.000 0.517 0.001 |
| 421217 | cycler | 2 | mean | 0.022 | 1.03e-03 | 0 | 0.466 0.000 0.000 0.533 0.001 |
| 421217 | cycler | 2 | plain | 0.028 | 1.03e-03 | 0 | 0.487 0.000 0.000 0.512 0.001 |
| 421217 | cycler | 2 | R | 0.062 | 1.03e-03 | 0 | 0.456 0.000 0.000 0.543 0.001 |
| 421217 | cycler | 2 | R25 | 7.72e-03 | 1.03e-03 | 0 | 0.482 0.000 0.000 0.518 0.000 |
| 421217 | cycler | 2 | t12 | 0.014 | 1.03e-03 | 0 | 0.459 0.000 0.000 0.541 0.000 |
| 421217 | cycler | 2 | w6000 | 0.013 | 1.02e-03 | 0 | 0.459 0.000 0.000 0.541 0.000 |
| 429429 | cycler | 2 | e16 | 5.75e-03 | 1.03e-03 | 0 | 0.416 0.000 0.000 0.584 0.000 |
| 429429 | cycler | 2 | mean | 0.022 | 1.03e-03 | 0 | 0.406 0.000 0.000 0.594 0.000 |
| 429429 | cycler | 2 | plain | 0.028 | 1.03e-03 | 0 | 0.420 0.000 0.000 0.580 0.000 |
| 429429 | cycler | 2 | R | 0.062 | 1.03e-03 | 0 | 0.412 0.000 0.000 0.588 0.000 |
| 429429 | cycler | 2 | R25 | 7.72e-03 | 1.03e-03 | 0 | 0.404 0.000 0.000 0.596 0.000 |
| 429429 | cycler | 2 | t12 | 0.014 | 1.03e-03 | 0 | 0.375 0.000 0.000 0.625 0.000 |
| 429429 | cycler | 2 | w6000 | 0.013 | 1.02e-03 | 0 | 0.375 0.000 0.000 0.625 0.000 |
