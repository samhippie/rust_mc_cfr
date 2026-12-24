# Topic 45, part 2, tables

Written by `experiments/t45_part2.py tables`; how each number is made is described there and in `t45_runs.py`. Games by their seed, `signal:seed=`.

**Runs with a reading that is nan or not positive:** none.

**Seeds complete for all three variants:** 4 on 18 games.

## Ratios of levels

| Games | Ratio | Value | 90% band, games and seeds | Standard error of ln over seeds alone | Above 1 | Without the most extreme game | Median over seeds |
|---|---|---|---|---|---|---|---|
| the 18 | net / netw50 | **1.010** | 0.95 to 1.07 | 0.026 | 11 of 18 | 1.023 (85726) | 1.021 |
| the 18 | netw50 / netmean | **1.043** | 1.01 to 1.08 | 0.016 | 17 of 18 | 1.032 (39293) | 1.038 |
| the 18 | net / netmean | **1.053** | 0.99 to 1.12 | 0.028 | 12 of 18 | 1.068 (85726) | 1.038 |
| part 1's six | net / netw50 | **1.016** | 0.80 to 1.21 | 0.123 | 4 of 6 | 1.097 (11336) | 0.947 |
| part 1's six | netw50 / netmean | **1.076** | 1.01 to 1.22 | 0.059 | 6 of 6 | 1.025 (11336) | 1.022 |
| part 1's six | net / netmean | **1.094** | 0.91 to 1.28 | 0.110 | 4 of 6 | 1.064 (91737) | 1.068 |
| all 24 | net / netw50 | **1.011** | 0.94 to 1.08 | 0.036 | 15 of 24 | 1.028 (11336) | 1.002 |
| all 24 | netw50 / netmean | **1.051** | 1.02 to 1.10 | 0.019 | 23 of 24 | 1.039 (11336) | 1.034 |
| all 24 | net / netmean | **1.063** | 1.00 to 1.13 | 0.035 | 16 of 24 | 1.074 (85726) | 1.046 |

Part 1's six with the seeds `netw50` has, 1 to 4. With all of part 1's seeds net / netmean is 1.089 there.

## Verdicts by rule

| Prediction | Ratio | Verdict |
|---|---|---|
| P4 | net / netw50 1.010, above 1 on 11 of 18 | **against** |
| P5 | netw50 / netmean 1.043, above 1 on 17 of 18 | **confirmed** |

## Jumps (amendment 20, no verdict)

*Ends high:* level more than 3 times the median of the game's runs. *Jumps on the way:* a period's mean level more than twice that of the period before, from pass 300 on.

| Games | Variant | Runs | End high | On games | Jump on the way | Jumps in all | On games |
|---|---|---|---|---|---|---|---|
| the 18 | net | 72 | 0 | 0 | 12 | 14 | 6 (85726, 45055, 25286, 35546, 30423, 29985) |
| the 18 | netmean | 72 | 0 | 0 | 13 | 16 | 5 (85726, 45055, 25286, 35546, 30423) |
| the 18 | netw50 | 72 | 0 | 0 | 11 | 15 | 5 (85726, 45055, 25286, 35546, 30423) |
| part 1's six | net | 24 | 1 | 1 (11336) | 0 | 0 | 0 |
| part 1's six | netmean | 24 | 1 | 1 (11336) | 0 | 0 | 0 |
| part 1's six | netw50 | 24 | 2 | 1 (11336) | 1 | 1 | 1 (11336) |

| Games | What | Game | Variant | Seed | Size |
|---|---|---|---|---|---|
| the 18 | jumps on the way | 85726 | net | 1 | after pass 500, 3.1 times |
| the 18 | jumps on the way | 85726 | net | 1 | after pass 600, 3.3 times |
| the 18 | jumps on the way | 85726 | net | 4 | after pass 600, 2.3 times |
| the 18 | jumps on the way | 85726 | net | 4 | after pass 700, 2.6 times |
| the 18 | jumps on the way | 45055 | net | 1 | after pass 400, 2.6 times |
| the 18 | jumps on the way | 45055 | net | 2 | after pass 400, 3.9 times |
| the 18 | jumps on the way | 45055 | net | 3 | after pass 400, 3.0 times |
| the 18 | jumps on the way | 45055 | net | 4 | after pass 400, 2.3 times |
| the 18 | jumps on the way | 25286 | net | 1 | after pass 400, 3.3 times |
| the 18 | jumps on the way | 25286 | net | 4 | after pass 500, 2.9 times |
| the 18 | jumps on the way | 35546 | net | 3 | after pass 500, 2.1 times |
| the 18 | jumps on the way | 35546 | net | 4 | after pass 500, 2.3 times |
| the 18 | jumps on the way | 30423 | net | 2 | after pass 500, 2.0 times |
| the 18 | jumps on the way | 29985 | net | 4 | after pass 600, 2.1 times |
| the 18 | jumps on the way | 85726 | netmean | 1 | after pass 500, 5.5 times |
| the 18 | jumps on the way | 85726 | netmean | 1 | after pass 600, 2.2 times |
| the 18 | jumps on the way | 85726 | netmean | 2 | after pass 600, 2.1 times |
| the 18 | jumps on the way | 85726 | netmean | 4 | after pass 600, 2.0 times |
| the 18 | jumps on the way | 85726 | netmean | 2 | after pass 700, 2.4 times |
| the 18 | jumps on the way | 85726 | netmean | 4 | after pass 700, 3.1 times |
| the 18 | jumps on the way | 45055 | netmean | 1 | after pass 400, 2.5 times |
| the 18 | jumps on the way | 45055 | netmean | 2 | after pass 400, 3.4 times |
| the 18 | jumps on the way | 45055 | netmean | 3 | after pass 400, 3.1 times |
| the 18 | jumps on the way | 45055 | netmean | 4 | after pass 400, 2.1 times |
| the 18 | jumps on the way | 25286 | netmean | 1 | after pass 400, 2.1 times |
| the 18 | jumps on the way | 25286 | netmean | 4 | after pass 500, 2.4 times |
| the 18 | jumps on the way | 35546 | netmean | 3 | after pass 500, 2.1 times |
| the 18 | jumps on the way | 35546 | netmean | 2 | after pass 600, 2.4 times |
| the 18 | jumps on the way | 30423 | netmean | 1 | after pass 500, 2.1 times |
| the 18 | jumps on the way | 30423 | netmean | 2 | after pass 500, 2.0 times |
| the 18 | jumps on the way | 85726 | netw50 | 1 | after pass 500, 4.6 times |
| the 18 | jumps on the way | 85726 | netw50 | 1 | after pass 600, 2.6 times |
| the 18 | jumps on the way | 85726 | netw50 | 2 | after pass 700, 2.2 times |
| the 18 | jumps on the way | 85726 | netw50 | 4 | after pass 700, 3.2 times |
| the 18 | jumps on the way | 45055 | netw50 | 1 | after pass 300, 2.3 times |
| the 18 | jumps on the way | 45055 | netw50 | 4 | after pass 300, 2.0 times |
| the 18 | jumps on the way | 45055 | netw50 | 1 | after pass 400, 2.2 times |
| the 18 | jumps on the way | 45055 | netw50 | 2 | after pass 400, 3.3 times |
| the 18 | jumps on the way | 45055 | netw50 | 3 | after pass 400, 3.2 times |
| the 18 | jumps on the way | 45055 | netw50 | 4 | after pass 400, 2.2 times |
| the 18 | jumps on the way | 25286 | netw50 | 1 | after pass 400, 2.8 times |
| the 18 | jumps on the way | 25286 | netw50 | 4 | after pass 400, 2.1 times |
| the 18 | jumps on the way | 25286 | netw50 | 4 | after pass 500, 2.4 times |
| the 18 | jumps on the way | 35546 | netw50 | 4 | after pass 600, 2.0 times |
| the 18 | jumps on the way | 30423 | netw50 | 2 | after pass 500, 2.0 times |
| part 1's six | ends high | 11336 | netw50 | 3 | 3.9 times the median |
| part 1's six | ends high | 11336 | netw50 | 4 | 5.1 times the median |
| part 1's six | ends high | 11336 | net | 2 | 4.3 times the median |
| part 1's six | ends high | 11336 | netmean | 4 | 5.7 times the median |
| part 1's six | jumps on the way | 11336 | netw50 | 4 | after pass 800, 2.8 times |

## By game

Ratios, then each variant's level over the exact update's, then `step_mixed`.

| Game | Set | Rank | Nodes | Infosets | Seeds | net / netw50 | netw50 / netmean | net / netmean | net, level | netmean, level | netw50, level | net, step | netmean, step | netw50, step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 68366 | the 18 | 10 | 6157 | 120 | 4 | 1.12 | 1.05 | 1.17 | 1.16 | 0.99 | 1.04 | 0.0142 | 0.0141 | 0.0141 |
| 65691 | the 18 | 12 | 3511 | 120 | 4 | 1.17 | 1.01 | 1.18 | 1.31 | 1.12 | 1.13 | 0.0153 | 0.0155 | 0.0154 |
| 34013 | the 18 | 17 | 757 | 160 | 4 | 0.86 | 1.06 | 0.91 | 3.46 | 3.80 | 4.01 | 0.0189 | 0.0189 | 0.0188 |
| 92021 | the 18 | 24 | 1981 | 384 | 4 | 1.06 | 1.04 | 1.11 | 2.55 | 2.30 | 2.40 | 0.0152 | 0.0154 | 0.0153 |
| 66549 | the 18 | 26 | 811 | 120 | 4 | 1.12 | 1.03 | 1.15 | 1.91 | 1.66 | 1.70 | 0.0186 | 0.0186 | 0.0185 |
| 35081 | the 18 | 28 | 3511 | 120 | 4 | 1.13 | 1.04 | 1.18 | 1.66 | 1.41 | 1.46 | 0.0186 | 0.0188 | 0.0186 |
| 85726 | the 18 | 29 | 4801 | 630 | 4 | 0.81 | 1.03 | 0.83 | 8.73 | 10.51 | 10.78 | 0.0165 | 0.0165 | 0.0164 |
| 45055 | the 18 | 30 | 9241 | 1160 | 4 | 1.02 | 1.11 | 1.13 | 16.51 | 14.55 | 16.17 | 0.0165 | 0.0167 | 0.0166 |
| 25284 | the 18 | 31 | 9577 | 208 | 4 | 1.16 | 1.04 | 1.20 | 1.57 | 1.31 | 1.35 | 0.0174 | 0.0177 | 0.0176 |
| 39499 | the 18 | 32 | 9451 | 288 | 4 | 1.02 | 1.02 | 1.04 | 1.09 | 1.06 | 1.08 | 0.0153 | 0.0152 | 0.0152 |
| 25286 | the 18 | 33 | 4801 | 630 | 4 | 0.85 | 1.18 | 1.00 | 3.42 | 3.43 | 4.04 | 0.0171 | 0.0171 | 0.0171 |
| 35546 | the 18 | 34 | 3781 | 240 | 4 | 0.97 | 0.88 | 0.85 | 6.30 | 7.41 | 6.52 | 0.0151 | 0.0149 | 0.0149 |
| 60568 | the 18 | 35 | 3781 | 240 | 4 | 1.25 | 1.01 | 1.26 | 1.52 | 1.21 | 1.22 | 0.0127 | 0.0126 | 0.0126 |
| 39293 | the 18 | 36 | 1981 | 384 | 4 | 0.90 | 1.24 | 1.12 | 3.60 | 3.22 | 4.01 | 0.0157 | 0.0157 | 0.0155 |
| 13655 | the 18 | 37 | 9451 | 288 | 4 | 1.04 | 1.02 | 1.06 | 3.51 | 3.32 | 3.38 | 0.0154 | 0.0153 | 0.0154 |
| 87111 | the 18 | 38 | 1981 | 384 | 4 | 1.00 | 1.05 | 1.05 | 2.08 | 1.97 | 2.07 | 0.0209 | 0.0210 | 0.0209 |
| 30423 | the 18 | 39 | 3781 | 704 | 4 | 0.97 | 1.00 | 0.97 | 2.67 | 2.75 | 2.76 | 0.0132 | 0.0134 | 0.0133 |
| 29985 | the 18 | 40 | 9451 | 288 | 4 | 0.86 | 1.03 | 0.89 | 1.49 | 1.68 | 1.73 | 0.0152 | 0.0151 | 0.0152 |
| 94266 | part 1 | 18 | 4411 | 40 | 4 | 1.08 | 1.01 | 1.08 | 1.06 | 0.98 | 0.98 | 0.0139 | 0.0139 | 0.0139 |
| 91737 | part 1 | 19 | 1801 | 260 | 4 | 1.23 | 1.02 | 1.26 | 5.39 | 4.28 | 4.37 | 0.0277 | 0.0281 | 0.0277 |
| 37633 | part 1 | 20 | 6157 | 56 | 4 | 0.96 | 1.01 | 0.97 | 0.94 | 0.97 | 0.98 | 0.0091 | 0.0091 | 0.0091 |
| 11336 | part 1 | 21 | 1009 | 360 | 4 | 0.70 | 1.37 | 0.96 | 1.53 | 1.60 | 2.20 | 0.0084 | 0.0085 | 0.0085 |
| 58237 | part 1 | 22 | 1801 | 260 | 4 | 1.06 | 1.05 | 1.12 | 3.49 | 3.12 | 3.28 | 0.0248 | 0.0250 | 0.0250 |
| 43233 | part 1 | 23 | 1873 | 208 | 4 | 1.17 | 1.04 | 1.22 | 3.35 | 2.75 | 2.87 | 0.0217 | 0.0218 | 0.0217 |

## Does the gain go with the size or with the lag? Rank correlations over games

Chance alone gives about 0.24 either way with 18 games and 0.21 with 24.

| Games | Gain | With the number of infosets | Lag from odd seeds, gain from even ones | The other way round | Mean of the two | Games with both halves |
|---|---|---|---|---|---|---|
| the 18 | net / netw50 | -0.57 | -0.59 | -0.46 | -0.52 | 18 |
| the 18 | net / netmean | -0.48 | -0.59 | -0.24 | -0.42 | 18 |
| all 24 | net / netw50 | -0.49 | -0.31 | -0.32 | -0.32 | 24 |
| all 24 | net / netmean | -0.32 | -0.23 | -0.14 | -0.19 | 24 |

**Repeated part:** `signal_seed_66549-netw50-1-4`, 604 lines, the same bit for bit without the seconds.

Seconds a run: net 24.4, netmean 24.4, netw50 24.1. 107.6 core-minutes in all.
