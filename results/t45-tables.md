# Topic 45, tables

Written by `experiments/t45_runs.py tables`; how each number is made is described there. Games by their seed, `signal:seed=`, from the lowest exact level up.

**Runs with a reading that is nan or not positive:** none.

## Ratios of levels

| Group | Ratio | Value | 90% band, games and seeds | Standard error of ln over seeds alone | By game | Above 1 | Without the most extreme game | Which | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| low | table03 / table | **2.548** | 2.26 to 2.87 | 0.046 | 3.15 2.63 1.98 2.71 2.30 2.69 | 6 of 6 | 2.680 | 35482 | 8 8 8 8 8 8 |
| low | own / table03 | **0.568** | 0.48 to 0.66 | 0.051 | 0.42 0.52 0.75 0.48 0.59 0.72 | 0 of 6 | 0.602 | 40228 | 8 8 8 8 8 8 |
| low | own / ownmean | **1.293** | 1.15 to 1.51 | 0.035 | 1.97 1.17 1.17 1.13 1.15 1.34 | 6 of 6 | 1.189 | 40228 | 8 8 8 8 8 8 |
| low | netmean / ownmean | **1.286** | 1.23 to 1.35 | 0.021 | 1.21 1.39 1.19 1.35 1.33 1.25 | 6 of 6 | 1.266 | 84636 | 8 8 8 8 8 8 |
| low | net / netmean | **1.392** | 1.24 to 1.55 | 0.044 | 1.72 1.35 1.11 1.35 1.51 1.39 | 6 of 6 | 1.456 | 35482 | 8 8 8 8 8 8 |
| low | table03 / table03mean | **1.420** | 1.21 to 1.71 | 0.042 | 2.29 1.46 1.05 1.26 1.34 1.38 | 6 of 6 | 1.290 | 40228 | 8 8 8 8 8 8 |
| low | net / netema | **0.688** | 0.58 to 0.81 | 0.040 | 0.46 0.76 0.57 0.88 0.87 0.70 | 0 of 6 | 0.745 | 40228 | 8 8 8 8 8 8 |
| ordinary | net / netmean | **1.089** | 0.91 to 1.27 | 0.107 | 1.08 1.22 0.98 0.96 1.12 1.22 | 4 of 6 | 1.118 | 11336 | 8 8 8 4 4 4 |
| ordinary | net / netema | **0.826** | 0.66 to 1.02 | 0.064 | 0.54 1.15 0.68 0.69 0.91 1.20 | 2 of 6 | 0.899 | 94266 | 8 8 8 4 4 4 |

Games, low: 40228 84636 35482 92571 62889 23030. Ordinary: 94266 91737 37633 11336 58237 43233.

## Verdicts by rule

| Prediction | Ratio | Verdict |
|---|---|---|
| P1 | table03/table 2.548, own/table03 0.568 | **undecided** |
| P2 | own/ownmean 1.293 | **confirmed** |
| P3 | netmean/ownmean 1.286 | **confirmed** |
|  | own/table03 by game between 0.8 and 1.25 | 0 of 6 |

## The last policy as reference over the mean policy, by game (low group)

| Game | table03 / table03mean | own / ownmean | net / netmean |
|---|---|---|---|
| 40228 | 2.29 | 1.97 | 1.72 |
| 84636 | 1.46 | 1.17 | 1.35 |
| 35482 | 1.05 | 1.17 | 1.11 |
| 92571 | 1.26 | 1.13 | 1.35 |
| 62889 | 1.34 | 1.15 | 1.51 |
| 23030 | 1.38 | 1.34 | 1.39 |
| *all six* | 1.420 | 1.293 | 1.392 |

## `step_mixed`: how far the policy at the mixed infosets moves in a pass, mean over seeds

| Game | table | table03 | table03mean | own | ownmean | net | netmean | netema |
|---|---|---|---|---|---|---|---|---|
| 40228 | 0.0044 | 0.0294 | 0.0301 | 0.0107 | 0.0106 | 0.0174 | 0.0174 | 0.0155 |
| 84636 | 0.0054 | 0.0351 | 0.0349 | 0.0254 | 0.0251 | 0.0325 | 0.0320 | 0.0366 |
| 35482 | 0.0071 | 0.0328 | 0.0338 | 0.0246 | 0.0243 | 0.0290 | 0.0295 | 0.0316 |
| 92571 | 0.0055 | 0.0373 | 0.0385 | 0.0252 | 0.0252 | 0.0332 | 0.0336 | 0.0376 |
| 62889 | 0.0049 | 0.0366 | 0.0379 | 0.0266 | 0.0266 | 0.0350 | 0.0350 | 0.0406 |
| 23030 | 0.0040 | 0.0238 | 0.0241 | 0.0175 | 0.0176 | 0.0202 | 0.0205 | 0.0184 |
| 94266 |  |  |  |  |  | 0.0139 | 0.0139 | 0.0136 |
| 91737 |  |  |  |  |  | 0.0272 | 0.0278 | 0.0274 |
| 37633 |  |  |  |  |  | 0.0092 | 0.0092 | 0.0092 |
| 11336 |  |  |  |  |  | 0.0084 | 0.0085 | 0.0085 |
| 58237 |  |  |  |  |  | 0.0248 | 0.0250 | 0.0247 |
| 43233 |  |  |  |  |  | 0.0217 | 0.0218 | 0.0215 |

### Does own over table03 go with their steps? (low group)

| Game | own / table03, level | own / table03, `step_mixed` |
|---|---|---|
| 40228 | 0.42 | 0.36 |
| 84636 | 0.52 | 0.72 |
| 35482 | 0.75 | 0.75 |
| 92571 | 0.48 | 0.67 |
| 62889 | 0.59 | 0.73 |
| 23030 | 0.72 | 0.73 |

Over 6 games, logarithms: correlation 0.71, by rank 1.00.

## Level over the exact update's, geometric mean of the seeds there are

| Game | Group | Rank | Exact | table | table03 | table03mean | own | ownmean | net | netmean | netema |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 40228 | low | 1 | 2.463e-04 | 3.22 | 10.13 | 4.42 | 4.31 | 2.19 | 4.57 | 2.66 | 9.84 |
| 84636 | low | 2 | 4.615e-04 | 1.65 | 4.32 | 2.96 | 2.27 | 1.93 | 3.62 | 2.69 | 4.77 |
| 35482 | low | 3 | 4.874e-04 | 1.60 | 3.16 | 3.01 | 2.37 | 2.03 | 2.69 | 2.42 | 4.71 |
| 92571 | low | 4 | 5.867e-04 | 1.46 | 3.95 | 3.13 | 1.90 | 1.68 | 3.06 | 2.27 | 3.49 |
| 62889 | low | 5 | 6.081e-04 | 1.35 | 3.11 | 2.31 | 1.82 | 1.58 | 3.17 | 2.11 | 3.66 |
| 23030 | low | 6 | 1.083e-03 | 1.23 | 3.30 | 2.40 | 2.37 | 1.77 | 3.08 | 2.21 | 4.42 |
| 94266 | ordinary | 18 | 2.379e-03 |  |  |  |  |  | 1.07 | 1.00 | 1.98 |
| 91737 | ordinary | 19 | 2.484e-03 |  |  |  |  |  | 5.21 | 4.26 | 4.54 |
| 37633 | ordinary | 20 | 2.535e-03 |  |  |  |  |  | 0.94 | 0.97 | 1.39 |
| 11336 | ordinary | 21 | 2.731e-03 |  |  |  |  |  | 1.53 | 1.60 | 2.21 |
| 58237 | ordinary | 22 | 2.816e-03 |  |  |  |  |  | 3.49 | 3.12 | 3.83 |
| 43233 | ordinary | 23 | 2.943e-03 |  |  |  |  |  | 3.35 | 2.75 | 2.79 |

## The exact update with other references, level over that with the last policy

| Game | Group | Mean of the last 50 | Averaged log-probabilities, 0.99 | Averaged probabilities, 0.99 |
|---|---|---|---|---|
| 40228 | low | 0.990 | 3.025 | 3.459 |
| 84636 | low | 1.004 | 2.368 | 2.844 |
| 35482 | low | 1.004 | 3.403 | 3.866 |
| 92571 | low | 1.003 | 1.904 | 2.279 |
| 62889 | low | 1.003 | 2.212 | 2.392 |
| 23030 | low | 1.000 | 3.157 | 3.154 |
| 94266 | ordinary | 1.001 | 1.880 | 1.919 |
| 91737 | ordinary | 1.001 | 1.656 | 1.656 |
| 37633 | ordinary | 1.000 | 1.288 | 1.345 |
| 11336 | ordinary | 0.995 | 1.949 | 1.917 |
| 58237 | ordinary | 0.996 | 1.269 | 1.259 |
| 43233 | ordinary | 1.006 | 1.366 | 1.354 |
| *geometric mean* | low | 1.001 | 2.621 | 2.946 |
| *geometric mean* | ordinary | 1.000 | 1.544 | 1.552 |

**Repeated part:** signal_seed_35482-netema-1-8, 1208 readings: the same bit for bit in every column but the seconds.

Seconds a run: net 14.8, netema 14.9, netmean 14.9, own 10.6, ownmean 10.6, table 6.7, table03 6.5, table03mean 6.5. 119.0 core-minutes in all.
