# Follow-up F1: a table on topic 55's games

Written by `experiments/f1_tables.py tables`; how every number is made is described there. Table runs: `f1_learn.py`. Networks: topic 55's stored runs, scored again with the same code. *Error:* NashConv over the payoff range. *Last stage:* mean error after passes 960, 980 and 1,000. *Mean:* geometric, over ten games and two seeds. *Band:* 90%, by redrawing the games. *Arms:* **a** pull 0.045, share 5%; **b** pull 0.1, share 5%; **c** pull 0.1, no share.

## Verdicts

|  | Result (band) | Lines | Then the page says |
|---|---|---|---|
| **T1.** Error of b over a, tables, last policy | **1.54** (1.10 to 2.01) | at most 0.8 with a band below 1; at least 1 with a band above 0.8 | On the last policy tables and networks disagree about the pull. |
| **T2.** Hole factor of arm a, tables, last policy | **0.98** (0.96 to 1.00) | at most 1.2; at least 1.5 | At the bot's setting this fault belongs to networks. |

### Beside the lines: ratio of mean errors, averaged policies, networks

| Policy | T1: b over a, geometric | Ratio of the mean errors | Games with a lower error in b | T2: hole factor of arm a | Games and runs at 1.5 or more |
|---|---|---|---|---|---|
| last policy | 1.54 (1.10 to 2.01) | 1.28 (0.84 to 1.91) | 1 of 10 | 0.98 (0.96 to 1.00) | 0 of 10, 0 of 20 |
| the trainer's own average | 1.68 (1.24 to 2.15) | 1.40 (0.95 to 2.08) | 1 of 10 | 0.98 (0.95 to 1.01) | 0 of 10, 0 of 20 |
| reach-weighted average (topic 57) | 1.67 (1.23 to 2.15) | 1.40 (0.95 to 2.07) | 1 of 10 | 0.98 (0.95 to 1.01) | 0 of 10, 0 of 20 |
| *networks, last policy* | 0.30 (0.22 to 0.42) | 0.23 (0.18 to 0.30) | 9 of 10 | 3.21 (2.45 to 4.20) | 9 of 10, 17 of 20 |
| *networks, the trainer's own average* | 0.29 (0.21 to 0.42) | 0.23 (0.18 to 0.31) | 9 of 10 | 3.63 (2.79 to 4.72) | 9 of 10, 18 of 20 |

### With one game left out

|  | All games | Range of the ten values | Verdicts | Games without which it changes |
|---|---|---|---|---|
| T1 | 1.54 | 1.46 to 1.84 | against 10 times | none |
| T2 | 0.98 | 0.98 to 1.00 | networks 10 times | none |

### The two seeds apart

|  | Seed 1 | Seed 2 |
|---|---|---|
| T1 | 1.45 (1.02 to 1.96), against | 1.64 (1.19 to 2.12), against |
| T2 | 0.98 (0.95 to 1.00), networks | 0.98 (0.96 to 1.01), networks |

## Tables and networks side by side

| Arm | Error at pass 100 | 300 | 500 | 1,000 | Last stage | Own average | Reach average | Hole factor | Runs of 20 at 1.5 or more: at 1,000, at 900 and 1,000 | Last stage, exact play at rare places | Last stage without folds there |
|---|---|---|---|---|---|---|---|---|---|---|---|
| table **a** | 0.0232 | 0.0064 | 0.0043 | 0.0034 | **0.0034** | 0.0032 | 0.0032 | 0.98 (0.96 to 1.00) | 0, 0 | 0.0035 | 0.0034 |
| table **b** | 0.0450 | 0.0160 | 0.0093 | 0.0053 | **0.0053** | 0.0053 | 0.0054 | 1.00 (0.99 to 1.00) | 0, 0 | 0.0053 | 0.0053 |
| table **c** | 0.0450 | 0.0153 | 0.0095 | 0.0133 | **0.0133** | 0.0123 | 0.0123 | 1.01 (1.00 to 1.03) | 0, 0 | 0.0132 | 0.0133 |
| network **a** | 0.0238 | 0.0193 | 0.0280 | 0.0216 | **0.0226** | 0.0223 |  | 3.21 (2.45 to 4.20) | 17, 16 | 0.0070 | 0.0078 |
| network **b** | 0.0445 | 0.0163 | 0.0102 | 0.0066 | **0.0067** | 0.0066 |  | 1.05 (1.01 to 1.10) | 0, 0 | 0.0064 | 0.0064 |
| network **c** | 0.0445 | 0.0157 | 0.0134 | 0.0384 | **0.0388** | 0.0357 |  | 2.06 (1.53 to 2.75) | 13, 12 | 0.0188 | 0.0201 |

### Network over table, last stage

| Arm | Policy | Error | Mean ratio (band) | Ratio of the mean errors | Games in which the network is better |
|---|---|---|---|---|---|
| a | last policy | as it is | 6.57 (4.22 to 10.06) | 7.33 (4.35 to 12.09) | 0 of 10 |
| a | last policy | exact play at each one's rare places | 2.01 (1.39 to 2.76) | 1.93 (1.18 to 3.05) | 1 of 10 |
| a | the trainer's own average | as it is | 7.00 (4.39 to 10.95) | 7.82 (4.61 to 12.92) | 0 of 10 |
| a | the trainer's own average | exact play at each one's rare places | 1.88 (1.32 to 2.58) | 1.83 (1.13 to 2.89) | 1 of 10 |
| b | last policy | as it is | 1.26 (1.14 to 1.39) | 1.30 (1.16 to 1.44) | 1 of 10 |
| b | last policy | exact play at each one's rare places | 1.20 (1.11 to 1.30) | 1.22 (1.12 to 1.33) | 1 of 10 |
| b | the trainer's own average | as it is | 1.23 (1.12 to 1.35) | 1.27 (1.14 to 1.40) | 1 of 10 |
| b | the trainer's own average | exact play at each one's rare places | 1.17 (1.09 to 1.27) | 1.20 (1.10 to 1.30) | 1 of 10 |
| c | last policy | as it is | 2.91 (2.00 to 4.21) | 3.93 (2.78 to 5.25) | 0 of 10 |
| c | last policy | exact play at each one's rare places | 1.43 (1.16 to 1.74) | 1.55 (1.25 to 1.85) | 1 of 10 |
| c | the trainer's own average | as it is | 2.91 (1.99 to 4.29) | 3.96 (2.71 to 5.43) | 0 of 10 |
| c | the trainer's own average | exact play at each one's rare places | 1.47 (1.22 to 1.77) | 1.60 (1.31 to 1.89) | 1 of 10 |

### Arm c (no line)

|  |  | Policy | Mean ratio (band) | Ratio of the mean errors | Games with a lower error |
|---|---|---|---|---|---|
| c over b (the share taken away at pull 0.1) | table | last policy | 2.52 (2.06 to 3.04) | 2.67 (2.23 to 3.11) | 0 of 10 |
| c over b (the share taken away at pull 0.1) | table | the trainer's own average | 2.29 (1.88 to 2.72) | 2.42 (2.06 to 2.76) | 0 of 10 |
| c over b (the share taken away at pull 0.1) | table | reach-weighted average (topic 57) | 2.29 (1.88 to 2.72) | 2.42 (2.06 to 2.76) | 0 of 10 |
| c over b (the share taken away at pull 0.1) | network | last policy | 5.80 (3.72 to 8.85) | 8.04 (5.53 to 10.88) | 0 of 10 |
| c over b (the share taken away at pull 0.1) | network | the trainer's own average | 5.44 (3.50 to 8.24) | 7.54 (5.17 to 10.21) | 0 of 10 |
| c over a | table | last policy | 3.88 (2.98 to 5.04) | 3.40 (2.45 to 4.96) | 0 of 10 |
| c over a | table | the trainer's own average | 3.85 (2.87 to 5.10) | 3.40 (2.38 to 5.04) | 0 of 10 |
| c over a | table | reach-weighted average (topic 57) | 3.83 (2.87 to 5.06) | 3.39 (2.38 to 4.99) | 0 of 10 |
| c over a | network | last policy | 1.72 (1.16 to 2.53) | 1.82 (1.29 to 2.45) | 3 of 10 |
| c over a | network | the trainer's own average | 1.60 (1.04 to 2.44) | 1.72 (1.22 to 2.29) | 3 of 10 |

## By pass

### Error, mean over games and seeds (picture: `f1-course.png`)

| Pass | table a | table b | table c | table a, own average | table b, own average | table c, own average | table a, reach average | table b, reach average | table c, reach average | network a | network b | network c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.0232 | 0.0450 | 0.0450 |  |  |  | 0.0232 | 0.0450 | 0.0450 | 0.0238 | 0.0445 | 0.0445 |
| 200 | 0.0099 | 0.0248 | 0.0241 | 0.0099 | 0.0248 | 0.0241 | 0.0143 | 0.0324 | 0.0319 | 0.0131 | 0.0249 | 0.0243 |
| 300 | 0.0064 | 0.0160 | 0.0153 | 0.0072 | 0.0188 | 0.0178 | 0.0083 | 0.0217 | 0.0208 | 0.0193 | 0.0163 | 0.0157 |
| 400 | 0.0051 | 0.0119 | 0.0114 | 0.0050 | 0.0138 | 0.0129 | 0.0055 | 0.0150 | 0.0141 | 0.0246 | 0.0124 | 0.0124 |
| 460 | 0.0045 | 0.0094 | 0.0096 | 0.0043 | 0.0115 | 0.0107 | 0.0046 | 0.0123 | 0.0115 | 0.0296 | 0.0105 | 0.0138 |
| 480 | 0.0045 | 0.0093 | 0.0095 | 0.0041 | 0.0110 | 0.0103 | 0.0044 | 0.0116 | 0.0109 | 0.0286 | 0.0105 | 0.0139 |
| 500 | 0.0043 | 0.0093 | 0.0095 | 0.0040 | 0.0106 | 0.0100 | 0.0042 | 0.0112 | 0.0105 | 0.0280 | 0.0102 | 0.0134 |
| 600 | 0.0041 | 0.0075 | 0.0104 | 0.0036 | 0.0084 | 0.0089 | 0.0037 | 0.0087 | 0.0093 | 0.0306 | 0.0092 | 0.0224 |
| 700 | 0.0039 | 0.0065 | 0.0119 | 0.0034 | 0.0069 | 0.0102 | 0.0036 | 0.0071 | 0.0103 | 0.0277 | 0.0085 | 0.0302 |
| 800 | 0.0037 | 0.0059 | 0.0124 | 0.0033 | 0.0061 | 0.0112 | 0.0034 | 0.0062 | 0.0113 | 0.0256 | 0.0077 | 0.0345 |
| 900 | 0.0035 | 0.0055 | 0.0130 | 0.0032 | 0.0056 | 0.0117 | 0.0033 | 0.0056 | 0.0119 | 0.0233 | 0.0070 | 0.0368 |
| 960 | 0.0035 | 0.0053 | 0.0134 | 0.0032 | 0.0054 | 0.0121 | 0.0032 | 0.0054 | 0.0122 | 0.0224 | 0.0067 | 0.0393 |
| 980 | 0.0034 | 0.0053 | 0.0133 | 0.0032 | 0.0053 | 0.0123 | 0.0032 | 0.0054 | 0.0123 | 0.0234 | 0.0067 | 0.0385 |
| 1,000 | 0.0034 | 0.0053 | 0.0133 | 0.0032 | 0.0053 | 0.0124 | 0.0032 | 0.0053 | 0.0124 | 0.0216 | 0.0066 | 0.0384 |

### Hole factor of the last policy, and in brackets the runs of 20 at 1.5 or more

The rare places are each arm's own (passes 800 to 1,000) at every pass. A factor early on is measured against a larger error elsewhere, so the *error added* at these places stands beside it (error minus that with exact play there, plain mean).

| Pass | table a | table b | table c | network a | network b | network c | added, table a | added, table b | added, table c | added, network a | added, network b | added, network c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.92 (0) | 0.89 (0) | 0.85 (0) | 0.95 (0) | 0.90 (0) | 0.84 (0) | -0.0020 | -0.0060 | -0.0083 | -0.0013 | -0.0054 | -0.0090 |
| 200 | 0.98 (0) | 0.99 (0) | 1.00 (0) | 1.16 (4) | 1.00 (0) | 1.00 (0) | -0.0003 | -0.0002 | -0.0000 | 0.0022 | -0.0001 | -0.0000 |
| 300 | 0.97 (0) | 1.00 (0) | 1.00 (0) | 1.82 (12) | 1.00 (0) | 1.01 (0) | -0.0003 | 0.0000 | 0.0000 | 0.0148 | -0.0000 | 0.0000 |
| 400 | 0.97 (0) | 1.00 (0) | 0.99 (0) | 2.29 (14) | 1.00 (0) | 1.02 (0) | -0.0002 | -0.0000 | -0.0001 | 0.0219 | -0.0000 | 0.0002 |
| 500 | 0.97 (0) | 1.00 (0) | 1.00 (0) | 2.74 (15) | 1.01 (0) | 1.19 (3) | -0.0002 | -0.0000 | -0.0000 | 0.0272 | 0.0001 | 0.0028 |
| 600 | 1.00 (0) | 1.00 (0) | 1.01 (0) | 3.12 (17) | 1.03 (0) | 1.58 (8) | -0.0000 | -0.0000 | 0.0001 | 0.0301 | 0.0003 | 0.0137 |
| 700 | 1.00 (0) | 1.00 (0) | 1.01 (0) | 3.02 (18) | 1.04 (1) | 1.84 (12) | -0.0000 | -0.0000 | 0.0002 | 0.0271 | 0.0004 | 0.0236 |
| 800 | 0.99 (0) | 0.99 (0) | 1.01 (0) | 3.27 (17) | 1.05 (1) | 1.94 (11) | -0.0001 | -0.0000 | 0.0002 | 0.0245 | 0.0005 | 0.0287 |
| 900 | 0.98 (0) | 0.99 (0) | 1.01 (0) | 3.14 (17) | 1.04 (0) | 2.00 (12) | -0.0001 | -0.0000 | 0.0002 | 0.0226 | 0.0004 | 0.0317 |
| 1,000 | 0.98 (0) | 1.00 (0) | 1.01 (0) | 3.21 (17) | 1.05 (0) | 2.06 (13) | -0.0001 | -0.0000 | 0.0002 | 0.0222 | 0.0004 | 0.0337 |

### The same by visits: exact play only at rare places with a median under 0.1 visits a pass, and only at those with 0.1 to 1

| Pass | table a, under 0.1 | table a, 0.1 to 1 | table b, under 0.1 | table b, 0.1 to 1 | table c, under 0.1 | table c, 0.1 to 1 | network a, under 0.1 | network a, 0.1 to 1 | network b, under 0.1 | network b, 0.1 to 1 | network c, under 0.1 | network c, 0.1 to 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.98 | 0.94 | 0.98 | 0.91 | 0.94 | 0.92 | 0.99 | 0.97 | 0.96 | 0.94 | 0.90 | 0.94 |
| 200 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 1.16 | 0.97 | 1.00 | 1.00 | 1.01 | 1.00 |
| 300 | 0.99 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.71 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| 400 | 0.99 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 2.13 | 0.97 | 1.00 | 1.00 | 1.00 | 1.01 |
| 500 | 0.99 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 2.43 | 0.97 | 1.01 | 1.00 | 1.14 | 1.04 |
| 600 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 2.72 | 0.98 | 1.02 | 1.01 | 1.47 | 1.04 |
| 700 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 2.69 | 0.95 | 1.02 | 1.01 | 1.76 | 1.02 |
| 800 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 1.01 | 2.89 | 0.98 | 1.03 | 1.02 | 1.88 | 1.01 |
| 900 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.01 | 2.75 | 0.96 | 1.03 | 1.02 | 1.93 | 1.02 |
| 1,000 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.01 | 2.82 | 0.94 | 1.03 | 1.01 | 1.97 | 1.02 |

### Folded hands that can't lose, last policy

Mean probability of the fold over all safe places of all runs. *Safe:* the fold is legal, the call ends the game, and every game that ends right after it pays the caller at least 0. *Under 0.1:* the geometric mean of the run's own visits at passes 300, 400 ... 1,000 is under 0.1 a pass, so the groups are the same at every pass. *Uniform* is what play before any learning folds there.

| Pass | table a, under 0.1 | table a, from 0.1 | table b, under 0.1 | table b, from 0.1 | table c, under 0.1 | table c, from 0.1 | network a, under 0.1 | network a, from 0.1 | network b, under 0.1 | network b, from 0.1 | network c, under 0.1 | network c, from 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| places a run | 63 | 147 | 20 | 190 | 55 | 155 | 113 | 97 | 60 | 150 | 112 | 98 |
| *uniform* | 44.7% | 36.4% | 45.3% | 38.2% | 44.2% | 37.0% | 43.0% | 34.1% | 46.1% | 36.0% | 42.9% | 34.3% |
| 100 | 2.54% | 1.31% | 2.28% | 1.40% | 1.87% | 1.35% | 0.33% | 0.06% | 0.14% | 0.25% | 0.16% | 0.29% |
| 200 | 1.88% | 0.70% | 1.42% | 0.57% | 1.02% | 0.48% | 2.74% | 0.07% | 0.09% | 0.05% | 0.06% | 0.02% |
| 300 | 1.75% | 0.55% | 1.27% | 0.41% | 0.88% | 0.32% | 7.65% | 0.19% | 0.25% | 0.08% | 0.14% | 0.01% |
| 400 | 1.70% | 0.49% | 1.24% | 0.37% | 0.85% | 0.26% | 11.7% | 0.24% | 0.68% | 0.17% | 0.62% | 0.03% |
| 500 | 1.69% | 0.47% | 1.28% | 0.37% | 0.83% | 0.24% | 13.3% | 0.25% | 1.26% | 0.31% | 2.28% | 0.15% |
| 600 | 1.75% | 0.49% | 1.38% | 0.42% | 0.83% | 0.23% | 12.9% | 0.24% | 1.35% | 0.28% | 5.37% | 0.35% |
| 700 | 1.85% | 0.53% | 1.55% | 0.51% | 0.82% | 0.22% | 12.2% | 0.23% | 1.14% | 0.28% | 8.13% | 0.39% |
| 800 | 1.95% | 0.58% | 1.72% | 0.61% | 0.82% | 0.21% | 11.3% | 0.16% | 1.11% | 0.27% | 10.2% | 0.32% |
| 900 | 2.02% | 0.62% | 1.85% | 0.69% | 0.82% | 0.21% | 11.6% | 0.14% | 1.14% | 0.25% | 11.6% | 0.33% |
| 1,000 | 2.08% | 0.64% | 1.94% | 0.73% | 0.82% | 0.21% | 11.8% | 0.12% | 1.09% | 0.22% | 12.4% | 0.38% |

The same with groups by the visits in this very pass:

| Pass | table a, under 0.1 | table a, from 0.1 | table b, under 0.1 | table b, from 0.1 | table c, under 0.1 | table c, from 0.1 | network a, under 0.1 | network a, from 0.1 | network b, under 0.1 | network b, from 0.1 | network c, under 0.1 | network c, from 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 13.5% | 1.65% |  | 1.49% |  | 1.49% | 0.62% | 0.20% |  | 0.22% |  | 0.22% |
| 200 | 6.16% | 0.89% |  | 0.65% |  | 0.62% | 4.52% | 0.27% | 0.06% | 0.06% | 0.03% | 0.04% |
| 300 | 3.53% | 0.66% | 2.58% | 0.47% | 2.23% | 0.43% | 9.23% | 0.17% | 0.24% | 0.12% | 0.16% | 0.07% |
| 400 | 2.22% | 0.53% | 1.62% | 0.40% | 1.38% | 0.34% | 12.5% | 0.28% | 0.71% | 0.20% | 0.85% | 0.10% |
| 500 | 1.82% | 0.47% | 1.34% | 0.38% | 0.98% | 0.27% | 13.6% | 0.28% | 1.34% | 0.28% | 2.68% | 0.13% |
| 600 | 1.69% | 0.48% | 1.27% | 0.41% | 0.79% | 0.21% | 13.0% | 0.22% | 1.39% | 0.22% | 5.49% | 0.14% |
| 700 | 1.70% | 0.51% | 1.33% | 0.47% | 0.70% | 0.18% | 12.0% | 0.22% | 1.17% | 0.21% | 7.62% | 0.23% |
| 800 | 1.76% | 0.54% | 1.45% | 0.55% | 0.65% | 0.16% | 10.9% | 0.25% | 1.11% | 0.21% | 9.04% | 0.27% |
| 900 | 1.81% | 0.57% | 1.58% | 0.60% | 0.63% | 0.15% | 11.0% | 0.22% | 1.11% | 0.19% | 9.95% | 0.23% |
| 1,000 | 1.84% | 0.59% | 1.63% | 0.63% | 0.61% | 0.14% | 11.3% | 0.21% | 1.03% | 0.17% | 10.4% | 0.09% |

The tables' averaged policies after pass 1,000 (groups by their own visits):

| Policy | a, under 0.1 | a, from 0.1 | b, under 0.1 | b, from 0.1 | c, under 0.1 | c, from 0.1 |
|---|---|---|---|---|---|---|
| last policy | 2.08% | 0.64% | 1.94% | 0.73% | 0.82% | 0.21% |
| the trainer's own average | 2.25% | 0.67% | 2.04% | 0.70% | 0.96% | 0.24% |
| reach-weighted average (topic 57) | 2.74% | 0.76% | 2.28% | 0.73% | 1.27% | 0.28% |

## Game by game

Both seeds' mean (of the logs): error of the last stage and hole factor after pass 1,000, last policy.

| Game | error, table a | error, table b | error, table c | error, network a | error, network b | error, network c | factor, table a | factor, table b | factor, table c | factor, network a | factor, network b | factor, network c | T1's ratio, tables |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 72685 | 0.0047 | 0.0049 | 0.0125 | 0.0566 | 0.0071 | 0.1334 | 1.01 | 0.97 | 1.00 | 4.61 | 1.20 | 5.03 | 1.04 |
| 40750 | 0.0035 | 0.0065 | 0.0213 | 0.0407 | 0.0110 | 0.0753 | 0.96 | 1.00 | 0.98 | 2.26 | 1.26 | 1.83 | 1.88 |
| 51528 | 0.0020 | 0.0046 | 0.0058 | 0.0096 | 0.0045 | 0.0062 | 1.00 | 1.00 | 1.00 | 2.27 | 1.00 | 1.00 | 2.27 |
| 82793 | 0.0023 | 0.0047 | 0.0170 | 0.0300 | 0.0053 | 0.0525 | 1.01 | 1.01 | 0.99 | 5.71 | 1.03 | 4.20 | 2.09 |
| 14863 | 0.0042 | 0.0066 | 0.0131 | 0.0361 | 0.0106 | 0.0515 | 0.86 | 0.99 | 1.00 | 2.62 | 1.00 | 1.68 | 1.59 |
| 63711 | 0.0046 | 0.0066 | 0.0179 | 0.0174 | 0.0067 | 0.0993 | 0.99 | 1.00 | 1.02 | 2.45 | 0.98 | 2.91 | 1.43 |
| 17807 | 0.0028 | 0.0054 | 0.0132 | 0.0634 | 0.0078 | 0.0460 | 1.01 | 1.00 | 1.01 | 8.16 | 1.00 | 1.73 | 1.93 |
| 30519 | 0.0021 | 0.0051 | 0.0075 | 0.0167 | 0.0057 | 0.0094 | 0.98 | 1.00 | 1.02 | 3.42 | 1.00 | 1.07 | 2.39 |
| 21115 | 0.0132 | 0.0042 | 0.0181 | 0.0179 | 0.0057 | 0.0621 | 0.98 | 1.00 | 1.03 | 3.87 | 1.06 | 3.50 | 0.32 |
| 98695 | 0.0020 | 0.0051 | 0.0164 | 0.0044 | 0.0053 | 0.0171 | 1.03 | 1.00 | 1.08 | 1.24 | 1.00 | 1.12 | 2.50 |

## Looked at afterwards (no lines, not planned)

Written by `f1_look.py`, with the second count's scorer.

### Error of b over a by pass

*Exact:* with exact play at each arm's own rare places (under 1 visit a pass).

| Pass | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| tables | 1.94 | 2.51 | 2.51 | 2.33 | 2.15 | 1.85 | 1.68 | 1.60 | 1.55 | 1.57 |
| networks | 1.87 | 1.90 | 0.84 | 0.50 | 0.36 | 0.30 | 0.31 | 0.30 | 0.30 | 0.31 |
| tables, exact | 2.02 | 2.47 | 2.42 | 2.27 | 2.10 | 1.85 | 1.68 | 1.60 | 1.53 | 1.54 |
| networks, exact | 1.98 | 2.21 | 1.54 | 1.15 | 0.99 | 0.91 | 0.90 | 0.94 | 0.91 | 0.94 |

### Holes at places that aren't so rare

Error over that with exact play at all places under a mark of visits a pass, after pass 500 and after pass 1,000; and the runs of 20 whose last stage is over 1.5 times their own best. *Exact play* is the exact update's (pull 0.1, no share). Its own error is 0.0077 (0.0055 to 0.0129 by game), so put in at many places it makes the better tables worse, and factors under 1 say nothing about holes.

| Arm | under 1: 500 | under 1: 1,000 | under 10: 500 | under 10: 1,000 | under 100: 500 | under 100: 1,000 | under 1,000: 500 | under 1,000: 1,000 | Runs that end high | Last stage over own best, mean and largest |
|---|---|---|---|---|---|---|---|---|---|---|
| table a | 0.97 | 0.98 | 1.00 | 1.01 | 0.86 | 0.75 | 0.60 | 0.43 | 3 | 1.28, 4.96 |
| table b | 1.00 | 1.00 | 0.96 | 0.98 | 0.78 | 0.82 | 0.78 | 0.65 | 0 | 1.01, 1.05 |
| table c | 1.00 | 1.01 | 0.98 | 1.09 | 0.88 | 1.49 | 0.93 | 1.68 | 11 | 1.55, 2.84 |
| network a | 2.74 | 3.21 | 3.15 | 3.94 | 3.30 | 3.59 | 3.33 | 2.63 | 16 | 2.38, 5.21 |
| network b | 1.01 | 1.05 | 0.99 | 1.07 | 0.85 | 0.91 | 0.86 | 0.78 | 0 | 1.05, 1.22 |
| network c | 1.19 | 2.06 | 1.22 | 2.57 | 1.17 | 3.44 | 1.30 | 4.54 | 16 | 3.71, 11.02 |

Table runs that end high: a: 72685 seed 2 (1.5 times), 21115 seed 1 (5.0 times), 21115 seed 2 (4.5 times); c: 72685 seed 1 (1.6 times), 72685 seed 2 (1.7 times), 40750 seed 1 (1.8 times), 82793 seed 1 (1.8 times), 82793 seed 2 (1.8 times), 63711 seed 1 (2.1 times), 63711 seed 2 (2.0 times), 21115 seed 1 (2.0 times), 21115 seed 2 (2.8 times), 98695 seed 1 (2.3 times), 98695 seed 2 (2.4 times).

### The one place that costs a table most, after pass 1,000

| Arm | Share of the error that exact play at this one place takes away: median and largest | Runs with over a third | Visits a pass there, in these runs |
|---|---|---|---|
| a | 7%, 72% | 3 of 20 | 3.23, 19.9, 35.4 |
| b | 5%, 13% | 0 of 20 |  |
| c | 10%, 41% | 2 of 20 | 10.6, 10.9 |

These runs one by one. Policies are fold / call / raise.

| Arm | Game | Seed | Error | Part | Place | The table there | Exact play | Its fold after passes 100, 200 ... 1,000 | Its visits then |
|---|---|---|---|---|---|---|---|---|---|
| c | 82793 | 1 | 0.0161 | 35% | 374 | 67% / 33% / 0% | 13% / 87% / 0% | 2, 1, 1, 3, 9, 25, 52, 69, 71, 67 % | 110, 88.2, 72.9, 59.6, 46.3, 35.2, 24.3, 17.7, 12.9, 10.6 |
| c | 82793 | 2 | 0.0178 | 41% | 336 | 77% / 22% / 0% | 11% / 89% / 0% | 2, 1, 1, 1, 2, 7, 22, 47, 68, 77 % | 52, 52.8, 51.1, 51.7, 44.5, 34.8, 24.5, 19.1, 14.1, 10.9 |
| a | 63711 | 1 | 0.0067 | 42% | 462 | 74% / 25% / 1% | 19% / 81% / 0% | 1, 1, 1, 2, 4, 50, 90, 94, 91, 74 % | 31.7, 12.7, 15.6, 11.7, 14.3, 18.1, 15.2, 18.4, 23.1, 35.4 |
| a | 21115 | 1 | 0.0147 | 72% | 714 | 75% / 24% / 1% | 12% / 88% / 0% | 2, 1, 1, 2, 5, 27, 59, 76, 80, 75 % | 69.9, 23.5, 10.8, 12.7, 15.5, 14.9, 15.9, 16.5, 18.3, 19.9 |
| a | 21115 | 2 | 0.0116 | 70% | 726 | 72% / 27% / 1% | 7% / 93% / 0% | 1, 1, 1, 1, 3, 8, 22, 50, 67, 72 % | 119, 35, 18, 15.6, 10.6, 8.07, 7.06, 4.6, 3.75, 3.23 |

## Cost

Core-seconds a run: network a 42, network b 42, network c 42, table a 18, table b 18, table c 18.
