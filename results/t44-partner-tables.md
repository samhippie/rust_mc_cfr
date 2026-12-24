# Topic 44, part 3: what the training partner remembers

Made by `python experiments/t44_memory.py partner-tables`; the words are explained in that script. Six stages, win or loss. Losses are in % of uniform play's NashConv, bands are 90% over the draws.

## The test: draws 151 to 190, twist 1

40 draws.

**P7: holds, narrow**; **P8: holds**; **P9: holds, narrow**.

| Claim | Ratio of medians | Value and band | Line | Reading |
| --- | --- | --- | --- | --- |
| P7 | last2: all / copy | 0.285 (0.157 to 1.100) | at most 0.5, against beyond 0.8 | holds, narrow |
| P7 | counts: all / copy | 0.071 (0.014 to 0.292) | at most 0.5, against beyond 0.8 | holds |
| P8 | counts: last3 / copy | 5.228 (1.098 to 31.666) | at least 0.7, against beyond 0.4 | holds |
| P9 | last2: last3 / copy | 0.639 (0.322 to 1.948) | at most 0.75 | holds, narrow |
| P9 | last2: last3 / all | 2.247 (0.872 to 2.943) | at least 1.3 | holds, narrow |

| The player remembers | The partner remembers | Median loss | At 300 passes | 1,000 over 300 passes: smallest, median, largest | Draws with no loss (0.01% or less) |
| --- | --- | --- | --- | --- | --- |
| last2 | copy | 3.446 (0.495 to 9.773) | 3.449 | 0.44, 1.00, 1.24 | 13 of 40 |
| last2 | last3 | 2.203 (0.533 to 3.942) | 2.164 | 0.80, 1.02, 1.44 | 13 of 40 |
| last2 | counts | 7.715 (1.750 to 13.528) | 6.990 | 0.83, 1.00, 4.29 | 8 of 40 |
| last2 | all | 0.980 (0.402 to 2.377) | 0.935 | 0.62, 0.98, 1.14 | 13 of 40 |
| counts | copy | 0.630 (0.013 to 3.791) | 0.661 | 0.18, 1.01, 1.57 | 14 of 40 |
| counts | last3 | 3.293 (0.939 to 6.274) | 3.801 | 0.48, 0.98, 1.24 | 11 of 40 |
| counts | all | 0.044 (0.001 to 0.329) | 0.058 | 0.12, 0.93, 1.02 | 16 of 40 |
| all | all | 0.006 (0.001 to 0.011) | 0.025 | 0.06, 0.22, 0.67 | 25 of 40 |

Control, `all` on both sides: largest loss 0.082.

| Memory | Partner | Over partner | Ratio of medians | Ratio of geometric means | Lower, higher, same (within 0.01 points) | Resamplings without a ratio |
| --- | --- | --- | --- | --- | --- | --- |
| last2 | last3 | copy | 0.639 (0.322 to 1.948) | 0.559 (0.475 to 0.673), the 26 draws where neither is 0 | 25, 3, 12 | 1% |
| last2 | counts | copy | 2.239 (0.928 to 10.643) | 1.397 (1.047 to 1.933), the 27 draws where neither is 0 | 12, 19, 9 | 1% |
| last2 | all | copy | 0.285 (0.157 to 1.100) | 0.312 (0.255 to 0.386), the 26 draws where neither is 0 | 25, 2, 13 | 1% |
| last2 | counts | last3 | 3.502 (1.993 to 11.272) | 2.630 (2.078 to 3.414), the 27 draws where neither is 0 | 1, 31, 8 | 1% |
| last2 | all | last3 | 0.445 (0.340 to 1.147) | 0.548 (0.448 to 0.660), the 27 draws where neither is 0 | 23, 4, 13 | 1% |
| last2 | all | counts | 0.127 (0.080 to 0.295) | 0.208 (0.166 to 0.259), the 27 draws where neither is 0 | 31, 0, 9 | 0% |
| counts | last3 | copy | 5.228 (1.098 to 31.666) | 1.996 (1.221 to 3.526), the 26 draws where neither is 0 | 10, 19, 11 | 3% |
| counts | all | copy | 0.071 (0.014 to 0.292) | 0.123 (0.088 to 0.176), the 24 draws where neither is 0 | 25, 1, 14 | 3% |
| counts | all | last3 | 0.013 (0.001 to 0.064) | 0.070 (0.052 to 0.096), the 24 draws where neither is 0 | 29, 0, 11 | 0% |

Winnings: average payoff minus the game's value, mean over the two seats, medians over the draws. Plus: the forgetful player wins more than the value.

| Memory | Trained against | Against the near-equilibrium | Against uniform play | Against the other training | For comparison, minus half the loss |
| --- | --- | --- | --- | --- | --- |
| last2 | copy | -0.066 (-0.423 to -0.000) | 39.597 (31.948 to 42.672) | 0.002 (0.000 to 0.359) | -1.723 |
| last2 | all | -0.092 (-0.445 to -0.001) | 37.473 (33.034 to 40.803) | -0.002 (-0.359 to 0.000) | -0.490 |
| counts | copy | -0.001 (-0.030 to 0.000) | 38.949 (32.144 to 42.571) | 0.000 (0.000 to 0.022) | -0.315 |
| counts | all | -0.000 (-0.016 to 0.000) | 37.789 (32.945 to 42.479) | -0.000 (-0.022 to 0.000) | -0.022 |

| Memory | `all` minus copy, draw by draw | Median | Mean | Draws where `all` wins more, less, same |
| --- | --- | --- | --- | --- |
| last2 | against the near-equilibrium | -0.000 (-0.001 to 0.000) | 0.015 | 10, 13, 17 |
| last2 | against uniform play | -0.250 (-1.088 to 0.006) | -0.874 | 15, 23, 2 |
| last2 | against each other (`all`'s own winnings) | -0.002 (-0.359 to 0.000) | -0.687 | 3, 18, 19 |
| counts | against the near-equilibrium | -0.000 (-0.000 to 0.000) | -0.010 | 6, 10, 24 |
| counts | against uniform play | 0.000 (-0.204 to 0.248) | -0.129 | 19, 19, 2 |
| counts | against each other (`all`'s own winnings) | -0.000 (-0.022 to 0.000) | -0.158 | 1, 16, 23 |

The game's value for player 1, in the same unit: median size 43.06, from -200.37 to 179.73; its error bar (the control's NashConv) at most 0.082.

| Draw | last2, copy | last2, last3 | last2, counts | last2, all | counts, copy | counts, last3 | counts, all | all, all | value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 151 | 21.572 | 12.923 | 21.788 | 5.151 | 3.907 | 7.918 | 0.317 | 0.002 | -22.56 |
| 152 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -124.60 |
| 153 | -0.000 | -0.000 | 0.539 | 0.001 | -0.000 | -0.000 | -0.000 | -0.000 | -21.64 |
| 154 | 9.645 | 3.388 | 16.728 | 1.791 | 0.002 | 3.384 | 0.001 | 0.002 | 52.58 |
| 155 | 9.742 | 4.028 | 15.997 | 2.204 | 7.143 | 6.904 | 1.724 | 0.008 | -7.69 |
| 156 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -110.66 |
| 157 | 1.844 | 0.704 | 2.809 | 1.004 | 0.186 | 1.045 | 0.012 | 0.013 | -50.15 |
| 158 | 27.967 | 13.828 | 30.299 | 7.410 | 29.733 | 22.806 | 4.724 | 0.041 | -200.37 |
| 159 | 16.041 | 8.019 | 18.327 | 5.991 | 18.055 | 17.410 | 0.886 | 0.065 | 37.29 |
| 160 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -57.50 |
| 161 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -5.36 |
| 162 | 0.289 | 0.518 | 6.963 | 0.555 | 0.011 | 3.201 | 0.038 | 0.009 | -56.73 |
| 163 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -115.29 |
| 164 | 0.816 | 0.385 | 11.720 | 0.658 | 3.675 | 1.834 | 0.051 | 0.006 | -48.65 |
| 165 | 4.367 | 2.497 | 8.251 | 2.378 | 0.684 | 3.594 | 0.340 | 0.047 | -11.03 |
| 166 | 9.805 | 3.216 | 8.152 | 1.894 | 2.492 | 6.601 | 0.227 | 0.026 | -29.23 |
| 167 | 28.528 | 16.149 | 27.338 | 5.269 | 24.520 | 19.098 | 2.040 | 0.014 | 111.18 |
| 168 | 58.351 | 29.154 | 58.136 | 18.448 | 30.388 | 41.618 | 6.621 | 0.082 | -45.87 |
| 169 | 20.750 | 11.836 | 15.337 | 6.476 | 12.305 | 11.098 | 3.969 | 0.005 | -3.52 |
| 170 | 26.147 | 13.173 | 26.838 | 8.186 | 8.378 | 14.663 | 1.560 | 0.054 | 15.09 |
| 171 | 0.366 | 1.404 | 1.151 | 0.078 | 0.311 | 0.557 | 0.012 | 0.006 | 112.60 |
| 172 | 33.352 | 22.726 | 46.400 | 14.590 | 32.614 | 15.398 | 2.700 | 0.040 | 70.86 |
| 173 | 0.000 | 0.000 | 0.978 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 7.89 |
| 174 | 41.896 | 26.736 | 63.246 | 13.366 | 23.554 | 28.413 | 3.390 | 0.051 | 9.53 |
| 175 | 76.568 | 28.030 | 68.597 | 15.864 | 44.074 | 47.086 | 5.637 | 0.066 | 36.98 |
| 176 | 37.149 | 10.726 | 33.023 | 6.710 | 19.912 | 20.019 | 1.620 | 0.026 | -179.86 |
| 177 | 6.529 | 3.856 | 5.428 | 2.628 | 0.576 | 2.628 | 0.186 | 0.003 | 22.35 |
| 178 | 0.000 | 2.816 | 8.166 | 0.957 | 0.016 | 5.560 | 0.000 | 0.000 | -67.88 |
| 179 | -0.000 | 0.000 | 0.083 | -0.000 | -0.000 | 0.358 | -0.000 | -0.000 | -46.37 |
| 180 | 7.172 | 1.909 | 2.350 | 0.557 | 8.970 | 5.948 | 0.453 | 0.005 | 179.73 |
| 181 | 44.480 | 15.398 | 29.263 | 6.335 | 23.952 | 13.999 | 1.966 | 0.018 | -0.33 |
| 182 | 0.634 | 0.559 | 7.277 | 0.250 | 0.428 | 1.601 | 0.033 | 0.008 | 47.91 |
| 183 | 2.525 | 0.000 | 1.024 | 0.000 | 2.873 | 0.833 | 0.000 | 0.000 | 58.51 |
| 184 | 66.201 | 44.417 | 63.341 | 21.782 | 41.031 | 42.664 | 5.329 | 0.052 | 151.20 |
| 185 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 40.25 |
| 186 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 23.03 |
| 187 | 0.625 | 0.548 | 0.625 | 0.625 | 0.000 | 0.484 | 0.000 | 0.000 | 12.71 |
| 188 | 0.000 | 0.000 | 0.520 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 23.11 |
| 189 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 10.01 |
| 190 | 10.560 | 5.531 | 9.893 | 2.376 | 1.604 | 4.692 | 0.150 | 0.031 | 10.10 |

## P11: a partner who remembers everything in a quarter of the games. Draws 151 to 190, twist 1

40 draws.

**P11: holds, narrow**.

| Claim | Ratio of medians | Value and band | Line | Reading |
| --- | --- | --- | --- | --- |
| P11 | last2: quarter / copy | 0.261 (0.176 to 1.360) | at most 0.7, against beyond 0.9 | holds, narrow |
| P11 | counts: quarter / copy | 0.167 (0.018 to 0.439) | at most 0.5, against beyond 0.9 | holds |

| The player remembers | Trained against | Median loss | At 300 passes | Over the copy: ratio of medians | Ratio of geometric means | Draws lower, higher, same than the copy | 1,000 over 300 passes: smallest, median, largest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last2 | copy | 3.446 (0.495 to 9.773) | 3.449 | - | - | - | 0.44, 1.00, 1.24 |
| last2 | quarter | 0.900 (0.635 to 4.668) | 0.912 | 0.261 (0.176 to 1.360) | 0.422 (0.296 to 0.572), 27 draws where neither is 0 | 23, 5, 12 | 0.30, 1.00, 1.11 |
| last2 | all | 0.980 (0.402 to 2.377) | 0.935 | 0.285 (0.157 to 1.100) | 0.312 (0.255 to 0.386), 26 draws where neither is 0 | 25, 2, 13 | 0.62, 0.98, 1.14 |
| counts | copy | 0.630 (0.013 to 3.791) | 0.661 | - | - | - | 0.18, 1.01, 1.57 |
| counts | quarter | 0.105 (0.003 to 0.286) | 0.130 | 0.167 (0.018 to 0.439) | 0.157 (0.100 to 0.256), 24 draws where neither is 0 | 25, 1, 14 | 0.19, 0.95, 1.07 |
| counts | all | 0.044 (0.001 to 0.329) | 0.058 | 0.071 (0.014 to 0.292) | 0.123 (0.088 to 0.176), 24 draws where neither is 0 | 25, 1, 14 | 0.12, 0.93, 1.02 |

Winnings of the three trainings, as above: payoff minus the game's value, mean over the two seats, medians over the draws; plus means more than the value. Half-trained: the copies' average policy after 10 passes.

| Memory | Trained against | Against the near-equilibrium | Against uniform play | Against the half-trained | Against `copy` | Against `quarter` | Against `all` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| last2 | copy | -0.066 (-0.423 to -0.000) | 39.597 (31.948 to 42.672) | 1.903 (1.455 to 2.490) | - | 0.010 (0.000 to 0.125) | 0.002 (0.000 to 0.359) |
| last2 | quarter | -0.050 (-0.259 to -0.000) | 38.950 (32.476 to 42.941) | 1.924 (1.362 to 2.422) | -0.010 (-0.125 to -0.000) | - | 0.041 (0.000 to 0.348) |
| last2 | all | -0.092 (-0.445 to -0.001) | 37.473 (33.034 to 40.803) | 0.936 (0.707 to 1.645) | -0.002 (-0.359 to 0.000) | -0.041 (-0.348 to -0.000) | - |
| counts | copy | -0.001 (-0.030 to 0.000) | 38.949 (32.144 to 42.571) | 3.224 (2.045 to 4.134) | - | 0.000 (0.000 to 0.004) | 0.000 (0.000 to 0.022) |
| counts | quarter | -0.000 (-0.015 to 0.000) | 39.378 (33.313 to 42.957) | 3.262 (2.136 to 4.310) | -0.000 (-0.004 to 0.000) | - | 0.000 (0.000 to 0.032) |
| counts | all | -0.000 (-0.016 to 0.000) | 37.789 (32.945 to 42.479) | 2.639 (1.969 to 3.611) | -0.000 (-0.022 to 0.000) | -0.000 (-0.032 to -0.000) | - |

| Memory | Difference in winnings, draw by draw | Against | Median | Mean | Draws more, less, same |
| --- | --- | --- | --- | --- | --- |
| last2 | quarter minus copy | the near-equilibrium | 0.000 (0.000 to 0.072) | 0.162 | 16, 6, 18 |
| last2 | quarter minus copy | uniform play | 0.389 (-0.055 to 0.830) | 0.435 | 24, 16, 0 |
| last2 | quarter minus copy | the half-trained | 0.000 (-0.099 to 0.006) | -0.008 | 14, 17, 9 |
| last2 | quarter minus copy | `copy`, head to head | -0.010 (-0.125 to -0.000) | -0.210 | 2, 20, 18 |
| last2 | all minus copy | the near-equilibrium | -0.000 (-0.001 to 0.000) | 0.015 | 10, 13, 17 |
| last2 | all minus copy | uniform play | -0.250 (-1.088 to 0.006) | -0.874 | 15, 23, 2 |
| last2 | all minus copy | the half-trained | -0.098 (-0.265 to -0.006) | -0.663 | 9, 24, 7 |
| last2 | all minus copy | `copy`, head to head | -0.002 (-0.359 to 0.000) | -0.687 | 3, 18, 19 |
| last2 | quarter minus all | the near-equilibrium | 0.000 (0.000 to 0.042) | 0.147 | 16, 5, 19 |
| last2 | quarter minus all | uniform play | 0.669 (0.207 to 1.374) | 1.309 | 29, 10, 1 |
| last2 | quarter minus all | the half-trained | 0.042 (0.009 to 0.431) | 0.655 | 24, 9, 7 |
| last2 | quarter minus all | `all`, head to head | 0.041 (0.000 to 0.348) | 0.721 | 22, 3, 15 |
| counts | quarter minus copy | the near-equilibrium | 0.000 (0.000 to 0.006) | 0.060 | 13, 1, 26 |
| counts | quarter minus copy | uniform play | 0.214 (0.066 to 0.557) | 0.567 | 27, 8, 5 |
| counts | quarter minus copy | the half-trained | 0.024 (0.004 to 0.132) | 0.187 | 23, 8, 9 |
| counts | quarter minus copy | `copy`, head to head | -0.000 (-0.004 to 0.000) | -0.055 | 1, 13, 26 |
| counts | all minus copy | the near-equilibrium | -0.000 (-0.000 to 0.000) | -0.010 | 6, 10, 24 |
| counts | all minus copy | uniform play | 0.000 (-0.204 to 0.248) | -0.129 | 19, 19, 2 |
| counts | all minus copy | the half-trained | -0.056 (-0.175 to 0.000) | -0.101 | 13, 22, 5 |
| counts | all minus copy | `copy`, head to head | -0.000 (-0.022 to 0.000) | -0.158 | 1, 16, 23 |
| counts | quarter minus all | the near-equilibrium | 0.000 (0.000 to 0.008) | 0.070 | 14, 1, 25 |
| counts | quarter minus all | uniform play | 0.528 (0.205 to 0.765) | 0.696 | 28, 8, 4 |
| counts | quarter minus all | the half-trained | 0.191 (0.096 to 0.278) | 0.288 | 28, 7, 5 |
| counts | quarter minus all | `all`, head to head | 0.000 (0.000 to 0.032) | 0.157 | 17, 0, 23 |

| Draw | last2, copy | last2, quarter | last2, all | counts, copy | counts, quarter | counts, all |
| --- | --- | --- | --- | --- | --- | --- |
| 151 | 21.572 | 5.316 | 5.151 | 3.907 | 0.132 | 0.317 |
| 152 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 153 | -0.000 | -0.000 | 0.001 | -0.000 | -0.000 | -0.000 |
| 154 | 9.645 | 5.760 | 1.791 | 0.002 | 0.005 | 0.001 |
| 155 | 9.742 | 4.658 | 2.204 | 7.143 | 1.941 | 1.724 |
| 156 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 157 | 1.844 | 0.324 | 1.004 | 0.186 | 0.014 | 0.012 |
| 158 | 27.967 | 11.541 | 7.410 | 29.733 | 7.261 | 4.724 |
| 159 | 16.041 | 7.625 | 5.991 | 18.055 | 1.415 | 0.886 |
| 160 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 161 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 162 | 0.289 | 0.850 | 0.555 | 0.011 | 0.258 | 0.038 |
| 163 | 0.000 | 0.951 | 0.000 | 0.000 | 0.000 | 0.000 |
| 164 | 0.816 | 0.645 | 0.658 | 3.675 | 0.034 | 0.051 |
| 165 | 4.367 | 2.881 | 2.378 | 0.684 | 0.314 | 0.340 |
| 166 | 9.805 | 3.020 | 1.894 | 2.492 | 0.237 | 0.227 |
| 167 | 28.528 | 11.475 | 5.269 | 24.520 | 2.112 | 2.040 |
| 168 | 58.351 | 32.610 | 18.448 | 30.388 | 8.592 | 6.621 |
| 169 | 20.750 | 11.397 | 6.476 | 12.305 | 5.216 | 3.969 |
| 170 | 26.147 | 10.915 | 8.186 | 8.378 | 2.011 | 1.560 |
| 171 | 0.366 | 0.539 | 0.078 | 0.311 | 0.014 | 0.012 |
| 172 | 33.352 | 18.691 | 14.590 | 32.614 | 4.509 | 2.700 |
| 173 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 174 | 41.896 | 21.294 | 13.366 | 23.554 | 4.266 | 3.390 |
| 175 | 76.568 | 28.023 | 15.864 | 44.074 | 7.940 | 5.637 |
| 176 | 37.149 | 9.614 | 6.710 | 19.912 | 2.305 | 1.620 |
| 177 | 6.529 | 4.678 | 2.628 | 0.576 | 0.225 | 0.186 |
| 178 | 0.000 | 0.651 | 0.957 | 0.016 | 0.000 | 0.000 |
| 179 | -0.000 | 0.000 | -0.000 | -0.000 | -0.000 | -0.000 |
| 180 | 7.172 | 0.765 | 0.557 | 8.970 | 0.216 | 0.453 |
| 181 | 44.480 | 11.278 | 6.335 | 23.952 | 2.157 | 1.966 |
| 182 | 0.634 | 0.709 | 0.250 | 0.428 | 0.078 | 0.033 |
| 183 | 2.525 | 0.017 | 0.000 | 2.873 | 0.000 | 0.000 |
| 184 | 66.201 | 39.732 | 21.782 | 41.031 | 7.943 | 5.329 |
| 185 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 186 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 187 | 0.625 | 0.625 | 0.625 | 0.000 | 0.000 | 0.000 |
| 188 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 189 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 190 | 10.560 | 3.853 | 2.376 | 1.604 | 0.348 | 0.150 |

## One random start instead of none. Draws 151 to 190 (40 draws), twist 1. Decides nothing

The columns without a start are for the same draws, so they are not the numbers that decide.

| The player remembers | Trained against | Median loss without a start | From a random start | Draws lower, higher, same with it | Largest move of a draw, points | Loss with it over loss without, draws where neither is 0: smallest, median, largest |
| --- | --- | --- | --- | --- | --- | --- |
| last2 | copy | 3.446 (0.495 to 9.773) | 5.070 (0.682 to 10.175) | 11, 15, 14 | 5.81 | 0.82, 1.00, 9.65 |
| counts | copy | 0.630 (0.013 to 3.791) | 1.331 (0.276 to 4.651) | 13, 14, 13 | 5.35 | 0.10, 1.00, 173.59 |
| last2 | all | 0.980 (0.402 to 2.377) | 1.406 (0.530 to 2.746) | 7, 13, 20 | 1.08 | 0.83, 1.00, 2.54 |
| counts | all | 0.044 (0.001 to 0.329) | 0.091 (0.001 to 0.222) | 7, 9, 24 | 0.29 | 0.30, 1.00, 6.05 |

| Claim | Ratio of medians | Line | No start, these draws | Copy from a random start | Copy and all from a random start |
| --- | --- | --- | --- | --- | --- |
| P7 | last2: all / copy | at most 0.5, against beyond 0.8 | 0.285 (0.157 to 1.100): holds, narrow | 0.193 (0.112 to 0.806): holds, narrow | 0.277 (0.155 to 0.905): holds, narrow |
| P7 | counts: all / copy | at most 0.5, against beyond 0.8 | 0.071 (0.014 to 0.292): holds | 0.033 (0.001 to 0.190): holds | 0.069 (0.001 to 0.215): holds |
| P8 | counts: last3 / copy | at least 0.7, against beyond 0.4 | 5.228 (1.098 to 31.666): holds | 2.474 (0.934 to 6.330): holds | 2.474 (0.934 to 6.330): holds |
| P9 | last2: last3 / copy | at most 0.75 | 0.639 (0.322 to 1.948): holds, narrow | 0.434 (0.215 to 0.923): holds, narrow | 0.434 (0.215 to 0.923): holds, narrow |
| P9 | last2: last3 / all | at least 1.3 | 2.247 (0.872 to 2.943): holds, narrow | 2.247 (0.872 to 2.943): holds, narrow | 1.567 (0.810 to 2.067): holds, narrow |
| P11 | last2: quarter / copy | at most 0.7, against beyond 0.9 | 0.261 (0.176 to 1.360): holds, narrow | 0.178 (0.140 to 0.946): holds, narrow | 0.178 (0.140 to 0.946): holds, narrow |
| P11 | counts: quarter / copy | at most 0.5, against beyond 0.9 | 0.167 (0.018 to 0.439): holds | 0.079 (0.003 to 0.273): holds | 0.079 (0.003 to 0.273): holds |

## Without a line: draws 151 to 190, twist 0.5

40 draws.

| The player remembers | The partner remembers | Median loss | At 300 passes | 1,000 over 300 passes: smallest, median, largest | Draws with no loss (0.01% or less) |
| --- | --- | --- | --- | --- | --- |
| last2 | copy | 0.457 (0.000 to 5.048) | 0.470 | 0.66, 1.00, 1.24 | 19 of 40 |
| last2 | last3 | 0.597 (0.000 to 1.246) | 0.627 | 0.92, 0.99, 1.14 | 19 of 40 |
| last2 | counts | 1.445 (0.000 to 9.034) | 1.297 | 0.59, 1.01, 1.45 | 17 of 40 |
| last2 | all | 0.268 (0.000 to 1.073) | 0.344 | 0.00, 0.99, 1.00 | 19 of 40 |
| counts | copy | 0.075 (0.000 to 1.832) | 0.115 | 0.41, 1.03, 2.42 | 19 of 40 |
| counts | last3 | 1.084 (0.000 to 4.280) | 1.033 | 0.71, 0.96, 1.21 | 19 of 40 |
| counts | all | 0.017 (0.000 to 0.097) | 0.026 | 0.43, 0.89, 1.03 | 20 of 40 |
| all | all | 0.001 (0.000 to 0.016) | 0.005 | 0.16, 0.24, 0.38 | 23 of 40 |

Control, `all` on both sides: largest loss 0.135.

| Memory | Partner | Over partner | Ratio of medians | Ratio of geometric means | Lower, higher, same (within 0.01 points) | Resamplings without a ratio |
| --- | --- | --- | --- | --- | --- | --- |
| last2 | last3 | copy | 1.307 (0.187 to 15.192) | 0.453 (0.330 to 0.660), the 21 draws where neither is 0 | 19, 2, 19 | 32% |
| last2 | counts | copy | 3.164 (0.815 to 39.634) | 1.306 (1.019 to 1.744), the 21 draws where neither is 0 | 10, 13, 17 | 32% |
| last2 | all | copy | 0.586 (0.000 to 8.220) | 0.193 (0.156 to 0.239), the 20 draws where neither is 0 | 21, 1, 18 | 32% |
| last2 | counts | last3 | 2.421 (1.304 to 9.638) | 2.885 (2.328 to 3.622), the 21 draws where neither is 0 | 0, 23, 17 | 32% |
| last2 | all | last3 | 0.448 (0.000 to 1.098) | 0.508 (0.447 to 0.583), the 20 draws where neither is 0 | 20, 2, 18 | 32% |
| last2 | all | counts | 0.185 (0.000 to 0.374) | 0.176 (0.147 to 0.211), the 21 draws where neither is 0 | 23, 0, 17 | 14% |
| counts | last3 | copy | 14.436 (0.000 to 43.519) | 1.996 (1.325 to 3.160), the 20 draws where neither is 0 | 8, 14, 18 | 31% |
| counts | all | copy | 0.224 (0.000 to 0.689) | 0.091 (0.063 to 0.134), the 20 draws where neither is 0 | 21, 0, 19 | 31% |
| counts | all | last3 | 0.015 (0.000 to 0.031) | 0.046 (0.035 to 0.060), the 20 draws where neither is 0 | 21, 0, 19 | 32% |

Winnings: average payoff minus the game's value, mean over the two seats, medians over the draws. Plus: the forgetful player wins more than the value.

| Memory | Trained against | Against the near-equilibrium | Against uniform play | Against the other training | For comparison, minus half the loss |
| --- | --- | --- | --- | --- | --- |
| last2 | copy | 0.000 (-0.059 to 0.000) | 38.345 (29.423 to 42.464) | 0.000 (0.000 to 0.020) | -0.228 |
| last2 | all | 0.000 (-0.008 to 0.000) | 37.290 (30.657 to 42.358) | -0.000 (-0.020 to 0.000) | -0.134 |
| counts | copy | -0.000 (-0.006 to 0.000) | 40.520 (30.410 to 44.883) | 0.000 (0.000 to 0.004) | -0.038 |
| counts | all | 0.000 (-0.006 to 0.000) | 39.794 (32.292 to 42.304) | -0.000 (-0.004 to 0.000) | -0.008 |

| Memory | `all` minus copy, draw by draw | Median | Mean | Draws where `all` wins more, less, same |
| --- | --- | --- | --- | --- |
| last2 | against the near-equilibrium | -0.000 (-0.000 to 0.000) | -0.189 | 5, 12, 23 |
| last2 | against uniform play | -0.071 (-0.401 to 0.000) | -1.096 | 14, 20, 6 |
| last2 | against each other (`all`'s own winnings) | -0.000 (-0.020 to 0.000) | -0.767 | 3, 16, 21 |
| counts | against the near-equilibrium | -0.000 (-0.000 to 0.000) | -0.035 | 2, 11, 27 |
| counts | against uniform play | -0.063 (-0.301 to 0.000) | -1.041 | 11, 21, 8 |
| counts | against each other (`all`'s own winnings) | -0.000 (-0.004 to 0.000) | -0.081 | 2, 13, 25 |

The game's value for player 1, in the same unit: median size 34.96, from -289.93 to 224.50; its error bar (the control's NashConv) at most 0.135.

| Draw | last2, copy | last2, last3 | last2, counts | last2, all | counts, copy | counts, last3 | counts, all | all, all | value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 151 | 6.867 | 0.901 | 9.296 | 0.521 | 3.404 | 1.937 | 0.059 | 0.024 | -77.96 |
| 152 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -145.24 |
| 153 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 14.86 |
| 154 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | 16.75 |
| 155 | 11.218 | 7.493 | 14.502 | 4.812 | 2.136 | 6.158 | 0.752 | 0.030 | -56.64 |
| 156 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -126.49 |
| 157 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -26.75 |
| 158 | 0.000 | 0.000 | 0.662 | 0.288 | 1.016 | 0.000 | 0.000 | 0.000 | -158.81 |
| 159 | 12.026 | 5.185 | 8.772 | 1.892 | 2.427 | 5.171 | 0.152 | 0.014 | -10.95 |
| 160 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -30.65 |
| 161 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -28.56 |
| 162 | 0.000 | 0.000 | 0.505 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -57.58 |
| 163 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -160.82 |
| 164 | 4.727 | 1.591 | 7.314 | 1.046 | 0.393 | 5.042 | 0.268 | 0.025 | -12.81 |
| 165 | 0.883 | 0.783 | 3.424 | 0.517 | 0.049 | 2.304 | 0.034 | 0.030 | -11.86 |
| 166 | 17.422 | 6.474 | 17.627 | 1.826 | 7.212 | 7.600 | 0.398 | 0.022 | -12.88 |
| 167 | 18.234 | 5.393 | 17.320 | 2.408 | 7.460 | 10.820 | 0.450 | 0.034 | 112.83 |
| 168 | 121.949 | 56.725 | 101.499 | 20.217 | 43.305 | 41.228 | 4.602 | 0.055 | -41.40 |
| 169 | 5.369 | 8.298 | 9.703 | 2.683 | 1.528 | 3.519 | 0.132 | 0.001 | -33.18 |
| 170 | 18.778 | 9.682 | 17.043 | 5.031 | 7.359 | 11.858 | 1.058 | 0.046 | 24.99 |
| 171 | 2.376 | 0.830 | 2.802 | 0.247 | 1.233 | 2.408 | 0.061 | 0.009 | 134.18 |
| 172 | 88.571 | 46.543 | 88.334 | 21.589 | 35.976 | 49.935 | 3.447 | 0.129 | 94.99 |
| 173 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 10.36 |
| 174 | 21.490 | 13.156 | 28.476 | 6.676 | 12.934 | 13.362 | 1.194 | 0.024 | 21.00 |
| 175 | 78.580 | 26.078 | 61.234 | 13.848 | 41.302 | 40.818 | 4.953 | 0.128 | 72.30 |
| 176 | 49.808 | 10.624 | 46.155 | 5.546 | 21.518 | 19.398 | 0.774 | 0.135 | -289.93 |
| 177 | 0.030 | 0.457 | 0.531 | 0.000 | 0.000 | 0.230 | 0.000 | 0.000 | 1.99 |
| 178 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -50.44 |
| 179 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -85.99 |
| 180 | 4.204 | 0.737 | 2.228 | 0.708 | 0.101 | 2.656 | 0.046 | 0.004 | 154.14 |
| 181 | 56.917 | 12.800 | 49.301 | 6.902 | 24.036 | 16.736 | 0.738 | 0.022 | -24.34 |
| 182 | 2.896 | 0.835 | 11.264 | 1.099 | 2.550 | 8.767 | 0.055 | 0.013 | 128.11 |
| 183 | 19.361 | 3.208 | 13.909 | 1.646 | 9.615 | 6.145 | 0.429 | 0.017 | 108.35 |
| 184 | 95.905 | 54.452 | 101.957 | 23.949 | 61.058 | 53.681 | 5.153 | 0.101 | 224.50 |
| 185 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | 26.60 |
| 186 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 36.75 |
| 187 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 29.63 |
| 188 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 8.66 |
| 189 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 | 31.31 |
| 190 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 17.23 |

## Exploring: draws 1 to 12, twist 1

12 draws.

| The player remembers | The partner remembers | Median loss | At 300 passes | 1,000 over 300 passes: smallest, median, largest | Draws with no loss (0.01% or less) |
| --- | --- | --- | --- | --- | --- |
| last2 | copy | 24.771 (14.110 to 38.505) | 21.886 | 0.64, 1.01, 1.21 | 0 of 12 |
| last2 | last3 | 10.269 (7.220 to 16.263) | 9.910 | 0.97, 1.01, 1.22 | 1 of 12 |
| last2 | counts | 20.137 (14.198 to 35.032) | 20.833 | 0.86, 0.98, 1.33 | 0 of 12 |
| last2 | all | 5.139 (2.601 to 9.770) | 5.338 | 0.94, 0.98, 1.01 | 0 of 12 |
| counts | copy | 9.970 (3.121 to 16.707) | 9.753 | 0.58, 1.01, 1.06 | 1 of 12 |
| counts | last3 | 13.434 (8.489 to 19.146) | 13.450 | 0.65, 0.99, 1.17 | 1 of 12 |
| counts | all | 0.772 (0.562 to 1.636) | 0.882 | 0.23, 0.94, 0.96 | 1 of 12 |
| all | all | 0.031 (0.015 to 0.051) | 0.103 | 0.07, 0.31, 0.34 | 3 of 12 |

Control, `all` on both sides: largest loss 0.106.

| Memory | Partner | Over partner | Ratio of medians | Ratio of geometric means | Lower, higher, same (within 0.01 points) | Resamplings without a ratio |
| --- | --- | --- | --- | --- | --- | --- |
| last2 | last3 | copy | 0.415 (0.344 to 0.654) | 0.476 (0.407 to 0.562), the 11 draws where neither is 0 | 12, 0, 0 | 0% |
| last2 | counts | copy | 0.813 (0.624 to 1.324) | 1.135 (0.860 to 1.586) | 6, 6, 0 | 0% |
| last2 | all | copy | 0.207 (0.121 to 0.321) | 0.245 (0.184 to 0.337) | 11, 0, 1 | 0% |
| last2 | counts | last3 | 1.961 (1.311 to 2.950) | 2.021 (1.596 to 2.554), the 11 draws where neither is 0 | 1, 11, 0 | 0% |
| last2 | all | last3 | 0.500 (0.329 to 0.615) | 0.446 (0.398 to 0.501), the 11 draws where neither is 0 | 11, 1, 0 | 0% |
| last2 | all | counts | 0.255 (0.131 to 0.342) | 0.216 (0.168 to 0.277) | 12, 0, 0 | 0% |
| counts | last3 | copy | 1.347 (0.964 to 2.757) | 1.707 (1.097 to 2.979), the 11 draws where neither is 0 | 4, 7, 1 | 0% |
| counts | all | copy | 0.077 (0.067 to 0.172) | 0.115 (0.095 to 0.142), the 11 draws where neither is 0 | 11, 0, 1 | 0% |
| counts | all | last3 | 0.057 (0.049 to 0.097) | 0.068 (0.044 to 0.095), the 11 draws where neither is 0 | 11, 0, 1 | 0% |

Winnings: average payoff minus the game's value, mean over the two seats, medians over the draws. Plus: the forgetful player wins more than the value.

| Memory | Trained against | Against the near-equilibrium | Against uniform play | Against the other training | For comparison, minus half the loss |
| --- | --- | --- | --- | --- | --- |
| last2 | copy | -0.384 (-0.616 to -0.126) | 26.461 (11.724 to 36.145) | 0.856 (0.564 to 1.709) | -12.385 |
| last2 | all | -0.598 (-0.707 to -0.356) | 26.743 (13.520 to 37.265) | -0.856 (-1.709 to -0.564) | -2.569 |
| counts | copy | -0.051 (-0.092 to -0.011) | 24.506 (10.682 to 35.616) | 0.147 (0.083 to 0.416) | -4.985 |
| counts | all | -0.092 (-0.184 to -0.029) | 27.322 (12.116 to 36.587) | -0.147 (-0.416 to -0.083) | -0.386 |

| Memory | `all` minus copy, draw by draw | Median | Mean | Draws where `all` wins more, less, same |
| --- | --- | --- | --- | --- |
| last2 | against the near-equilibrium | -0.214 (-0.420 to -0.004) | -0.258 | 3, 8, 1 |
| last2 | against uniform play | 0.173 (-1.058 to 0.727) | -0.069 | 7, 5, 0 |
| last2 | against each other (`all`'s own winnings) | -0.856 (-1.709 to -0.564) | -1.349 | 0, 11, 1 |
| counts | against the near-equilibrium | -0.060 (-0.111 to -0.017) | -0.081 | 1, 9, 2 |
| counts | against uniform play | 0.130 (-0.185 to 0.884) | 0.474 | 6, 6, 0 |
| counts | against each other (`all`'s own winnings) | -0.147 (-0.416 to -0.083) | -0.255 | 0, 10, 2 |

The game's value for player 1, in the same unit: median size 87.53, from -203.02 to 477.57; its error bar (the control's NashConv) at most 0.106.

| Draw | last2, copy | last2, last3 | last2, counts | last2, all | counts, copy | counts, last3 | counts, all | all, all | value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.049 | 0.000 | 0.338 | 0.057 | 0.000 | 0.000 | 0.000 | 0.000 | 59.59 |
| 2 | 16.413 | 9.809 | 9.352 | 4.785 | 0.174 | 5.241 | 0.040 | 0.009 | 303.33 |
| 3 | 53.298 | 25.509 | 50.227 | 12.174 | 31.519 | 31.220 | 2.928 | 0.106 | 477.57 |
| 4 | 34.468 | 16.263 | 19.045 | 5.493 | 13.939 | 11.960 | 0.827 | 0.031 | 245.38 |
| 5 | 26.605 | 8.588 | 35.410 | 2.601 | 9.251 | 12.399 | 0.718 | 0.041 | -161.62 |
| 6 | 14.110 | 5.579 | 14.896 | 2.514 | 6.651 | 8.489 | 0.562 | 0.015 | 28.52 |
| 7 | 10.915 | 10.728 | 21.229 | 5.765 | 3.121 | 14.906 | 0.670 | 0.106 | 6.75 |
| 8 | 5.525 | 2.569 | 6.286 | 0.857 | 3.119 | 3.137 | 0.509 | 0.005 | -110.48 |
| 9 | 22.936 | 7.220 | 18.951 | 2.934 | 10.690 | 14.468 | 1.202 | 0.035 | -203.02 |
| 10 | 43.879 | 14.524 | 59.784 | 9.770 | 27.436 | 26.093 | 3.781 | 0.030 | -16.04 |
| 11 | 40.644 | 21.135 | 35.032 | 11.149 | 22.725 | 19.016 | 2.206 | 0.030 | -26.17 |
| 12 | 38.505 | 25.872 | 28.267 | 13.071 | 15.039 | 23.823 | 1.636 | 0.071 | -64.58 |
