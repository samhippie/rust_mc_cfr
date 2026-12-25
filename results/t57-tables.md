# Topic 57: ease, keep or tighten the pull at the end of training, in tables

Made by `python experiments/t57_pull.py tables`; the words are explained at the top of that script, the plan is topic 57 in claude-scratch. Games: draws 311 to 390 of topic 44's chain games, two stages. Step 3.7, 100 traversals a pass, 5% uniform play in the copy, two seeds.

*Error:* NashConv over the payoff range, median of five readings, mean of both seeds. *Effect:* the mean error of a branch over the 80 games, divided by the mean error with the pull kept. Above 1 the change hurts. In brackets the 90% band over the games. `ease`: the pull goes to a fifth, `tighten`: to four times.

## The predictions

The ratio of mean errors decides. The geometric mean of the games' own ratios stands beside it.

| | What | Holds | Against | Ratio of mean errors | Geometric mean | Verdict | Near a line |
|---|---|---|---|---|---|---|---|
| **P1** | Trunk 800: `ease` at 0.027 over `ease` at 0.1 | at least 1.3 | at most 1.1 | 2.04 (1.82 to 2.28) | 1.32 (1.20 to 1.46) | **holds** | no |
| **P2** | Trunk 3,200, pull 0.045, after 1,000 passes: `tighten` | at most 0.8 | at least 0.95 | 2.45 (2.24 to 2.75) | 4.41 (3.70 to 5.28) | **against** | no |
| **P3** | Pull 0.045, `ease`: trunk 3,200 over trunk 800, both read after 100 passes | no line | | 1.00 (0.93 to 1.07) | 0.95 (0.91 to 0.99) | | |
| | the same, the long one read after 1,000 | no line | | 0.93 (0.86 to 0.99) | 0.16 (0.09 to 0.26) | | |

"Holds" also needs a band without 1, "against" a band without the line of "holds".

The same comparisons, measured otherwise (no verdicts):

| | P1 | P2 | P3, both after 100 | P3, long after 1,000 |
|---|---|---|---|---|
| **As judged** | 2.04 (1.82 to 2.28) | 2.45 (2.24 to 2.75) | 1.00 (0.93 to 1.07) | 0.93 (0.86 to 0.99) |
| Averages that begin empty | 2.25 (2.02 to 2.53) | 2.45 (2.24 to 2.75) | 0.97 (0.90 to 1.06) | 0.65 (0.59 to 0.71) |
| Last policy instead of the average | 0.95 (0.87 to 1.04) | 0.69 (0.63 to 0.78) | 1.03 (0.95 to 1.11) | 0.96 (0.90 to 1.03) |
| Geometric mean of the games' ratios | 1.32 (1.20 to 1.46) | 4.41 (3.70 to 5.28) | 0.95 (0.91 to 0.99) | 0.16 (0.09 to 0.26) |
| Geometric mean, averages that begin empty | 1.26 (1.10 to 1.45) | 4.41 (3.70 to 5.28) | 0.96 (0.91 to 1.02) | 0.19 (0.12 to 0.28) |
| Only the 51 games that must mix | 1.95 (1.73 to 2.18) | 2.04 (1.91 to 2.21) | 0.99 (0.92 to 1.07) | 0.93 (0.87 to 1.00) |
| Only the 29 games that needn't mix | 1.37 (1.03 to 1.64) | 9.91 (8.38 to 12.06) | 0.86 (0.79 to 0.92) | 0.18 (0.10 to 0.26) |
| Without the five games that weigh most | 1.90 (1.73 to 2.09) | 2.67 (2.40 to 3.03) | | |

Left out in the last row: draws 324, 331, 345, 348, 372 for P1, 340, 345, 348, 370, 372 for P2 (errors over their cell's mean, summed over the cells of the prediction).

## Effects for every pull and trunk

"Begun": the average begins as the policy its part starts from (judged). "Empty": it begins with nothing, as in topic 49. Same runs.

| Trunk | Pull | Error kept, % of the range | `ease`, begun | `ease`, empty | `tighten`, begun | `tighten`, empty |
|---|---|---|---|---|---|---|
| 800, read after 100 | 0.027 | 0.1906 | 1.17 (1.04 to 1.31) | 1.54 (1.40 to 1.68) | 1.82 (1.68 to 1.98) | 1.56 (1.40 to 1.77) |
| 800, read after 100 | 0.045 | 0.2245 | 0.87 (0.80 to 0.93) | 1.25 (1.13 to 1.35) | 2.23 (2.07 to 2.43) | 2.28 (2.07 to 2.55) |
| 800, read after 100 | 0.1 | 0.4112 | 0.58 (0.54 to 0.61) | 0.69 (0.61 to 0.75) | 2.27 (2.13 to 2.43) | 2.68 (2.48 to 2.91) |
| 3,200, read after 100 | 0.027 | 0.2073 | 1.02 (0.94 to 1.09) | 1.39 (1.29 to 1.48) | 1.82 (1.70 to 1.97) | 1.60 (1.47 to 1.79) |
| 3,200, read after 100 | 0.045 | 0.2419 | 0.87 (0.80 to 0.93) | 1.21 (1.11 to 1.30) | 2.18 (2.03 to 2.38) | 2.31 (2.11 to 2.58) |
| 3,200, read after 100 | 0.1 | 0.4015 | 0.60 (0.57 to 0.63) | 0.68 (0.62 to 0.74) | 2.22 (2.05 to 2.42) | 2.60 (2.39 to 2.86) |
| 3,200, read after 1,000 | 0.027 | 0.2603 | 1.08 (0.95 to 1.21) | 1.08 (0.95 to 1.21) | 2.02 (1.86 to 2.24) | 2.02 (1.86 to 2.24) |
| 3,200, read after 1,000 | 0.045 | 0.3113 | 0.81 (0.72 to 0.89) | 0.81 (0.72 to 0.89) | 2.45 (2.24 to 2.75) | 2.45 (2.24 to 2.75) |
| 3,200, read after 1,000 | 0.1 | 0.4949 | 0.50 (0.44 to 0.56) | 0.50 (0.44 to 0.56) | 3.02 (2.71 to 3.41) | 3.02 (2.71 to 3.41) |

### Games that must mix, averages begun

| Trunk | Pull | Error kept, % of the range | `ease` | `tighten` |
|---|---|---|---|---|
| 800, read after 100 | 0.027 | 0.2864 | 1.20 (1.07 to 1.34) | 1.66 (1.54 to 1.78) |
| 800, read after 100 | 0.045 | 0.3227 | 0.91 (0.84 to 0.97) | 1.97 (1.86 to 2.10) |
| 800, read after 100 | 0.1 | 0.5271 | 0.62 (0.58 to 0.65) | 1.99 (1.89 to 2.11) |
| 3,200, read after 100 | 0.027 | 0.3151 | 1.04 (0.97 to 1.11) | 1.67 (1.57 to 1.78) |
| 3,200, read after 100 | 0.045 | 0.3545 | 0.90 (0.84 to 0.96) | 1.93 (1.82 to 2.06) |
| 3,200, read after 100 | 0.1 | 0.5280 | 0.65 (0.63 to 0.68) | 1.90 (1.77 to 2.04) |
| 3,200, read after 1,000 | 0.027 | 0.3980 | 1.11 (0.97 to 1.24) | 1.78 (1.67 to 1.93) |
| 3,200, read after 1,000 | 0.045 | 0.4628 | 0.85 (0.76 to 0.93) | 2.04 (1.91 to 2.21) |
| 3,200, read after 1,000 | 0.1 | 0.6731 | 0.57 (0.52 to 0.63) | 2.39 (2.18 to 2.64) |

### Games that needn't mix, averages begun

| Trunk | Pull | Error kept, % of the range | `ease` | `tighten` |
|---|---|---|---|---|
| 800, read after 100 | 0.027 | 0.0221 | 0.53 (0.39 to 0.64) | 5.48 (4.22 to 7.69) |
| 800, read after 100 | 0.045 | 0.0520 | 0.45 (0.36 to 0.53) | 5.09 (4.23 to 6.35) |
| 800, read after 100 | 0.1 | 0.2074 | 0.39 (0.34 to 0.43) | 3.50 (3.11 to 3.98) |
| 3,200, read after 100 | 0.027 | 0.0176 | 0.45 (0.33 to 0.55) | 6.54 (5.17 to 8.87) |
| 3,200, read after 100 | 0.045 | 0.0439 | 0.38 (0.31 to 0.45) | 5.77 (4.82 to 7.13) |
| 3,200, read after 100 | 0.1 | 0.1790 | 0.35 (0.31 to 0.39) | 3.87 (3.47 to 4.34) |
| 3,200, read after 1,000 | 0.027 | 0.0182 | 0.10 (0.04 to 0.17) | 11.03 (8.75 to 14.69) |
| 3,200, read after 1,000 | 0.045 | 0.0449 | 0.08 (0.04 to 0.13) | 9.91 (8.38 to 12.06) |
| 3,200, read after 1,000 | 0.1 | 0.1815 | 0.07 (0.04 to 0.09) | 7.11 (6.43 to 7.90) |

### Last policy, all games

| Trunk | Pull | Error kept, % of the range | `ease` | `tighten` |
|---|---|---|---|---|
| 800, read after 100 | 0.027 | 1.9111 | 1.95 (1.84 to 2.08) | 0.53 (0.49 to 0.57) |
| 800, read after 100 | 0.045 | 1.5582 | 2.05 (1.93 to 2.16) | 0.60 (0.54 to 0.68) |
| 800, read after 100 | 0.1 | 1.1056 | 2.06 (1.94 to 2.17) | 1.07 (0.93 to 1.27) |
| 3,200, read after 100 | 0.027 | 1.8887 | 1.80 (1.68 to 1.93) | 0.55 (0.52 to 0.59) |
| 3,200, read after 100 | 0.045 | 1.4435 | 2.11 (1.99 to 2.22) | 0.66 (0.61 to 0.74) |
| 3,200, read after 100 | 0.1 | 1.0818 | 1.98 (1.84 to 2.12) | 1.05 (0.90 to 1.26) |
| 3,200, read after 1,000 | 0.027 | 2.1527 | 1.89 (1.79 to 1.99) | 0.61 (0.56 to 0.67) |
| 3,200, read after 1,000 | 0.045 | 1.7882 | 1.97 (1.88 to 2.07) | 0.69 (0.63 to 0.78) |
| 3,200, read after 1,000 | 0.1 | 1.3081 | 1.87 (1.74 to 1.98) | 1.28 (1.10 to 1.55) |

### Geometric means and added error, all games, averages begun

Added: mean error of the branch less that of `keep`, in hundredths of a percent of the payoff range.

| Trunk | Pull | `ease`, geometric | `tighten`, geometric | `ease`, added | `tighten`, added |
|---|---|---|---|---|---|
| 800, read after 100 | 0.027 | 0.61 (0.52 to 0.72) | 3.74 (2.98 to 4.72) | 3.33 (0.73 to 6.53) | 15.55 (13.81 to 17.35) |
| 800, read after 100 | 0.045 | 0.55 (0.49 to 0.63) | 3.33 (2.90 to 3.84) | -2.96 (-4.34 to -1.55) | 27.59 (25.40 to 29.91) |
| 800, read after 100 | 0.1 | 0.47 (0.43 to 0.50) | 2.62 (2.42 to 2.83) | -17.44 (-19.10 to -15.91) | 52.23 (49.62 to 54.78) |
| 3,200, read after 100 | 0.027 | 0.57 (0.49 to 0.66) | 3.83 (3.07 to 4.82) | 0.36 (-1.05 to 2.06) | 16.90 (14.92 to 18.98) |
| 3,200, read after 100 | 0.045 | 0.53 (0.46 to 0.59) | 3.35 (2.92 to 3.88) | -3.25 (-4.48 to -1.82) | 28.58 (26.13 to 31.15) |
| 3,200, read after 100 | 0.1 | 0.47 (0.44 to 0.51) | 2.67 (2.44 to 2.91) | -15.88 (-17.54 to -14.36) | 48.85 (46.40 to 51.25) |
| 3,200, read after 1,000 | 0.027 | 0.07 (0.03 to 0.14) | 4.89 (3.81 to 6.38) | 2.09 (-1.31 to 5.79) | 26.51 (23.75 to 29.49) |
| 3,200, read after 1,000 | 0.045 | 0.09 (0.04 to 0.16) | 4.41 (3.70 to 5.28) | -6.03 (-8.34 to -3.66) | 45.26 (42.11 to 48.65) |
| 3,200, read after 1,000 | 0.1 | 0.15 (0.10 to 0.21) | 4.00 (3.54 to 4.50) | -24.55 (-27.64 to -21.57) | 99.91 (94.83 to 104.91) |

## Mean errors, and how much the five largest games make of them

Averages begun, all games, % of the payoff range. In brackets the share of the sum that a cell's own five largest games make up (of 80, so 6% if all were alike).

| Trunk | Pull | `keep` | `ease` | `tighten` |
|---|---|---|---|---|
| 800, read after 100 | 0.027 | 0.1906 (22%) | 0.2238 (32%) | 0.3461 (17%) |
| 800, read after 100 | 0.045 | 0.2245 (22%) | 0.1949 (25%) | 0.5004 (15%) |
| 800, read after 100 | 0.1 | 0.4112 (15%) | 0.2368 (20%) | 0.9335 (12%) |
| 3,200, read after 100 | 0.027 | 0.2073 (25%) | 0.2109 (30%) | 0.3763 (19%) |
| 3,200, read after 100 | 0.045 | 0.2419 (23%) | 0.2095 (29%) | 0.5277 (16%) |
| 3,200, read after 100 | 0.1 | 0.4015 (18%) | 0.2426 (22%) | 0.8900 (12%) |
| 3,200, read after 1,000 | 0.027 | 0.2603 (24%) | 0.2812 (35%) | 0.5255 (19%) |
| 3,200, read after 1,000 | 0.045 | 0.3113 (22%) | 0.2510 (30%) | 0.7639 (16%) |
| 3,200, read after 1,000 | 0.1 | 0.4949 (17%) | 0.2494 (26%) | 1.4940 (10%) |

## The curve

Mean error by pass, averages begun, % of the payoff range. The pull changes until pass 200, then the branch starts again from its own average. Everything is in `t57-curve.csv`, the picture is `t57-curve.png`.

Trunk 800:

| Pull | Branch | 0 | 100 | 200 | 220 | 260 | 300 |
|---|---|---|---|---|---|---|---|
| 0.027 | `keep` | 0.2896 | 0.1842 | 0.2545 | 0.2273 | 0.1912 | 0.1679 |
| 0.027 | `ease` | 0.2896 | 0.1800 | 0.2368 | 0.2269 | 0.2235 | 0.2508 |
| 0.027 | `tighten` | 0.2896 | 0.1977 | 0.4029 | 0.3750 | 0.3438 | 0.3296 |
| 0.045 | `keep` | 0.3748 | 0.2321 | 0.2948 | 0.2656 | 0.2256 | 0.1976 |
| 0.045 | `ease` | 0.3748 | 0.2256 | 0.2129 | 0.1974 | 0.2012 | 0.1944 |
| 0.045 | `tighten` | 0.3748 | 0.2859 | 0.5190 | 0.5061 | 0.4994 | 0.4999 |
| 0.1 | `keep` | 0.6285 | 0.4699 | 0.4941 | 0.4594 | 0.4084 | 0.3873 |
| 0.1 | `ease` | 0.6285 | 0.4269 | 0.3142 | 0.2861 | 0.2367 | 0.2069 |
| 0.1 | `tighten` | 0.6285 | 0.5953 | 0.8681 | 0.8919 | 0.9326 | 0.9656 |

Trunk 3,200:

| Pull | Branch | 0 | 100 | 200 | 220 | 300 | 400 | 600 | 800 | 1,000 | 1,200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.027 | `keep` | 0.2652 | 0.1729 | 0.2571 | 0.2336 | 0.1650 | 0.2530 | 0.2733 | 0.2670 | 0.2560 | 0.2659 |
| 0.027 | `ease` | 0.2652 | 0.1739 | 0.2191 | 0.2088 | 0.1966 | 0.2772 | 0.2965 | 0.2868 | 0.2813 | 0.2974 |
| 0.027 | `tighten` | 0.2652 | 0.1868 | 0.4244 | 0.4005 | 0.3392 | 0.4599 | 0.5379 | 0.5610 | 0.5039 | 0.5420 |
| 0.045 | `keep` | 0.3245 | 0.2072 | 0.3100 | 0.2750 | 0.1962 | 0.3115 | 0.3337 | 0.3444 | 0.3009 | 0.3237 |
| 0.045 | `ease` | 0.3245 | 0.2011 | 0.2290 | 0.2153 | 0.1960 | 0.2402 | 0.2848 | 0.2610 | 0.2636 | 0.2606 |
| 0.045 | `tighten` | 0.3245 | 0.2537 | 0.5356 | 0.5269 | 0.5165 | 0.6214 | 0.7728 | 0.8084 | 0.7708 | 0.7785 |
| 0.1 | `keep` | 0.5385 | 0.4042 | 0.4726 | 0.4415 | 0.3620 | 0.4651 | 0.5250 | 0.5406 | 0.4826 | 0.5147 |
| 0.1 | `ease` | 0.5385 | 0.3668 | 0.3016 | 0.2770 | 0.1950 | 0.2367 | 0.2533 | 0.2711 | 0.2413 | 0.2613 |
| 0.1 | `tighten` | 0.5385 | 0.5252 | 0.8109 | 0.8392 | 0.9214 | 1.0646 | 1.3603 | 1.4479 | 1.4818 | 1.5003 |

The trunks alone:

| Pull | 100 | 200 | 400 | 800 | 1,600 | 3,200 |
|---|---|---|---|---|---|---|
| 0.027 | 2.2132 | 0.9099 | 0.3005 | 0.2896 | 0.3018 | 0.2652 |
| 0.045 | 2.1899 | 1.0387 | 0.4065 | 0.3748 | 0.3858 | 0.3245 |
| 0.1 | 4.0157 | 2.2775 | 0.8949 | 0.6285 | 0.5729 | 0.5385 |

## Choices the plan left open

Made before any run and agreed with the coordinating session.

1. *Without the five largest games:* the five that weigh most in that prediction. A game's errors are divided by their cell's mean and summed over the prediction's cells, four for P1 and two for P2. The shares above are each cell's own five largest.
2. *Geometric mean:* the two seeds are averaged in logarithms, as in topic 49. The ratio of mean errors takes the mean of the two seeds' errors.
3. *Bands on the right side:* "holds" needs the whole band above 1 in P1 and below 1 in P2, "against" a band wholly short of the line of "holds".
4. *Near a line:* the value, or the band's end that decides, is within 5% of it.
5. *The empty average of the trunk* begins in pass 1, as in topic 49. It is only read.

*Cost:* 0.019 core-hours so far. Errors below 1e-17 that the geometric mean raised to it: 0.
