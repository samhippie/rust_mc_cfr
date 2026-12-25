# Topic 55, tables

Written by `experiments/t55_tables.py tables`; how every number is made is described there. *Error:* NashConv over the payoff range. *Mean:* geometric, over ten games and two seeds. *Band:* 90%, by redrawing the games. *Hole factor:* the error after pass 1,000 over that with exact play at the rare places. *Stage:* mean error after passes 460, 480, 500 (first) or 960, 980, 1,000 (second, decides).

## Verdicts

|  | Result | First stage | Holds, against | Verdict |  |
|---|---|---|---|---|---|
| **P1.** Mean hole factor of arm a | 3.21 (2.46 to 4.20) |  | at least 1.5, at most 1.2 | **holds** | 9 of 10 games and 17 of 20 runs at 1.5 or more |
| **P2.** The share's part of the mean ln hole factor at pull 0.1 | 93% gone (87% to 99%) |  | at least 50%, at most 20%; needs a factor of 1.65 without the share | **holds** | factors 1.05 (1.01 to 1.10) with it, 2.06 (1.55 to 2.76) without |
| **P3.** Odd opponents: error of d over a | 0.38 (0.27 to 0.55) | 0.36 (0.25 to 0.52) | at most 0.67, at least 0.87 | **holds** | the first stage alone would say: holds |
| **P4.** Wider: error of e over a | 0.63 (0.47 to 0.87) | 0.62 (0.48 to 0.84) | at most 0.67, at least 0.87 | **holds** | the first stage alone would say: holds |

### With one game left out

|  | All games | Range of the ten values | Verdicts | Games without which it changes |
|---|---|---|---|---|
| P1 | 3.21 | 2.89 to 3.56 | holds 10 times | none |
| P2 | 0.93 | 0.92 to 0.96 | holds 10 times | none |
| P3 | 0.38 | 0.32 to 0.44 | holds 10 times | none |
| P4 | 0.63 | 0.56 to 0.68 | holds 7 times, between 3 times | 40750, 51528, 30519 |

## The arms side by side

| Arm | Pull | Share | Extra | Error at pass 100 | 300 | 500 | 1,000 | Mean hole factor | Runs with a factor of 1.5 or more at pass 1,000 | at 900 and at 1,000 | Error without folds, second stage | Averaged weights, second stage | Runs that end over 1.5 times above their own best |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **a** | 0.045 | 5% | the 6v6 bot's setting | 0.0238 | 0.0193 | 0.0280 | 0.0216 | 3.21 (2.46 to 4.20) | 17 of 20 | 16 of 20 | 0.0078 | 0.0223 | 16 of 20 |
| **b** | 0.1 | 5% |  | 0.0445 | 0.0163 | 0.0102 | 0.0066 | 1.05 (1.01 to 1.10) | 0 of 20 | 0 of 20 | 0.0064 | 0.0066 | 0 of 20 |
| **c** | 0.1 | 0 |  | 0.0445 | 0.0157 | 0.0134 | 0.0384 | 2.06 (1.55 to 2.76) | 13 of 20 | 12 of 20 | 0.0201 | 0.0357 | 16 of 20 |
| **d** | 0.045 | 5% | odd opponents | 0.0250 | 0.0102 | 0.0099 | 0.0086 | 0.99 (0.94 to 1.05) | 0 of 20 | 0 of 20 | 0.0086 | 0.0078 | 1 of 20 |
| **e** | 0.045 | 5% | layers of 256 | 0.0233 | 0.0150 | 0.0174 | 0.0129 | 2.66 (1.70 to 4.27) | 11 of 20 | 11 of 20 | 0.0057 | 0.0133 | 9 of 20 |

## Beside P3 and P4

*Added error:* the first arm's error minus the second's. Seeds are averaged as plain errors there and in the ratio of mean errors.

|  | Error | Stage | Mean ratio (band) | Lowest and highest game | Ratio of the mean errors | Added error, mean over games | Games with a lower mean error |
|---|---|---|---|---|---|---|---|
| d over a | last network (decides) | second | 0.38 (0.27 to 0.55) | 0.11 to 1.69 | 0.32 (0.24 to 0.42) | -0.0211 (-0.0302 to -0.0129) | 9 of 10 |
| d over a | last network (decides) | first | 0.36 (0.25 to 0.52) | 0.13 to 1.46 | 0.28 (0.22 to 0.40) | -0.0281 (-0.0402 to -0.0162) | 9 of 10 |
| d over a | without folds | second | 1.10 (0.88 to 1.35) | 0.43 to 2.15 | 1.04 (0.85 to 1.26) | +0.0004 (-0.0015 to +0.0020) | 2 of 10 |
| d over a | without folds | first | 0.93 (0.81 to 1.06) | 0.62 to 1.48 | 0.88 (0.79 to 1.00) | -0.0016 (-0.0031 to -0.0000) | 8 of 10 |
| d over a | averaged weights | second | 0.35 (0.25 to 0.52) | 0.11 to 2.07 | 0.28 (0.22 to 0.39) | -0.0215 (-0.0309 to -0.0130) | 9 of 10 |
| d over a | averaged weights | first | 0.42 (0.28 to 0.64) | 0.13 to 1.60 | 0.31 (0.23 to 0.45) | -0.0208 (-0.0311 to -0.0109) | 7 of 10 |
| e over a | last network (decides) | second | 0.63 (0.47 to 0.87) | 0.34 to 1.97 | 0.78 (0.53 to 1.04) | -0.0069 (-0.0150 to +0.0011) | 7 of 10 |
| e over a | last network (decides) | first | 0.62 (0.48 to 0.84) | 0.34 to 2.31 | 0.68 (0.50 to 0.97) | -0.0124 (-0.0230 to -0.0010) | 9 of 10 |
| e over a | without folds | second | 0.72 (0.61 to 0.84) | 0.39 to 1.05 | 0.70 (0.57 to 0.86) | -0.0028 (-0.0050 to -0.0010) | 9 of 10 |
| e over a | without folds | first | 0.75 (0.66 to 0.84) | 0.54 to 1.07 | 0.73 (0.65 to 0.81) | -0.0034 (-0.0049 to -0.0020) | 9 of 10 |
| e over a | averaged weights | second | 0.59 (0.42 to 0.87) | 0.26 to 2.34 | 0.80 (0.51 to 1.10) | -0.0061 (-0.0148 to +0.0028) | 7 of 10 |
| e over a | averaged weights | first | 0.63 (0.52 to 0.78) | 0.34 to 1.65 | 0.62 (0.48 to 0.85) | -0.0114 (-0.0195 to -0.0034) | 9 of 10 |

## Other pairs (no line, nobody asked beforehand)

|  | Error | Stage | Mean ratio (band) | Lowest and highest game | Ratio of the mean errors | Added error, mean over games | Games with a lower mean error |
|---|---|---|---|---|---|---|---|
| b over a (stronger pull, same share) | last network (decides) | second | 0.30 (0.21 to 0.41) | 0.12 to 1.21 | 0.23 (0.18 to 0.30) | -0.0238 (-0.0333 to -0.0151) | 9 of 10 |
| b over a (stronger pull, same share) | last network (decides) | first | 0.36 (0.25 to 0.53) | 0.12 to 1.15 | 0.27 (0.21 to 0.38) | -0.0286 (-0.0410 to -0.0165) | 9 of 10 |
| b over a (stronger pull, same share) | without folds | second | 0.82 (0.66 to 1.00) | 0.39 to 1.53 | 0.71 (0.58 to 0.91) | -0.0027 (-0.0051 to -0.0006) | 8 of 10 |
| b over a (stronger pull, same share) | without folds | first | 0.91 (0.75 to 1.15) | 0.53 to 2.56 | 0.82 (0.72 to 0.99) | -0.0022 (-0.0043 to -0.0001) | 7 of 10 |
| b over a (stronger pull, same share) | averaged weights | second | 0.29 (0.21 to 0.42) | 0.12 to 1.50 | 0.23 (0.18 to 0.31) | -0.0233 (-0.0327 to -0.0145) | 9 of 10 |
| b over a (stronger pull, same share) | averaged weights | first | 0.55 (0.35 to 0.88) | 0.15 to 2.32 | 0.39 (0.29 to 0.59) | -0.0183 (-0.0291 to -0.0080) | 7 of 10 |
| c over b (the share taken away at pull 0.1) | last network (decides) | second | 5.80 (3.75 to 8.85) | 1.39 to 18.69 | 8.04 (5.54 to 10.89) | +0.0492 (+0.0304 to +0.0696) | 0 of 10 |
| c over b (the share taken away at pull 0.1) | last network (decides) | first | 1.32 (1.13 to 1.53) | 0.87 to 1.82 | 1.42 (1.22 to 1.60) | +0.0045 (+0.0022 to +0.0066) | 3 of 10 |
| c over b (the share taken away at pull 0.1) | without folds | second | 3.14 (2.49 to 3.89) | 1.39 to 5.32 | 3.52 (2.88 to 4.13) | +0.0166 (+0.0114 to +0.0218) | 0 of 10 |
| c over b (the share taken away at pull 0.1) | without folds | first | 1.17 (1.06 to 1.28) | 0.87 to 1.52 | 1.21 (1.10 to 1.32) | +0.0022 (+0.0009 to +0.0035) | 3 of 10 |
| c over b (the share taken away at pull 0.1) | averaged weights | second | 5.44 (3.52 to 8.27) | 1.14 to 18.78 | 7.54 (5.22 to 10.20) | +0.0449 (+0.0273 to +0.0639) | 0 of 10 |
| c over b (the share taken away at pull 0.1) | averaged weights | first | 1.00 (0.96 to 1.05) | 0.88 to 1.14 | 1.02 (0.97 to 1.06) | +0.0002 (-0.0004 to +0.0008) | 4 of 10 |
| c over a | last network (decides) | second | 1.72 (1.16 to 2.55) | 0.56 to 5.70 | 1.82 (1.31 to 2.47) | +0.0254 (+0.0098 to +0.0424) | 3 of 10 |
| c over a | last network (decides) | first | 0.47 (0.36 to 0.62) | 0.22 to 1.18 | 0.38 (0.32 to 0.49) | -0.0241 (-0.0350 to -0.0137) | 9 of 10 |
| c over a | without folds | second | 2.56 (2.09 to 3.19) | 1.32 to 4.97 | 2.50 (2.10 to 3.09) | +0.0139 (+0.0099 to +0.0179) | 0 of 10 |
| c over a | without folds | first | 1.07 (0.90 to 1.28) | 0.65 to 2.22 | 1.00 (0.88 to 1.16) | -0.0000 (-0.0018 to +0.0017) | 5 of 10 |
| c over a | averaged weights | second | 1.60 (1.05 to 2.45) | 0.39 to 5.17 | 1.72 (1.24 to 2.31) | +0.0217 (+0.0074 to +0.0370) | 3 of 10 |
| c over a | averaged weights | first | 0.56 (0.37 to 0.85) | 0.15 to 2.07 | 0.40 (0.30 to 0.58) | -0.0181 (-0.0286 to -0.0083) | 7 of 10 |
| e over d | last network (decides) | second | 1.66 (1.03 to 2.70) | 0.43 to 10.02 | 2.47 (1.41 to 3.88) | +0.0142 (+0.0042 to +0.0256) | 3 of 10 |
| e over d | last network (decides) | first | 1.74 (1.16 to 2.64) | 0.40 to 6.32 | 2.42 (1.61 to 3.39) | +0.0158 (+0.0068 to +0.0256) | 3 of 10 |
| e over d | without folds | second | 0.66 (0.56 to 0.77) | 0.43 to 1.09 | 0.67 (0.55 to 0.80) | -0.0032 (-0.0052 to -0.0017) | 8 of 10 |
| e over d | without folds | first | 0.81 (0.69 to 0.90) | 0.39 to 1.01 | 0.83 (0.72 to 0.92) | -0.0019 (-0.0032 to -0.0009) | 9 of 10 |
| e over d | averaged weights | second | 1.70 (1.00 to 2.95) | 0.36 to 11.77 | 2.80 (1.50 to 4.46) | +0.0154 (+0.0044 to +0.0279) | 4 of 10 |
| e over d | averaged weights | first | 1.50 (1.02 to 2.19) | 0.41 to 4.71 | 2.01 (1.40 to 2.71) | +0.0094 (+0.0036 to +0.0154) | 3 of 10 |

## Game by game

Hole factor after pass 1,000 and mean error of the second stage, mean of both seeds' logs.

| Game | Factor a | Factor b | Factor c | Factor d | Factor e | Error a | Error b | Error c | Error d | Error e |
|---|---|---|---|---|---|---|---|---|---|---|
| 72685 | 4.61 | 1.20 | 5.03 | 0.97 | 13.75 | 0.0566 | 0.0071 | 0.1334 | 0.0064 | 0.0638 |
| 40750 | 2.26 | 1.26 | 1.83 | 1.06 | 1.24 | 0.0407 | 0.0110 | 0.0753 | 0.0220 | 0.0144 |
| 51528 | 2.27 | 1.00 | 1.00 | 1.08 | 1.12 | 0.0096 | 0.0045 | 0.0062 | 0.0046 | 0.0032 |
| 82793 | 5.71 | 1.03 | 4.20 | 1.02 | 3.59 | 0.0300 | 0.0053 | 0.0525 | 0.0079 | 0.0185 |
| 14863 | 2.62 | 1.00 | 1.68 | 0.88 | 3.39 | 0.0361 | 0.0106 | 0.0515 | 0.0145 | 0.0431 |
| 63711 | 2.45 | 0.98 | 2.91 | 1.00 | 1.67 | 0.0174 | 0.0067 | 0.0993 | 0.0074 | 0.0085 |
| 17807 | 8.16 | 1.00 | 1.73 | 0.99 | 3.97 | 0.0634 | 0.0078 | 0.0460 | 0.0132 | 0.0270 |
| 30519 | 3.42 | 1.00 | 1.07 | 0.96 | 1.22 | 0.0167 | 0.0057 | 0.0094 | 0.0052 | 0.0056 |
| 21115 | 3.87 | 1.06 | 3.50 | 0.82 | 9.56 | 0.0179 | 0.0057 | 0.0621 | 0.0079 | 0.0353 |
| 98695 | 1.24 | 1.00 | 1.12 | 1.20 | 0.98 | 0.0044 | 0.0053 | 0.0171 | 0.0074 | 0.0032 |

## The course

Mean error by pass (picture: `t55-course.png`).

| Pass | a | b | c | d | e |
|---|---|---|---|---|---|
| 100 | 0.0238 | 0.0445 | 0.0445 | 0.0250 | 0.0233 |
| 200 | 0.0131 | 0.0249 | 0.0243 | 0.0130 | 0.0119 |
| 300 | 0.0193 | 0.0163 | 0.0157 | 0.0102 | 0.0150 |
| 400 | 0.0246 | 0.0124 | 0.0124 | 0.0102 | 0.0180 |
| 460 | 0.0296 | 0.0105 | 0.0138 | 0.0108 | 0.0180 |
| 480 | 0.0286 | 0.0105 | 0.0139 | 0.0102 | 0.0169 |
| 500 | 0.0280 | 0.0102 | 0.0134 | 0.0099 | 0.0174 |
| 600 | 0.0306 | 0.0092 | 0.0224 | 0.0099 | 0.0162 |
| 700 | 0.0277 | 0.0085 | 0.0302 | 0.0088 | 0.0169 |
| 800 | 0.0256 | 0.0077 | 0.0345 | 0.0088 | 0.0170 |
| 900 | 0.0233 | 0.0070 | 0.0368 | 0.0086 | 0.0165 |
| 960 | 0.0224 | 0.0067 | 0.0393 | 0.0087 | 0.0156 |
| 980 | 0.0234 | 0.0067 | 0.0385 | 0.0084 | 0.0137 |
| 1,000 | 0.0216 | 0.0066 | 0.0384 | 0.0086 | 0.0129 |

*Own best:* the lowest mean of three neighbouring readings.

| Arm | Runs that end over 1.5 times above their own best | End over own best, mean | Largest | Pass of the best: median and range |
|---|---|---|---|---|
| a | 16 of 20 | 2.38 | 5.21 | 226 (119 to 994) |
| b | 0 of 20 | 1.05 | 1.22 | 976 (812 to 994) |
| c | 16 of 20 | 3.71 | 11.02 | 399 (315 to 959) |
| d | 1 of 20 | 1.19 | 1.58 | 763 (399 to 994) |
| e | 9 of 20 | 2.03 | 10.24 | 514 (175 to 966) |

## Exploring: when the holes appear, and what they are

The rare places are the arm's own (passes 800 to 1,000) at every pass, exact play is the exact update's after pass 1,000. *Without folds:* the error over that with the folds of safe hands taken out at the rare places: if it equals the hole factor, the holes are these folds. *Safe:* every game that ends right after the call pays the caller at least 0.

| Pass | a: hole factor | without folds | runs at 1.5 or more | fold at safe rare places | b: hole factor | without folds | runs at 1.5 or more | fold at safe rare places | c: hole factor | without folds | runs at 1.5 or more | fold at safe rare places | d: hole factor | without folds | runs at 1.5 or more | fold at safe rare places | e: hole factor | without folds | runs at 1.5 or more | fold at safe rare places |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.95 | 1.00 | 0 | 0.3% | 0.90 | 1.00 | 0 | 0.2% | 0.84 | 1.00 | 0 | 0.2% | 0.95 | 1.00 | 0 | 0.1% | 0.95 | 1.00 | 0 | 0.3% |
| 200 | 1.16 | 1.16 | 4 | 2.1% | 1.00 | 1.00 | 0 | 0.1% | 1.00 | 1.00 | 0 | 0.1% | 0.99 | 1.00 | 0 | 0.1% | 1.09 | 1.10 | 1 | 1.9% |
| 300 | 1.82 | 1.77 | 12 | 5.9% | 1.00 | 1.00 | 0 | 0.2% | 1.01 | 1.00 | 0 | 0.1% | 1.00 | 1.00 | 0 | 0.1% | 1.70 | 1.66 | 8 | 4.0% |
| 400 | 2.29 | 2.20 | 14 | 8.9% | 1.00 | 1.00 | 0 | 0.6% | 1.02 | 1.00 | 0 | 0.5% | 1.01 | 1.00 | 0 | 0.1% | 2.21 | 2.14 | 12 | 6.3% |
| 460 | 2.68 | 2.54 | 16 | 10.1% | 1.01 | 1.02 | 0 | 1.1% | 1.19 | 1.15 | 3 | 1.8% | 1.01 | 1.00 | 0 | 0.0% | 2.10 | 2.01 | 10 | 6.1% |
| 480 | 2.81 | 2.66 | 16 | 10.6% | 1.01 | 1.01 | 0 | 1.1% | 1.19 | 1.15 | 3 | 1.8% | 1.01 | 1.00 | 0 | 0.0% | 2.17 | 2.13 | 11 | 5.8% |
| 500 | 2.74 | 2.56 | 15 | 10.0% | 1.01 | 1.01 | 0 | 1.1% | 1.19 | 1.15 | 3 | 1.8% | 1.00 | 1.00 | 0 | 0.0% | 2.30 | 2.26 | 13 | 6.1% |
| 600 | 3.12 | 2.86 | 17 | 9.7% | 1.03 | 1.03 | 0 | 1.1% | 1.58 | 1.49 | 8 | 4.2% | 1.00 | 1.00 | 0 | 0.0% | 2.37 | 2.31 | 12 | 6.4% |
| 700 | 3.02 | 2.75 | 18 | 9.2% | 1.04 | 1.04 | 1 | 1.0% | 1.84 | 1.76 | 12 | 6.2% | 1.00 | 1.00 | 0 | 0.0% | 2.52 | 2.30 | 13 | 6.1% |
| 800 | 3.27 | 2.93 | 17 | 8.5% | 1.05 | 1.05 | 1 | 0.9% | 1.94 | 1.86 | 11 | 7.6% | 1.00 | 1.00 | 0 | 0.0% | 2.65 | 2.44 | 11 | 6.3% |
| 900 | 3.14 | 2.80 | 17 | 8.7% | 1.04 | 1.04 | 0 | 0.9% | 2.00 | 1.88 | 12 | 8.5% | 1.00 | 1.00 | 0 | 0.0% | 2.83 | 2.57 | 13 | 5.8% |
| 960 | 3.13 | 2.80 | 17 | 9.0% | 1.05 | 1.05 | 0 | 0.9% | 2.05 | 1.92 | 13 | 9.3% | 0.99 | 1.00 | 0 | 0.0% | 2.96 | 2.62 | 13 | 5.6% |
| 980 | 3.26 | 2.95 | 18 | 9.1% | 1.05 | 1.04 | 0 | 0.9% | 2.07 | 1.95 | 13 | 9.3% | 0.99 | 1.00 | 0 | 0.0% | 2.72 | 2.49 | 12 | 5.2% |
| 1,000 | 3.21 | 2.88 | 17 | 8.8% | 1.05 | 1.05 | 0 | 0.8% | 2.06 | 1.93 | 13 | 9.1% | 0.99 | 1.00 | 0 | 0.0% | 2.66 | 2.39 | 11 | 4.8% |

Runs by the first pass (every 100th) after which their hole factor is 1.5 or more:

| Arm | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 | Never | Closed again by pass 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 0 | 4 | 8 | 2 | 1 | 2 | 1 | 0 | 1 | 0 | 1 | 2 |
| b | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 19 | 1 |
| c | 0 | 0 | 0 | 0 | 3 | 5 | 4 | 0 | 1 | 1 | 6 | 1 |
| d | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 20 | 0 |
| e | 0 | 1 | 7 | 5 | 1 | 1 | 0 | 1 | 0 | 0 | 4 | 5 |

| Arm | Rare places of 1,160 | Safe places | Safe and rare | Fold there after pass 1,000 | Fold at the other safe places | Hole factor of the averaged weights |
|---|---|---|---|---|---|---|
| a | 585 | 210 | 154 | 8.8% | 0.024% | 3.63 (2.80 to 4.70) |
| b | 438 | 210 | 117 | 0.8% | 0.060% | 1.04 (1.00 to 1.09) |
| c | 622 | 210 | 160 | 9.1% | 0.025% | 2.02 (1.53 to 2.68) |
| d | 598 | 210 | 154 | 0.0% | 0.003% | 0.96 (0.87 to 1.05) |
| e | 567 | 210 | 150 | 4.8% | 0.019% | 3.30 (1.98 to 5.63) |

## Games

`signal:seed=...:ranks=5:cap=3:suits=1:rounds=2:independent=0`, topic 51's list from place 486 to 499: 14 seeds looked at, 10 count (`t55-games.csv`).

| Passed over | Place | Why |
|---|---|---|
| 92861 | 490 | not new: tree of signal:seed=29423:ranks=5:cap=3:suits=1:rounds=2:independent=0 |
| 35365 | 493 | not new: tree of signal:seed=29423:ranks=5:cap=3:suits=1:rounds=2:independent=0 |
| 77580 | 495 | not new: tree of signal:seed=84379:ranks=5:cap=3:suits=1:rounds=2:independent=0 |
| 49215 | 498 | not new: tree of signal:seed=32132 |

Seconds a run: a 42, b 42, c 42, d 43, e 195. 140.4 core-minutes in all.
