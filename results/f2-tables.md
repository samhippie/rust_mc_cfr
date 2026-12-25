# Follow-up F2, step 2: whole runs of a second training program

Written by `experiments/f2_verdict.py verdict`; how every number is made is described there. *Old:* topic 55's stored runs. *New:* runs of a program that somebody else wrote from the topic files, with its own random numbers. Ten games, seeds 1 and 2, 1,000 passes. *Error:* NashConv over the payoff range. *Last stage:* mean error after passes 960, 980 and 1,000. *Mean:* geometric. *Band:* 90%, by redrawing the games. *Arms:* **a** pull 0.045, share 5% (the bot); **b** pull 0.1, share 5%; **d** as a, with odd opponents.

## Verdicts

**All lines agree: the topic files may say "training written twice".**

|  | Old, with its band | New (band) | Agrees | Doesn't | Verdict |
|---|---|---|---|---|---|
| **1.** Hole factor of arm a | 3.21 (2.44 to 4.18) | **3.11** (2.28 to 4.24) | at least 1.5 | at most 1.2 | **agrees** |
| **2.** Error of d over a | 0.38 (0.27 to 0.55) | **0.36** (0.25 to 0.52) | at most 0.67 | at least 0.87 | **agrees** |
| **3.** Error of b over a | 0.30 (0.22 to 0.42) | **0.30** (0.20 to 0.44) | at most 0.67 | at least 0.87 | **agrees** |
| **4a.** Arm a's error, new over old |  | **1.03** (0.84 to 1.26) | band contains 1 | band leaves out 1 and ratio over 1.25 or under 0.8 | **agrees** |
| **4b.** Arm b's error, new over old |  | **1.04** (0.97 to 1.10) | band contains 1 | band leaves out 1 and ratio over 1.25 or under 0.8 | **agrees** |
| **4d.** Arm d's error, new over old |  | **0.98** (0.87 to 1.11) | band contains 1 | band leaves out 1 and ratio over 1.25 or under 0.8 | **agrees** |

### With one game left out

|  | All games | Range of the ten values | Verdicts | Games without which it changes |
|---|---|---|---|---|
| 1 | 3.11 | 2.82 to 3.40 | agrees 10 times | none |
| 2 | 0.36 | 0.31 to 0.42 | agrees 10 times | none |
| 3 | 0.30 | 0.26 to 0.34 | agrees 10 times | none |
| 4a | 1.03 | 0.98 to 1.11 | agrees 10 times | none |
| 4b | 1.04 | 1.02 to 1.07 | between 1 times, agrees 9 times | 72685 |
| 4d | 0.98 | 0.93 to 1.02 | agrees 10 times | none |

### The seeds apart

New seed 1 against old seed 1, and 2 against 2. The numbers of the seeds mean nothing across the programs. Rare places are those of both seeds.

|  | Seed 1 | Seed 2 |
|---|---|---|
| 1 | 3.04 (2.01 to 4.66), agrees | 3.19 (2.22 to 4.55), agrees |
| 2 | 0.35 (0.22 to 0.58), agrees | 0.37 (0.25 to 0.56), agrees |
| 3 | 0.31 (0.20 to 0.52), agrees | 0.28 (0.18 to 0.43), agrees |
| 4a | 0.95 (0.63 to 1.42), agrees | 1.13 (0.72 to 1.84), agrees |
| 4b | 1.08 (0.98 to 1.19), agrees | 0.99 (0.92 to 1.06), agrees |
| 4d | 0.91 (0.76 to 1.08), agrees | 1.05 (0.94 to 1.19), agrees |

## Old and new side by side

*Exact play at rare places:* the exact update's answers, at each arm's and each program's own rare places. *Without folds:* safe hands at those places don't fold.

| Arm | Error, last stage: old | new | New over old | The same with exact play at rare places | The same without folds there | Games in which new is lower | Hole factor: old | new | Runs of 20 at 1.5 or more after pass 1,000, after 900 and 1,000: old | new |
|---|---|---|---|---|---|---|---|---|---|---|
| **a** | 0.0226 | 0.0234 | 1.03 (0.84 to 1.26) | 1.06 (0.95 to 1.18) | 1.06 (0.96 to 1.18) | 4 of 10 | 3.21 (2.44 to 4.18) | 3.11 (2.28 to 4.24) | 17, 16 | 17, 16 |
| **b** | 0.0067 | 0.0069 | 1.04 (0.97 to 1.10) | 1.01 (0.97 to 1.05) | 1.01 (0.98 to 1.06) | 4 of 10 | 1.05 (1.01 to 1.10) | 1.07 (1.01 to 1.14) | 0, 0 | 1, 1 |
| **d** | 0.0086 | 0.0084 | 0.98 (0.87 to 1.11) | 0.96 (0.86 to 1.08) | 0.98 (0.87 to 1.11) | 6 of 10 | 0.99 (0.94 to 1.05) | 1.00 (0.95 to 1.05) | 0, 0 | 0, 0 |

### How far two seeds of a game are apart

| Arm |  | Root mean square: old | new | Mean without sign: old | new |
|---|---|---|---|---|---|
| a | ln error, last stage | 0.76 | 0.94 | 0.60 | 0.73 |
| a | ln hole factor | 0.69 | 0.90 | 0.53 | 0.68 |
| b | ln error, last stage | 0.12 | 0.17 | 0.09 | 0.14 |
| b | ln hole factor | 0.09 | 0.12 | 0.04 | 0.07 |
| d | ln error, last stage | 0.24 | 0.33 | 0.20 | 0.26 |
| d | ln hole factor | 0.05 | 0.08 | 0.04 | 0.06 |

## By pass

### Error, old and new (picture: `f2-course.png`)

| Pass | a: old | a: new | a: new over old | b: old | b: new | b: new over old | d: old | d: new | d: new over old |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 0.0238 | 0.0240 | 1.01 (0.99 to 1.03) | 0.0445 | 0.0443 | 1.00 (0.98 to 1.01) | 0.0250 | 0.0250 | 1.00 (0.97 to 1.03) |
| 200 | 0.0131 | 0.0129 | 0.99 (0.88 to 1.10) | 0.0249 | 0.0253 | 1.02 (1.00 to 1.03) | 0.0130 | 0.0128 | 0.99 (0.96 to 1.02) |
| 300 | 0.0193 | 0.0190 | 0.98 (0.83 to 1.15) | 0.0163 | 0.0165 | 1.01 (0.99 to 1.03) | 0.0102 | 0.0103 | 1.01 (0.97 to 1.06) |
| 400 | 0.0246 | 0.0263 | 1.07 (0.90 to 1.27) | 0.0124 | 0.0126 | 1.02 (1.00 to 1.04) | 0.0102 | 0.0104 | 1.01 (0.95 to 1.09) |
| 460 | 0.0296 | 0.0292 | 0.98 (0.78 to 1.28) | 0.0105 | 0.0109 | 1.04 (1.01 to 1.07) | 0.0108 | 0.0108 | 1.00 (0.93 to 1.07) |
| 480 | 0.0286 | 0.0290 | 1.02 (0.79 to 1.33) | 0.0105 | 0.0107 | 1.02 (0.99 to 1.06) | 0.0102 | 0.0102 | 1.01 (0.91 to 1.11) |
| 500 | 0.0280 | 0.0299 | 1.07 (0.82 to 1.41) | 0.0102 | 0.0106 | 1.04 (1.01 to 1.07) | 0.0099 | 0.0107 | 1.07 (0.96 to 1.22) |
| 600 | 0.0306 | 0.0275 | 0.90 (0.66 to 1.26) | 0.0092 | 0.0098 | 1.06 (1.01 to 1.12) | 0.0099 | 0.0098 | 1.00 (0.90 to 1.11) |
| 700 | 0.0277 | 0.0245 | 0.89 (0.71 to 1.15) | 0.0085 | 0.0091 | 1.07 (1.00 to 1.14) | 0.0088 | 0.0098 | 1.12 (0.98 to 1.29) |
| 800 | 0.0256 | 0.0244 | 0.95 (0.72 to 1.26) | 0.0077 | 0.0085 | 1.10 (1.04 to 1.18) | 0.0088 | 0.0090 | 1.02 (0.92 to 1.14) |
| 900 | 0.0233 | 0.0230 | 0.98 (0.75 to 1.27) | 0.0070 | 0.0075 | 1.07 (1.01 to 1.13) | 0.0086 | 0.0088 | 1.02 (0.92 to 1.14) |
| 960 | 0.0224 | 0.0238 | 1.06 (0.86 to 1.29) | 0.0067 | 0.0071 | 1.06 (0.99 to 1.13) | 0.0087 | 0.0084 | 0.96 (0.84 to 1.10) |
| 980 | 0.0234 | 0.0231 | 0.99 (0.78 to 1.23) | 0.0067 | 0.0069 | 1.03 (0.96 to 1.10) | 0.0084 | 0.0086 | 1.03 (0.90 to 1.18) |
| 1,000 | 0.0216 | 0.0229 | 1.06 (0.87 to 1.29) | 0.0066 | 0.0068 | 1.02 (0.95 to 1.08) | 0.0086 | 0.0081 | 0.95 (0.84 to 1.07) |

### Hole factor, and in brackets the runs of 20 at 1.5 or more

| Pass | a: old | a: new | b: old | b: new | d: old | d: new |
|---|---|---|---|---|---|---|
| 100 | 0.95 (0) | 0.93 (0) | 0.90 (0) | 0.89 (0) | 0.95 (0) | 0.94 (0) |
| 200 | 1.16 (4) | 1.13 (2) | 1.00 (0) | 1.00 (0) | 0.99 (0) | 0.99 (0) |
| 300 | 1.82 (12) | 1.88 (10) | 1.00 (0) | 1.00 (0) | 1.00 (0) | 1.01 (0) |
| 400 | 2.29 (14) | 2.34 (13) | 1.00 (0) | 1.00 (0) | 1.01 (0) | 1.03 (0) |
| 500 | 2.74 (15) | 2.70 (16) | 1.01 (0) | 1.02 (0) | 1.00 (0) | 1.02 (0) |
| 600 | 3.12 (17) | 2.72 (15) | 1.03 (0) | 1.06 (0) | 1.00 (0) | 1.01 (0) |
| 700 | 3.02 (18) | 2.91 (15) | 1.04 (1) | 1.09 (1) | 1.00 (0) | 1.02 (0) |
| 800 | 3.27 (17) | 3.18 (15) | 1.05 (1) | 1.09 (1) | 1.00 (0) | 1.01 (0) |
| 900 | 3.14 (17) | 3.09 (16) | 1.04 (0) | 1.08 (1) | 1.00 (0) | 1.02 (0) |
| 1,000 | 3.21 (17) | 3.11 (17) | 1.05 (0) | 1.07 (1) | 0.99 (0) | 1.00 (0) |

### Folded hands that can't lose

Mean probability of the fold over the safe places of all runs. *Under 0.1:* the geometric mean of the run's visits at passes 300 to 1,000 is under 0.1 a pass, if both players play the run's own policy (in arm d the odd games aren't counted as visits).

| Pass | a, old, under 0.1 | a, old, from 0.1 | a, new, under 0.1 | a, new, from 0.1 | b, old, under 0.1 | b, old, from 0.1 | b, new, under 0.1 | b, new, from 0.1 | d, old, under 0.1 | d, old, from 0.1 | d, new, under 0.1 | d, new, from 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| places a run | 113 | 97 | 113 | 97 | 60 | 150 | 60 | 150 | 110 | 100 | 109 | 101 |
| 100 | 0.33% | 0.06% | 0.42% | 0.06% | 0.14% | 0.25% | 0.15% | 0.26% | 0.18% | 0.05% | 0.17% | 0.05% |
| 200 | 2.74% | 0.07% | 2.82% | 0.04% | 0.09% | 0.05% | 0.07% | 0.05% | 0.10% | 0.01% | 0.11% | 0.01% |
| 300 | 7.65% | 0.19% | 6.78% | 0.12% | 0.25% | 0.08% | 0.23% | 0.07% | 0.08% | 0.01% | 0.11% | 0.01% |
| 400 | 11.7% | 0.24% | 10.8% | 0.19% | 0.68% | 0.17% | 0.80% | 0.17% | 0.07% | 0.01% | 0.09% | 0.01% |
| 500 | 13.3% | 0.25% | 12.3% | 0.18% | 1.26% | 0.31% | 1.49% | 0.24% | 0.05% | 0.01% | 0.07% | 0.01% |
| 600 | 12.9% | 0.24% | 13.0% | 0.19% | 1.35% | 0.28% | 2.02% | 0.33% | 0.05% | 0.01% | 0.07% | 0.01% |
| 700 | 12.2% | 0.23% | 12.6% | 0.19% | 1.14% | 0.28% | 1.72% | 0.29% | 0.06% | 0.01% | 0.05% | 0.01% |
| 800 | 11.3% | 0.16% | 13.1% | 0.18% | 1.11% | 0.27% | 1.71% | 0.26% | 0.05% | 0.01% | 0.06% | 0.01% |
| 900 | 11.6% | 0.14% | 13.6% | 0.17% | 1.14% | 0.25% | 1.53% | 0.24% | 0.04% | 0.00% | 0.05% | 0.01% |
| 1,000 | 11.8% | 0.12% | 13.6% | 0.17% | 1.09% | 0.22% | 1.36% | 0.20% | 0.03% | 0.00% | 0.05% | 0.00% |

## Game by game

Both seeds' mean: error of the last stage, hole factor after pass 1,000.

| Game | error a, old | error a, new | error b, old | error b, new | error d, old | error d, new | factor a, old | factor a, new | factor b, old | factor b, new | factor d, old | factor d, new |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 72685 | 0.0566 | 0.0681 | 0.0071 | 0.0056 | 0.0064 | 0.0065 | 4.61 | 7.49 | 1.20 | 0.97 | 0.97 | 1.00 |
| 40750 | 0.0407 | 0.0285 | 0.0110 | 0.0130 | 0.0220 | 0.0152 | 2.26 | 1.54 | 1.26 | 1.35 | 1.06 | 0.97 |
| 51528 | 0.0096 | 0.0060 | 0.0045 | 0.0047 | 0.0046 | 0.0042 | 2.27 | 1.41 | 1.00 | 1.00 | 1.08 | 1.06 |
| 82793 | 0.0300 | 0.0394 | 0.0053 | 0.0053 | 0.0079 | 0.0072 | 5.71 | 7.14 | 1.03 | 1.00 | 1.02 | 1.13 |
| 14863 | 0.0361 | 0.0258 | 0.0106 | 0.0099 | 0.0145 | 0.0122 | 2.62 | 1.72 | 1.00 | 1.02 | 0.88 | 0.91 |
| 63711 | 0.0174 | 0.0286 | 0.0067 | 0.0080 | 0.0074 | 0.0116 | 2.45 | 3.82 | 0.98 | 1.34 | 1.00 | 1.05 |
| 17807 | 0.0634 | 0.0361 | 0.0078 | 0.0085 | 0.0132 | 0.0119 | 8.16 | 4.47 | 1.00 | 1.07 | 0.99 | 1.00 |
| 30519 | 0.0167 | 0.0233 | 0.0057 | 0.0055 | 0.0052 | 0.0076 | 3.42 | 2.93 | 1.00 | 1.00 | 0.96 | 1.04 |
| 21115 | 0.0179 | 0.0292 | 0.0057 | 0.0063 | 0.0079 | 0.0062 | 3.87 | 4.64 | 1.06 | 1.06 | 0.82 | 0.80 |
| 98695 | 0.0044 | 0.0058 | 0.0053 | 0.0059 | 0.0074 | 0.0075 | 1.24 | 1.84 | 1.00 | 1.00 | 1.20 | 1.11 |

## Looked at afterwards (no lines, not planned)

Written by `f2_look.py`.

### Are the new runs independent of the old ones?

Mean distance of two runs' policies after pass 100, weighted by visits. Runs with the same seed number in both programs are no closer than others if the programs don't share random numbers.

| Arm | old 1, old 2 | new 1, new 2 | new 1, old 1 | new 2, old 2 | new 1, old 2 | new 2, old 1 |
|---|---|---|---|---|---|---|
| a | 0.0314 | 0.0304 | 0.0318 | 0.0347 | 0.0309 | 0.0326 |
| b | 0.0216 | 0.0209 | 0.0207 | 0.0202 | 0.0211 | 0.0210 |
| d | 0.0328 | 0.0340 | 0.0351 | 0.0338 | 0.0322 | 0.0329 |

### Arm b, new over old by pass

| Pass | As it is | With exact play at rare places | Games in which new is lower |
|---|---|---|---|
| 100 | 1.00 (0.98 to 1.01) | 1.00 (0.98 to 1.01) | 6 of 10 |
| 200 | 1.02 (1.00 to 1.03) | 1.01 (1.00 to 1.03) | 3 of 10 |
| 300 | 1.01 (0.99 to 1.03) | 1.01 (0.99 to 1.04) | 3 of 10 |
| 400 | 1.02 (1.00 to 1.04) | 1.01 (0.99 to 1.04) | 2 of 10 |
| 460 | 1.04 (1.01 to 1.07) | 1.03 (1.01 to 1.05) | 3 of 10 |
| 480 | 1.02 (0.99 to 1.06) | 1.01 (0.98 to 1.04) | 4 of 10 |
| 500 | 1.04 (1.01 to 1.07) | 1.03 (1.01 to 1.06) | 3 of 10 |
| 600 | 1.06 (1.01 to 1.12) | 1.03 (1.00 to 1.06) | 3 of 10 |
| 700 | 1.07 (1.00 to 1.14) | 1.02 (0.99 to 1.05) | 3 of 10 |
| 800 | 1.10 (1.04 to 1.18) | 1.07 (1.02 to 1.12) | 2 of 10 |
| 900 | 1.07 (1.01 to 1.13) | 1.04 (1.00 to 1.08) | 2 of 10 |
| 960 | 1.06 (0.99 to 1.13) | 1.04 (0.99 to 1.09) | 4 of 10 |
| 980 | 1.03 (0.96 to 1.10) | 1.01 (0.97 to 1.04) | 2 of 10 |
| 1,000 | 1.02 (0.95 to 1.08) | 0.99 (0.95 to 1.04) | 4 of 10 |

*Chance?* The four runs of each game dealt anew to the two programs, 20,000 times: a mean ratio as far from 1 as the real one (1.059, passes 500 to 1,000) comes in 4% of the deals, a single pass as far off as the worst real one in 6%.

### Are two seeds further apart in the new program?

New over old, root mean square: a 1.23, b 1.45, d 1.40; mean 1.36. With old and new swapped at random in whole games, as much or more either way comes in 6% of the cases.

