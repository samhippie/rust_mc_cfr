# Topic 18: tables

Built by `analysis/t18_tables.py` from `results/t18-*.csv.gz`, `f09-restricted.csv.gz` and `t02-games.csv.gz`.

## P1. The seven duels: the measured rate and the map's

Rates in decades per 100,000 iterations. Slopes: the last two windows of 100,000 before T. Map: the slowest mode at T. Curve: the slope of the linear map's own NashConv over the same 200,000 passes, from the state at their start. S: the largest relative change of any played infoset's sum over them. Copy 1.

| Game | T | Window 1 | Window 2 | Mean | Map | Map / mean | Curve | Curve / slope | S change | h max | h min | Neutral: map = game |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| duel:seed=9 | 1,000,000 | 0.6644 | 0.6631 | 0.6638 | 0.6641 | 1.00 | 0.6668 | 1.00 | 3.1e-08 | 0.664 | 0.00391 | 6 = 6 |
| duel:seed=68 | 1,000,000 | 0.3954 | 0.3840 | 0.3897 | 0.2905 | 0.75 | 0.3900 | 1.00 | 8.7e-06 | 0.638 | 0.00259 | 942 = 942 |
| duel:seed=10 | 1,000,000 | 0.3095 | 0.3085 | 0.3090 | 0.3084 | 1.00 | 0.3057 | 1.00 | 4.0e-05 | 0.633 | 0.00266 | 86 = 86 |
| duel:seed=64 | 1,000,000 | 0.1354 | 0.1352 | 0.1353 | 0.1357 | 1.00 | 0.1355 | 1.00 | 9.6e-05 | 0.553 | 0.00177 | 6 = 6 |
| duel:seed=932+reveal:0.7 | 1,000,000 | 0.0585 | 0.0577 | 0.0581 | 0.0434 | 0.75 | 0.0708 | 1.17 | 3.4e-03 | 0.539 | 0.00100 | 424 = 424 |
| duel:seed=55 | 1,100,000 | 0.0967 | 0.0931 | 0.0949 | 0.0980 | 1.03 | 0.1215 | 1.01 | 5.3e-03 | 0.650 | 0.00150 | 86 = 86 |
| duel:seed=56 | 1,000,000 | 0.1127 | 0.1122 | 0.1125 | 0.1160 | 1.03 | 0.2008 | 1.74 | 6.9e-03 | 0.599 | 0.00163 | 6 = 6 |

- Copy 1: within 1.5x on 7 of 7, within 10% on 5 (one fit over both windows: 4; the map at the raw last strategies: 5); worst 1.34x.
- Copy 1.0000000001: within 1.5x on 7 of 7, within 10% on 5 (one fit over both windows: 4; the map at the raw last strategies: 5); worst 1.34x.
- A constant guess of 0.165: within 1.5x on 2, within 10% on 0.

**Following the slowest mode itself** (post hoc; 1,000,000 passes more, `t18-extend.csv`): decay of its amplitude over the last 500,000 passes against its eigenvalue.

| Game | Mode's rate, measured | Map | Ratio - 1 | NashConv's slope, last two windows | Share of the amplitude at the start | at the end |
|---|---|---|---|---|---|---|
| duel:seed=9 | 0.664174 | 0.664086 | 1.3e-04 | 0.6639, 0.6649 | 1.00 | 1.00 |
| duel:seed=68 | 0.290496 | 0.290495 | 1.6e-06 | 0.3045, 0.2973 | 0.41 | 0.82 |
| duel:seed=10 | 0.308362 | 0.308354 | 2.7e-05 | 0.3067, 0.3108 | 1.00 | 1.00 |
| duel:seed=64 | 0.135722 | 0.135722 | 1.1e-06 | 0.1359, 0.1363 | 1.00 | 1.00 |
| duel:seed=932+reveal:0.7 | 0.043387 | 0.043387 | 4.7e-06 | 0.0558, 0.0508 | 0.21 | 0.67 |
| duel:seed=55 | 0.097976 | 0.097977 | -3.0e-06 | 0.0932, 0.0990 | 0.77 | 0.97 |
| duel:seed=56 | 0.116026 | 0.116027 | -3.2e-06 | 0.1146, 0.1144 | 1.00 | 1.00 |

Trace against topic 03's recorded one: 89 to 89 checkpoints a duel, largest absolute difference 1.6e-14, relative 4.2e-07.

**S per infoset** (`t18-p1-sums.csv`; infosets that mix, copy 1): relative change from pass 100,000 to T, and over the last 200,000.

| Game | Infosets | 100k to T: median | largest | Last 200k: median | largest |
|---|---|---|---|---|---|
| duel:seed=9 | 6 | 5.9e-04 | 1.4e-03 | 2.5e-08 | 3.1e-08 |
| duel:seed=68 | 942 | 7.3e-06 | 1.4e-03 | 4.8e-09 | 8.7e-06 |
| duel:seed=10 | 70 | 3.5e-07 | 4.2e-03 | 4.5e-09 | 4.0e-05 |
| duel:seed=64 | 6 | 2.8e-04 | 1.1e-03 | 3.0e-05 | 9.6e-05 |
| duel:seed=932+reveal:0.7 | 176 | 2.3e-07 | 1.1e-02 | 4.1e-09 | 3.4e-03 |
| duel:seed=55 | 70 | 8.8e-06 | 4.6e-02 | 7.9e-08 | 5.3e-03 |
| duel:seed=56 | 6 | 2.9e-02 | 1.1e-01 | 2.2e-03 | 6.9e-03 |

**The largest singular value along the run** (at the final equilibrium, with the sums of pass t):

| Game | 1 | 10 | 100 | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---|---|---|---|---|---|---|
| duel:seed=9 | 25.372 | 1.183 | 1.148 | 0.784 | 0.664 | 0.664 | 0.664 |
| duel:seed=68 | 9.551 | 0.794 | 0.637 | 0.638 | 0.638 | 0.638 | 0.638 |
| duel:seed=10 | 3.093 | 0.848 | 0.632 | 0.633 | 0.633 | 0.633 | 0.633 |
| duel:seed=64 | 1.705 | 0.710 | 0.552 | 0.553 | 0.553 | 0.553 | 0.553 |
| duel:seed=932+reveal:0.7 | 0.907 | 0.824 | 0.716 | 0.556 | 0.542 | 0.539 | 0.539 |
| duel:seed=55 | 2.087 | 0.877 | 0.649 | 0.650 | 0.650 | 0.650 | 0.650 |
| duel:seed=56 | 2.025 | 0.709 | 0.614 | 0.600 | 0.605 | 0.597 | 0.599 |

## P2 and P3. Sums doubled or halved, prediction halved or off

Slope of NashConv over the last 300,000 of 500,000 passes after the change (decades per 100,000); factor = untouched run / arm. Curve: the linear map's factor from the same state. The slowest mode's own factor is 4.00 and 2.00 on every duel.

**From pass 100,000, copy 1**

| Game | Untouched | S x2 | Factor | Curve's | theta 0.5 | Factor | Curve's | theta 0 | S / 2 | Speed-up | h max at S / 2 | Modes above 2/3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| duel:seed=9 | 0.6640 | 0.1661 | 4.00 | 4.01 | 0.3320 | 2.00 | 2.00 | -0.0000 | 0.6634 | 1.00 | 1.33 | 1 |
| duel:seed=68 | 0.4795 | 0.1328 | 3.61 | 3.62 | 0.2536 | 1.89 | 1.89 | 0.0002 | 0.6444 | 1.34 | 1.28 | 157 |
| duel:seed=10 | 0.3097 | 0.1291 | 2.40 | 2.42 | 0.1754 | 1.77 | 1.75 | 0.0000 | 0.3178 | 1.03 | 1.27 | 11 |
| duel:seed=64 | 0.1357 | 0.0340 | 3.99 | 3.95 | 0.0678 | 2.00 | 2.00 | -0.0000 | 0.1687 | 1.24 | 1.11 | 1 |
| duel:seed=932+reveal:0.7 | 0.0651 | 0.1246 | 0.52 | 0.66 | 0.0848 | 0.77 | 1.25 | 0.0005 | 0.0775 | 1.19 | 1.08 | 4 |
| duel:seed=55 | 0.1617 | 0.0503 | 3.21 | 3.08 | 0.0891 | 1.82 | 1.77 | 0.0015 | 0.1816 | 1.12 | 1.30 | 11 |
| duel:seed=56 | 0.1157 | 0.0286 | 4.05 | 4.26 | 0.0579 | 2.00 | 1.99 | 0.0005 | 0.1047 | 0.90 | 1.20 | 1 |

- Doubling slows by 3 to 5.5x on 5 of 7, by 2.5x or less on 2; half prediction by 1.6 to 2.5x on 6 of 7.

**From pass 100,000, copy 1.0000000001**

| Game | Untouched | S x2 | Factor | Curve's | theta 0.5 | Factor | Curve's | theta 0 | S / 2 | Speed-up | h max at S / 2 | Modes above 2/3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| duel:seed=9 | 0.6641 | 0.1661 | 4.00 | 4.01 | 0.3320 | 2.00 | 2.00 | -0.0000 | 0.6637 | 1.00 | 1.33 | 1 |
| duel:seed=68 | 0.4795 | 0.1328 | 3.61 | 3.62 | 0.2536 | 1.89 | 1.89 | 0.0002 | 0.6443 | 1.34 | 1.28 | 157 |
| duel:seed=10 | 0.3097 | 0.1291 | 2.40 | 2.42 | 0.1754 | 1.77 | 1.75 | 0.0000 | 0.3177 | 1.03 | 1.27 | 11 |
| duel:seed=64 | 0.1357 | 0.0340 | 3.99 | 3.95 | 0.0678 | 2.00 | 2.00 | -0.0000 | 0.1683 | 1.24 | 1.11 | 1 |
| duel:seed=932+reveal:0.7 | 0.0651 | 0.1246 | 0.52 | 0.66 | 0.0848 | 0.77 | 1.25 | 0.0005 | 0.0775 | 1.19 | 1.08 | 4 |
| duel:seed=55 | 0.1617 | 0.0503 | 3.21 | 3.08 | 0.0891 | 1.82 | 1.77 | 0.0015 | 0.1816 | 1.12 | 1.30 | 11 |
| duel:seed=56 | 0.1157 | 0.0286 | 4.05 | 4.26 | 0.0579 | 2.00 | 1.99 | 0.0005 | 0.1047 | 0.90 | 1.20 | 1 |

- Doubling slows by 3 to 5.5x on 5 of 7, by 2.5x or less on 2; half prediction by 1.6 to 2.5x on 6 of 7.

**From the end of the P1 run, copy 1**

| Game | Untouched | S x2 | Factor | Curve's | theta 0.5 | Factor | Curve's | theta 0 | S / 2 | Speed-up | h max at S / 2 | Modes above 2/3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| duel:seed=9 | 0.5492 | 0.1660 | 3.31 | 3.28 | 0.3245 | 1.69 | 1.67 | 0.0001 | 0.6637 | 1.21 | 1.33 | 1 |
| duel:seed=68 | 0.3488 | 0.0915 | 3.81 | 3.82 | 0.1808 | 1.93 | 1.92 | 0.0002 | 0.5803 | 1.66 | 1.28 | 157 |
| duel:seed=10 | 0.3076 | 0.0767 | 4.01 | 4.04 | 0.1534 | 2.00 | 2.00 | -0.0007 | 0.3105 | 1.01 | 1.27 | 11 |
| duel:seed=64 | 0.1357 | 0.0341 | 3.98 | 3.98 | 0.0679 | 2.00 | 2.00 | -0.0000 | 0.1494 | 1.10 | 1.11 | 1 |
| duel:seed=932+reveal:0.7 | 0.0591 | 0.0148 | 3.99 | 3.84 | 0.0296 | 2.00 | 1.93 | -0.0004 | 0.0803 | 1.36 | 1.08 | 4 |
| duel:seed=55 | 0.1128 | 0.0288 | 3.92 | 3.88 | 0.0587 | 1.92 | 1.92 | 0.0008 | 0.1747 | 1.55 | 1.30 | 11 |
| duel:seed=56 | 0.1154 | 0.0280 | 4.13 | 2.93 | 0.0574 | 2.01 | 1.63 | -0.0006 | 0.1032 | 0.89 | 1.20 | 1 |

- Doubling slows by 3 to 5.5x on 7 of 7, by 2.5x or less on 0; half prediction by 1.6 to 2.5x on 7 of 7.

**After halving**: the largest singular value as the sums grow back, and NashConv.

| From | Game | At once | 100 passes | 1,000 | 10,000 | 500,000 | NashConv before | highest after | at the end |
|---|---|---|---|---|---|---|---|---|---|
| 100k | duel:seed=9 | 1.328 | 1.204 | 0.792 | 0.663 | 0.663 | 2.9e-07 | 1.1e-03 | 6.3e-10 |
| 100k | duel:seed=68 | 1.277 | 0.661 | 0.661 | 0.661 | 0.661 | 5.6e-07 | 5.0e-05 | 3.2e-10 |
| 100k | duel:seed=10 | 1.267 | 0.632 | 0.632 | 0.632 | 0.632 | 1.5e-06 | 7.9e-04 | 8.0e-09 |
| 100k | duel:seed=64 | 1.106 | 0.617 | 0.617 | 0.617 | 0.617 | 2.6e-08 | 6.8e-06 | 3.9e-09 |
| 100k | duel:seed=932+reveal:0.7 | 1.077 | 0.661 | 0.586 | 0.593 | 0.585 | 2.0e-06 | 1.9e-04 | 1.8e-07 |
| 100k | duel:seed=55 | 1.301 | 0.649 | 0.649 | 0.649 | 0.649 | 8.4e-06 | 5.4e-04 | 4.2e-07 |
| 100k | duel:seed=56 | 1.200 | 0.581 | 0.571 | 0.576 | 0.574 | 2.4e-05 | 7.2e-04 | 5.8e-06 |
| end | duel:seed=9 | 1.328 | 1.171 | 0.783 | 0.663 | 0.663 | 3.6e-13 | 2.2e-03 | 6.4e-10 |
| end | duel:seed=68 | 1.277 | 0.652 | 0.652 | 0.652 | 0.652 | 3.3e-11 | 4.9e-05 | 6.6e-10 |
| end | duel:seed=10 | 1.267 | 0.622 | 0.621 | 0.621 | 0.621 | 1.5e-09 | 6.6e-04 | 9.1e-09 |
| end | duel:seed=64 | 1.106 | 0.580 | 0.580 | 0.580 | 0.580 | 1.7e-09 | 8.5e-06 | 1.6e-09 |
| end | duel:seed=932+reveal:0.7 | 1.077 | 0.656 | 0.588 | 0.594 | 0.585 | 1.1e-07 | 6.0e-04 | 1.5e-07 |
| end | duel:seed=55 | 1.301 | 0.657 | 0.653 | 0.653 | 0.653 | 1.0e-07 | 1.1e-03 | 1.3e-07 |
| end | duel:seed=56 | 1.198 | 0.579 | 0.569 | 0.573 | 0.570 | 2.2e-06 | 6.3e-04 | 5.0e-06 |

## P4. Topic 03's settled games

49 settled games. T_settle equals topic 03's on 49 of 49 (copy 1). Map built on 49; its neutral count equals the game's on 48.

Spearman with the measured rate (the number of games in brackets). The lines were 0.8 and 0.6 on both halves, for the map's slowest mode.

| Copy | Games | Part | n | Map, slowest mode | with the game's count of neutral directions | Map's curve | 1/S^2 alone | Restricted sharpness | Face sharpness |
|---|---|---|---|---|---|---|---|---|---|
| 1 | fittable | all | 47 | 0.904 (47) | 0.999 (47) | 1.000 (43) | 0.069 (47) | 0.435 (34) | 0.251 (32) |
| 1 | fittable | half A | 22 | 0.824 (22) | 0.997 (22) | 0.999 (21) | 0.015 (22) | 0.535 (16) | 0.346 (15) |
| 1 | fittable | half B | 25 | 0.999 (25) | 0.999 (25) | 1.000 (22) | 0.207 (25) | 0.226 (18) | 0.172 (17) |
| 1 | fittable, fit R2 above 0.9 | all | 40 | 0.999 (40) | 0.999 (40) | 1.000 (38) | -0.031 (40) | 0.484 (28) | 0.287 (27) |
| 1 | fittable, fit R2 above 0.9 | half A | 18 | 0.998 (18) | 0.998 (18) | 1.000 (18) | -0.356 (18) | 0.664 (12) | 0.427 (11) |
| 1 | fittable, fit R2 above 0.9 | half B | 22 | 1.000 (22) | 1.000 (22) | 1.000 (20) | 0.254 (22) | 0.356 (16) | 0.329 (16) |
| 1.0000000001 | fittable | all | 45 | 0.999 (45) | 0.999 (45) | 1.000 (43) | 0.017 (45) | 0.452 (32) | 0.252 (30) |
| 1.0000000001 | fittable | half A | 21 | 0.996 (21) | 0.996 (21) | 0.999 (21) | -0.034 (21) | 0.468 (15) | 0.279 (14) |
| 1.0000000001 | fittable | half B | 24 | 1.000 (24) | 1.000 (24) | 1.000 (22) | 0.146 (24) | 0.414 (17) | 0.329 (16) |
| 1.0000000001 | fittable, fit R2 above 0.9 | all | 40 | 0.999 (40) | 0.999 (40) | 1.000 (38) | -0.037 (40) | 0.478 (28) | 0.291 (27) |
| 1.0000000001 | fittable, fit R2 above 0.9 | half A | 18 | 0.998 (18) | 0.998 (18) | 1.000 (18) | -0.381 (18) | 0.636 (12) | 0.436 (11) |
| 1.0000000001 | fittable, fit R2 above 0.9 | half B | 22 | 1.000 (22) | 1.000 (22) | 1.000 (20) | 0.254 (22) | 0.356 (16) | 0.329 (16) |

On the 34 fittable games with a restricted sharpness: map 0.87, 1/S^2 0.05, sharpness 0.43.
Sizes, copy 1, 47 fittable games: the slowest mode is within 10% of the measured rate on 39, within 1.5x on 45, and below it by more than 1.5x on 2. The map's curve against the run over the same passes: within 10% on 42 of 43, within 1.5x on 43.

The largest singular value at the tail's end, all 49 games: 0.111 to 0.6665, median 0.650; above 2/3 on 0, between 0.6 and 2/3 on 41.
The slowest mode is the smallest singular value on 44 of the 47 fittable games (rate about h_min^2) and the largest, whose real root is just above -1, on 3: duel:seed=32, signal:seed=13, signal:seed=31. Spearman of h_min^2 alone with the measured rate: 0.88, of (h_min/h_max)^2: 0.88.

| Game | T_settle | Tail, passes | Decades | Measured | R2 | Map | Curve (same passes: run) | h max | h min | S | Half |
|---|---|---|---|---|---|---|---|---|---|---|---|
| duel:seed=932+reveal:0.7 | 21,309 | 978,691 | 2.1 | 0.0607 | 0.80 | 0.0434 | 0.073 (0.0607) | 0.539 | 0.001 | 0.00098 | B |
| duel:seed=56 | 1,723 | 998,277 | 1.0 | 0.116 | 0.86 | 0.116 | 0.221 (0.116) | 0.599 | 0.0016 | 0.061 | A |
| duel:seed=64 | 21 | 999,979 | 4.0 | 0.136 | 0.95 | 0.136 | 0.136 (0.136) | 0.553 | 0.0018 | 0.007 | A |
| duel:seed=55 | 1,776 | 998,224 | 2.2 | 0.138 | 0.54 | 0.098 | 0.139 (0.136) | 0.650 | 0.0015 | 0.014 | A |
| duel:seed=10 | 39 | 999,961 | 6.9 | 0.308 | 0.84 | 0.308 | 0.308 (0.309) | 0.633 | 0.0027 | 0.018 | A |
| duel:seed=68 | 9 | 999,991 | 8.5 | 0.42 | 0.99 | 0.29 | 0.416 (0.416) | 0.638 | 0.0026 | 0.00037 | A |
| duel:seed=9 | 2,261 | 997,739 | 9.1 | 0.664 | 1.00 | 0.664 | 0.664 (0.664) | 0.664 | 0.0039 | 0.024 | B |
| duel:seed=24 | 3,555 | 808,655 | 8.0 | 0.95 | 0.99 | 0.949 | 0.949 (0.949) | 0.659 | 0.0047 | 0.087 | B |
| duel:seed=35 | 14 | 547,116 | 9.4 | 1.18 | 1.00 | 1.18 | 1.18 (1.18) | 0.619 | 0.0052 | 0.023 | B |
| signal:seed=533+noise:0.3:898 | 1,100 | 469,350 | 9.2 | 1.47 | 0.98 | 1.47 | 1.48 (1.48) | 0.664 | 0.0058 | 0.0032 | B |
| signal:seed=890+skew:1:891 | 67,816 | 405,994 | 8.7 | 1.68 | 0.97 | 1.45 | 1.67 (1.67) | 0.662 | 0.0058 | 0.0021 | A |
| leduc:cap=1 | 515,017 | 122,903 | 8.5 | 1.72 | 0.46 | 1.72 | 1.58 (1.58) | 0.667 | 0.0063 | 0.0092 | A |
| signal:seed=554+mistake:30:1:257 | 13,656 | 330,324 | 7.9 | 2.15 | 0.99 | 2.15 | 2.16 (2.16) | 0.666 | 0.007 | 0.00059 | A |
| signal:seed=54 | 1,671 | 342,809 | 8.6 | 2.32 | 1.00 | 2.32 | 2.32 (2.32) | 0.640 | 0.0073 | 0.0056 | B |
| leduc:suits=3 | 10,478 | 243,582 | 9.4 | 3.08 | 1.00 | 3.08 | 3.08 (3.08) | 0.666 | 0.0084 | 0.0066 | B |
| duel:seed=65 | 416 | 230,084 | 8.9 | 3.4 | 0.96 | 3.39 | 3.4 (3.4) | 0.661 | 0.0088 | 0.023 | A |
| leduc:ranks=4 | 44,858 | 164,492 | 6.4 | 3.45 | 0.92 | 3.45 | 3.45 (3.45) | 0.662 | 0.0089 | 0.0031 | B |
| signal:seed=34 | 165,856 | 95,544 | 8.7 | 4.61 | 0.98 | 4.61 | 4.61 (4.61) | 0.665 | 0.01 | 0.005 | B |
| signal:seed=6 | 36,389 | 97,401 | 8.8 | 5.34 | 0.98 | 5.34 | 5.34 (5.34) | 0.666 | 0.011 | 0.0033 | A |
| duel:seed=11 | 106 | 121,204 | 10.9 | 7.71 | 0.99 | 7.71 | 7.71 (7.71) | 0.507 | 0.013 | 0.11 | B |
| leduc | 6,449 | 56,911 | 9.7 | 12.4 | 0.99 | 12.4 | 12.5 (12.5) | 0.665 | 0.017 | 0.0065 | A |
| leduc:ranks=5 | 5,402 | 39,828 | 7.9 | 16.6 | 0.98 | 16.6 | 16.7 (16.7) | 0.655 | 0.02 | 0.0018 | B |
| signal:seed=37 | 2,530 | 40,610 | 9.4 | 17.5 | 0.99 | 17.5 | 17.5 (17.5) | 0.666 | 0.02 | 0.0012 | B |
| signal:seed=5 | 70,622 | 21,608 | 8.9 | 18.5 | 0.92 | 18.5 | 18.8 (18.8) | 0.666 | 0.021 | 0.0016 | A |
| duel:seed=38 | 3,132 | 35,758 | 8.6 | 21.9 | 0.97 | 21.9 | 21.8 (21.8) | 0.611 | 0.022 | 0.012 | B |
| signal:seed=1 | 1,802 | 33,238 | 9.0 | 22.3 | 0.94 | 22.3 | 22.3 (22.3) | 0.602 | 0.023 | 0.0081 | A |
| signal:seed=48 | 4,805 | 33,015 | 9.1 | 22.9 | 1.00 | 22.9 | 22.9 (22.9) | 0.654 | 0.023 | 0.0063 | A |
| signal:seed=49 | 1,437 | 31,353 | 8.2 | 23.2 | 0.99 | 23.2 | 23.2 (23.2) | 0.627 | 0.023 | 0.0012 | B |
| duel:seed=383+depth:5 | 114 | 26,706 | 10.9 | 34.7 | 0.99 | 34.7 | 34.7 (34.7) | 0.634 | 0.028 | 0.12 | B |
| duel:seed=32 | 113 | 25,175 | 9.6 | 36.9 | 0.89 | 36.8 | 37 (36.9) | 0.666 | 0.18 | 0.00017 | B |
| signal:seed=29 | 3,720 | 16,480 | 8.8 | 39.6 | 0.96 | 39.6 | 39.5 (39.5) | 0.666 | 0.03 | 0.0024 | B |
| signal:seed=14 | 1,036 | 16,403 | 8.0 | 47.1 | 0.99 | 47.1 | 47.2 (47.2) | 0.650 | 0.033 | 0.0041 | A |
| signal:seed=20 | 1,654 | 15,812 | 8.3 | 48.3 | 0.98 | 48.2 | 48.3 (48.3) | 0.623 | 0.033 | 0.002 | B |
| signal:seed=22 | 1,242 | 15,188 | 9.3 | 48.6 | 0.99 | 41 | 48.1 (48.1) | 0.663 | 0.031 | 0.0024 | A |
| signal:seed=31 | 47 | 13,685 | 9.8 | 62.3 | 1.00 | 62.1 | 62.7 (62.3) | 0.666 | 0.19 | 0.015 | B |
| duel:seed=4 | 216 | 7,552 | 8.8 | 97.9 | 0.99 | 97.9 | 97.9 (97.9) | 0.659 | 0.047 | 0.0023 | A |
| duel:seed=31 | 10 | 7,663 | 11.4 | 120 | 1.00 | 119 | 120 (120) | 0.627 | 0.052 | 0.023 | B |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | 26,317 | 388 | 1.7 | 130 | 0.21 | 69.4 | – | 0.585 | 0.04 | 0.00064 | B |
| signal:seed=13 | 15,789 | 5,860 | 8.7 | 153 | 0.99 | 153 | 153 (153) | 0.666 | 0.07 | 0.0021 | A |
| duel:seed=62 | 35 | 5,488 | 11.0 | 171 | 0.98 | 170 | 172 (172) | 0.636 | 0.063 | 0.048 | B |
| leduc+skew:2:883+drop:0.25:838 | 55,849 | 4,991 | 9.4 | 194 | 1.00 | 184 | – | 0.666 | 0.065 | 0.00025 | B |
| goofspiel:4:info=winners+drop:0.25:997 | 4,827 | 458 | 1.0 | 206 | 0.50 | 2.02e-17 | – | 0.611 | 2.2e-11 | 0.0013 | A |
| kuhn:6+mistake:15:1:308 | 77 | 4,203 | 9.5 | 218 | 0.99 | 218 | 218 (218) | 0.617 | 0.071 | 0.0082 | A |
| duel:seed=51 | 173,204 | 2,356 | 5.7 | 221 | 0.97 | 221 | – | 0.621 | 0.071 | 0.0027 | B |
| goofspiel:4:info=winners+mistake:100:1:166 | 183 | 3,874 | 9.0 | 222 | 0.98 | 222 | 223 (223) | 0.111 | 0.071 | 0.0064 | B |
| matrix:seed=27 | 39 | 4,404 | 11.0 | 243 | 1.00 | 244 | 243 (243) | 0.617 | 0.075 | 1.5 | A |
| duel:seed=57 | 4,763 | 2,370 | 6.9 | 283 | 0.95 | 282 | 282 (282) | 0.404 | 0.08 | 0.01 | A |
| signal:seed=43 | 4,164 | 1,995 | 9.7 | 386 | 0.97 | 305 | 401 (401) | 0.664 | 0.084 | 0.0062 | A |
| signal:seed=7 | 6,916 | 172 | 4.1 | 2.03e+03 | 0.99 | 1.81e+03 | – | 0.582 | 0.2 | 0.0057 | A |

## P6. Where the largest singular value stops when theta changes

From scratch, 300,000 passes, copy 1. The threshold 2/(1+2 theta) is 0.667 at theta = 1 and 1 at 0.5.

| Game | h max, theta 1 | theta 0.5 | Ratio | h max / h min, theta 1 | theta 0.5 | Map's rate, theta 1 | theta 0.5 | Ratio | NashConv, theta 1 | theta 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| duel:seed=9 | 0.664 | 0.993 | 1.50 | 170 | 171 | 0.6641 | 0.7345 | 1.11 | 1.6e-08 | 5.7e-09 |
| duel:seed=68 | 0.638 | 0.919 | 1.44 | 247 | 365 | 0.2905 | 0.1377 | 0.47 | 5.0e-08 | 1.7e-07 |
| duel:seed=10 | 0.633 | 0.991 | 1.57 | 238 | 235 | 0.3084 | 0.3867 | 1.25 | 1.3e-07 | 3.7e-09 |
| duel:seed=64 | 0.553 | 0.992 | 1.79 | 313 | 313 | 0.1357 | 0.2184 | 1.61 | 1.3e-08 | 7.0e-09 |
| duel:seed=932+reveal:0.7 | 0.539 | 0.814 | 1.51 | 539 | 537 | 0.0434 | 0.0498 | 1.15 | 2.8e-07 | 2.5e-07 |
| duel:seed=55 | 0.650 | 0.857 | 1.32 | 433 | 464 | 0.0980 | 0.0742 | 0.76 | 2.8e-06 | 2.6e-06 |
| duel:seed=56 | 0.599 | 0.878 | 1.47 | 366 | 365 | 0.1162 | 0.1258 | 1.08 | 1.4e-05 | 1.4e-05 |

- With theta = 0.5, h_max ends between 0.67 and 1 on 7 of 7, below 2/3 on 0.

## P5, cycles

The derivative frozen at the midpoint of two consecutive iterates, own terms kept. cycle: T = 17,783. late (post hoc): the last of topic 03's windows in which the recorded infoset cycles. after: min(1.2 T_settle, T_conv).

| Game | Copy | Point | T | At or below -1 | Values | h max | Recorded | Its weight | Heaviest | Cosine with the cycle | NashConv, iterate | midpoint |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leduc+skew:2:883+drop:0.25:838 | 1 | after | 64,938 | 0 | -0.9955 | 0.6657 | P2I34 | 38.9% | P1I4 42%, P2I34 39% | 0.98 | 7.9e-17 | -2.1e-18 |
| leduc+skew:2:883+drop:0.25:838 | 1 | cycle | 17,783 | 2 | -3.0291, -1.1853 | 0.9940 | P2I34 | 70.0% | P2I34 70%, P1I4 26% | 0.58 | 2.9e-04 | 4.1e-07 |
| leduc+skew:2:883+drop:0.25:838 | 1 | late | 42,170 | 1 | -1.3612 | 0.7401 | P2I34 | 49.6% | P2I34 50%, P1I4 40% | 0.98 | 2.4e-04 | 2.3e-08 |
| leduc+skew:2:883+drop:0.25:838 | 1.0000000001 | after | 64,938 | 0 | -0.9955 | 0.6657 | P2I34 | 38.9% | P1I4 42%, P2I34 39% | 0.39 | 1.1e-17 | 2.1e-18 |
| leduc+skew:2:883+drop:0.25:838 | 1.0000000001 | cycle | 17,783 | 2 | -3.0367, -1.1828 | 0.9949 | P2I34 | 70.0% | P2I34 70%, P1I4 26% | 0.58 | 2.8e-04 | 4.1e-07 |
| leduc+skew:2:883+drop:0.25:838 | 1.0000000001 | late | 42,170 | 1 | -1.3623 | 0.7403 | P2I34 | 49.6% | P2I34 50%, P1I4 40% | 0.98 | 2.8e-04 | 2.3e-08 |
| leduc:cap=1 | 1 | after | 618,020 | 0 | -0.9993 | 0.6665 | P2I54 | 5.6% | P1I82 21%, P1I6 18% | 0.11 | 1.2e-12 | 1.2e-12 |
| leduc:cap=1 | 1 | cycle | 17,783 | 2 | -3.9482, -1.0983 | 1.1060 | P2I54 | 1.9% | P1I4 66%, P2I28 10% | 0.56 | 2.1e-04 | 7.2e-07 |
| leduc:cap=1 | 1 | late | 421,697 | 1 | -1.0499 | 0.6776 | P2I54 | 5.7% | P1I82 23%, P1I6 17% | 1.00 | 6.0e-05 | 1.2e-08 |
| leduc:cap=1 | 1.0000000001 | after | 618,020 | 0 | -0.9993 | 0.6665 | P2I54 | 5.6% | P1I82 21%, P1I6 18% | 0.11 | 1.2e-12 | 1.2e-12 |
| leduc:cap=1 | 1.0000000001 | cycle | 17,783 | 2 | -3.9482, -1.0983 | 1.1060 | P2I54 | 1.9% | P1I4 66%, P2I28 10% | 0.56 | 2.1e-04 | 7.2e-07 |
| leduc:cap=1 | 1.0000000001 | late | 421,697 | 1 | -1.0499 | 0.6776 | P2I54 | 5.7% | P1I82 23%, P1I6 17% | 1.00 | 6.0e-05 | 1.2e-08 |
| signal:seed=34 | 1 | after | 199,027 | 0 | -0.9919 | 0.6649 | P1I35 | 11.1% | P2I96 17%, P1I57 15% | 0.10 | 1.2e-10 | 1.2e-10 |
| signal:seed=34 | 1 | cycle | 17,783 | 1 | -1.6257 | 0.7877 | P1I35 | 41.5% | P1I35 42%, P1I57 18% | 0.71 | 2.7e-04 | 6.4e-07 |
| signal:seed=34 | 1 | late | 133,352 | 1 | -1.0782 | 0.6837 | P1I35 | 28.5% | P1I35 28%, P2I96 16% | 0.97 | 1.1e-04 | 1.1e-07 |
| signal:seed=34 | 1.0000000001 | after | 199,027 | 0 | -0.9919 | 0.6649 | P1I35 | 11.1% | P2I96 17%, P1I57 15% | 0.10 | 1.2e-10 | 1.2e-10 |
| signal:seed=34 | 1.0000000001 | cycle | 17,783 | 1 | -1.6256 | 0.7876 | P1I35 | 41.5% | P1I35 42%, P1I57 18% | 0.71 | 2.7e-04 | 6.6e-07 |
| signal:seed=34 | 1.0000000001 | late | 133,352 | 1 | -1.0782 | 0.6837 | P1I35 | 28.5% | P1I35 28%, P2I96 16% | 0.97 | 1.1e-04 | 1.1e-07 |
| signal:seed=5 | 1 | after | 84,746 | 0 | -0.9977 | 0.6662 | P2I264 | 59.0% | P2I264 59%, P1I882 24% | 0.06 | 9.4e-12 | 9.3e-12 |
| signal:seed=5 | 1 | cycle | 17,783 | 2 | -2.5212, -1.5181 | 0.9258 | P2I264 | 84.8% | P2I264 85%, P1I882 12% | 0.38 | 3.0e-04 | 3.1e-07 |
| signal:seed=5 | 1 | late | 56,234 | 1 | -1.1707 | 0.7029 | P2I264 | 66.5% | P2I264 67%, P1I882 25% | 0.96 | 6.3e-05 | 7.0e-08 |
| signal:seed=5 | 1.0000000001 | after | 84,746 | 0 | -0.9976 | 0.6661 | P2I264 | 57.1% | P2I264 57%, P1I882 25% | 0.06 | 5.8e-12 | 5.8e-12 |
| signal:seed=5 | 1.0000000001 | cycle | 17,783 | 2 | -2.5275, -1.5139 | 0.9266 | P2I264 | 83.0% | P2I264 83%, P1I882 13% | 0.39 | 2.9e-04 | 3.1e-07 |
| signal:seed=5 | 1.0000000001 | late | 56,234 | 1 | -1.1563 | 0.7000 | P2I264 | 63.9% | P2I264 64%, P1I882 28% | 0.97 | 5.4e-05 | 1.1e-07 |

**The largest singular value and the end of the cycle** (post hoc, `t18-cycles-track.csv`):

| Game | Copy | 0.1 T_settle | 0.5 T_settle | 0.9 T_settle | 0.95 T_settle | 0.99 T_settle | 0.995 T_settle | 1 T_settle | 1.005 T_settle | 1.01 T_settle | 1.02 T_settle | 1.2 T_settle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leduc+skew:2:883+drop:0.25:838 | 1 | 2.2250 | 0.8539 | 0.6938 | 0.6798 | 0.6692 | 0.6679 | 0.6667 | 0.6658 | 0.6657 | 0.6657 | 0.6657 |
| leduc+skew:2:883+drop:0.25:838 | 1.0000000001 | 2.2438 | 0.8543 | 0.6939 | 0.6799 | 0.6693 | 0.6680 | 0.6668 | 0.6658 | 0.6657 | 0.6657 | 0.6657 |
| leduc:cap=1 | 1 | 1.8375 | 0.7037 | 0.6725 | 0.6695 | 0.6672 | 0.6669 | 0.6667 | 0.6665 | 0.6665 | 0.6665 | 0.6665 |
| leduc:cap=1 | 1.0000000001 | 1.8375 | 0.7037 | 0.6725 | 0.6695 | 0.6672 | 0.6669 | 0.6667 | 0.6665 | 0.6665 | 0.6665 | 0.6665 |
| signal:seed=34 | 1 | 0.7906 | 0.7133 | 0.6765 | 0.6730 | 0.6704 | 0.6700 | 0.6649 | 0.6649 | 0.6649 | 0.6648 | 0.6649 |
| signal:seed=34 | 1.0000000001 | 0.7906 | 0.7133 | 0.6765 | 0.6730 | 0.6704 | 0.6700 | 0.6698 | 0.6649 | 0.6649 | 0.6648 | 0.6649 |
| signal:seed=5 | 1 | 1.1763 | 1.5274 | 0.6799 | 0.6721 | 0.6675 | 0.7425 | 0.6667 | 0.6663 | 0.6662 | 0.6662 | 0.6662 |
| signal:seed=5 | 1.0000000001 | 1.1659 | 0.7960 | 0.7435 | 0.6693 | 0.6662 | 0.6661 | 0.6661 | 0.6661 | 0.6661 | 0.6661 | 0.6661 |

## P5a, the dip on `leduc:bets=2-2`

|  | copy 1, median theta and S | copy 1, first theta and S | copy 1.0000000001, median theta and S | copy 1.0000000001, first theta and S |
|---|---|---|---|---|
| Support changes in the window | 0 | 0 | 0 | 0 |
| Complex pairs | 28 | 27 | 28 | 29 |
| with a period of 45 to 75 | 1 | 1 | 1 | 1 |
| its period | 59.824 | 60.543 | 63.150 | 64.003 |
| its modulus a pass | 0.996 | 0.997 | 0.997 | 0.998 |
| **its share of the variance of 254's strategy** (read from each state) | -0.024 | -0.019 | 0.001 | 0.004 |
| the same, run from the first state | -0.010 | -0.008 | 0.021 | 0.013 |
| the best pair of any period | 0.319 | 0.150 | 0.402 | 0.080 |
| that pair's period | 9.452 | 15.204 | 8.776 | 11.112 |
| Share of the variance in a parabola through the window (the drift) | 0.957 | 0.957 | 0.958 | 0.958 |
| the 45 to 75 pair's share of the rest (post hoc) | 0.846 | 0.857 | 0.978 | 0.977 |
| the same, run from the first state (post hoc) | 0.805 | 0.683 | 0.883 | 0.613 |
| the next best pair's share of the rest | 0.460 | 0.165 | 0.608 | 0.126 |
| The whole linear map from the first state: share of the variance | 0.974 | -1.7e+109 | 0.973 | 0.954 |
| of the rest | 0.937 | -3.8e+110 | 0.893 | 0.619 |
| 254's strategy linear in the state | 1.000 | 1.000 | 1.000 | 1.000 |
| Eigenvalues at or below -1 | 0 | 2 | 0 | 0 |
| Linear pass with each pass's own sums, median theta | 0.972 | 0.972 | 0.968 | 0.968 |
| with each pass's own theta, median sums | -1.3e+05 | -1.3e+05 | -6.5e+05 | -6.5e+05 |
| with both | -2.312 | -2.312 | -5.8e+05 | -5.8e+05 |
| Largest error of the engine's next regrets from the recorded state | 7.3e-14 | 7.3e-14 | 5.8e-14 | 5.8e-14 |

The pairs with a period above 40:

| Copy | Map | Period | Modulus | Share | Share of the rest | Strategy weight |
|---|---|---|---|---|---|---|
| 1 | median | 59.8 | 0.9957 | -0.024 | 0.846 | P1I15:0.48 P1I254:0.34 P2I68:0.05 P1I23:0.02 |
| 1 | first | 60.5 | 0.9967 | -0.019 | 0.857 | P1I15:0.46 P1I254:0.34 P2I68:0.05 P1I23:0.02 |
| 1 | first | 41.8 | 0.9779 | 0.000 | -0.132 | P1I252:0.64 P1I254:0.17 P1I15:0.12 P2I82:0.04 |
| 1.0000000001 | median | 63.2 | 0.9966 | 0.001 | 0.978 | P1I15:0.55 P1I254:0.30 P1I23:0.04 P2I68:0.03 |
| 1.0000000001 | first | 64.0 | 0.9975 | 0.004 | 0.977 | P1I15:0.55 P1I254:0.30 P1I23:0.03 P2I68:0.03 |

Sums the pace moved in the window:

| Copy | Infoset | Passes | Product | S first | S last |
|---|---|---|---|---|---|
| 1 | P1I15 | 1 | 0.909 | 1.7e-02 | 1.6e-02 |
| 1 | P1I254 | 18 | 0.349 | 1.1e-02 | 3.7e-03 |
| 1 | P2I82 | 4 | 0.839 | 2.8e-02 | 2.4e-02 |
| 1 | P2I154 | 4 | 0.804 | 2.1e-01 | 1.7e-01 |
| 1.0000000001 | P1I15 | 5 | 0.829 | 1.4e-02 | 1.1e-02 |
| 1.0000000001 | P1I254 | 7 | 0.545 | 8.2e-03 | 4.3e-03 |
| 1.0000000001 | P2I88 | 3 | 0.863 | 3.9e-02 | 3.4e-02 |

## Which mode is the slow one

Share of the strategy's change per infoset, slowest mode (copy 1); then its plan move against topic 02's flattest direction of the same player.

| Game | Infosets | Heaviest | Two heaviest | Needed for half | Effective number | Turn, passes | Cosine with the flattest direction, P1/P2 | Median other mode | Best mode (places from the slowest) | NashConv per unit move: slow mode / flattest | median other mode / flattest |
|---|---|---|---|---|---|---|---|---|---|---|---|
| duel:seed=9 | 6 | P1I4 41% | 63% | 2 | 3.9 | 1,607 | 0.98/0.88 | 0.08/0.24 | 0.98 (0)/0.88 (0) | 0.19/0.039 | 35/8.5 |
| duel:seed=68 | 942 | P2I425 39% | 62% | 2 | 4.1 | 2,429 | – | – | – | – | – |
| duel:seed=10 | 70 | P1I56 46% | 81% | 2 | 2.9 | 2,358 | 0.00/0.11 | 0.00/0.00 | 0.97 (3)/0.96 (2) | 0.38/0.25 | 2.2/1.4 |
| duel:seed=64 | 6 | P1I4 36% | 64% | 2 | 4.2 | 3,554 | 1.00/1.00 | 0.02/0.02 | 1.00 (0)/1.00 (0) | 0.54/1 | 1.3e+02/3.9e+02 |
| duel:seed=932+reveal:0.7 | 224 | P2I22 36% | 56% | 2 | 4.6 | 6,286 | 0.01/0.00 | 0.09/0.03 | 0.82 (2)/0.72 (3) | 0.071/0.51 | 2.7/24 |
| duel:seed=55 | 70 | P1I109 92% | 95% | 1 | 1.2 | 4,183 | 0.00/0.00 | 0.00/0.00 | 0.63 (23)/0.46 (12) | 0.27/0.53 | 2.5/4.9 |
| duel:seed=56 | 6 | P2I2 40% | 63% | 2 | 4.0 | 3,844 | 1.00/1.00 | 0.08/0.12 | 1.00 (0)/1.00 (0) | 0.42/1.1 | 1.6e+02/2.7e+02 |

## UCF: what falls between restarts and what falls at them

| Game | Copy | Restarts in 4,000 passes | NashConv first | last | Decades fallen between restarts | at restarts | Mean theta | Infoset-passes at theta 0 |
|---|---|---|---|---|---|---|---|---|
| duel:seed=9 | 1 | 5 | 6.3e-07 | 8.3e-17 | -1.51 | 5.27 | 0.17 | 48% |
| duel:seed=9 | 1.0000000001 | 8 | 2.2e-06 | 2.4e-10 | -0.94 | 4.90 | 0.18 | 56% |
| duel:seed=64 | 1 | 4 | 2.9e-08 | 2.4e-10 | -0.56 | 2.65 | 0.28 | 48% |
| duel:seed=64 | 1.0000000001 | 4 | 3.2e-08 | 1.0e-09 | -0.74 | 2.24 | 0.28 | 47% |
| duel:seed=56 | 1 | 4 | 7.0e-05 | 3.2e-07 | 0.55 | 1.79 | 0.33 | 41% |
| duel:seed=56 | 1.0000000001 | 4 | 2.7e-05 | 6.3e-07 | -0.92 | 2.55 | 0.35 | 39% |
| duel:seed=10 | 1 | 8 | 3.9e-05 | 1.1e-08 | -0.92 | 4.47 | 0.29 | 32% |
| duel:seed=10 | 1.0000000001 | 10 | 2.4e-05 | 1.6e-10 | -0.48 | 5.66 | 0.33 | 30% |
| duel:seed=55 | 1 | 3 | 1.0e-05 | 5.4e-08 | 0.33 | 1.95 | 0.53 | 21% |
| duel:seed=55 | 1.0000000001 | 3 | 1.0e-05 | 2.3e-07 | 0.09 | 1.56 | 0.56 | 20% |

The heaviest mode of each stretch (R/S; e-folds lost over the stretch, negative = grown):

| Game | Stretches | Median passes | Median turns | Lost: median (lowest, highest) | Full prediction would lose | The law with the run's theta | law / full |
|---|---|---|---|---|---|---|---|
| duel:seed=10 | 19 | 474 | 0.65 | -0.086 (-0.266, 0.023) | 0.035 | 0.015 | 0.43 |
| duel:seed=55 | 4 | 1173 | 0.95 | -0.002 (-0.051, 0.049) | 0.025 | 0.017 | 0.65 |
| duel:seed=56 | 10 | 1066 | 0.57 | -0.077 (-0.127, 0.001) | 0.012 | 0.005 | 0.38 |
| duel:seed=64 | 10 | 1066 | 0.70 | -0.091 (-0.264, 0.004) | 0.018 | 0.006 | 0.34 |
| duel:seed=9 | 14 | 474 | 0.65 | 0.013 (0.003, 0.019) | 0.035 | 0.009 | 0.26 |

## Theory, checked on five duels' equilibria with random sums

| theta (one for all) | Maps | Largest distance, spectrum to closed form | Smallest real eigenvalue at h max = 2/(1+2 theta) |
|---|---|---|---|
| 0 | 25 | 5.3e-13 | -1.0000001121 to -1.0000000000 |
| 0.3 | 25 | 2.2e-12 | -1.0000000000 to -1.0000000000 |
| 0.5 | 25 | 2.0e-12 | -1.0000000000 to -1.0000000000 |
| 1 | 25 | 2.3e-12 | -1.0000000000 to -1.0000000000 |

One theta per infoset: 400 modes with h below 0.1. The first-order law is within 0.21% on all 397 that decay (median 0.0016%); the mean theta in its place is off by 25% in the median. The other 3 have no weight on an infoset with prediction, and 1 - |l| is 3e-15 at most.
