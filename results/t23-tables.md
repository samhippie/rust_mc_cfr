# Topic 23: branch a run instead of restarting it

## Share of UCF's copies solved

At 1e-12 of the range:

| Game | Copies | 1,000 | 2,500 | 5,000 | 10,000 | 20,000 | 50,000 | 100,000 | 130,000 | 150,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | 305 | 0% | 0% | 0% | 3% | 12% | 19% | 26% | 30% | 33% |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 160 | 0% | 29% | 72% | 89% | 96% | 98% | 99% | 99% | 99% |
| `signal:seed=554+mistake:30:1:257` | 40 | 0% | 0% | 0% | 50% | 62% | 70% | 72% | 78% | 80% |
| `duel:seed=27` | 80 | 0% | 0% | 0% | 0% | 0% | 39% | 51% | 54% | 54% |

At 1e-11 of the range:

| Game | Copies | 1,000 | 2,500 | 5,000 | 10,000 | 20,000 | 50,000 | 100,000 | 130,000 | 150,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | 305 | 0% | 0% | 0% | 3% | 14% | 26% | 37% | 43% | 45% |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | 160 | 0% | 31% | 73% | 89% | 96% | 98% | 99% | 99% | 99% |
| `signal:seed=554+mistake:30:1:257` | 40 | 0% | 0% | 0% | 52% | 62% | 70% | 75% | 78% | 80% |
| `duel:seed=27` | 80 | 0% | 0% | 0% | 0% | 0% | 44% | 51% | 54% | 54% |

Median level (log10):

| Game | 1,000 | 2,500 | 5,000 | 10,000 | 20,000 | 50,000 | 100,000 | 130,000 | 150,000 |
|---|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | -5.1 | -5.2 | -5.5 | -6.6 | -9.2 | -9.8 | -10.3 | -10.7 | -10.8 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | -5.4 | -6.9 | -16.4 | -17.0 | -17.0 | -17.0 | -17.0 | -17.0 | -17.0 |
| `signal:seed=554+mistake:30:1:257` | -5.2 | -6.7 | -8.5 | -12.0 | -15.0 | -15.1 | -15.4 | -15.7 | -15.8 |
| `duel:seed=27` | -4.7 | -5.5 | -6.2 | -6.8 | -7.9 | -8.9 | -14.5 | -14.5 | -14.6 |

## P2: does an early score tell who will have solved it at 150,000? (AUC, 5 to 95%)

Solved at 1e-12:

| Game | By | 1,000 | 2,500 | 5,000 | 10,000 | 20,000 | 50,000 | mean of 5,000 and 10,000 |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` (33% solved) | NashConv | 0.57 (0.51 to 0.62) | 0.57 (0.50 to 0.62) | 0.76 (0.71 to 0.81) | 0.82 (0.78 to 0.86) | 0.84 (0.80 to 0.88) | 0.95 (0.93 to 0.97) | **0.79** |
| `duel:seed=24` (33% solved) | mean log pace | 0.52 (0.46 to 0.57) | 0.64 (0.59 to 0.70) | 0.86 (0.82 to 0.90) | 0.84 (0.80 to 0.88) | 0.71 (0.66 to 0.75) | 0.69 (0.63 to 0.74) | **0.85** |
| `duel:seed=24` (33% solved) | pace, infoset 2 | 0.51 (0.46 to 0.57) | 0.58 (0.53 to 0.64) | 0.82 (0.78 to 0.86) | 0.81 (0.77 to 0.85) | 0.63 (0.58 to 0.67) | 0.50 (0.46 to 0.54) | **0.82** |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (99% solved) | NashConv | 0.64 (0.57 to 0.70) | 0.96 (0.94 to 0.99) | 0.78 (0.73 to 0.83) | 0.92 (0.89 to 0.96) | 0.99 (0.98 to 1.00) | 1.00 (1.00 to 1.00) | **0.85** |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (99% solved) | mean log pace | 0.55 (0.48 to 0.62) | 0.61 (0.54 to 0.67) | 0.44 (0.38 to 0.50) | 0.45 (0.38 to 0.52) | 0.47 (0.41 to 0.54) | 0.47 (0.41 to 0.53) | **0.44** |
| `signal:seed=554+mistake:30:1:257` (80% solved) | NashConv | 0.49 (0.26 to 0.73) | 0.49 (0.28 to 0.70) | 0.58 (0.38 to 0.76) | 0.79 (0.66 to 0.90) | 0.95 (0.88 to 1.00) | 0.98 (0.94 to 1.00) | **0.69** |
| `signal:seed=554+mistake:30:1:257` (80% solved) | mean log pace | 0.62 (0.44 to 0.79) | 0.57 (0.42 to 0.74) | 0.62 (0.41 to 0.80) | 0.89 (0.79 to 0.97) | 0.92 (0.83 to 0.98) | 0.97 (0.93 to 1.00) | **0.76** |
| `duel:seed=27` (54% solved) | NashConv | 0.58 (0.47 to 0.69) | 0.41 (0.30 to 0.51) | 0.68 (0.58 to 0.78) | 0.20 (0.11 to 0.30) | 0.24 (0.15 to 0.33) | 0.88 (0.80 to 0.95) | **0.44** |
| `duel:seed=27` (54% solved) | mean log pace | 0.37 (0.27 to 0.48) | 0.57 (0.46 to 0.67) | 0.30 (0.20 to 0.40) | 0.11 (0.05 to 0.17) | 0.47 (0.34 to 0.59) | 0.94 (0.88 to 1.00) | **0.20** |

Solved at 1e-11:

| Game | By | 1,000 | 2,500 | 5,000 | 10,000 | 20,000 | 50,000 | mean of 5,000 and 10,000 |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` (45% solved) | NashConv | 0.57 (0.51 to 0.63) | 0.54 (0.49 to 0.60) | 0.73 (0.68 to 0.77) | 0.76 (0.71 to 0.80) | 0.80 (0.76 to 0.84) | 0.93 (0.90 to 0.95) | **0.74** |
| `duel:seed=24` (45% solved) | mean log pace | 0.50 (0.45 to 0.55) | 0.60 (0.54 to 0.65) | 0.81 (0.77 to 0.85) | 0.80 (0.76 to 0.84) | 0.69 (0.64 to 0.74) | 0.70 (0.64 to 0.74) | **0.81** |
| `duel:seed=24` (45% solved) | pace, infoset 2 | 0.51 (0.46 to 0.56) | 0.56 (0.50 to 0.61) | 0.78 (0.73 to 0.82) | 0.78 (0.74 to 0.82) | 0.61 (0.56 to 0.66) | 0.52 (0.47 to 0.56) | **0.78** |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (99% solved) | NashConv | 0.64 (0.57 to 0.70) | 0.96 (0.94 to 0.99) | 0.78 (0.72 to 0.83) | 0.92 (0.89 to 0.96) | 0.99 (0.98 to 1.00) | 1.00 (1.00 to 1.00) | **0.85** |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` (99% solved) | mean log pace | 0.55 (0.48 to 0.61) | 0.61 (0.54 to 0.67) | 0.44 (0.38 to 0.50) | 0.45 (0.38 to 0.51) | 0.47 (0.40 to 0.53) | 0.47 (0.41 to 0.53) | **0.44** |
| `signal:seed=554+mistake:30:1:257` (80% solved) | NashConv | 0.49 (0.27 to 0.72) | 0.49 (0.28 to 0.70) | 0.58 (0.38 to 0.77) | 0.79 (0.67 to 0.90) | 0.95 (0.88 to 1.00) | 0.98 (0.94 to 1.00) | **0.69** |
| `signal:seed=554+mistake:30:1:257` (80% solved) | mean log pace | 0.62 (0.43 to 0.79) | 0.57 (0.42 to 0.72) | 0.62 (0.44 to 0.80) | 0.89 (0.78 to 0.97) | 0.92 (0.84 to 0.98) | 0.97 (0.93 to 1.00) | **0.76** |
| `duel:seed=27` (54% solved) | NashConv | 0.58 (0.47 to 0.69) | 0.41 (0.30 to 0.51) | 0.68 (0.58 to 0.78) | 0.20 (0.11 to 0.29) | 0.24 (0.15 to 0.34) | 0.88 (0.80 to 0.95) | **0.44** |
| `duel:seed=27` (54% solved) | mean log pace | 0.37 (0.27 to 0.48) | 0.57 (0.46 to 0.66) | 0.30 (0.21 to 0.40) | 0.11 (0.05 to 0.17) | 0.47 (0.35 to 0.59) | 0.94 (0.88 to 0.99) | **0.20** |

## P3b and P4: the best of five, kept at 5,000, against one run with the same total work

Solved at 1e-12:

| Game | Kept by | Copies | One run at 150,000 | at 130,000 (= kept at random) | Best of five | Lead, points | p | if the best were known |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | NashConv | 305 | 33% | 30% | 59% | **+26** (+20 to +32) | 0.0000 | 84% |
| `duel:seed=24` | mean log pace | 305 | 33% | 30% | 66% | **+32** (+27 to +37) | 0.0000 | 84% |
| `duel:seed=24` | pace, infoset 2 | 305 | 33% | 30% | 62% | **+29** (+23 to +34) | 0.0000 | 84% |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | NashConv | 160 | 99% | 99% | 100% | **+1** (+0 to +2) | 0.2249 | 100% |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | mean log pace | 160 | 99% | 99% | 100% | **+0** (+0 to +1) | 0.5657 | 100% |
| `signal:seed=554+mistake:30:1:257` | NashConv | 40 | 80% | 78% | 87% | **+7** (-6 to +17) | 0.1658 | 100% |
| `signal:seed=554+mistake:30:1:257` | mean log pace | 40 | 80% | 78% | 90% | **+10** (-1 to +18) | 0.0911 | 100% |
| `duel:seed=27` | NashConv | 80 | 54% | 54% | 74% | **+20** (+9 to +30) | 0.0037 | 98% |
| `duel:seed=27` | mean log pace | 80 | 54% | 54% | 32% | **-21** (-32 to -9) | 0.9976 | 98% |

P4 at 1e-12: the pace product at infoset 2 leads NashConv by +3 points (-2 to +8), 305 copies.

Solved at 1e-11:

| Game | Kept by | Copies | One run at 150,000 | at 130,000 (= kept at random) | Best of five | Lead, points | p | if the best were known |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=24` | NashConv | 305 | 45% | 43% | 69% | **+24** (+18 to +29) | 0.0000 | 94% |
| `duel:seed=24` | mean log pace | 305 | 45% | 43% | 76% | **+30** (+25 to +35) | 0.0000 | 94% |
| `duel:seed=24` | pace, infoset 2 | 305 | 45% | 43% | 73% | **+27** (+21 to +32) | 0.0000 | 94% |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | NashConv | 160 | 99% | 99% | 100% | **+1** (+0 to +2) | 0.2284 | 100% |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | mean log pace | 160 | 99% | 99% | 100% | **+0** (+0 to +1) | 0.5604 | 100% |
| `signal:seed=554+mistake:30:1:257` | NashConv | 40 | 80% | 78% | 87% | **+7** (-6 to +17) | 0.1696 | 100% |
| `signal:seed=554+mistake:30:1:257` | mean log pace | 40 | 80% | 78% | 90% | **+10** (-1 to +19) | 0.0896 | 100% |
| `duel:seed=27` | NashConv | 80 | 54% | 54% | 74% | **+20** (+9 to +30) | 0.0034 | 98% |
| `duel:seed=27` | mean log pace | 80 | 54% | 54% | 32% | **-21** (-32 to -10) | 0.9976 | 98% |

P4 at 1e-11: the pace product at infoset 2 leads NashConv by +4 points (-1 to +9), 305 copies.

Kept at another time, by NashConv, lead in points at 1e-12 (the kept run is read at the last stored budget before its work runs out, so these are lower bounds):

| Game | 1,000 (read at 130,000) | 2,500 (read at 130,000) | 5,000 (read at 130,000) | 10,000 (read at 100,000) | 20,000 (read at 50,000) |
|---|---|---|---|---|---|
| `duel:seed=24` | +3 | +8 | +26 | +21 | +22 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | +1 | +1 | +1 | +1 | +1 |
| `signal:seed=554+mistake:30:1:257` | -4 | -3 | +7 | +19 | +20 |
| `duel:seed=27` | +1 | -5 | +20 | -41 | -14 |

After the fact: share solved at 150,000 (1e-12) by quarter of the level at T, best quarter first; and the median number of restarts by T of the copies that end solved, unsolved:

| Game | T | best quarter | second | third | worst quarter | restarts: solved, unsolved |
|---|---|---|---|---|---|---|
| `duel:seed=24` | 5,000 | 64% | 32% | 28% | 9% | 8, 8 |
| `duel:seed=24` | 10,000 | 69% | 39% | 18% | 5% | 13, 9 |
| `duel:seed=24` | 20,000 | 78% | 28% | 18% | 8% | 17, 14 |
| `signal:seed=554+mistake:30:1:257` | 5,000 | 80% | 90% | 70% | 80% | 17, 14 |
| `signal:seed=554+mistake:30:1:257` | 10,000 | 100% | 100% | 50% | 70% | 29, 16 |
| `signal:seed=554+mistake:30:1:257` | 20,000 | 100% | 100% | 90% | 30% | 30, 16 |
| `duel:seed=27` | 5,000 | 80% | 50% | 55% | 30% | 11, 11 |
| `duel:seed=27` | 10,000 | 0% | 60% | 85% | 70% | 11, 14 |
| `duel:seed=27` | 20,000 | 35% | 30% | 55% | 95% | 13, 15 |

Five copies all run to 150,000 (five times the work, the same time on five cores): solved by at least one, at 1e-12: `duel:seed=24` 87%, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` 100%, `signal:seed=554+mistake:30:1:257` 100%, `duel:seed=27` 98%.

## P1: duel:seed=24, 65 prefixes branched into 10 each

Share of the variance of solved-or-not at 150,000 that lies between prefixes (variance component; in brackets 5 to 95% over prefixes).

| Branched after | Share at 1e-12 | solved | prefixes with none, some, all solved | Share at 1e-11 | solved | none, some, all |
|---|---|---|---|---|---|---|
| 500 | **0.03** (0.00 to 0.06) | 35% | 0, 65, 0 | **-0.00** (-0.03 to 0.02) | 47% | 0, 65, 0 |
| 2,000 | **0.21** (0.13 to 0.29) | 38% | 2, 59, 4 | **0.16** (0.09 to 0.23) | 51% | 1, 58, 6 |
| 5,000 | **0.52** (0.40 to 0.61) | 34% | 15, 40, 10 | **0.45** (0.35 to 0.52) | 45% | 5, 49, 11 |
| 20,000 | **0.85** (0.76 to 0.92) | 33% | 37, 10, 18 | **0.82** (0.75 to 0.88) | 43% | 23, 19, 23 |
| 50,000 | **0.98** (0.94 to 1.00) | 34% | 42, 2, 21 | **0.98** (0.95 to 1.00) | 45% | 35, 2, 28 |

## What pruning would cost on ordinary games (topic 33's stored UCF runs, 194 games, four copies)

| Iterations | Runs | solved at 1e-12 | solved at 1e-11 |
|---|---|---|---|
| 1,000 | 776 | 79.5% | 79.9% |
| 5,000 | 776 | 91.9% | 92.1% |
| 20,000 | 776 | 94.3% | 94.5% |
| 31,623 | 776 | 95.1% | 95.2% |
| 50,000 | 776 | 95.9% | 96.3% |

