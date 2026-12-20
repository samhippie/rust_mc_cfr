
## results/stab-copies-mixed-5000.csv: 192 games, variants ['m12', 'm3', 'm6', 'm9', 'prec', 'ucf'], 3.30 solve-hours
GM ratio = geometric-mean NashConv of the variant over UCF's on the same games (below 1: better), from per-game means over the copies.

| variant | scoring | games | moved | > 0.01 | > 0.1 | > 1 | mean spread | median | max | set mean by copy (min … max) | spread of set mean | vs UCF: GM ratio [5–95%] | games better/worse by > 0.1 | runs identical to UCF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ucf | plain | 192 | 104 | 104 | 86 | 24 | 0.524 | 0.045 | 9.14 | -13.880 … -13.721 | 0.159 | 1.000 [1.000, 1.000] | 0/0 | 960/960 |
| ucf | precise | 192 | 98 | 96 | 78 | 23 | 0.497 | 0.011 | 9.14 | -13.894 … -13.716 | 0.178 | 1.000 [1.000, 1.000] | 0/0 | 960/960 |
| ucf@96 | plain | 96 | 59 | 59 | 46 | 12 | 0.572 | 0.083 | 7.99 | -13.702 … -13.566 | 0.136 | 1.000 [1.000, 1.000] | 0/0 | 480/480 |
| ucf@96 | precise | 96 | 54 | 53 | 39 | 10 | 0.524 | 0.039 | 7.99 | -13.701 … -13.571 | 0.130 | 1.000 [1.000, 1.000] | 0/0 | 480/480 |
| m12 | plain | 96 | 56 | 56 | 42 | 12 | 0.585 | 0.052 | 9.59 | -13.702 … -13.568 | 0.134 | 1.007 [0.971, 1.045] | 5/8 | 397/480 |
| m12 | precise | 96 | 54 | 53 | 39 | 10 | 0.542 | 0.039 | 9.59 | -13.701 … -13.564 | 0.137 | 1.007 [0.973, 1.043] | 4/5 | 397/480 |
| m9 | plain | 192 | 103 | 103 | 85 | 27 | 0.544 | 0.045 | 9.59 | -13.873 … -13.720 | 0.153 | 0.999 [0.977, 1.021] | 11/10 | 795/960 |
| m9 | precise | 192 | 98 | 96 | 79 | 23 | 0.511 | 0.011 | 9.59 | -13.893 … -13.713 | 0.181 | 0.999 [0.980, 1.018] | 9/6 | 795/960 |
| m6 | plain | 96 | 56 | 56 | 44 | 12 | 0.554 | 0.052 | 8.40 | -13.678 … -13.577 | 0.101 | 1.026 [0.989, 1.066] | 6/10 | 366/480 |
| m6 | precise | 96 | 54 | 53 | 41 | 10 | 0.515 | 0.039 | 8.40 | -13.700 … -13.566 | 0.134 | 1.033 [0.999, 1.072] | 4/8 | 366/480 |
| m3 | plain | 192 | 103 | 102 | 85 | 22 | 0.598 | 0.045 | 9.42 | -13.872 … -13.751 | 0.121 | 1.003 [0.939, 1.074] | 18/19 | 535/960 |
| m3 | precise | 192 | 100 | 97 | 81 | 20 | 0.585 | 0.015 | 9.42 | -13.890 … -13.751 | 0.139 | 1.013 [0.951, 1.083] | 14/19 | 535/960 |
| prec | plain | 192 | 103 | 103 | 85 | 24 | 0.529 | 0.045 | 9.14 | -13.868 … -13.734 | 0.134 | 1.001 [0.986, 1.016] | 7/7 | 832/960 |
| prec | precise | 192 | 96 | 94 | 74 | 23 | 0.492 | 0.001 | 9.14 | -13.891 … -13.719 | 0.172 | 1.001 [0.993, 1.009] | 1/4 | 832/960 |

Per-game spread (max - min over the copies) against UCF's, paired by game: games narrower / wider by > 0.01, mean difference [5-95% bootstrap over games]:
- m12 (plain): 11 narrower / 9 wider of 96; mean +0.013 [-0.027, +0.055]
- m12 (precise): 8 narrower / 10 wider of 96; mean +0.018 [-0.024, +0.060]
- m9 (plain): 14 narrower / 23 wider of 192; mean +0.020 [-0.004, +0.047]
- m9 (precise): 14 narrower / 21 wider of 192; mean +0.014 [-0.010, +0.040]
- m6 (plain): 12 narrower / 13 wider of 96; mean -0.018 [-0.058, +0.018]
- m6 (precise): 9 narrower / 14 wider of 96; mean -0.009 [-0.046, +0.023]
- m3 (plain): 34 narrower / 39 wider of 192; mean +0.074 [-0.021, +0.190]
- m3 (precise): 27 narrower / 43 wider of 192; mean +0.088 [-0.005, +0.204]
- prec (plain): 17 narrower / 16 wider of 192; mean +0.005 [-0.013, +0.025]
- prec (precise): 18 narrower / 13 wider of 192; mean -0.005 [-0.018, +0.007]

Decision counts (means over runs) and runs whose counts equal UCF's same copy:
- ucf: paced_down 2625, restarts 23.0, resets 4.6, checks 206; counts equal to UCF's: 960/960
- m12: paced_down 2236, restarts 23.2, resets 4.6, checks 211; counts equal to UCF's: 386/480
- m9: paced_down 2580, restarts 23.0, resets 4.7, checks 206; counts equal to UCF's: 735/960
- m6: paced_down 2190, restarts 23.1, resets 4.6, checks 211; counts equal to UCF's: 320/480
- m3: paced_down 2205, restarts 23.1, resets 4.7, checks 207; counts equal to UCF's: 493/960
- prec: paced_down 2625, restarts 23.0, resets 4.6, checks 206; counts equal to UCF's: 873/960

Precise against plain scoring (ucf, 960 runs): changed 374, by > 0.01 179, by > 0.1 71, largest 0.971; mean change -0.0020; runs at the floor plain 612, precise 610
