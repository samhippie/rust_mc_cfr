```
All of this was looked at after the test had been read. Error 1e-6, better of last and average.

Simpler calls: long ones called, short ones called short
  trees  as planned                  0.88 0.84
  trees  without the rotation term   0.87 0.84
  trees  size x width > error        0.91 0.81
  trees  width > 0                   0.96 0.72
  tables as planned                  0.83 0.95
  tables without the rotation term   0.76 0.95
  tables size x width > error        0.96 0.79
  tables width > 0                   0.96 0.63

The hump: by size x width / error, share of long ones, median of passes over the easy game's [band by order statistics, cases taken as independent], number
  trees  0 to 1e-09 half 0.02  1 [1, 1]  536
  trees  0 to 1e-09 pull 0.02  1 [1, 1]  536
  trees  0 to 1e-09 uc   0.02  1 [1, 1]  536
  trees  1e-09 to 1 half 0.14  1.04 [1, 1.33]  73
  trees  1e-09 to 1 pull 0.14  1 [1, 1.13]  73
  trees  1e-09 to 1 uc   0.14  1.06 [1, 1.15]  73
  trees  1 to 3 half 0.47  2.25 [1.17, 51.3]  47
  trees  1 to 3 pull 0.51  4.44 [1.17, 109]  47
  trees  1 to 3 uc   0.53  4.73 [1, 14.8]  47
  trees  3 to 10 half 0.67  71.9 [16.5, 217]  55
  trees  3 to 10 pull 0.75  190 [30.2, 303]  55
  trees  3 to 10 uc   0.56  10.4 [2, 25.5]  55
  trees  10 to 100 half 0.73  119 [33, 233]  101
  trees  10 to 100 pull 0.74  155 [59.2, 303]  101
  trees  10 to 100 uc   0.63  17.1 [7.05, 29.6]  101
  trees  100 to 1000 half 0.65  42.7 [8.28, 107]  94
  trees  100 to 1000 pull 0.66  49.4 [7.25, 172]  94
  trees  100 to 1000 uc   0.49  7.78 [4.6, 13.9]  94
  trees  1000 to 1e+09 half 0.54  24.5 [7.9, 63.9]  54
  trees  1000 to 1e+09 pull 0.54  27.7 [9.29, 68.8]  54
  trees  1000 to 1e+09 uc   0.43  7.92 [4.11, 10.6]  54
  tables 0 to 1e-09 half 0.05  1 [1, 1]  360
  tables 0 to 1e-09 pull 0.04  1 [1, 1]  360
  tables 0 to 1e-09 uc   0.02  1 [1, 1]  360
  tables 1e-09 to 1 half 0.00  1 [1, 1]  85
  tables 1e-09 to 1 pull 0.00  1 [1, 1]  85
  tables 1e-09 to 1 uc   0.00  1 [1, 1]  85
  tables 1 to 3 half 0.82  133 [60.9, 181]  22
  tables 1 to 3 pull 0.82  354 [206, 472]  22
  tables 1 to 3 uc   0.77  44 [13.3, 136]  22
  tables 3 to 10 half 0.91  151 [90, 165]  58
  tables 3 to 10 pull 0.91  385 [216, 536]  58
  tables 3 to 10 uc   0.90  82.9 [46.8, 125]  58
  tables 10 to 100 half 0.99  58.8 [39.3, 89]  80
  tables 10 to 100 pull 1.00  183 [118, 226]  80
  tables 10 to 100 uc   0.95  25.8 [19, 44.3]  80
  tables 100 to 1000 half 0.86  18.8 [11.4, 27.6]  80
  tables 100 to 1000 pull 0.91  24.7 [18.1, 68.7]  80
  tables 100 to 1000 uc   0.70  5.51 [3.99, 11]  80
  tables 1000 to 1e+09 half 0.52  3.21 [2.52, 4.65]  155
  tables 1000 to 1e+09 pull 0.46  3.12 [2, 4.16]  155
  tables 1000 to 1e+09 uc   0.25  1.75 [1.52, 2.03]  155

Long without a width, trees: game, kind, free directions, cases, first (size, rule, easy passes, passes)
  duel:seed=1056993 noise [0, 0] 1 (0.01, 'uc', 89, 279)
  duel:seed=1056886 noise [0, 0] 9 (0.0001, 'half', 1, 3407)
  duel:seed=1056886 deal [0, 0] 3 (0.01, 'half', 1, 5029)
  goofspiel:3+reveal:0.1 noise [4, 20] 5 (0.001, 'half', 4, 3407)
  goofspiel:3+reveal:0.5+drop:0.25:1056056 noise [5, 7] 9 (1e-05, 'half', 2, 7797)
  signal:seed=1057808 price [19, 19] 1 (1e-05, 'uc', 16, 135)
  leduc:cap=1+skew:1:1056806+depth:3 price [0, 3] 2 (0.01, 'half', 3, 145)

Missed on trees: 87: {'right end': 27, 'size x width below the error': 30, 'no width': 30}
False alarms on trees: 356, median of passes over the easy game's 1.14 {'deal': 26, 'noise': 124, 'price': 67, 'rare': 139}
By family: long, cases, long ones called, short ones called short
  signal       233 576 0.88 0.75
  duel          13 576 0.00 0.98
  leduc        108 576 0.85 0.83
  liars-dice   261 576 0.99 0.61
  goofspiel     88 576 0.68 0.88
Runs on trees that never came within 10,000 passes: {'half': 62, 'pull': 73, 'uc': 29} of 960 each
```
