SEEN AFTERWARDS

1. Another noise of 1e-10 on all payoffs, all 400 games
  pull, second run: apart 140 of 400, pull quicker in 121: share 0.86 [0.80, 0.92]; median half / pull at 1e-4 1.09 [1.04, 1.14]: YES
  c = 23, second run: apart 154 of 400, c23 quicker in 146: share 0.95 [0.90, 0.98]; median half / c23 at 1e-4 1.14 [1.08, 1.19]: YES
  first run (rows: pull quicker, neither, slower) against second (same order): [[114, 6, 0], [7, 246, 4], [0, 8, 15]]
  pull: second over first run to 1e-6, over 2 times apart in 7 of 400
  c23: second over first run to 1e-6, over 2 times apart in 9 of 400
  half: second over first run to 1e-6, over 2 times apart in 6 of 400

2. By nodes, thirds of the 400: apart, pull quicker; median half / pull at 1e-6
  107 to 630 (132): 44, 34; 1.04 [0.95, 1.16]
  631 to 2052 (134): 41, 34; 1.10 [1.00, 1.33]
  2053 to 4993 (134): 58, 52; 1.41 [1.21, 1.76]

3. How slow the game is (the quicker one's passes to 1e-6): games, pull over 2 times quicker / slower
  0 to 100: 142, 25/17
  100 to 500: 130, 61/2
  500 to 2000: 66, 30/4
  2000 to 10002: 62, 4/0

4. The games in which the pull was over 2 times slower: pull, c23, half, restart
  signal:seed=1046864 (3511): 1353 1228 597 689 | second run 1996 1115 657
  leduc+depth:4+depth:6 (631): 54 28 25 38 | second run 54 28 25
  leduc:bets=2-2+drop:0.25:1044595+mistake:15:0.5:1047724 (4527): 39 21 19 25 | second run 39 21 19
  leduc:cap=1+skew:0.5:1042757 (3511): 6417 266 337 407 | second run 448 3942 306
  liars-dice:sides=2:dice=1-1:wild=1+noise:0.3:1040234 (125): 56 27 26 37 | second run 56 27 26
  liars-dice:sides=2:dice=1-1:wild=0+dup:1:0.5:1045451 (358): 60 30 26 44 | second run 63 31 24
  liars-dice:sides=2:dice=1-1:wild=0+dup:1:0.5:1040656 (423): 60 30 27 42 | second run 66 32 29
  liars-dice:sides=2:dice=1-1:wild=0+dup:1:0.5:1042186 (341): 69 32 28 43 | second run 66 32 35
  liars-dice:sides=2:dice=1-2:wild=0+depth:5+dup:2:0.25:1044678 (719): 69 33 34 53 | second run 66 33 35
  liars-dice:sides=2:dice=1-1:wild=0+drop:0.25:1040467 (119): 66 31 31 42 | second run 66 29 28
  liars-dice:sides=2:dice=1-1:wild=0+reveal:0.1 (251): 56 31 27 43 | second run 63 31 27
  liars-dice:sides=2:dice=1-2:wild=0+drop:0.5:1046488 (662): 106 37 38 63 | second run 81 39 48
  goofspiel:4+noise:0.3:1045658 (2966): 1901 200 388 370 | second run 7797 210 388
  goofspiel:4:info=winners+drop:0.5:1043761 (1308): 93 37 46 72 | second run 93 37 46
  goofspiel:4:payoff=points+noise:0.3:1048267 (2966): 116 4139 40 52 | second run 116 4139 40
  goofspiel:3:payoff=points+dup:2:0.25:1042451+noise:0.3:1044124 (1123): 4345 2944 1062 1062 | second run 4345 2804 1062
  signal:seed=1041281+skew:2:1044707 (541): 3942 4139 964 1012 | second run 1901 4790 1062
  leduc:ranks=4:cap=1+drop:0.25:1042415+noise:0.03:1046254 (4095): 1811 1062 796 1289 | second run 1170 1062 796
  leduc:rounds=1+drop:0.25:1043676+reveal:0.7 (603): 50 28 24 37 | second run 50 28 24
  liars-dice:sides=2:dice=1-1:wild=0+dup:1:0.25:1043306 (234): 60 29 28 43 | second run 72 32 36
  liars-dice:sides=2:dice=1-1:wild=0+reveal:0.3 (251): 56 31 26 40 | second run 56 31 26
  liars-dice:sides=3:dice=1-1:wild=0+drop:0.5:1047085 (1000): 66 32 32 49 | second run 66 31 32
  goofspiel:4+drop:0.5:1047264 (1334): 93 40 46 86 | second run 85 38 58

5. UC over c = 23 where either needs 500 passes (54): 0.63 [0.51, 0.82]

6. c = 23 against the restarts: 1e-03: 1.53 [1.50, 1.56] 42/0  1e-04: 1.46 [1.42, 1.53] 60/3  1e-06: 1.61 [1.53, 1.71] 128/9  1e-08: 1.65 [1.53, 1.77] 143/6
   half prediction over c = 23: 1e-03: 1.08 [1.05, 1.09] 4/1  1e-04: 1.14 [1.09, 1.19] 29/4  1e-06: 1.55 [1.41, 1.76] 148/9  1e-08: 1.64 [1.42, 1.94] 174/6
