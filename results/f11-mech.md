# Topic 11 follow-up 4: does the swapped pace make the opponent's best response jump?

Written by analysis/f11_mech.py from experiments/f11_mech.py's runs. UCF = `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; SWAPPED adds `/pacepun:8.85` (P3's deciding rule: free exact signals on LP games, free cheap ones elsewhere); NOPACE is UCF without the pace. Windows: `lab cycle --window 100 --nc plain`, the measure in Python on `lab export`'s sequence form (see the script's header). Copies: the game ('plain') and the game scaled by 1.0000000001 ('scaled').

## The swapped rule with this binary

Two recorded swapped runs (results/t11-halfb-free-8.85.csv) rerun with lab built from fd286a8, from af0b492 and with this round's binary (plain scoring; results/f11-mech-bisect.csv): `leduc:cap=1` (t11-signals-exact) on fd286a8: bit for bit True, NashConv at 5,000 1.292e-05 recorded, 1.292e-05 rerun; `leduc:cap=1` (t11-signals-exact) on af0b492: bit for bit True, NashConv at 5,000 1.292e-05 recorded, 1.292e-05 rerun; `leduc:cap=1` (t11-signals-exact) on f11: bit for bit True, NashConv at 5,000 1.292e-05 recorded, 1.292e-05 rerun; `signal:seed=19` (t11-signals-cheap) on fd286a8: bit for bit True, NashConv at 5,000 0.0153 recorded, 0.0153 rerun; `signal:seed=19` (t11-signals-cheap) on af0b492: bit for bit False, NashConv at 5,000 0.0153 recorded, 0.0003728 rerun; `signal:seed=19` (t11-signals-cheap) on f11: bit for bit False, NashConv at 5,000 0.0153 recorded, 0.0003728 rerun. So af0b492 changed some of the swapped rule's runs. That commit floors each infoset's product of pace factors at 1e-200 (and rebuilt the discount tables, which left every default rule bit-identical); the swapped rule's all-free infosets shrink with no cap, so the floor is the likely cause (not isolated).

P3's swapped rule rerun on half B with this binary (`lab run --jobs 1 --nc plain`, 5,000; results/f11-p3now.csv): free exact C=8.85: 67 games, score identical on 65, moved by more than 0.01 log10 on 2 (geometric mean now / recorded 0.414); free cheap C=8.85: 96 games, score identical on 80, moved by more than 0.01 log10 on 16 (geometric mean now / recorded 0.171).

| swapped rule | games | geo. mean vs UCF | 2x worse | 2x better | worst |
|---|---|---|---|---|---|
| recorded (237f203 binary) | 96 | 34 | 22 | 1 | 2.54e+13 |
| this binary | 96 | 6.67 | 17 | 1 | 5.81e+11 |

Games (log10 scores at 5,000; ratio = swapped minus UCF's recorded run; 'selected' = still 2x or more worse with this binary, the set measured):

| game | lp | UCF | deciding | deciding_now | log_ratio | log_ratio_now | selected |
|---|---|---|---|---|---|---|---|
| leduc:cap=1 | True | -14.78 | -4.89 | -4.89 | 9.89 | 9.89 | True |
| signal:seed=19 | False | -4.26 | -1.82 | -3.43 | 2.45 | 0.83 | True |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | True | -14.75 | -5.14 | -5.14 | 9.61 | 9.61 | True |
| signal:seed=18 | False | -15.0 | -2.51 | -15.0 | 12.49 | 0.0 | False |
| signal:seed=63 | False | -5.02 | -2.53 | -2.95 | 2.49 | 2.07 | True |
| signal:seed=12 | True | -15.0 | -1.6 | -15.0 | 13.4 | 0.0 | False |
| liars-dice:4+mistake:100:0.5:258 | False | -15.0 | -13.34 | -13.34 | 1.66 | 1.66 | True |
| signal:seed=65 | True | -15.0 | -2.76 | -15.0 | 12.24 | 0.0 | False |
| duel:seed=27 | False | -5.84 | -5.35 | -5.35 | 0.49 | 0.49 | True |
| duel:seed=65 | True | -12.2 | -10.33 | -10.33 | 1.87 | 1.87 | True |
| signal:seed=22 | False | -15.0 | -2.75 | -14.32 | 12.25 | 0.68 | True |
| leduc:ranks=4 | False | -14.77 | -2.34 | -3.0 | 12.43 | 11.76 | True |
| duel:seed=49 | False | -15.0 | -8.58 | -8.58 | 6.42 | 6.42 | True |
| signal:seed=34 | True | -8.78 | -4.86 | -4.86 | 3.92 | 3.92 | True |
| leduc:suits=3 | True | -13.92 | -13.61 | -13.61 | 0.32 | 0.32 | True |
| signal:seed=5 | False | -6.14 | -5.79 | -5.79 | 0.36 | 0.36 | True |
| signal:seed=890+skew:1:891 | False | -10.94 | -1.9 | -2.1 | 9.04 | 8.84 | True |
| leduc+reveal:0.1+dup:2:0.5:930 | False | -13.86 | -2.38 | -4.98 | 11.48 | 8.89 | True |
| goofspiel:4:order=random:info=bids:payoff=winloss | False | -15.0 | -3.59 | -14.77 | 11.41 | 0.23 | False |
| goofspiel:4:order=random:info=winners:payoff=points | False | -5.02 | -3.51 | -5.01 | 1.5 | 0.01 | False |
| goofspiel:5:order=fixed:info=winners:payoff=points | False | -13.71 | -9.86 | -9.86 | 3.85 | 3.85 | True |
| goofspiel:5:order=fixed:info=winners:payoff=winloss | False | -14.89 | -6.52 | -6.52 | 8.37 | 8.37 | True |

## Checks

The Python best response against `lab run`'s nash_conv_last (pdcfr+ at 1,000, `--diag` strategy): `leduc:cap=1` 0.0112711 vs 0.0112711 (relative gap 1.8e-14); `signal:seed=19` 0.0586011 vs 0.0586011 (relative gap 1.4e-15); `goofspiel:5:order=fixed:info=winners:payoff=points` 0.00736305 vs 0.00736305 (relative gap 7.5e-15).

Units: `lab cycle` counts iterations (solver steps); `lab run`'s budget also counts each restart check as an iteration, so lab run's 5,000 is fewer iterations (UCF: 4,545 to 4,974 on half B's LP games). Cycle's last iterate after I iterations equals lab run's at the budget where the solver had taken I steps (results/f11-mech-units.csv): `leduc:cap=1` I = 100 (budget 146): 0.0008829 vs 0.0008829, equal True; `leduc:cap=1` I = 1000 (budget 1122): 9.76e-05 vs 9.76e-05, equal True; `signal:seed=34` I = 100 (budget 148): 0.002239 vs 0.002239, equal True; `signal:seed=34` I = 1000 (budget 1110): 0.0003013 vs 0.0003013, equal True. Every window below is in iterations; the matched window's t* was searched in iterations too.

## Validity check V1: the measure along UCF's own run (plain copy)

Churn per 100 iterations in the window after T, with the played profile's NashConv over the range (window mean):

| game | T | played NC d9 | churn d9 | churn r1 | churn d0 |
|---|---|---|---|---|---|
| duel:seed=65 | 30 | 1.61e-03 | 1339 | 420 | 1339 |
| duel:seed=65 | 100 | 4.94e-04 | 1242 | 222 | 1253 |
| duel:seed=65 | 300 | 2.48e-04 | 1642 | 204 | 1651 |
| duel:seed=65 | 1000 | 2.44e-05 | 2016 | 291 | 2032 |
| duel:seed=65 | 3000 | 1.78e-09 | 26 | 184 | 1202 |
| duel:seed=65 | 5000 | 2.33e-14 | 0 | 2 | 1139 |
| leduc:cap=1 | 30 | 1.93e-03 | 2048 | 415 | 2048 |
| leduc:cap=1 | 100 | 7.36e-04 | 1682 | 136 | 1682 |
| leduc:cap=1 | 300 | 1.31e-04 | 2758 | 548 | 2758 |
| leduc:cap=1 | 1000 | 6.57e-05 | 3974 | 1072 | 3974 |
| leduc:cap=1 | 3000 | 2.06e-12 | 0 | 399 | 2697 |
| leduc:cap=1 | 5000 | 3.23e-18 | 0 | 2568 | 6859 |
| leduc:ranks=4 | 30 | 2.98e-03 | 10098 | 1092 | 10098 |
| leduc:ranks=4 | 100 | 1.86e-03 | 11286 | 3041 | 11286 |
| leduc:ranks=4 | 300 | 6.82e-04 | 11075 | 2983 | 11075 |
| leduc:ranks=4 | 1000 | 2.91e-06 | 5321 | 291 | 5768 |
| leduc:ranks=4 | 3000 | 5.85e-17 | 0 | 147 | 7776 |
| leduc:ranks=4 | 5000 | 4.42e-17 | 0 | 1868 | 10048 |
| signal:seed=19 | 30 | 3.00e-03 | 11274 | 4903 | 11280 |
| signal:seed=19 | 100 | 2.31e-03 | 12971 | 6232 | 12971 |
| signal:seed=19 | 300 | 2.90e-03 | 12063 | 5479 | 12073 |
| signal:seed=19 | 1000 | 1.23e-03 | 11118 | 4864 | 11118 |
| signal:seed=19 | 3000 | 5.50e-04 | 12829 | 5624 | 12829 |
| signal:seed=19 | 5000 | 5.45e-04 | 11724 | 5112 | 11724 |
| signal:seed=34 | 30 | 2.36e-03 | 7270 | 2432 | 7270 |
| signal:seed=34 | 100 | 1.53e-03 | 7351 | 2564 | 7351 |
| signal:seed=34 | 300 | 2.34e-04 | 4954 | 1218 | 4962 |
| signal:seed=34 | 1000 | 3.27e-04 | 9454 | 4091 | 9454 |
| signal:seed=34 | 3000 | 1.14e-04 | 11804 | 4659 | 11808 |
| signal:seed=34 | 5000 | 1.77e-12 | 0 | 4333 | 11956 |
| signal:seed=63 | 30 | 7.31e-03 | 20942 | 2241 | 20942 |
| signal:seed=63 | 100 | 3.03e-03 | 19829 | 2592 | 19829 |
| signal:seed=63 | 300 | 1.07e-03 | 19743 | 2855 | 19743 |
| signal:seed=63 | 1000 | 4.40e-04 | 18048 | 2701 | 18048 |
| signal:seed=63 | 3000 | 1.95e-04 | 22070 | 4890 | 22074 |
| signal:seed=63 | 5000 | 1.28e-04 | 20418 | 2432 | 20428 |

## Validity check V2: kicks (UCF, the infoset's regrets x 0.01 after iteration T; churn_per_100 is d9)

| game | T | which | kick | churn_per_100 | churn r1 | played_nc_mean | last_nc_TW |
|---|---|---|---|---|---|---|---|
| duel:seed=65 | 300 | flat | 144:0.01 | 2030 | 1123 | 8.67e-04 | 2.68e-04 |
| duel:seed=65 | 300 | none |  | 1642 | 204 | 2.48e-04 | 1.93e-04 |
| duel:seed=65 | 300 | sharp | 1:0.01 | 2055 | 1311 | 8.23e-03 | 6.10e-04 |
| duel:seed=65 | 5000 | flat | 144:0.01 | 1715 | 1162 | 6.55e-04 | 1.42e-04 |
| duel:seed=65 | 5000 | none |  | 0 | 2 | 2.33e-14 | 2.36e-14 |
| duel:seed=65 | 5000 | sharp | 1:0.01 | 2236 | 1527 | 1.01e-02 | 2.10e-03 |
| leduc:cap=1 | 300 | flat | 52:0.01 | 2758 | 548 | 1.31e-04 | 1.07e-04 |
| leduc:cap=1 | 300 | none |  | 2758 | 548 | 1.31e-04 | 1.07e-04 |
| leduc:cap=1 | 300 | sharp | 67:0.01 | 2758 | 548 | 1.31e-04 | 1.07e-04 |
| leduc:cap=1 | 5000 | flat | 52:0.01 | 0 | 2574 | 2.60e-18 | 2.49e-16 |
| leduc:cap=1 | 5000 | none |  | 0 | 2568 | 3.23e-18 | 7.33e-17 |
| leduc:cap=1 | 5000 | sharp | 67:0.01 | 0 | 2568 | 3.23e-18 | 7.33e-17 |
| signal:seed=34 | 300 | flat | 269:0.01 | 4954 | 1218 | 2.34e-04 | 5.42e-05 |
| signal:seed=34 | 300 | none |  | 4954 | 1218 | 2.34e-04 | 5.42e-05 |
| signal:seed=34 | 300 | sharp | 51:0.01 | 4954 | 1218 | 2.34e-04 | 5.42e-05 |
| signal:seed=34 | 5000 | flat | 269:0.01 | 0 | 4333 | 1.77e-12 | 1.16e-09 |
| signal:seed=34 | 5000 | none |  | 0 | 4333 | 1.77e-12 | 1.16e-09 |
| signal:seed=34 | 5000 | sharp | 51:0.01 | 0 | 4333 | 1.77e-12 | 1.16e-09 |

## Main: churn ratios over the 17 selected games

| copy | delta | comparison | games | geo. mean | used | >= 2x | <= 0.5x | both 0 | denominator 0 only | numerator 0 only |
|---|---|---|---|---|---|---|---|---|---|---|
| plain | d9 | matched: swapped (5,000) / UCF at matched NashConv | 17 | 0.497 | 17 | 1 | 5 | 6 | 0 | 0 |
| plain | d9 | same iteration: swapped / UCF, all games | 17 | 1.26 | 10 | 1 | 0 | 6 | 7 | 0 |
| plain | d9 | same iteration: swapped / UCF, where UCF's window churns | 4 | 1.8 | 4 | 1 | 0 | 0 | 0 | 0 |
| plain | d9 | same iteration: swapped / NOPACE | 17 | 0.9 | 12 | 0 | 0 | 6 | 5 | 0 |
| plain | d9 | NOPACE (5,000) / UCF at matched NashConv | 17 | 0.784 | 12 | 0 | 1 | 6 | 0 | 5 |
| plain | r1 | matched: swapped (5,000) / UCF at matched NashConv | 17 | 0.195 | 14 | 0 | 9 | 0 | 0 | 3 |
| plain | r1 | same iteration: swapped / UCF, all games | 17 | 0.224 | 14 | 2 | 7 | 0 | 0 | 3 |
| plain | r1 | same iteration: swapped / UCF, where UCF's window churns | 17 | 0.224 | 14 | 2 | 7 | 0 | 0 | 3 |
| plain | r1 | same iteration: swapped / NOPACE | 17 | 0.535 | 17 | 1 | 3 | 3 | 0 | 0 |
| plain | r1 | NOPACE (5,000) / UCF at matched NashConv | 17 | 0.416 | 14 | 2 | 6 | 0 | 0 | 3 |
| plain | d0 | matched: swapped (5,000) / UCF at matched NashConv | 17 | 0.627 | 17 | 0 | 4 | 0 | 0 | 0 |
| plain | d0 | same iteration: swapped / UCF, all games | 17 | 0.587 | 17 | 0 | 5 | 0 | 0 | 0 |
| plain | d0 | same iteration: swapped / NOPACE | 17 | 0.765 | 17 | 1 | 4 | 0 | 0 | 0 |
| plain | d0 | NOPACE (5,000) / UCF at matched NashConv | 17 | 0.82 | 17 | 0 | 2 | 0 | 0 | 0 |
| scaled | d9 | matched: swapped (5,000) / UCF at matched NashConv | 17 | 0.716 | 14 | 0 | 3 | 7 | 0 | 3 |
| scaled | d9 | same iteration: swapped / UCF, all games | 17 | 0.829 | 12 | 0 | 2 | 9 | 4 | 1 |
| scaled | d9 | same iteration: swapped / UCF, where UCF's window churns | 4 | 0.472 | 3 | 0 | 2 | 0 | 0 | 1 |
| scaled | d9 | same iteration: swapped / NOPACE | 17 | 0.93 | 15 | 0 | 1 | 10 | 2 | 0 |
| scaled | d9 | NOPACE (5,000) / UCF at matched NashConv | 17 | 0.862 | 12 | 0 | 1 | 7 | 0 | 5 |
| scaled | r1 | matched: swapped (5,000) / UCF at matched NashConv | 17 | 0.215 | 11 | 0 | 6 | 0 | 0 | 6 |
| scaled | r1 | same iteration: swapped / UCF, all games | 17 | 0.371 | 11 | 0 | 4 | 0 | 0 | 6 |
| scaled | r1 | same iteration: swapped / UCF, where UCF's window churns | 17 | 0.371 | 11 | 0 | 4 | 0 | 0 | 6 |
| scaled | r1 | same iteration: swapped / NOPACE | 17 | 0.919 | 12 | 2 | 3 | 2 | 1 | 4 |
| scaled | r1 | NOPACE (5,000) / UCF at matched NashConv | 17 | 0.375 | 14 | 2 | 6 | 0 | 0 | 3 |
| scaled | d0 | matched: swapped (5,000) / UCF at matched NashConv | 17 | 0.635 | 17 | 1 | 6 | 0 | 0 | 0 |
| scaled | d0 | same iteration: swapped / UCF, all games | 17 | 0.566 | 17 | 2 | 9 | 0 | 0 | 0 |
| scaled | d0 | same iteration: swapped / NOPACE | 17 | 0.825 | 17 | 1 | 5 | 0 | 0 | 0 |
| scaled | d0 | NOPACE (5,000) / UCF at matched NashConv | 17 | 0.77 | 17 | 2 | 4 | 0 | 0 | 0 |

### Per game, plain copy (churn columns d9, r1 columns the r1 reading)

| game | T matched | played NC swapped | played NC UCF matched | played NC UCF 5000 | played NC NOPACE | churn swapped | churn UCF matched | churn UCF 5000 | churn NOPACE | r1 swapped | r1 UCF matched | r1 UCF 5000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leduc:cap=1 | 2512 | 3.78e-06 | 1.97e-06 | 3.23e-18 | 2.71e-06 | 1668 | 4584 | 0 | 2738 | 8 | 1645 | 2568 |
| signal:seed=19 | 126 | 6.18e-04 | 2.40e-03 | 5.45e-04 | 6.10e-04 | 10006 | 12888 | 11724 | 11271 | 3064 | 6936 | 5112 |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | 3631 | 1.20e-07 | 1.43e-08 | 1.43e-18 | 1.20e-07 | 107 | 649 | 0 | 107 | 0 | 351 | 174 |
| signal:seed=63 | 5000 | 3.93e-05 | 1.28e-04 | 1.28e-04 | 2.38e-05 | 10256 | 20418 | 20418 | 18637 | 765 | 2432 | 2432 |
| liars-dice:4+mistake:100:0.5:258 | 3311 | -2.43e-17 | -9.95e-19 | -6.25e-21 | -1.10e-17 | 0 | 0 | 0 | 0 | 115 | 133 | 306 |
| duel:seed=27 | 3020 | 2.20e-05 | 1.61e-05 | 1.53e-05 | 5.75e-06 | 12299 | 19966 | 22796 | 12146 | 259 | 1034 | 2057 |
| duel:seed=65 | 4786 | 8.56e-12 | 1.41e-14 | 2.33e-14 | 8.56e-12 | 0 | 0 | 0 | 0 | 0 | 388 | 2 |
| signal:seed=22 | 2188 | 2.65e-17 | -2.33e-18 | 1.67e-18 | 3.44e-18 | 0 | 0 | 0 | 0 | 242 | 770 | 3829 |
| leduc:ranks=4 | 209 | 9.68e-04 | 8.22e-04 | 4.42e-17 | 7.85e-15 | 9554 | 9832 | 0 | 0 | 1564 | 2825 | 1868 |
| duel:seed=49 | 398 | 5.11e-10 | 4.64e-11 | 1.46e-17 | 5.11e-10 | 0 | 0 | 0 | 0 | 0 | 390 | 15806 |
| signal:seed=34 | 955 | 1.67e-04 | 2.39e-04 | 1.77e-12 | 1.25e-04 | 9922 | 9492 | 0 | 10625 | 5292 | 3793 | 4333 |
| leduc:suits=3 | 4169 | -2.35e-16 | 1.25e-16 | 7.29e-18 | 1.98e-14 | 0 | 0 | 0 | 0 | 192 | 107 | 122 |
| signal:seed=5 | 4786 | 1.50e-05 | 5.15e-08 | 5.86e-10 | 9.37e-12 | 12620 | 5021 | 281 | 0 | 4578 | 2983 | 2795 |
| signal:seed=890+skew:1:891 | 759 | 6.89e-05 | 7.24e-05 | 3.96e-14 | 9.84e-10 | 3908 | 16422 | 0 | 0 | 199 | 766 | 97 |
| leduc+reveal:0.1+dup:2:0.5:930 | 2291 | 1.48e-07 | 1.36e-08 | 1.06e-16 | 4.52e-17 | 704 | 1566 | 0 | 0 | 4 | 935 | 152 |
| goofspiel:5:order=fixed:info=winners:payoff=points | 2754 | 7.82e-13 | 2.46e-13 | -5.90e-17 | 1.20e-11 | 0 | 0 | 0 | 0 | 164 | 455 | 58 |
| goofspiel:5:order=fixed:info=winners:payoff=winloss | 363 | 9.68e-07 | 3.65e-07 | 3.26e-18 | 1.68e-17 | 10 | 5863 | 0 | 0 | 10 | 3590 | 9254 |

### Per game, scaled copy (churn columns d9, r1 columns the r1 reading)

| game | T matched | played NC swapped | played NC UCF matched | played NC UCF 5000 | played NC NOPACE | churn swapped | churn UCF matched | churn UCF 5000 | churn NOPACE | r1 swapped | r1 UCF matched | r1 UCF 5000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| leduc:cap=1 | 2884 | 6.83e-06 | 1.94e-07 | -7.14e-19 | 4.44e-06 | 1358 | 2569 | 0 | 2044 | 0 | 619 | 2740 |
| signal:seed=19 | 5000 | 1.84e-04 | 5.02e-04 | 5.02e-04 | 5.73e-04 | 10515 | 11895 | 11895 | 11946 | 4949 | 6051 | 6051 |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | 1514 | 3.15e-07 | 1.43e-07 | 1.79e-18 | 3.15e-07 | 0 | 1143 | 0 | 0 | 0 | 270 | 202 |
| signal:seed=63 | 5000 | 2.02e-05 | 1.65e-04 | 1.65e-04 | 3.37e-07 | 6526 | 23098 | 23098 | 16074 | 0 | 3688 | 3688 |
| liars-dice:4+mistake:100:0.5:258 | 3311 | 4.90e-09 | -3.98e-16 | 3.61e-20 | 4.51e-20 | 0 | 0 | 0 | 0 | 0 | 161 | 389 |
| duel:seed=27 | 5000 | 3.78e-06 | 8.66e-06 | 8.66e-06 | 4.45e-06 | 9826 | 23289 | 23289 | 7345 | 303 | 1360 | 1360 |
| duel:seed=65 | 3802 | 8.30e-12 | 3.12e-12 | 6.36e-14 | 8.30e-12 | 0 | 0 | 0 | 0 | 10 | 160 | 18 |
| signal:seed=22 | 2089 | -1.02e-17 | -5.23e-18 | 7.35e-20 | 3.27e-20 | 0 | 0 | 0 | 0 | 58 | 839 | 3493 |
| leduc:ranks=4 | 166 | 1.05e-03 | 1.43e-03 | 2.35e-17 | 1.71e-10 | 9441 | 11832 | 0 | 0 | 1798 | 2882 | 2166 |
| duel:seed=49 | 417 | 5.78e-10 | 5.50e-12 | 1.26e-17 | 5.78e-10 | 0 | 0 | 0 | 0 | 0 | 228 | 18776 |
| signal:seed=34 | 1000 | 1.36e-04 | 9.45e-05 | 6.53e-17 | 1.17e-04 | 10737 | 10585 | 0 | 10175 | 4727 | 4437 | 4622 |
| leduc:suits=3 | 4786 | 9.63e-17 | -2.46e-17 | 2.97e-17 | 4.26e-16 | 0 | 0 | 0 | 0 | 182 | 286 | 192 |
| signal:seed=5 | 5000 | 4.02e-19 | 2.28e-09 | 2.28e-09 | 6.32e-12 | 0 | 917 | 917 | 0 | 2559 | 3113 | 3113 |
| signal:seed=890+skew:1:891 | 1585 | 1.48e-05 | 6.56e-06 | 2.10e-13 | 6.65e-10 | 3627 | 17635 | 0 | 0 | 2 | 1701 | 6 |
| leduc+reveal:0.1+dup:2:0.5:930 | 2630 | -1.92e-13 | 5.03e-14 | 7.68e-18 | -3.10e-16 | 0 | 0 | 0 | 0 | 42 | 130 | 1675 |
| goofspiel:5:order=fixed:info=winners:payoff=points | 2754 | 6.24e-13 | 4.38e-14 | 4.34e-16 | 3.43e-12 | 0 | 0 | 0 | 0 | 153 | 351 | 78 |
| goofspiel:5:order=fixed:info=winners:payoff=winloss | 316 | 4.34e-06 | 8.90e-07 | -5.59e-19 | -9.47e-18 | 0 | 8734 | 0 | 0 | 0 | 6731 | 9773 |

### How often each pace shrank (5,000 iterations, lab cycle's count; neither rule lifts here; results/f11-mech-pace.csv)

The swapped pace shrinks nothing on 2 games (`duel:seed=49`, `duel:seed=65`). Its main window equals NOPACE's (window NashConv, churn and the printed NashConv after it, both copies) on 3 games: `duel:seed=49`, `duel:seed=65`, `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`. It shrinks more often than UCF's on 10 games in both copies and less often on 6 in both; geometric mean swapped / UCF 0.988 (0 counted as 1).

| game | copy | UCF shrinks | swapped shrinks | swapped / UCF |
|---|---|---|---|---|
| duel:seed=27 | plain | 20024.0 | 5937.0 | 0.296 |
| duel:seed=27 | scaled | 19293.0 | 5178.0 | 0.268 |
| duel:seed=49 | plain | 44950.0 | 0.0 | 0 |
| duel:seed=49 | scaled | 46778.0 | 0.0 | 0 |
| duel:seed=65 | plain | 10767.0 | 0.0 | 0 |
| duel:seed=65 | scaled | 8497.0 | 0.0 | 0 |
| goofspiel:5:order=fixed:info=winners:payoff=points | plain | 19864.0 | 69538.0 | 3.5 |
| goofspiel:5:order=fixed:info=winners:payoff=points | scaled | 21736.0 | 56671.0 | 2.61 |
| goofspiel:5:order=fixed:info=winners:payoff=winloss | plain | 2042.0 | 7843.0 | 3.84 |
| goofspiel:5:order=fixed:info=winners:payoff=winloss | scaled | 2071.0 | 9101.0 | 4.39 |
| leduc+reveal:0.1+dup:2:0.5:930 | plain | 12899.0 | 171015.0 | 13.3 |
| leduc+reveal:0.1+dup:2:0.5:930 | scaled | 13530.0 | 334257.0 | 24.7 |
| leduc:cap=1 | plain | 3356.0 | 3289.0 | 0.98 |
| leduc:cap=1 | scaled | 3519.0 | 2488.0 | 0.707 |
| leduc:ranks=4 | plain | 7215.0 | 47670.0 | 6.61 |
| leduc:ranks=4 | scaled | 7225.0 | 56833.0 | 7.87 |
| leduc:suits=3 | plain | 3755.0 | 9459.0 | 2.52 |
| leduc:suits=3 | scaled | 3724.0 | 9312.0 | 2.5 |
| liars-dice:4+mistake:100:0.5:258 | plain | 6822.0 | 30766.0 | 4.51 |
| liars-dice:4+mistake:100:0.5:258 | scaled | 13846.0 | 10695.0 | 0.772 |
| signal:seed=19 | plain | 2601.0 | 105105.0 | 40.4 |
| signal:seed=19 | scaled | 2440.0 | 94629.0 | 38.8 |
| signal:seed=22 | plain | 3692.0 | 41947.0 | 11.4 |
| signal:seed=22 | scaled | 4069.0 | 46569.0 | 11.4 |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | plain | 3055.0 | 970.0 | 0.318 |
| signal:seed=280+mistake:30:0.5:335+noise:0.03:555 | scaled | 2840.0 | 961.0 | 0.338 |
| signal:seed=34 | plain | 891.0 | 448.0 | 0.503 |
| signal:seed=34 | scaled | 865.0 | 685.0 | 0.792 |
| signal:seed=5 | plain | 4911.0 | 13721.0 | 2.79 |
| signal:seed=5 | scaled | 4627.0 | 35988.0 | 7.78 |
| signal:seed=63 | plain | 1496.0 | 69280.0 | 46.3 |
| signal:seed=63 | scaled | 1887.0 | 82335.0 | 43.6 |
| signal:seed=890+skew:1:891 | plain | 14095.0 | 125990.0 | 8.94 |
| signal:seed=890+skew:1:891 | scaled | 13383.0 | 155762.0 | 11.6 |

### The matched windows

t* reached in 29 of 34 game copies; where not reached, UCF's last iterate stays above the swapped rule's at 5,000 and its window at 5,000 stands in (results/f11-mech-match.csv): `duel:seed=27` scaled, `signal:seed=19` scaled, `signal:seed=5` scaled, `signal:seed=63` plain, `signal:seed=63` scaled.

## Per-game gaps of the matched ratio

- plain, d9: geometric mean 0.497 over 17 games (0 with UCF's matched window at 0 and the swapped rule's not, left out; 0 the reverse, left out); largest with the swapped rule churning more: 2.51 `signal:seed=5`; 1.05 `signal:seed=34`; largest with it churning less: 0.00172 `goofspiel:5:order=fixed:info=winners:payoff=winloss`; 0.165 `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`; 0.238 `signal:seed=890+skew:1:891`; 0.364 `leduc:cap=1`; without the 3 that carry most of it: 0.849.
- plain, r1: geometric mean 0.195 over 14 games (0 with UCF's matched window at 0 and the swapped rule's not, left out; 3 the reverse, left out); largest with the swapped rule churning more: 1.79 `leduc:suits=3`; 1.53 `signal:seed=5`; 1.4 `signal:seed=34`; largest with it churning less: 0.00281 `goofspiel:5:order=fixed:info=winners:payoff=winloss`; 0.00432 `leduc+reveal:0.1+dup:2:0.5:930`; 0.00491 `leduc:cap=1`; 0.25 `duel:seed=27`; without the 3 that carry most of it: 0.565.
- scaled, d9: geometric mean 0.716 over 14 games (0 with UCF's matched window at 0 and the swapped rule's not, left out; 3 the reverse, left out); largest with the swapped rule churning more: 1.01 `signal:seed=34`; largest with it churning less: 0.206 `signal:seed=890+skew:1:891`; 0.283 `signal:seed=63`; 0.422 `duel:seed=27`; 0.529 `leduc:cap=1`; without the 3 that carry most of it: 0.915.
- scaled, r1: geometric mean 0.215 over 11 games (0 with UCF's matched window at 0 and the swapped rule's not, left out; 6 the reverse, left out); largest with the swapped rule churning more: 1.07 `signal:seed=34`; largest with it churning less: 0.00119 `signal:seed=890+skew:1:891`; 0.0633 `duel:seed=65`; 0.0686 `signal:seed=22`; 0.223 `duel:seed=27`; without the 3 that carry most of it: 0.555.

## Verdict

Matched reading, d9, geometric mean of swapped / UCF churn: plain 0.497, scaled 0.716. By the amended rule: **refuted (no difference)**. The other readings, matched: plain r1 0.195; plain d0 0.627; scaled r1 0.215; scaled d0 0.635.
