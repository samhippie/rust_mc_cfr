# Topic 14 follow-up 5: a dip detector from the size of the increment

Written by `analysis/f14_dips.py` from E19's cycle records (UNDO's rows). A series is called a dip if its autocorrelation has a local peak above 0.3 at some lag in 10..min(40, N - 10), N the window's passes (100 on bets, d24 and d51; 50 on r9m, where lag 40 rests on 10 pairs). Primary series: the running k the pace reads; alternate: |r|, the L1 size of the pass's regrets. Prediction: 10 or more of 12 dips detected, at most 1 of 8 near-LO crawls flagged; against: 4 or more near-LO crawls flagged.

## Detected or flagged, by label

| Series | Dips detected (of 12) | Near-LO flagged (of 8) | Floor crawls flagged (of 31) | Verdict |
|---|---|---|---|---|
| k (primary) | 1 | 1 | 1 | neither (fails the prediction, short of the against line) |
| |r| (alternate) | 4 | 5 | 31 | refuted (against) |
| k, detrended | 1 | 1 | 4 | neither (fails the prediction, short of the against line) |
| |r|, detrended | 4 | 5 | 31 | refuted (against) |

## Per record

| Record | Label | Passes | Infosets | k: detected | |r|: detected | k: peak lags | |r|: peak lags |
|---|---|---|---|---|---|---|---|
| bets-1500 | dips | 100 | 1 | 0 | 1 | - | 26 |
| bets-10000 | dips | 100 | 3 | 1 | 1 | 10 | 21 |
| d24-3000 | dips | 100 | 1 | 0 | 0 | - | - |
| d51-3000 | near-LO | 100 | 6 | 1 | 3 | 38 | 13, 40, 40 |
| d51-6000 | near-LO | 100 | 2 | 0 | 2 | - | 23, 23 |
| d51-16000 | unlabelled | 100 | 1 | 0 | 0 | - | - |
| r9m-1000 | floor | 50 | 16 | 0 | 16 | - | 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10 |
| r9m-4000 | floor | 50 | 15 | 1 | 15 | 12 | 10, 10, 10, 10, 10, 12, 10, 10, 10, 10, 10, 12, 10, 10, 10 |
| r9m-7000 | dips | 50 | 7 | 0 | 2 | - | 10, 10 |

## Per infoset

| Record | Infoset | Label | k: dip, lag, peak, largest acf in range | |r|: dip, lag, peak, largest | k detrended: dip | |r| detrended: dip |
|---|---|---|---|---|---|---|
| bets-1500 | 285 | dips | no, , , 0.17 | yes, 26, 0.44, 0.44 | no | yes |
| bets-10000 | 82 | dips | no, , , 0.21 | yes, 21, 0.34, 0.34 | no | yes |
| bets-10000 | 154 | dips | yes, 10, 0.54, 0.54 | no, , , 0.21 | yes | no |
| bets-10000 | 254 | dips | no, , , 0.32 | no, , , 0.06 | no | no |
| d24-3000 | 3 | dips | no, , , 0.24 | no, , , 0.23 | no | no |
| d51-3000 | 363 | near-LO | no, , , 0.27 | no, , , 0.22 | no | no |
| d51-3000 | 412 | near-LO | no, , , 0.14 | no, , , 0.27 | no | no |
| d51-3000 | 414 | near-LO | no, , , 0.05 | no, , , 0.29 | no | no |
| d51-3000 | 416 | near-LO | no, , , 0.38 | yes, 13, 0.36, 0.36 | no | yes |
| d51-3000 | 450 | near-LO | yes, 38, 0.32, 0.32 | yes, 40, 0.41, 0.41 | yes | yes |
| d51-3000 | 452 | near-LO | no, , , 0.10 | yes, 40, 0.36, 0.36 | no | yes |
| d51-6000 | 450 | near-LO | no, , , 0.24 | yes, 23, 0.34, 0.34 | no | yes |
| d51-6000 | 452 | near-LO | no, , , 0.23 | yes, 23, 0.39, 0.39 | no | yes |
| d51-16000 | 565 | unlabelled | no, , , 0.07 | no, , , 0.21 | no | no |
| r9m-1000 | 99 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-1000 | 134 | floor | no, , , 0.39 | yes, 10, 0.77, 0.77 | no | yes |
| r9m-1000 | 307 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-1000 | 613 | floor | no, , , 0.32 | yes, 10, 0.75, 0.75 | no | yes |
| r9m-1000 | 975 | floor | no, , , 0.24 | yes, 10, 0.44, 0.44 | no | yes |
| r9m-1000 | 1031 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-1000 | 1151 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-1000 | 1154 | floor | no, , , 0.04 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-1000 | 1160 | floor | no, , , 0.35 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-1000 | 1169 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-1000 | 1448 | floor | no, , , 0.23 | yes, 10, 0.78, 0.78 | no | yes |
| r9m-1000 | 1592 | floor | no, , , 0.39 | yes, 10, 0.79, 0.79 | yes | yes |
| r9m-1000 | 1730 | floor | no, , , 0.37 | yes, 10, 0.79, 0.79 | yes | yes |
| r9m-1000 | 1868 | floor | no, , , 0.37 | yes, 10, 0.79, 0.79 | yes | yes |
| r9m-1000 | 2135 | floor | no, , , 0.05 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-1000 | 2408 | floor | no, , , 0.24 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 99 | floor | no, , , 0.05 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 307 | floor | no, , , -0.02 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 331 | floor | no, , , 0.34 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 475 | floor | no, , , 0.34 | yes, 10, 0.77, 0.77 | no | yes |
| r9m-4000 | 592 | floor | no, , , 0.25 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 626 | floor | yes, 12, 0.35, 0.35 | yes, 12, 0.74, 0.74 | yes | yes |
| r9m-4000 | 1151 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-4000 | 1154 | floor | no, , , 0.36 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 1160 | floor | no, , , 0.34 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 1169 | floor | no, , , 0.24 | yes, 10, 0.79, 0.79 | no | yes |
| r9m-4000 | 1862 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-4000 | 2003 | floor | no, , , 0.18 | yes, 12, 0.75, 0.75 | no | yes |
| r9m-4000 | 2144 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-4000 | 2408 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-4000 | 2426 | floor | no, , , 0.24 | yes, 10, 0.80, 0.80 | no | yes |
| r9m-7000 | 44 | dips | no, , , -0.01 | yes, 10, 0.52, 0.52 | no | yes |
| r9m-7000 | 155 | dips | no, , , -0.01 | yes, 10, 0.39, 0.39 | no | no |
| r9m-7000 | 762 | dips | no, , , 0.25 | no, , , 0.14 | no | no |
| r9m-7000 | 900 | dips | no, , , 0.25 | no, , , 0.14 | no | no |
| r9m-7000 | 1033 | dips | no, , , 0.07 | no, , , 0.05 | no | no |
| r9m-7000 | 1165 | dips | no, , , 0.22 | no, , , 0.40 | no | yes |
| r9m-7000 | 1171 | dips | no, , , 0.06 | no, , , 0.27 | no | no |
