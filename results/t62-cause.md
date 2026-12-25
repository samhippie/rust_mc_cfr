# Topic 62: the look at the cause (no line)

Written by `t62_verdict.py cause`. P1's cell, tables, 0.3 bluffs a pass, ten seeds. *third:* a third of the rate. *common:* all places share Adam's second moment. *fromexact:* begun with exact play.

| Player | Game | Bluffs a pass | Pull | Seeds | Rare copy: error | Least and most of a seed | Common copy: error | Mean call | Low readings | Seeds with one | Bluffs seen a pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| table | same | 0.3 | 0.045 | 10 | **0.205** | 0.0874, 0.286 | 0.0048 | 0.40 | 61% | 9 | 0.560 |
| table | same | 0.3 | 0.1 | 10 | **0.0992** | 0.0364, 0.275 | 0.0013 | 0.66 | 12% | 2 | 0.293 |
| table | same third | 0.3 | 0.045 | 10 | **0.0107** | 0.0079, 0.0134 | 0.0007 | 0.97 | 0% | 0 | 0.480 |
| table | same third | 0.3 | 0.1 | 10 | **0.0125** | 0.0098, 0.0169 | 0.0011 | 0.97 | 0% | 0 | 0.593 |
| table | same common | 0.3 | 0.045 | 10 | **0.146** | 0.144, 0.149 | 0.0098 | 0.56 | 0% | 0 | 1.325 |
| table | same common | 0.3 | 0.1 | 10 | **0.124** | 0.119, 0.129 | 0.0021 | 0.62 | 0% | 0 | 1.416 |
| table | same fromexact | 0.3 | 0.045 | 10 | **0.0481** | 0.0089, 0.180 | 0.0052 | 0.83 | 5% | 1 | 0.279 |
| table | same fromexact | 0.3 | 0.1 | 10 | **0.0424** | 0.0047, 0.144 | 0.0013 | 0.83 | 4% | 1 | 0.308 |
| table | same common fromexact | 0.3 | 0.045 | 10 | **0.0002** | 0.0000, 0.0004 | 0.0095 | 0.87 | 0% | 0 | 0.298 |
| table | same common fromexact | 0.3 | 0.1 | 10 | **0.0003** | 0.0001, 0.0007 | 0.0019 | 0.87 | 0% | 0 | 0.299 |

## Call in the rare copy by pass, mean over seeds (right: 0.875)

| Learner | Pull | 20 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| as it is | 0.045 | 0.62 | 0.94 | 0.97 | 0.96 | 0.88 | 0.71 | 0.41 | 0.32 | 0.35 | 0.42 | 0.47 |
| third | 0.045 | 0.54 | 0.75 | 0.90 | 0.94 | 0.96 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| common | 0.045 | 0.50 | 0.50 | 0.52 | 0.52 | 0.53 | 0.54 | 0.55 | 0.56 | 0.56 | 0.57 | 0.57 |
| fromexact | 0.045 | 0.86 | 0.77 | 0.71 | 0.81 | 0.87 | 0.89 | 0.87 | 0.85 | 0.82 | 0.79 | 0.77 |
| common fromexact | 0.045 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 |
| as it is | 0.1 | 0.62 | 0.92 | 0.96 | 0.96 | 0.92 | 0.86 | 0.73 | 0.65 | 0.62 | 0.61 | 0.61 |
| third | 0.1 | 0.53 | 0.74 | 0.89 | 0.94 | 0.96 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| common | 0.1 | 0.50 | 0.51 | 0.53 | 0.55 | 0.57 | 0.59 | 0.60 | 0.62 | 0.63 | 0.64 | 0.64 |
| fromexact | 0.1 | 0.86 | 0.82 | 0.82 | 0.82 | 0.87 | 0.91 | 0.88 | 0.84 | 0.82 | 0.79 | 0.78 |
| common fromexact | 0.1 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 | 0.87 |

## How far one pass moves the log-odds of the call, mean size, passes 501 to 1,000

| Learner | Pull | Common copy | Rare copy | Rare over common |
|---|---|---|---|---|
| as it is | 0.045 | 0.0442 | 0.0112 | 0.254 |
| as it is | 0.1 | 0.0213 | 0.0113 | 0.531 |
| third | 0.045 | 0.0062 | 0.0026 | 0.425 |
| third | 0.1 | 0.0046 | 0.0026 | 0.569 |
| common | 0.045 | 0.0638 | 0.0003 | 0.0044 |
| common | 0.1 | 0.0332 | 0.0005 | 0.0149 |
| fromexact | 0.045 | 0.0426 | 0.0102 | 0.239 |
| fromexact | 0.1 | 0.0220 | 0.0104 | 0.470 |
| common fromexact | 0.045 | 0.0650 | 0.0000 | 0.0006 |
| common fromexact | 0.1 | 0.0318 | 0.0001 | 0.0023 |

## A third of the rate over 3,000 passes (amendment 19)

Written down before the runs: 0.05 or more at both pulls, *smaller steps only take longer to lose it*; 0.02 or less at both, *they keep it*. Error over passes 1,560 to 3,000, ten seeds; the rate falls to a tenth over all 3,000.

**only later.** Smaller steps only take longer to lose it.

| Pull | Rare copy: error | Least and most of a seed | Common copy: error | Mean call | Low readings | Seeds with one | Bluffs seen a pass |
|---|---|---|---|---|---|---|---|
| 0.045 | **0.137** | 0.0307, 0.259 | 0.0007 | 0.57 | 36% | 7 | 0.886 |
| 0.1 | **0.0807** | 0.0113, 0.198 | 0.0011 | 0.71 | 10% | 2 | 0.749 |

Call in the rare copy by pass, mean over seeds (right: 0.875):

| Pull | 200 | 400 | 600 | 800 | 1,000 | 1,200 | 1,400 | 1,600 | 1,800 | 2,000 | 2,200 | 2,400 | 2,600 | 2,800 | 3,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.045 | 0.91 | 0.97 | 0.97 | 0.96 | 0.90 | 0.77 | 0.57 | 0.44 | 0.40 | 0.43 | 0.50 | 0.61 | 0.70 | 0.77 | 0.81 |
| 0.1 | 0.90 | 0.96 | 0.97 | 0.96 | 0.90 | 0.78 | 0.64 | 0.56 | 0.54 | 0.59 | 0.66 | 0.75 | 0.82 | 0.87 | 0.89 |

Error of the rare copy by pass, mean over seeds:

| Pull | 200 | 400 | 600 | 800 | 1,000 | 1,200 | 1,400 | 1,600 | 1,800 | 2,000 | 2,200 | 2,400 | 2,600 | 2,800 | 3,000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.045 | 0.0335 | 0.0215 | 0.0087 | 0.0258 | 0.0326 | 0.0722 | 0.145 | 0.187 | 0.194 | 0.179 | 0.157 | 0.127 | 0.0958 | 0.0725 | 0.0590 |
| 0.1 | 0.0328 | 0.0236 | 0.0082 | 0.0205 | 0.0320 | 0.0623 | 0.110 | 0.134 | 0.133 | 0.115 | 0.0943 | 0.0659 | 0.0424 | 0.0280 | 0.0211 |

