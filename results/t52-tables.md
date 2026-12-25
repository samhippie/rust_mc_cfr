# Topic 52, tables

Written by `experiments/t52_tables.py main`; how every number is made is described there. *Error:* NashConv over the payoff range, mean over 64 disguises no training has seen (with one disguise, that one), averaged weights. *Effect:* error of the eased branch over that of the kept one, above 1 easing hurts. *Band:* 90%, over the games.

## Verdicts

|  | Result | Lines | Verdict |
|---|---|---|---|
| **First check** | 4000 games a round, width 64 | gauge over 5, twice that with one disguise, error at most half of uniform play's | **passes** |
| **Control.** Four passes over one, new disguises | 1.18 (0.62 to 2.06) | shows it from 1.3, doesn't up to 1.05 | **in between** |
| **P1.** Effect with new disguises over effect with one | 0.75 (0.62 to 0.89); easing is worse with one disguise | holds from 1.5 to either side, against up to 1.15 | **undecided** |
| P1 without the folds that can't be right | 0.73 (0.61 to 0.86) | the same | undecided |

## Easing's effect

|  | New disguises | One disguise | P1's difference |
|---|---|---|---|
| All 20 games | 1.06 (1.04 to 1.08) | 1.41 (1.19 to 1.70) | 0.75 (0.62 to 0.89) |
| `signal`, 10 | 1.05 (1.02 to 1.07) | 1.78 (1.31 to 2.44) | 0.59 (0.43 to 0.79) |
| `duel`, 10 | 1.07 (1.03 to 1.11) | 1.12 (1.06 to 1.17) | 0.96 (0.92 to 1.01) |
| All, without the folds that can't be right | 1.07 (1.05 to 1.10) | 1.47 (1.24 to 1.76) | 0.73 (0.61 to 0.86) |
| `signal`, the same | 1.08 (1.05 to 1.11) | 1.94 (1.46 to 2.57) | 0.56 (0.42 to 0.73) |
| All, last weights | 1.21 (1.12 to 1.31) | 1.99 (1.64 to 2.44) | 0.61 (0.49 to 0.73) |
| All, average without the weights a part starts with | 1.09 (1.05 to 1.12) | 1.67 (1.35 to 2.11) | 0.65 (0.52 to 0.81) |

Games hurt by easing: 19 of 20 with new disguises, 16 with one. Easing is worse with new disguises in 5 of 20. Spread of ln between games: effect 0.06 and 0.50, difference 0.49. Spread between a game's two seeds: 0.05 and 0.42.

## Errors, the pull's strength, and how far training has come

Geometric means over the 20 games. *Pull in payoffs:* 0.1 times the spread of the advantages, rounds 701 to 800 of the trunk, payoffs from -1 to 1.

|  | New disguises | One disguise | New over one |
|---|---|---|---|
| Pull in payoffs | 0.0327 | 0.0323 | 1.01 |
| Error, trunk | 0.0129 | 0.0057 | 2.27 (1.53 to 3.55) |
| Error, `keep` | 0.0118 | 0.0036 | 3.33 (1.95 to 6.08) |
| Error, `pull+share` | 0.0125 | 0.0050 | 2.50 (1.63 to 4.04) |
| `keep` over uniform play | 0.105 | 0.031 |  |
| Error without the folds, `keep`, `signal` | 0.0053 | 0.0021 | 2.60 (1.86 to 3.83) |
| Error without the folds, `pull+share`, `signal` | 0.0057 | 0.0040 | 1.44 (1.13 to 1.93) |
| Error, `keep`, `signal` | 0.0216 | 0.0026 | 8.19 (3.37 to 21.11) |
| Error, `pull+share`, `signal` | 0.0226 | 0.0047 | 4.81 (2.30 to 10.48) |

## Is easing's harm shared by the seeds? (exploring)

*Averaged:* one policy from both seeds' averaged weights, each player's plans averaged, under the same disguise.

|  | New disguises | One disguise |
|---|---|---|
| Effect in single seeds | 1.06 (1.04 to 1.08) | 1.41 (1.19 to 1.70) |
| Effect in both seeds averaged | 1.05 (1.00 to 1.08) | 1.47 (1.18 to 1.88) |
| Error of the average over the single seeds', `keep` | 0.86 (0.79 to 0.92) | 0.83 (0.75 to 0.91) |
| Error of the average over the single seeds', `pull+share` | 0.85 (0.78 to 0.92) | 0.87 (0.78 to 0.94) |

## Exploring, added after the verdict was seen (no lines)

**P1 by other policies.** The verdict uses averaged weights that begin as the weights a part starts with, as at 2v2 and in `t45_learn.py`; after 100 rounds those still have 37% of the weight. Topic 49's tables began their average empty, which is `fresh` here.

| Policy | New over one | Turned round | By the same rule |
|---|---|---|---|
| averaged weights (**the verdict's**) | 0.75 (0.62 to 0.89) | 1.33 | undecided |
| averaged weights without the start | 0.65 (0.52 to 0.81) | 1.54 | holds |
| last weights | 0.61 (0.49 to 0.73) | 1.65 | holds |
| without the start, and without the folds | 0.63 (0.52 to 0.76) | 1.58 | holds |

**Does the effect go with how small the error already is?** *Far:* error of `keep` over uniform play's; the halves are cut at the median of all 40 (0.069).

|  | Rank correlation of far and effect | Effect, nearer half | Effect, farther half | Added error, median | Added error, mean |
|---|---|---|---|---|---|
| New disguises | -0.28 | 8 games: 1.09 | 12 games: 1.04 | 0.00062 | 0.00111 |
| One disguise | -0.63 | 12 games: 1.68 | 8 games: 1.08 | 0.00102 | 0.00091 |

Over the games, P1's difference goes with how much farther behind the network is with new disguises: rank correlation -0.59. In the 7 games where that is under 1.5 times, P1's difference is 0.99; in the others 0.65.

**What the folds that can't be right cost,** `signal`: error over the error without them.

|  | New disguises | One disguise |
|---|---|---|
| `keep` | 4.05 (1.82 to 10.46) | 1.28 (1.00 to 2.10) |
| `pull+share` | 3.93 (1.79 to 9.86) | 1.18 (1.00 to 1.58) |

**The control by kind of game.**

| Four passes over one | New disguises | One disguise |
|---|---|---|
| All ten | 1.18 (0.62 to 2.09) | 1.47 (0.93 to 2.58) |
| All ten, without the folds | 1.96 (1.60 to 2.48) | 0.98 (0.81 to 1.17) |
| `signal`, 5 | 0.58 (0.24 to 1.31) | 1.85 (0.73 to 5.35) |
| `signal`, without the folds | 1.59 (1.46 to 1.73) | 0.83 (0.64 to 1.08) |
| `duel`, 5 | 2.41 (1.69 to 3.59) | 1.16 (0.98 to 1.36) |

## Control, by game

| Game | New disguises | without the folds | last weights | One disguise | without the folds | last weights |
|---|---|---|---|---|---|---|
| signal:seed=53972 | 1.80 | 1.80 | 1.72 | 0.46 | 0.46 | 0.75 |
| duel:seed=38928 | 1.98 | 1.98 | 2.08 | 0.81 | 0.81 | 1.13 |
| signal:seed=25080 | 0.08 | 1.78 | 0.14 | 0.65 | 0.65 | 1.23 |
| duel:seed=30129 | 4.17 | 4.17 | 3.90 | 1.42 | 1.42 | 1.45 |
| signal:seed=12784 | 0.89 | 1.45 | 0.80 | 19.23 | 0.92 | 8.71 |
| duel:seed=32609 | 1.33 | 1.33 | 1.82 | 1.14 | 1.14 | 1.43 |
| signal:seed=10483 | 0.31 | 1.34 | 0.43 | 3.11 | 1.19 | 2.29 |
| duel:seed=46681 | 4.56 | 4.56 | 4.19 | 1.12 | 1.12 | 1.58 |
| signal:seed=25048 | 1.65 | 1.65 | 1.73 | 1.22 | 1.23 | 1.32 |
| duel:seed=11380 | 1.64 | 1.64 | 1.62 | 1.47 | 1.47 | 1.42 |
| **geometric mean** | **1.18** | **1.96** | **1.30** | **1.47** | **0.98** | **1.63** |

## The first check

Four passes, 800 rounds, two seeds. *Gauge:* what an update gains on its own games over what it gains on others, summed over rounds 710 to 800 and both seeds; in brackets by seed. *Error:* NashConv of the averaged weights over the payoff range, rounds 700 to 800.

| Games a round | Width | Game | Gauge, new disguises | Gauge, one | Error, new | Error, one | Uniform play | Over 5 | Twice the one | Learned | Passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 64 | kuhn:3 | **inf** (inf, 121.4) | 1.8 (1.9, 1.7) | 0.0596 | 0.0357 | 0.229 | yes | yes | yes | yes |
| 250 | 64 | leduc:ranks=4:cap=1 | **45.8** (70.7, 34.4) | 16.6 (19.0, 15.0) | 0.0715 | 0.0521 | 0.178 | yes | yes | yes | yes |
| 250 | 256 | kuhn:3 | **44.4** (150.7, 28.0) | 1.5 (1.4, 1.6) | 0.0722 | 0.0288 | 0.229 | yes | yes | yes | yes |
| 250 | 256 | leduc:ranks=4:cap=1 | **438.1** (764.2, 304.2) | 23.7 (106.0, 13.5) | 0.0688 | 0.0470 | 0.178 | yes | yes | yes | yes |
| 1000 | 64 | kuhn:3 | **15.9** (17.0, 15.0) | 1.2 (1.3, 1.1) | 0.0563 | 0.0147 | 0.229 | yes | yes | yes | yes |
| 1000 | 64 | leduc:ranks=4:cap=1 | **44.6** (29.2, 88.6) | 6.3 (4.9, 9.3) | 0.0481 | 0.0228 | 0.178 | yes | yes | yes | yes |
| 1000 | 256 | kuhn:3 | **46.7** (52.1, 42.6) | 1.4 (1.5, 1.4) | 0.0607 | 0.0198 | 0.229 | yes | yes | yes | yes |
| 1000 | 256 | leduc:ranks=4:cap=1 | **272.7** (174.7, 580.3) | 6.7 (6.9, 6.6) | 0.0582 | 0.0206 | 0.178 | yes | yes | yes | yes |
| 4000 | 64 | kuhn:3 | **6.1** (6.5, 5.6) | 1.1 (1.0, 1.2) | 0.0457 | 0.0162 | 0.229 | yes | yes | yes | yes |
| 4000 | 64 | leduc:ranks=4:cap=1 | **12.3** (8.7, 22.0) | 4.5 (3.3, 6.7) | 0.0321 | 0.0177 | 0.178 | yes | yes | yes | yes |
| 4000 | 256 | kuhn:3 | **26.8** (28.7, 25.1) | 1.1 (1.1, 1.0) | 0.0644 | 0.0116 | 0.229 | yes | yes | yes | yes |
| 4000 | 256 | leduc:ranks=4:cap=1 | **104.1** (147.1, 80.7) | 3.3 (3.1, 3.5) | 0.0516 | 0.0144 | 0.178 | yes | yes | yes | yes |

## Game by game

|  | Game | Places | Mixing places | Effect, new (seeds) | Effect, one (seeds) | Difference | Kept, new | Kept, one | Uniform |
|---|---|---|---|---|---|---|---|---|---|
| 1 | signal:seed=53972 | 24 | 2.0 | 1.04 (1.04, 1.05) | 3.24 (1.69, 6.22) | 0.32 | 0.0030 | 0.0009 | 0.180 |
| 2 | duel:seed=38928 | 78 | 28.0 | 1.19 (1.16, 1.22) | 1.13 (1.21, 1.06) | 1.05 | 0.0114 | 0.0109 | 0.171 |
| 3 | signal:seed=25080 | 40 | 4.0 | 1.01 (1.03, 0.99) | 1.37 (0.67, 2.82) | 0.74 | 0.1345 | 0.0016 | 0.171 |
| 4 | duel:seed=30129 | 56 | 26.0 | 1.02 (1.02, 1.02) | 1.23 (1.29, 1.18) | 0.83 | 0.0099 | 0.0047 | 0.067 |
| 5 | signal:seed=12784 | 40 | 9.0 | 1.03 (1.02, 1.05) | 3.79 (3.87, 3.72) | 0.27 | 0.0827 | 0.0008 | 0.172 |
| 6 | duel:seed=32609 | 40 | 23.0 | 1.09 (1.06, 1.11) | 0.97 (0.73, 1.28) | 1.13 | 0.0069 | 0.0049 | 0.080 |
| 7 | signal:seed=10483 | 32 | 8.0 | 1.04 (1.06, 1.02) | 0.88 (0.73, 1.05) | 1.19 | 0.0699 | 0.0221 | 0.179 |
| 8 | duel:seed=46681 | 26 | 26.0 | 0.96 (1.03, 0.89) | 1.08 (1.22, 0.95) | 0.89 | 0.0032 | 0.0031 | 0.043 |
| 9 | signal:seed=25048 | 20 | 9.0 | 1.15 (1.15, 1.15) | 1.93 (2.04, 1.83) | 0.60 | 0.0089 | 0.0039 | 0.149 |
| 10 | duel:seed=11380 | 42 | 42.0 | 1.01 (1.01, 1.01) | 0.96 (0.94, 0.98) | 1.05 | 0.0036 | 0.0035 | 0.010 |
| 11 | signal:seed=98653 | 30 | 10.0 | 1.01 (1.01, 1.01) | 1.02 (1.01, 1.04) | 0.99 | 0.0613 | 0.0593 | 0.210 |
| 12 | duel:seed=64487 | 40 | 23.0 | 1.18 (1.15, 1.22) | 1.24 (1.23, 1.24) | 0.96 | 0.0099 | 0.0064 | 0.169 |
| 13 | signal:seed=58381 | 32 | 4.0 | 1.01 (1.01, 1.02) | 2.93 (1.76, 4.89) | 0.35 | 0.0024 | 0.0002 | 0.160 |
| 14 | duel:seed=89870 | 42 | 12.0 | 1.08 (1.10, 1.07) | 1.21 (1.14, 1.27) | 0.90 | 0.0104 | 0.0046 | 0.208 |
| 15 | signal:seed=27939 | 32 | 11.0 | 1.01 (0.92, 1.11) | 1.20 (1.20, 1.20) | 0.84 | 0.0293 | 0.0180 | 0.202 |
| 16 | duel:seed=94450 | 56 | 26.0 | 1.13 (1.08, 1.17) | 1.25 (1.31, 1.20) | 0.90 | 0.0054 | 0.0052 | 0.035 |
| 17 | signal:seed=39950 | 56 | 8.0 | 1.02 (1.04, 1.00) | 0.77 (1.14, 0.52) | 1.32 | 0.0059 | 0.0025 | 0.271 |
| 18 | duel:seed=49589 | 40 | 28.0 | 1.06 (1.03, 1.09) | 1.07 (1.11, 1.04) | 0.99 | 0.0105 | 0.0065 | 0.190 |
| 19 | signal:seed=82583 | 32 | 3.0 | 1.14 (1.12, 1.17) | 4.00 (6.35, 2.52) | 0.29 | 0.0415 | 0.0004 | 0.176 |
| 20 | duel:seed=54335 | 42 | 42.0 | 1.01 (1.00, 1.02) | 1.08 (1.12, 1.04) | 0.94 | 0.0025 | 0.0023 | 0.027 |
