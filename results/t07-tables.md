# Topic 07: coupling between infosets, and when prediction helps

Written by analysis/t07_coupling.py from results/t07-*.csv (experiments/t07_coupling.py).

## P1: coupling against prediction's gain (192 mixed games, 1,000 iterations)

Prediction's gain is log10 NashConv(rule without prediction) / NashConv(rule with it), each run's lower of average and last iterate over the payoff range, floored at 1e-15. Geometric means of the ratio over the 192: plus / pcfr+ 3.01e+05, plus / plus+predict 2.61e+05, dcfr+ / pdcfr+ 4.82e+05. `pcfr+` is at the floor on 87 games, `plus` on 3.

| Measure | plus / pcfr+: A | plus / pcfr+: B | plus / plus+predict: A | plus / plus+predict: B | dcfr+ / pdcfr+: A | dcfr+ / pdcfr+: B |
|---|---|---|---|---|---|---|
| opponent coupling O (CFR's average at 100) | +0.42 (96) | +0.44 (96) | +0.42 (96) | +0.43 (96) | +0.50 (96) | +0.47 (96) |
| self coupling S (same) | -0.18 (96) | -0.06 (96) | -0.18 (96) | -0.07 (96) | -0.10 (96) | -0.04 (96) |
| O / (O + S), game level (same) | +0.35 (96) | +0.12 (96) | +0.36 (96) | +0.14 (96) | +0.28 (96) | +0.12 (96) |
| O / (O + S), per infoset, mean (same) | +0.39 (96) | +0.17 (96) | +0.39 (96) | +0.19 (96) | +0.34 (96) | +0.18 (96) |
| rotation share (RM+ iterates 51-100) | +0.30 (95) | +0.12 (95) | +0.31 (95) | +0.12 (95) | +0.26 (95) | +0.14 (95) |
| O at sigma* (136 LP games) | +0.38 (69) | +0.47 (67) | +0.38 (69) | +0.46 (67) | +0.46 (69) | +0.50 (67) |
| O / (O + S) at sigma* (136 LP games) | +0.57 (69) | +0.17 (67) | +0.57 (69) | +0.18 (67) | +0.51 (69) | +0.15 (67) |

Controls (plus / pcfr+): Spearman of the gain with each control, of O with it, and O's partial correlation with the gain given it.

| Control | gain vs control A, B | O vs control A, B | partial (O, gain) A, B |
|---|---|---|---|
| log_sequences | -0.43, -0.25 | +0.22, -0.01 | +0.58, +0.45 |
| cfr_nc_100 | +0.46, +0.28 | +0.44, +0.26 | +0.27, +0.40 |
| chance_share | -0.02, -0.35 | -0.48, -0.52 | +0.46, +0.32 |
| plus | +0.37, +0.27 | +0.35, +0.38 | +0.33, +0.38 |

By family (median log10 gain, median O): duel 39 games, 1.5, 0.041; goofspiel 24 games, 7.5, 0.371; kuhn 18 games, 10.0, 0.158; leduc 16 games, 0.0, 0.122; liars-dice 9 games, 5.8, 0.673; matrix 19 games, 10.6, 0.255; ocp 1 games, 9.7, 0.114; signal 66 games, 1.7, 0.132.

## P2: the linear pair model

Spectral radius per iteration of the linearised pair (self term g, cross term h; alternating passes), minimised over the prediction scale theta in [0, 4] (step 0.005). Cells: best theta (radius at it; radius at theta 0). `edge` marks a best theta at the grid's end.

| g \ h | 0 | 0.01 | 0.03 | 0.1 | 0.3 | 0.6 | 1 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| 0 |  | 4.00 edge (1.000; 1.000) | 4.00 edge (0.996; 1.000) | 4.00 edge (0.965; 1.000) | 2.61 (0.851; 1.000) | 0.98 (0.705; 1.000) | 0.38 (0.525; 1.000) | 0.14 (0.347; 1.000) |
| 0.01 | 0.00 (0.990; 0.990) | 0.24 (0.990; 0.990) | 4.00 edge (0.987; 0.990) | 4.00 edge (0.958; 0.990) | 2.50 (0.850; 0.990) | 0.95 (0.705; 0.990) | 0.37 (0.525; 0.990) | 0.13 (0.367; 0.990) |
| 0.03 | 0.00 (0.970; 0.970) | 0.00 (0.970; 0.970) | 0.23 (0.970; 0.970) | 4.00 edge (0.947; 0.970) | 2.31 (0.849; 0.970) | 0.91 (0.703; 0.970) | 0.35 (0.524; 0.970) | 0.12 (0.411; 0.970) |
| 0.1 | 0.00 (0.900; 0.900) | 0.00 (0.900; 0.900) | 0.00 (0.900; 0.900) | 0.20 (0.900; 0.900) | 1.55 (0.831; 0.900) | 0.74 (0.691; 0.900) | 0.28 (0.514; 0.900) | 0.10 (0.334; 0.900) |
| 0.3 | 0.00 (0.700; 0.700) | 0.00 (0.700; 0.700) | 0.00 (0.700; 0.700) | 0.00 (0.700; 0.700) | 0.12 (0.697; 0.700) | 0.33 (0.606; 0.700) | 0.15 (0.434; 0.700) | 0.03 (0.520; 0.700) |
| 0.6 | 0.00 (0.400; 0.400) | 0.00 (0.400; 0.400) | 0.00 (0.400; 0.400) | 0.00 (0.400; 0.400) | 0.00 (0.400; 0.400) | 0.04 (0.370; 0.400) | 0.03 (0.227; 0.400) | 0.00 (1.330; 1.330) |
| 1 | 0.00 (0.000; 0.000) | 0.00 (0.000; 0.000) | 0.00 (0.001; 0.001) | 0.00 (0.010; 0.010) | 0.00 (0.090; 0.090) | 0.00 (0.360; 0.360) | 0.00 (1.000; 1.000) | 0.00 (2.250; 2.250) |

## P3: gainp with a coupling cap (136 LP games, 5,000 iterations)

The cap at each infoset is clip((rho_I - a) / (1 - a), 0, 1) with rho_I = O_I / (O_I + S_I) at CFR's average after 100 iterations; the scale is min(gainp's, cap). Ratios are NashConv(capped) / NashConv(gainp), the Python engine for both (its gainp matches `lab run` to 7 digits for 56 iterations on Leduc and then parts, as chaotic runs do).

| Rule | Half A: geo. mean | ahead, behind (>2%) | Half B: geo. mean | ahead, behind | median, B | infosets capped below 1 (median) |
|---|---|---|---|---|---|---|
| `share>0` | 1.84 | 3, 13 | 0.859 | 7, 7 | 1 | 25% |
| `share>0.5` | 1.48 | 5, 12 | 0.557 | 11, 5 | 1 | 25% |
| `share>0.7` | 2.52 | 5, 15 | 0.986 | 11, 6 | 1 | 25% |
| `share>0.9` | 4.38 | 8, 15 | 1.73 | 7, 11 | 1 | 25% |

Noise between two runs of one rule: the Python gainp over `lab run`'s gainp, geometric mean, half A 0.761 (15 of 69 games more than 2% apart); half B 1.25 (16 of 67 games more than 2% apart).

With four nudged starts per rule (first pass's regrets times 1 + 1e-10 N(0,1)); per game the mean of the four log10 scores:

| Set | games | share>0.5 / gainp, geo. mean | ahead, behind (>2%) | median | games whose seeds spread over 2x (gainp) |
|---|---|---|---|---|---|
| Half A | 69 | 1.64 | 7, 13 | 1 | 10 |
| Half B | 67 | 0.654 | 9, 11 | 1 | 10 |

## P4: Leduc with 3 to 6 ranks

| Game | O (cfr100) | S | O/(O+S) | O at sigma* | S at sigma* | O/(O+S) at sigma* | rotation share | plus / pcfr+ at 1,000 | at 5,000 | dcfr / pdcfr+ at 1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| leduc:ranks=3 | 0.1212 | 0.0171 | 0.876 | 0.1117 | 0.0161 | 0.874 | 0.9944 | 0.37 | 0.22 | 0.21 |
| leduc:ranks=4 | 0.1108 | 0.0178 | 0.861 | 0.0895 | 0.0119 | 0.883 | 0.9912 | 1.15 | 1.80 | 1.11 |
| leduc:ranks=5 | 0.0947 | 0.0173 | 0.846 | 0.0826 | 0.0118 | 0.875 | 0.9902 | 1.12 | 1.33 | 0.50 |
| leduc:ranks=6 | 0.0963 | 0.0150 | 0.865 | 0.0868 | 0.0090 | 0.906 | 0.9898 | 1.52 | 3.19 | 0.42 |

## P5: the floor-crawl infosets' partners (leduc:ranks=9+mistake:10:0.5, UNDO)

Floor crawl: g below 1e-3 on the window's median pass and a mean movement above 0.01 (the change in sigma summed over actions, per pass). For each, the recorded regret change dr(t) is split exactly into its own (downstream) part and a part per opponent infoset J (only J's strategy changed); R^2(J) = 1 - sum |dr - delta_J|^2 / sum |dr|^2. The literal test is P5's: I's regret change on its most variable action against J's strategy change on its most variable action, lag 0 or 1, |r| >= 0.9.

| Window | Player | Infoset | move | g (median) | product | own share of dr | best partner | R^2 | second R^2 | literal: partners with abs(r) >= 0.9 |
|---|---|---|---|---|---|---|---|---|---|---|
| r9m-1000 | P1 | 308 | 0.039 | 7.5e-25 | 1.0e+00 | 1.7e-05 | 307 (P2) | 0.99 | 0.15 | 254 |
| r9m-1000 | P1 | 2144 | 0.029 | 4.2e-20 | 1.0e+00 | 4.1e-06 | 99 (P2) | 0.74 | 0.69 | 254 |
| r9m-1000 | P1 | 2227 | 0.013 | 5.3e-20 | 1.0e+00 | 5.2e-06 | 1 (P2) | 0.65 | 0.64 | 254 |
| r9m-1000 | P1 | 2408 | 0.181 | 1.3e-24 | 2.9e-01 | 6.7e-04 | 99 (P2) | 0.73 | 0.69 | 254 |
| r9m-1000 | P2 | 99 | 0.520 | 5.7e-23 | 3.6e-12 | 7.4e-03 | 2098 (P1) | 0.55 | 0.37 | 252 |
| r9m-1000 | P2 | 134 | 0.295 | 2.1e-05 | 2.9e-05 | 8.8e-03 | 1684 (P1) | 0.52 | 0.51 | 253 |
| r9m-1000 | P2 | 307 | 0.487 | 9.5e-25 | 7.4e-11 | 6.3e-03 | 2098 (P1) | 0.55 | 0.37 | 252 |
| r9m-1000 | P2 | 1031 | 1.248 | 4.1e-15 | 1.8e-44 | 1.2e-03 | 1684 (P1) | 0.42 | 0.41 | 254 |
| r9m-1000 | P2 | 1126 | 0.021 | 1.6e-20 | 1.0e+00 | 2.6e-07 | 2098 (P1) | 0.93 | 0.31 | 252 |
| r9m-1000 | P2 | 1151 | 0.489 | 7.1e-15 | 2.3e-11 | 2.7e-04 | 2098 (P1) | 0.90 | 0.20 | 251 |
| r9m-1000 | P2 | 1160 | 0.499 | 4.5e-09 | 2.0e-16 | 4.8e-04 | 2098 (P1) | 0.99 | 0.13 | 251 |
| r9m-1000 | P2 | 1169 | 1.149 | 4.4e-20 | 9.4e-43 | 5.3e-04 | 2098 (P1) | 0.62 | 0.32 | 252 |
| r9m-4000 | P1 | 1862 | 0.066 | 8.8e-29 | 3.2e-01 | 4.5e-05 | 307 (P2) | 0.79 | 0.68 | 219 |
| r9m-4000 | P1 | 2144 | 0.100 | 4.0e-155 | 4.3e-01 | 9.8e-05 | 307 (P2) | 0.78 | 0.67 | 219 |
| r9m-4000 | P1 | 2408 | 0.108 | 1.1e-92 | 3.7e-04 | 2.6e-04 | 307 (P2) | 0.77 | 0.67 | 219 |
| r9m-4000 | P1 | 2426 | 0.198 | 4.5e-31 | 4.8e-11 | 1.1e-03 | 307 (P2) | 0.76 | 0.65 | 219 |
| r9m-4000 | P2 | 99 | 0.405 | 4.6e-09 | 6.0e-42 | 6.2e-03 | 2098 (P1) | 0.49 | 0.39 | 230 |
| r9m-4000 | P2 | 307 | 0.496 | 3.6e-09 | 2.9e-42 | 9.2e-03 | 2098 (P1) | 0.48 | 0.39 | 230 |
| r9m-4000 | P2 | 1151 | 0.365 | 2.6e-152 | 1.1e-69 | 1.1e-04 | 2098 (P1) | 0.81 | 0.28 | 230 |
| r9m-4000 | P2 | 1154 | 0.518 | 4.0e-16 | 1.7e-129 | 7.4e-04 | 2098 (P1) | 0.99 | 0.06 | 230 |
| r9m-4000 | P2 | 1160 | 0.538 | 1.6e-06 | 1.4e-119 | 8.5e-04 | 2098 (P1) | 0.99 | 0.07 | 232 |
| r9m-4000 | P2 | 1169 | 0.497 | 7.1e-158 | 2.5e-163 | 1.4e-04 | 2098 (P1) | 0.56 | 0.36 | 230 |

Single partner (R^2 >= 0.81): 6 of 22; median R^2 0.75. Over all 428 infoset-windows moving more than 0.01 a pass in the three r9m windows, the own share of dr is at most 0.009 (median 1.3e-04), and the literal test finds a median of 252 opponent infosets with |r| >= 0.9.

## P6: the pair under the lab's rules

Three 2x2 zero-sum games, alternating passes, regret sums floored, no discount; passes to NashConv <= 1e-12 of the range within 30,000 (or the NashConv reached).

| Game | gainp | UNDO | UC | UCF | theta 1 | theta 0 | g at P1, P2 after 300 (gainp) |
|---|---|---|---|---|---|---|---|
| rare | 325 | 325 | 325 | 325 | 159 | > 30,000 (2e-02) | 1.13, 1.39 |
| skew | 240 | 240 | 240 | 240 | 109 | > 30,000 (2e-02) | nan, nan |
| rare2 | > 30,000 (4e-10) | > 30,000 (4e-10) | > 30,000 (4e-10) | > 30,000 (4e-10) | 1722 | > 30,000 (2e-03) | 3.00, 2.49 |

| Game | Rule | sums held at 100, 10, 3, 1 passes' regret | one shrink at 30 by 0.1, 0.01, 1e-4 | at 100 |
|---|---|---|---|---|
| rare | gainp | > 30,000 (7e-02), > 30,000 (1e-01), > 30,000 (7e-02), > 30,000 (2e-01) | 122, 110, 134 | 494, 232, 273 |
| rare | theta 1 | > 30,000 (2e-02), > 30,000 (9e-02), > 30,000 (5e-01), > 30,000 (7e-01) | 175, 178, 173 | 228, 209, 233 |
| skew | gainp | > 30,000 (2e-01), > 30,000 (2e-01), > 30,000 (2e-01), > 30,000 (1e-01) | 201, 188, 181 | 338, 215, 339 |
| skew | theta 1 | > 30,000 (1e-02), > 30,000 (2e-01), > 30,000 (2e-01), > 30,000 (4e-01) | 111, 131, 113 | 193, 207, 179 |
| rare2 | gainp | > 30,000 (3e-02), > 30,000 (2e-02), > 30,000 (1e-02), > 30,000 (1e-01) | 85, 153, 145 | 276, 276, 543 |
| rare2 | theta 1 | > 30,000 (1e-02), > 30,000 (2e-02), > 30,000 (1e-02), > 30,000 (3e-01) | 1761, 1176, 1174 | 1870, 1246, 1244 |

## P7: a cross-gain FREE, judged offline on E19's shrinks

Cross gain: the RMS of I's regret change attributed to its best partner J over the RMS of J's strategy change (window-pooled). It would free a shrink when cross gain >= 10 x self gain k (the lab's running k at the window's end, or its median over the window); UCF frees where g < 0.001 (here the window's median g).

| Record | shrinks (infosets) | freed by g < 0.001 | by cross >= 10 k (k at end) | (k median) |
|---|---|---|---|---|
| r9m-1000 | 231 (16) | 72% | 92% | 92% |
| r9m-4000 | 244 (15) | 75% | 98% | 98% |
| r9m-7000 | 40 (7) | 0% | 0% | 0% |
| bets-1500 | 3 (1) | 0% | 0% | 0% |
| bets-10000 | 14 (3) | 0% | 43% | 0% |
| d24-3000 | 3 (1) | 0% | 0% | 0% |

Cross gain over k at the shrunk infosets of the sensitive games and of r9m at 7,000 (k at end; k median): bets-1500 285 0.9; 0.9; bets-10000 82 0.088; 0.14; bets-10000 154 0.66; 0.49; bets-10000 254 16; 9.2; d24-3000 3 3.2; 1.9; r9m-7000 44 0.19; 3.4; r9m-7000 155 0.22; 0.93; r9m-7000 762 4.3; 1.5; r9m-7000 900 2.3; 0.82; r9m-7000 1033 3.5; 2.6; r9m-7000 1165 3.5; 1.2; r9m-7000 1171 5; 4.1.

## P8: after a shrink, where do the regrets move?

Per run of shrinks (its first pass), with 20 passes before and after inside the window: the sum of |dr|^2 (pass to pass, recorded regrets) over the 20 after over the 20 before, at the shrunk infoset (own) and summed over the other player's infosets below it (opponent). Baseline: the same ratios at the same infosets' passes without a shrink.

| Game | window | runs | opponent rise > own | own rise, geo. mean | opponent rise | opponent / own, geo. mean | baseline: opponent > own | baseline opponent / own |
|---|---|---|---|---|---|---|---|---|
| bets | 100 | 4 | 4 | 0.61 | 0.73 | 1.20 | 49% | 1.19 |
| bets | 400 | 22 | 13 | 2.16 | 1.88 | 0.87 | 51% | 1.03 |
| d24 | 100 | 2 | 2 | 7.35 | 12.38 | 1.68 | 39% | 0.95 |
| d24 | 400 | 3 | 2 | 27.17 | 26.87 | 0.99 | 40% | 0.92 |
| r9m | 100 | 5 | 0 | 1.36 | 0.69 | 0.50 | 8% | 0.14 |
