# Topic 04 follow-up tables

Written by `analysis/f04_reveal.py`. Reads topic 04's results/t04-reveal.csv (G at four profiles, G_min, dv per refinement) and experiments/f04_reveal.py's results/f04-vertices.csv, f04-change.csv, f04-determinized.csv. Values are over the payoff range. Halves: E9's split restricted to the 136 (analysis/ t04_reveal.py `halves`); nothing here is chosen on half A, half B is shown as a check, as topic 04 did. Floors: loss and G values at or below 2e-15 of the range count as 2e-15 (the 1e-15 floor is reported alongside where it could matter). Gzips the f04 CSVs.

Half A: 69, half B: 67 of the 136 games.

## Follow-up 1: the minimum of G over profiles against G_min and dv

Root (WHEN = 0, WHAT = all), (game, player) with G_min > 1e-6, from `results/t04-reveal.csv`. Tolerance 1e-07 of the range on 'below dv' and on the multiples of G_min.

| Games | Minimum over | (game, player) | within [dv, 1.2 G_min] | above 1.5 G_min | below dv | median min/G_min | 10% | 90% |
|---|---|---|---|---|---|---|---|---|
| all 136 | star, star_int, cfr100, pdcfr100 (as posed) | 234 | 0.936 | 0.0128 | 0.0427 | 0.972 | 0.728 | 1.03 |
| all 136 | cfr100, pdcfr100 (cheap only) | 234 | 0.91 | 0.0299 | 0.0427 | 0.972 | 0.728 | 1.06 |
| all 136 | star, star_int (two exact equilibria) | 234 | 0.962 | 0.0214 | 0 | 1 | 1 | 1.08 |
| all 136 | star (LP vertex) | 234 | 0.919 | 0.0299 | 0 | 1 | 1 | 1.17 |
| all 136 | star_int | 234 | 0.94 | 0.0342 | 0 | 1 | 1 | 1.12 |
| all 136 | cfr100 | 234 | 0.897 | 0.0342 | 0.0342 | 0.983 | 0.794 | 1.11 |
| all 136 | pdcfr100 | 234 | 0.927 | 0.0342 | 0.0171 | 1 | 0.864 | 1.11 |
| half B | star, star_int, cfr100, pdcfr100 (as posed) | 117 | 0.915 | 0.0171 | 0.0598 | 0.978 | 0.808 | 1.04 |
| half B | cfr100, pdcfr100 (cheap only) | 117 | 0.872 | 0.0427 | 0.0598 | 0.978 | 0.808 | 1.08 |
| half B | star, star_int (two exact equilibria) | 117 | 0.957 | 0.0256 | 0 | 1 | 1 | 1.08 |
| half B | star (LP vertex) | 117 | 0.88 | 0.0427 | 0 | 1 | 1 | 1.22 |
| half B | star_int | 117 | 0.94 | 0.0342 | 0 | 1 | 1 | 1.11 |
| half B | cfr100 | 117 | 0.872 | 0.0513 | 0.0513 | 0.985 | 0.825 | 1.13 |
| half B | pdcfr100 | 117 | 0.897 | 0.0513 | 0.0256 | 1 | 0.899 | 1.14 |

Root, only where the LP vertex's G exceeds G_min by more than 1% (70 (game, player); elsewhere the opponent's equilibrium set gives one G):

| Minimum over | (game, player) | within [dv, 1.2 G_min] | above 1.5 G_min | below dv | median min/G_min | 10% | 90% |
|---|---|---|---|---|---|---|---|
| star, star_int, cfr100, pdcfr100 (as posed) | 70 | 0.914 | 0.0429 | 0.0143 | 1 | 0.848 | 1.09 |
| cfr100, pdcfr100 (cheap only) | 70 | 0.886 | 0.0571 | 0.0143 | 1.01 | 0.848 | 1.19 |
| star, star_int (two exact equilibria) | 70 | 0.871 | 0.0714 | 0 | 1.06 | 1.01 | 1.24 |
| star (LP vertex) | 70 | 0.729 | 0.1 | 0 | 1.1 | 1.02 | 1.5 |
| star_int | 70 | 0.829 | 0.0857 | 0 | 1.07 | 1.01 | 1.36 |
| cfr100 | 70 | 0.857 | 0.0571 | 0.0143 | 1.02 | 0.852 | 1.21 |
| pdcfr100 | 70 | 0.857 | 0.0571 | 0.0143 | 1.07 | 0.934 | 1.23 |

Root cases where the minimum over the four falls below dv (10), all through a rough profile:

| Game | Player | family | dv | G_min | G star | G star_int | G cfr100 | G pdcfr100 |
|---|---|---|---|---|---|---|---|---|
| duel:seed=24 | 1 | duel | 2.34e-05 | 0.023 | 0.023 | 0.023 | 0 | 0.00118 |
| duel:seed=44 | 1 | duel | 0.000312 | 0.0481 | 0.0481 | 0.0481 | 0 | 0.0196 |
| duel:seed=53 | 1 | duel | 1.15e-05 | 0.00286 | 0.00286 | 0.00286 | 4.18e-05 | 1.04e-17 |
| duel:seed=67 | 2 | duel | 0.00401 | 0.00548 | 0.00548 | 0.00548 | 0.0056 | 0 |
| duel:seed=9 | 1 | duel | 1.06e-05 | 0.00175 | 0.00175 | 0.00175 | 0 | 0.00148 |
| goofspiel:4:info=winners+drop:0.5:821 | 2 | transformed | 0.5 | 0.5 | 0.5 | 0.5 | 0.49 | 0.496 |
| liars-dice:sides=2:dice=1-1:wild=0 | 1 | dice | 0.5 | 0.5 | 0.5 | 0.5 | 0.495 | 0.5 |
| liars-dice:sides=2:dice=1-2:wild=0 | 1 | dice | 0.5 | 0.5 | 0.5 | 0.5 | 0.495 | 0.5 |
| matrix:seed=34 | 2 | matrix | 0.106 | 0.106 | 0.106 | 0.106 | 0.105 | 0.106 |
| signal:seed=27 | 1 | signal | 0.0625 | 0.0625 | 0.0937 | 0.0625 | 0.0614 | 0.0625 |

Later refinements (WHAT = all), G_min > 1e-6, minimum over the four profiles (and over the two cheap ones):

| Refinements | (game, player) | within [dv, 1.2 G_min] | above 1.5 G_min | below dv | median min/G_min | 10% | 90% |
|---|---|---|---|---|---|---|---|
| WHEN = 1.. (from a later own decision) | 200 | 0.95 | 0 | 0.05 | 0.904 | 0.536 | 0.994 |
| WHEN = 1.. (from a later own decision), cheap only | 200 | 0.92 | 0.015 | 0.05 | 0.904 | 0.536 | 0.994 |
| eH (last H decisions) | 225 | 0.964 | 0 | 0.0311 | 0.916 | 0.644 | 0.999 |
| eH (last H decisions), cheap only | 225 | 0.933 | 0.0222 | 0.0311 | 0.916 | 0.644 | 0.999 |
| e1 only | 119 | 0.95 | 0 | 0.042 | 0.937 | 0.643 | 0.998 |
| e1 only, cheap only | 119 | 0.924 | 0.0252 | 0.042 | 0.937 | 0.643 | 0.998 |

### Random vertices of the opponent's equilibrium set (`results/f04-vertices.csv`)

Each vertex minimises a random linear objective over the opponent's equilibrium set (slack 1e-9 of the range). 'mean of 8' is G at the average of the 8 vertices' plans (G is convex on the equilibrium set, so this is at most the vertices' mean G). cfr1000 = plain CFR's average after 1000 iterations, pdcfr1000 = pdcfr+'s last iterate after 1000.

WHEN = 0:

| Pairs | G at | (game, player) | within [dv, 1.2 G_min] | above 1.5 G_min | below dv | median min/G_min | 10% | 90% |
|---|---|---|---|---|---|---|---|---|
| all | min over 1 vertices | 234 | 0.863 | 0.0641 | 0 | 1 | 1 | 1.29 |
| all | min over 2 vertices | 234 | 0.923 | 0.047 | 0 | 1 | 1 | 1.17 |
| all | min over 4 vertices | 234 | 0.962 | 0.0171 | 0 | 1 | 1 | 1.09 |
| all | min over 8 vertices | 234 | 0.974 | 0.00855 | 0 | 1 | 1 | 1.06 |
| all | mean of 8 vertices | 234 | 0.94 | 0.0214 | 0 | 1 | 1 | 1.14 |
| all | min over 8 vertices and their mean | 234 | 0.983 | 0.00427 | 0 | 1 | 1 | 1.05 |
| all | star_int (t01's interior equilibrium) | 234 | 0.94 | 0.0342 | 0 | 1 | 1 | 1.12 |
| all | cfr1000 | 234 | 0.923 | 0.0256 | 0.0214 | 0.999 | 0.954 | 1.11 |
| all | pdcfr1000 | 234 | 0.944 | 0.0256 | 0.00427 | 1 | 0.993 | 1.13 |
| all | min over cfr100, pdcfr100, cfr1000, pdcfr1000 | 234 | 0.919 | 0.0128 | 0.0427 | 0.972 | 0.728 | 1.04 |
| vertex G > 1.01 G_min | min over 1 vertices | 70 | 0.657 | 0.186 | 0 | 1.1 | 1.01 | 1.87 |
| vertex G > 1.01 G_min | min over 2 vertices | 70 | 0.786 | 0.143 | 0 | 1.07 | 1 | 1.76 |
| vertex G > 1.01 G_min | min over 4 vertices | 70 | 0.886 | 0.0429 | 0 | 1.04 | 1 | 1.22 |
| vertex G > 1.01 G_min | min over 8 vertices | 70 | 0.914 | 0.0286 | 0 | 1.02 | 1 | 1.17 |
| vertex G > 1.01 G_min | mean of 8 vertices | 70 | 0.843 | 0.0714 | 0 | 1.08 | 1.01 | 1.28 |
| vertex G > 1.01 G_min | min over 8 vertices and their mean | 70 | 0.943 | 0.0143 | 0 | 1.02 | 1 | 1.15 |
| vertex G > 1.01 G_min | star_int (t01's interior equilibrium) | 70 | 0.829 | 0.0857 | 0 | 1.07 | 1.01 | 1.36 |
| vertex G > 1.01 G_min | cfr1000 | 70 | 0.857 | 0.0571 | 0.0143 | 1.05 | 0.972 | 1.24 |
| vertex G > 1.01 G_min | pdcfr1000 | 70 | 0.9 | 0.0429 | 0 | 1.07 | 1 | 1.19 |
| vertex G > 1.01 G_min | min over cfr100, pdcfr100, cfr1000, pdcfr1000 | 70 | 0.9 | 0.0429 | 0.0143 | 1.01 | 0.848 | 1.17 |

WHEN = e1:

| Pairs | G at | (game, player) | within [dv, 1.2 G_min] | above 1.5 G_min | below dv | median min/G_min | 10% | 90% |
|---|---|---|---|---|---|---|---|---|
| all | min over 1 vertices | 119 | 0.958 | 0.042 | 0 | 1 | 1 | 1.06 |
| all | min over 2 vertices | 119 | 0.958 | 0.042 | 0 | 1 | 1 | 1.04 |
| all | min over 4 vertices | 119 | 0.958 | 0.042 | 0 | 1 | 1 | 1.01 |
| all | min over 8 vertices | 119 | 0.966 | 0.0252 | 0 | 1 | 1 | 1 |
| all | mean of 8 vertices | 119 | 0.966 | 0.0168 | 0 | 1 | 1 | 1.03 |
| all | min over 8 vertices and their mean | 119 | 0.975 | 0.0084 | 0 | 1 | 1 | 1 |
| all | star_int (t01's interior equilibrium) | 119 | 0.975 | 0.0168 | 0 | 1 | 1 | 1.04 |
| all | cfr1000 | 119 | 0.933 | 0.0252 | 0.0168 | 0.996 | 0.945 | 1.06 |
| all | pdcfr1000 | 119 | 0.958 | 0.0336 | 0 | 1 | 0.982 | 1.05 |
| all | min over cfr100, pdcfr100, cfr1000, pdcfr1000 | 119 | 0.924 | 0.0252 | 0.042 | 0.937 | 0.643 | 0.997 |
| vertex G > 1.01 G_min | min over 1 vertices | 22 | 0.818 | 0.182 | 0 | 1.05 | 1 | 1.94 |
| vertex G > 1.01 G_min | min over 2 vertices | 22 | 0.818 | 0.182 | 0 | 1.02 | 1 | 1.93 |
| vertex G > 1.01 G_min | min over 4 vertices | 22 | 0.818 | 0.182 | 0 | 1.01 | 1 | 1.75 |
| vertex G > 1.01 G_min | min over 8 vertices | 22 | 0.818 | 0.136 | 0 | 1.01 | 1 | 1.6 |
| vertex G > 1.01 G_min | mean of 8 vertices | 22 | 0.864 | 0.0909 | 0 | 1.02 | 1 | 1.23 |
| vertex G > 1.01 G_min | min over 8 vertices and their mean | 22 | 0.864 | 0.0455 | 0 | 1 | 1 | 1.23 |
| vertex G > 1.01 G_min | star_int (t01's interior equilibrium) | 22 | 0.864 | 0.0909 | 0 | 1.04 | 1 | 1.37 |
| vertex G > 1.01 G_min | cfr1000 | 22 | 0.864 | 0.0455 | 0 | 1 | 0.85 | 1.26 |
| vertex G > 1.01 G_min | pdcfr1000 | 22 | 0.864 | 0.0909 | 0 | 1.02 | 0.981 | 1.24 |
| vertex G > 1.01 G_min | min over cfr100, pdcfr100, cfr1000, pdcfr1000 | 22 | 0.909 | 0.0455 | 0 | 0.917 | 0.607 | 1.11 |

Check: the vertices' best-response gap in the original game is at most 1e-09 of the range (the slack is 1e-9). The 8 vertices' G differ by more than 1% (max over min) in 41% of the 234 root pairs with G_min > 1e-6 (`distinct_vertices` in the CSV counts plans distinct at 1e-9 rounding, so it also counts wiggles within the slack; it is not used). NashConv at cfr1000: median 0.00044; at pdcfr1000: median 1.4e-16 of the range.

## Follow-up 2: where the opponent changes when the state is revealed

o's equilibrium in the refined game closest to its equilibrium in the original game (local, reach-weighted L1 change of behaviour; see experiments/f04_reveal.py). 'before' = the change at o's infosets above every shown p decision on the path; 'opportunity before' = the share of o's own reach (old plan) at those infosets. Primary: variant `pair`, weights `own`.

Checks: the new plan's best-response gap in the refined game is at most 1e-09, the old plan's in the original at most 3.6e-08 of the range (slack 1e-9). Rows: 1932.

Mixed o infosets (histories both before and after a shown p decision; their change is split by the chance × uniform-p weight of the histories): in 17 of 322 refinements, all in games with the `drop` transform (goofspiel:4:info=winners+drop:0.25:997, goofspiel:4:info=winners+drop:0.5:821, leduc+drop:0.5:227, leduc+drop:0.5:452+mistake:30:1:365, leduc+skew:2:883+drop:0.25:838, signal:seed=422+reveal:0.7+drop:0.25:670). They carry over 10% of o's change in 5 refinements.

The picked games (topic 04's list: Kuhn, Leduc, the three signal, duel and classic (game, player) pairs with the largest drop from the root's dv/G_min to e1's, D ≥ 2):

| Game | p | dv/G_min root | dv/G_min e1 | change root | change e1 | before root | before e1 | opportunity before e1 | o infosets after / all (e1) | mixed (e1) |
|---|---|---|---|---|---|---|---|---|---|---|
| kuhn | 1 | 0.429 | 0.667 | 1.33 | 0.667 | 0 | 1 | 1 | 0 / 6 | 0 |
| leduc | 1 | 0.358 | 0.141 | 6.24 | 7.62 | 0 | 0.766 | 0.832 | 45 / 144 | 0 |
| leduc | 2 | 0.275 | 0.0997 | 5.25 | 9.49 | 0.405 | 0.974 | 0.861 | 45 / 144 | 0 |
| signal:seed=42 | 2 | 0.555 | 0.126 | 2.17 | 2.43 | 0.276 | 1 | 0.938 | 5 / 20 | 0 |
| signal:seed=36 | 2 | 0.685 | 0.306 | 0.938 | 2.26 | 0.516 | 1 | 0.879 | 4 / 12 | 0 |
| signal:seed=15 | 2 | 0.529 | 0.156 | 1.97 | 2.88 | 0.377 | 1 | 0.889 | 5 / 15 | 0 |
| duel:seed=65 | 2 | 0.378 | 0.364 | 9.61 | 7.45 | 0.125 | 1 | 1 | 0 / 82 | 0 |
| duel:seed=57 | 1 | 0.0084 | 0.00436 | 15.5 | 16.9 | 0 | 0.148 | 0.143 | 36 / 39 | 0 |
| duel:seed=69 | 2 | 0.827 | 0.825 | 20.6 | 56.9 | 0.0769 | 1 | 1 | 0 / 157 | 0 |
| leduc:rounds=1 | 1 | 0.471 | 0.167 | 1 | 1.12 | 0 | 1 | 0.8 | 3 / 9 | 0 |
| leduc:bets=2-2 | 1 | 0.403 | 0.165 | 5.22 | 4.88 | 0 | 0.846 | 0.82 | 45 / 144 | 0 |

Every (game, player) with D ≥ 2, G_min > 1e-6 at the root and at e1, and a change above 1e-06 at both:

| Games | pairs | median before (e1) | share ≥ 0.5 | median opportunity before (e1) | median before − opportunity | before > opportunity | before < opportunity | pairs with o infosets after (e1) | their median before | their share ≥ 0.5 | median before (root) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all 136 | 117 | 1 | 0.949 | 0.912 | 0 | 0.453 | 0.111 | 65 | 0.963 | 0.908 | 0 |
| half A | 65 | 1 | 0.954 | 0.912 | 0.00105 | 0.508 | 0.0923 | 38 | 0.978 | 0.921 | 0 |
| half B | 52 | 1 | 0.942 | 0.922 | 0 | 0.385 | 0.135 | 27 | 0.948 | 0.889 | 0 |

Where e1's dv/G_min is below the root's (85 pairs): median before at e1 1, opportunity 0.886; Spearman of before-share (e1) with the drop in dv/G_min from root to e1, over all 117: -0.08.

Pairs where o has reach after the shown decisions at e1 (opportunity before < 1):

| Games | pairs | median before | median opportunity before | median before − opportunity | before > opportunity | before < opportunity | all change before | median density ratio (where finite) |
|---|---|---|---|---|---|---|---|---|
| all 136 | 65 | 0.963 | 0.824 | 0.0953 | 0.815 | 0.185 | 0.354 | 1.77 |
| half A | 38 | 0.978 | 0.828 | 0.1 | 0.868 | 0.132 | 0.368 | 1.83 |
| half B | 27 | 0.948 | 0.814 | 0.0741 | 0.741 | 0.259 | 0.333 | 1.6 |

Size of the change (own weights, sum over o's infosets of reach × L1 change): e1's over the root's, median 1 (10–90%: 0.5–1.53); e1 needs more change than the root in 47% of the 117 pairs, though its G_min is lower in 95%.

By family (all 136):

| Family | pairs | median before (e1) | median opportunity before (e1) | share with o infosets after | median dv/G_min root | median dv/G_min e1 |
|---|---|---|---|---|---|---|
| classic | 15 | 0.975 | 0.853 | 0.667 | 0.471 | 0.534 |
| duel | 14 | 1 | 1 | 0.214 | 0.329 | 0.332 |
| signal | 56 | 1 | 0.884 | 0.661 | 0.525 | 0.363 |
| transformed | 32 | 1 | 0.989 | 0.469 | 0.55 | 0.56 |

Variants (same eligible pairs): `pair` alternates to the closest pair of equilibria; `int` and `vertex` measure the change from star_int or the LP vertex. Weights `chance` multiply each infoset's change by its chance × uniform-p reach.

| Weights | Variant | pairs | median before (e1) | share ≥ 0.5 (e1) | median opportunity (e1) | median before (root) | median objective (e1) | median rounds |
|---|---|---|---|---|---|---|---|---|
| chance | int | 117 | 1 | 0.983 | 0.981 | 0 | 0.333 | 1 |
| chance | pair | 117 | 1 | 0.983 | 0.981 | 0 | 0.241 | 3 |
| chance | vertex | 117 | 1 | 0.966 | 0.981 | 0 | 0.306 | 1 |
| own | int | 117 | 1 | 0.957 | 0.912 | 0 | 3.87 | 1 |
| own | pair | 117 | 1 | 0.949 | 0.912 | 0 | 3.53 | 3 |
| own | vertex | 117 | 1 | 0.94 | 0.912 | 0 | 3.87 | 1 |

## Follow-up 3: does G predict the loss of determinized play?

Determinized policy for player p (perfect-information values per world, belief-weighted under σ*; see experiments/f04_reveal.py). `loss_fixed` = v_p − u_p(det, σ*_o), `loss_br` = v_p − min_y u_p(det, y), over the range. Root G from `results/t04-reveal.csv` (WHAT = all, WHEN = 0). Floor 2e-15 (and 1e-15).

Loss against σ*_o and root G (Spearman over (game, player)):

| σ* | ties | Games | pairs | Spearman with G_min | (1e-15 floor) | with G (vertex) | with G (cfr100) | pairs G_min < 1e-3 | of them loss < 1e-3 | median loss | share loss > 1e-3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| star_int | uniform | all 136 | 272 | 0.096 | 0.096 | 0.117 | 0.0918 | 43 | 0.907 | 1.11e-10 | 0.312 |
| star_int | uniform | half B | 134 | 0.0441 | 0.0441 | 0.072 | 0.0516 | 22 | 0.818 | 3.23e-11 | 0.313 |
| star_int | uniform_1e-9 | all 136 | 272 | 0.0636 | 0.0636 | 0.0806 | 0.059 | 43 | 0.907 | 2.5e-17 | 0.312 |
| star_int | uniform_1e-9 | half B | 134 | 0.0045 | 0.0045 | 0.0268 | 0.0118 | 22 | 0.818 | 2.5e-17 | 0.313 |
| star_int | uniform_1e-5 | all 136 | 272 | 0.103 | 0.103 | 0.123 | 0.0982 | 43 | 0.907 | 1.66e-10 | 0.312 |
| star_int | uniform_1e-5 | half B | 134 | 0.0547 | 0.0547 | 0.0818 | 0.0612 | 22 | 0.818 | 6.72e-11 | 0.313 |
| star_int | first | all 136 | 272 | 0.0744 | 0.0744 | 0.0894 | 0.065 | 43 | 0.907 | 1.83e-17 | 0.331 |
| star_int | first | half B | 134 | 0.0274 | 0.0274 | 0.0452 | 0.025 | 22 | 0.818 | 1.99e-17 | 0.328 |
| star | uniform | all 136 | 272 | 0.0533 | 0.0533 | 0.0691 | 0.0397 | 43 | 0.907 | 1.09e-17 | 0.316 |
| star | uniform | half B | 134 | -0.0196 | -0.0196 | 0.00501 | -0.0237 | 22 | 0.818 | 7.53e-18 | 0.306 |
| star | uniform_1e-9 | all 136 | 272 | 0.0533 | 0.0533 | 0.0691 | 0.0397 | 43 | 0.907 | 1.09e-17 | 0.316 |
| star | uniform_1e-9 | half B | 134 | -0.0196 | -0.0196 | 0.00501 | -0.0237 | 22 | 0.818 | 7.53e-18 | 0.306 |
| star | uniform_1e-5 | all 136 | 272 | 0.0533 | 0.0533 | 0.0691 | 0.0397 | 43 | 0.907 | 1.12e-17 | 0.316 |
| star | uniform_1e-5 | half B | 134 | -0.0196 | -0.0196 | 0.00501 | -0.0237 | 22 | 0.818 | 9.27e-18 | 0.306 |
| star | first | all 136 | 272 | 0.0605 | 0.0605 | 0.0732 | 0.044 | 43 | 0.93 | 9.48e-18 | 0.316 |
| star | first | half B | 134 | 0.00166 | 0.00166 | 0.0189 | -0.0114 | 22 | 0.864 | 7.43e-18 | 0.306 |

By family (σ* = star_int, ties uniform):

| Family | pairs | median G_min | median loss vs σ* | share loss vs σ* > 1e-3 | median loss vs BR | Spearman loss vs σ* / G_min | Spearman loss vs BR / G_min |
|---|---|---|---|---|---|---|---|
| classic | 20 | 0.0598 | 0.00137 | 0.55 | 0.0306 | -0.34 | -0.58 |
| dice | 4 | 0.25 | -1.73e-18 | 0 | 0.0208 | – | -0.943 |
| duel | 58 | 0.0162 | 0 | 0.0517 | 0.0126 | 0.12 | 0.343 |
| matrix | 38 | 0.0173 | 0 | 0.0526 | 0.0779 | -0.218 | -0.0673 |
| signal | 88 | 0.0549 | 0.00152 | 0.545 | 0.0263 | -0.318 | 0.257 |
| transformed | 64 | 0.0207 | 6.12e-05 | 0.328 | 0.00971 | -0.0944 | 0.504 |

Loss against a best responder: is it dominated by matrix games and duels, whatever their G? (top quartile by loss_br)

| σ* | ties | pairs | matrix+duel share of pairs | their share of the top quartile | median loss_br matrix+duel | median loss_br others | Spearman loss_br/G_min matrix+duel | Spearman others | Spearman all |
|---|---|---|---|---|---|---|---|---|---|
| star_int | uniform | 272 | 0.353 | 0.571 | 0.0256 | 0.0218 | 0.117 | 0.343 | 0.256 |
| star_int | uniform_1e-9 | 272 | 0.353 | 0.588 | 0.0256 | 0.0217 | 0.119 | 0.335 | 0.255 |
| star_int | uniform_1e-5 | 272 | 0.353 | 0.565 | 0.0256 | 0.022 | 0.117 | 0.339 | 0.253 |
| star_int | first | 272 | 0.353 | 0.574 | 0.0412 | 0.0187 | 0.345 | 0.233 | 0.218 |
| star | uniform | 272 | 0.353 | 0.588 | 0.0256 | 0.0227 | 0.119 | 0.356 | 0.271 |
| star | uniform_1e-9 | 272 | 0.353 | 0.588 | 0.0256 | 0.0227 | 0.119 | 0.356 | 0.271 |
| star | uniform_1e-5 | 272 | 0.353 | 0.574 | 0.0256 | 0.0227 | 0.117 | 0.356 | 0.268 |
| star | first | 272 | 0.353 | 0.544 | 0.0412 | 0.0198 | 0.345 | 0.271 | 0.247 |

Exploratory (found after looking at the largest losses on all 136, so not chosen on half A): the perfect-information values let the *opponent* see p's private information, so p's loss may follow the opponent's root G_min (G_o, o shown everything at the root) rather than p's own. G_p(1): p's G_min shown from its second decision on.

| σ* | ties | Games | pairs | loss vs σ*: Spearman G_p | G_o | G_p(1) | G_p + G_o | loss < 1e-3 where G_o < 1e-3 | share loss > 1e-3 where G_o ≥ 1e-3 | loss vs BR: Spearman G_p | G_o | G_p + G_o | max(G_p, G_o) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| star_int | uniform | all 136 | 272 | 0.096 | 0.403 | 0.187 | 0.143 | 43 / 43 | 0.371 | 0.256 | 0.512 | 0.694 | 0.706 |
| star_int | uniform | half A | 138 | 0.15 | 0.357 | 0.274 | 0.0962 | 21 / 21 | 0.368 | 0.252 | 0.544 | 0.674 | 0.662 |
| star_int | uniform | half B | 134 | 0.0441 | 0.457 | 0.104 | 0.192 | 22 / 22 | 0.375 | 0.251 | 0.487 | 0.713 | 0.756 |
| star_int | first | all 136 | 272 | 0.0744 | 0.413 | 0.102 | 0.166 | 43 / 43 | 0.393 | 0.218 | 0.324 | 0.558 | 0.599 |
| star_int | first | half A | 138 | 0.124 | 0.365 | 0.199 | 0.104 | 21 / 21 | 0.393 | 0.249 | 0.411 | 0.614 | 0.613 |
| star_int | first | half B | 134 | 0.0274 | 0.467 | 0.0112 | 0.232 | 22 / 22 | 0.393 | 0.194 | 0.24 | 0.505 | 0.581 |
| star | uniform | all 136 | 272 | 0.0533 | 0.408 | 0.0788 | 0.156 | 43 / 43 | 0.376 | 0.271 | 0.511 | 0.728 | 0.746 |
| star | uniform | half A | 138 | 0.124 | 0.373 | 0.202 | 0.11 | 21 / 21 | 0.385 | 0.296 | 0.526 | 0.736 | 0.73 |
| star | uniform | half B | 134 | -0.0196 | 0.449 | -0.039 | 0.204 | 22 / 22 | 0.366 | 0.237 | 0.497 | 0.714 | 0.759 |
| star | first | all 136 | 272 | 0.0605 | 0.404 | 0.0453 | 0.149 | 43 / 43 | 0.376 | 0.247 | 0.324 | 0.593 | 0.632 |
| star | first | half A | 138 | 0.119 | 0.371 | 0.161 | 0.116 | 21 / 21 | 0.385 | 0.304 | 0.405 | 0.681 | 0.679 |
| star | first | half B | 134 | 0.00166 | 0.443 | -0.0645 | 0.188 | 22 / 22 | 0.366 | 0.194 | 0.249 | 0.51 | 0.582 |

Infosets where σ*_o never reaches (beliefs from chance × uniform o): 1207 of 9764. Mixed (tied) determinized infosets with uniform ties: 2518.

Largest losses against σ*_o (star_int, uniform ties):

| Game | p | family | G_min | dv | loss vs σ* | loss vs BR |
|---|---|---|---|---|---|---|
| goofspiel:4:info=winners+drop:0.5:821 | 1 | transformed | 0 | 0 | 0.143 | 0.333 |
| matrix:seed=22 | 1 | matrix | -1.9e-17 | 0 | 0.11 | 0.227 |
| kuhn:6+skew:2:422 | 2 | transformed | 0.0133 | 0.00696 | 0.0371 | 0.0771 |
| kuhn:6+dup:2:0.25:100 | 2 | transformed | 0.0611 | 0.0347 | 0.0227 | 0.0403 |
| kuhn:6 | 2 | classic | 0.0611 | 0.0347 | 0.0203 | 0.0403 |
| kuhn:9 | 2 | classic | 0.0576 | 0.0394 | 0.02 | 0.0422 |
| kuhn:6+reveal:0.1+skew:1:174 | 2 | transformed | 0.0668 | 0.0301 | 0.0182 | 0.034 |
| kuhn:6+skew:2:85 | 2 | transformed | 0.0106 | 0.00792 | 0.0155 | 0.22 |
| signal:seed=53 | 2 | signal | 0.0542 | 0.0406 | 0.0143 | 0.0625 |
| signal:seed=4 | 2 | signal | 0.0604 | 0.0376 | 0.0131 | 0.0603 |
| kuhn:4 | 2 | classic | 0.0625 | 0.0312 | 0.013 | 0.0312 |
| matrix:seed=27 | 1 | matrix | 3.54e-19 | 0 | 0.0121 | 0.23 |

