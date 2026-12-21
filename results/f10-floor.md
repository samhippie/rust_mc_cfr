# Topic 10 follow-up 3: the fit's floor with the guess's scale fixed

Written by `analysis/f10_floor.py` from `results/f10-floor-infosets.csv.gz`, `f10-floor-identical.csv.gz` and `f10-noise3.csv.gz` (definitions in its docstring and `analysis/f10_common.py`).

## The model (`experiments/f10_models.py noise3`)

One two-action infoset, a white push, S held; true g = 1/S. Pooled fit over S and the running clipped k over S (median), with the white-push floor at the fixed theta, or at the median theta for the adaptive rule (theta = min(1, max(0, 0.6/g - 1/2))).

| theta | push sd | S | true g | pooled fit / S | running k / S | median theta | floor at that theta | pooled / floor |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.01 | 2 | 0.5 | 0.503 | 0.846 | 1.00 | 0.40 | 1.256 |
| 1.0 | 0.01 | 5 | 0.2 | 0.436 | 0.869 | 1.00 | 0.40 | 1.090 |
| 1.0 | 0.01 | 20 | 0.05 | 0.406 | 0.877 | 1.00 | 0.40 | 1.015 |
| 1.0 | 0.01 | 100 | 0.01 | 0.399 | 0.898 | 1.00 | 0.40 | 0.996 |
| 1.0 | 0.01 | 500 | 0.002 | 0.397 | 0.882 | 1.00 | 0.40 | 0.993 |
| 1.0 | 0.01 | 2000 | 0.0005 | 0.397 | 0.880 | 1.00 | 0.40 | 0.992 |
| 0.5 | 0.01 | 2 | 0.5 | 0.701 | 1.273 | 0.50 | 0.60 | 1.168 |
| 0.5 | 0.01 | 5 | 0.2 | 0.637 | 1.229 | 0.50 | 0.60 | 1.062 |
| 0.5 | 0.01 | 20 | 0.05 | 0.607 | 1.263 | 0.50 | 0.60 | 1.011 |
| 0.5 | 0.01 | 100 | 0.01 | 0.599 | 1.288 | 0.50 | 0.60 | 0.998 |
| 0.5 | 0.01 | 500 | 0.002 | 0.597 | 1.269 | 0.50 | 0.60 | 0.996 |
| 0.5 | 0.01 | 2000 | 0.0005 | 0.597 | 1.267 | 0.50 | 0.60 | 0.995 |
| 0.0 | 0.01 | 2 | 0.5 | 1.143 | 2.021 | 0.00 | 1.00 | 1.143 |
| 0.0 | 0.01 | 5 | 0.2 | 1.058 | 1.992 | 0.00 | 1.00 | 1.058 |
| 0.0 | 0.01 | 20 | 0.05 | 1.015 | 1.938 | 0.00 | 1.00 | 1.015 |
| 0.0 | 0.01 | 100 | 0.01 | 1.004 | 1.929 | 0.00 | 1.00 | 1.004 |
| 0.0 | 0.01 | 500 | 0.002 | 1.002 | 1.955 | 0.00 | 1.00 | 1.002 |
| 0.0 | 0.01 | 2000 | 0.0005 | 1.001 | 1.941 | 0.00 | 1.00 | 1.001 |
| adaptive | 0.01 | 2 | 0.5 | 1.129 | 2.004 | 0.00 | 1.00 | 1.129 |
| adaptive | 0.01 | 5 | 0.2 | 1.039 | 1.971 | 0.00 | 1.00 | 1.039 |
| adaptive | 0.01 | 20 | 0.05 | 0.994 | 1.920 | 0.00 | 1.00 | 0.994 |
| adaptive | 0.01 | 100 | 0.01 | 0.980 | 1.908 | 0.00 | 1.00 | 0.980 |
| adaptive | 0.01 | 500 | 0.002 | 0.975 | 1.914 | 0.00 | 1.00 | 0.975 |
| adaptive | 0.01 | 2000 | 0.0005 | 0.975 | 1.902 | 0.00 | 1.00 | 0.975 |

At S of 20 or more (both push sizes): pooled / floor theta 1.0: 0.992 to 1.015; theta 0.5: 0.995 to 1.011; theta 0.0: 1.001 to 1.015; theta adaptive: 0.975 to 0.994. The adaptive rule's theta sits at 0 in every run (median theta 0.00 at most): the running clipped k reads about 2 S on a white push, above 2C = 1.2, so gainp turns the guess off.

## The identity behind topic 10's lab match

gainp holds theta at C/g - 1/2 (C = 0.6; within [0, 1]). The floor at that theta, as a function of g:

| g | theta = 0.6/g - 1/2 | white floor at theta | floor / g |
|---|---|---|---|
| 0.3 | 1.000 | 0.400 | 1.333 |
| 0.4 | 1.000 | 0.400 | 1.000 |
| 0.5 | 0.700 | 0.503 | 1.006 |
| 0.6 | 0.500 | 0.600 | 1.000 |
| 0.7 | 0.357 | 0.689 | 0.984 |
| 0.8 | 0.250 | 0.769 | 0.962 |
| 0.9 | 0.167 | 0.840 | 0.933 |
| 1.0 | 0.100 | 0.902 | 0.902 |
| 1.2 | 0.000 | 1.000 | 0.833 |

So wherever the hold sets an infoset's theta (g from 0.4 to 1.2), comparing its running g with the floor at its own theta compares g with a function of g that is within 4% of g from 0.4 to 0.8. That comparison cannot fail there.

## The lab (`lab cycle`, 3,000 + 100, `experiments/f10_cycle.py floor`)

F1 and F5 (the gain only read, the pace's LO at 1e-300) against plain `pdcfr+` and `pdcfr+/guess:cur:1:0.5`: identical in 12 of 12 windows (sigma, instant and regret in every row).

Per game, rule and copy, over the infosets that move on 10 or more passes: the median pooled fit over S, the median running k over S (g_run), the median theta, the medians of the white floor and of the floor with each infoset's own lag autocorrelations (push), and the median of pooled / white.

| game | rule | copy | infosets | pooled / S | g_run | theta | white floor | push floor | pooled / white | g_run / white | pooled within 10% of white |
|---|---|---|---|---|---|---|---|---|---|---|---|
| leduc:bets=2-2 | A0 | unscaled | 58 | 0.353 | 1.05 | 0.0692 | 0.932 | 0.404 | 0.482 | 1.13 | 3% |
| leduc:bets=2-2 | A0 | x1.0000000001 | 59 | 0.509 | 1.35 | 0 | 1 | 0.447 | 0.579 | 1.35 | 3% |
| leduc:bets=2-2 | AL | unscaled | 57 | 0.183 | 0.593 | 0.51 | 0.594 | 0.155 | 0.345 | 1 | 5% |
| leduc:bets=2-2 | AL | x1.0000000001 | 56 | 0.39 | 0.64 | 0.445 | 0.632 | 0.206 | 0.549 | 1 | 7% |
| leduc:bets=2-2 | F1 | unscaled | 59 | 0.000673 | 0.0232 | 1 | 0.4 | -0.000459 | 0.00168 | 0.058 | 0% |
| leduc:bets=2-2 | F1 | x1.0000000001 | 59 | 0.000561 | 0.0218 | 1 | 0.4 | -6.44e-05 | 0.0014 | 0.0544 | 0% |
| leduc:bets=2-2 | F5 | unscaled | 58 | 0.00239 | 0.0895 | 0.5 | 0.6 | 4.47e-06 | 0.00398 | 0.149 | 0% |
| leduc:bets=2-2 | F5 | x1.0000000001 | 58 | 0.274 | 0.261 | 0.5 | 0.6 | 0.102 | 0.456 | 0.434 | 2% |
| leduc:bets=2-2 | F1L | unscaled | 86 | 0.661 | 0.67 | 1 | 0.4 | 0.665 | 1.65 | 1.67 | 5% |
| leduc:bets=2-2 | F1L | x1.0000000001 | 83 | 0.664 | 0.673 | 1 | 0.4 | 0.664 | 1.66 | 1.68 | 2% |
| leduc:bets=2-2 | F5L | unscaled | 80 | 0.775 | 0.946 | 0.5 | 0.6 | 0.787 | 1.29 | 1.58 | 15% |
| leduc:bets=2-2 | F5L | x1.0000000001 | 63 | 0.862 | 0.996 | 0.5 | 0.6 | 0.885 | 1.44 | 1.66 | 5% |
| duel:seed=24 | A0 | unscaled | 4 | 1.41 | 2.06 | 0 | 1 | 1.52 | 1.41 | 2.06 | 0% |
| duel:seed=24 | A0 | x1.0000000001 | 4 | 1.31 | 2.23 | 0 | 1 | 1.5 | 1.31 | 2.23 | 0% |
| duel:seed=24 | AL | unscaled | 4 | 1.04 | 0.767 | 0.347 | 0.724 | 1.09 | 1.47 | 1.05 | 0% |
| duel:seed=24 | AL | x1.0000000001 | 4 | 0.862 | 0.407 | 0.771 | 0.488 | 0.742 | 1.58 | 0.797 | 25% |
| duel:seed=24 | F1 | unscaled | 3 | -0.000183 | 4.97e-05 | 1 | 0.4 | -4.76e-09 | -0.000457 | 0.000124 | 0% |
| duel:seed=24 | F1 | x1.0000000001 | 3 | -0.000183 | 4.97e-05 | 1 | 0.4 | -4.76e-09 | -0.000457 | 0.000124 | 0% |
| duel:seed=24 | F5 | unscaled | 4 | 1.15 | 1.18 | 0.5 | 0.6 | 0.999 | 1.92 | 1.97 | 0% |
| duel:seed=24 | F5 | x1.0000000001 | 4 | 1.15 | 1.18 | 0.5 | 0.6 | 0.999 | 1.92 | 1.97 | 0% |
| duel:seed=24 | F1L | unscaled | 4 | 0.745 | 0.762 | 1 | 0.4 | 0.666 | 1.86 | 1.91 | 0% |
| duel:seed=24 | F1L | x1.0000000001 | 0 | | | | | | | | |
| duel:seed=24 | F5L | unscaled | 4 | 1.27 | 0.762 | 0.5 | 0.6 | 0.975 | 2.12 | 1.27 | 0% |
| duel:seed=24 | F5L | x1.0000000001 | 4 | 0.925 | 0.623 | 0.5 | 0.6 | 0.825 | 1.54 | 1.04 | 0% |
| duel:seed=56 | A0 | unscaled | 6 | 1.04 | 1.3 | 0.195 | 0.833 | 1.42 | 1.29 | 1.47 | 17% |
| duel:seed=56 | A0 | x1.0000000001 | 6 | 0.704 | 2.12 | 0 | 1 | 1.35 | 0.813 | 2.12 | 0% |
| duel:seed=56 | AL | unscaled | 5 | 0.738 | 0.55 | 0.591 | 0.552 | 0.809 | 1.34 | 0.998 | 0% |
| duel:seed=56 | AL | x1.0000000001 | 6 | 0.365 | 0.481 | 0.74 | 0.49 | 0.474 | 0.649 | 0.982 | 0% |
| duel:seed=56 | F1 | unscaled | 6 | -0.00214 | 1.5e-14 | 1 | 0.4 | -4.16e-07 | -0.00535 | 3.75e-14 | 0% |
| duel:seed=56 | F1 | x1.0000000001 | 6 | -0.00214 | 1.5e-14 | 1 | 0.4 | -4.16e-07 | -0.00535 | 3.75e-14 | 0% |
| duel:seed=56 | F5 | unscaled | 6 | 0.00637 | 0.00632 | 0.5 | 0.6 | 1.78e-09 | 0.0106 | 0.0105 | 0% |
| duel:seed=56 | F5 | x1.0000000001 | 6 | 0.00637 | 0.00632 | 0.5 | 0.6 | 1.78e-09 | 0.0106 | 0.0105 | 0% |
| duel:seed=56 | F1L | unscaled | 6 | 0.736 | 0.646 | 1 | 0.4 | 0.617 | 1.84 | 1.61 | 0% |
| duel:seed=56 | F1L | x1.0000000001 | 6 | 0.707 | 0.664 | 1 | 0.4 | 0.592 | 1.77 | 1.66 | 0% |
| duel:seed=56 | F5L | unscaled | 6 | 0.946 | 0.682 | 0.5 | 0.6 | 0.86 | 1.58 | 1.14 | 0% |
| duel:seed=56 | F5L | x1.0000000001 | 6 | 0.891 | 0.737 | 0.5 | 0.6 | 0.829 | 1.48 | 1.23 | 0% |

Rules: A0 = gainp (adaptive); AL = gainp + E17's lift (adaptive; topic 10's check); F1 = theta 1 fixed; F5 = theta 0.5 fixed; F1L = theta 1 fixed + lift; F5L = theta 0.5 fixed + lift.

## Pooled over the three games (each copy separately)

| rule | copy | infosets | pooled / S, median (IQR) | pooled / white, median | within 10% of white | g_run / white, median | c1, median | pooled / push, median | within 10% of push |
|---|---|---|---|---|---|---|---|---|---|
| A0 | unscaled | 68 | 0.513 (0.0562 to 1.48) | 0.622 | 4% | 1.23 | 0.01 | 0.972 | 38% |
| A0 | x1.0000000001 | 69 | 0.579 (0.109 to 1.5) | 0.71 | 3% | 1.48 | 0.07 | 0.989 | 41% |
| AL | unscaled | 66 | 0.215 (0.104 to 0.899) | 0.434 | 5% | 1 | 0.85 | 0.989 | 29% |
| AL | x1.0000000001 | 66 | 0.413 (0.192 to 0.678) | 0.63 | 8% | 1 | 0.79 | 1.23 | 15% |
| F1 | unscaled | 68 | 0.000406 (-8.66e-06 to 0.00136) | 0.00101 | 0% | 0.0277 | 1.00 | -0.162 | 0% |
| F1 | x1.0000000001 | 68 | 0.000386 (-0.000108 to 0.0014) | 0.000966 | 0% | 0.0314 | 1.00 | -0.259 | 0% |
| F5 | unscaled | 68 | 0.00389 (-0.00189 to 0.0108) | 0.00649 | 0% | 0.148 | 1.00 | -0.304 | 0% |
| F5 | x1.0000000001 | 68 | 0.252 (0.0382 to 0.755) | 0.42 | 1% | 0.407 | 0.94 | 0.999 | 24% |
| F1L | unscaled | 96 | 0.663 (0.622 to 0.675) | 1.66 | 4% | 1.68 | -0.98 | 0.999 | 65% |
| F1L | x1.0000000001 | 89 | 0.664 (0.635 to 0.678) | 1.66 | 2% | 1.68 | -0.94 | 1 | 60% |
| F5L | unscaled | 90 | 0.837 (0.556 to 0.976) | 1.39 | 13% | 1.57 | -0.39 | 1 | 44% |
| F5L | x1.0000000001 | 73 | 0.873 (0.599 to 0.963) | 1.45 | 4% | 1.64 | -0.54 | 1 | 51% |

