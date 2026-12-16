# E5: new sampled algorithms against the default

The default is `dcfr:2:0.5:1`, outcome sampling (ε 0.6), the predictive baseline, batch 1,000. A ratio below 1 is better than the default. See experiments/e5.py for the candidates.

Panel (16 games): `leduc`, `kuhn`, `leduc:suits=3`, `liars-dice:sides=4:dice=1-1:wild=1`, `liars-dice:sides=3:dice=1-2:wild=1`, `goofspiel:5:order=fixed:info=bids:payoff=points`, `goofspiel:4:order=random:info=bids:payoff=winloss`, `signal:seed=72`, `signal:seed=1`, `signal:seed=60`, `duel:seed=24`, `duel:seed=27`, `matrix:seed=38`, `matrix:seed=28`, `duel:seed=903+drop:0.5:854`, `kuhn+mistake:15:0.25:971`

Held out (39 games): `leduc:bets=2-2`, `kuhn:6`, `leduc:cap=1`, `leduc:rounds=1`, `kuhn:4`, `ocp`, `liars-dice:sides=2:dice=1-1:wild=0`, `liars-dice:sides=2:dice=1-2:wild=0`, `liars-dice:sides=5:dice=1-1:wild=1`, `goofspiel:4:order=random:info=winners:payoff=winloss`, `goofspiel:4:order=random:info=winners:payoff=points`, `goofspiel:5:order=fixed:info=winners:payoff=points`, `goofspiel:4:order=random:info=bids:payoff=points`, `goofspiel:4:order=fixed:info=winners:payoff=winloss`, `goofspiel:5:order=fixed:info=winners:payoff=winloss`, `signal:seed=47`, `signal:seed=57`, `signal:seed=15`, `signal:seed=43`, `signal:seed=54`, `signal:seed=3`, `duel:seed=2`, `duel:seed=53`, `duel:seed=14`, `duel:seed=67`, `duel:seed=19`, `duel:seed=34`, `matrix:seed=22`, `matrix:seed=26`, `matrix:seed=34`, `matrix:seed=30`, `matrix:seed=21`, `matrix:seed=4`, `kuhn:6+skew:2:422`, `leduc+reveal:0.1+dup:2:0.5:930`, `signal:seed=554+mistake:30:1:257`, `goofspiel:4:info=winners+skew:1:868`, `signal:seed=392+mistake:30:1:590`, `duel:seed=932+reveal:0.7`

**Rung 1: 16 games, 3 seeds at 3×10^7 nodes**

| Candidate | Ratio to default (geo. mean) | Median | Ahead on | Worst |
|---|---|---|---|---|
| predict/guess:base @1000 | 0.67 | 0.72 | 94% | 1.28 |
| predict/guess:prev:0.3:0.5 @1000 | 0.69 | 0.72 | 94% | 1.19 |
| predict/guess:prev:0.3 @1000 | 0.71 | 0.71 | 100% | 0.99 |
| predict/guess:base:0.3 @1000 | 0.71 | 0.73 | 100% | 0.92 |
| predict/guess:prev @1000 | 0.72 | 0.78 | 88% | 1.48 |
| predict/guess:prev @100 | 0.73 | 0.84 | 75% | 1.05 |
| predict/guess:prev:0.3 @100 | 0.74 | 0.78 | 81% | 1.03 |
| predict/guess:base:0.3 @100 | 0.76 | 0.83 | 100% | 0.97 |
| predict/guess:cur:1:0.3 @1000 | 0.76 | 0.81 | 81% | 1.15 |
| es predict | 0.79 | 0.81 | 81% | 1.63 |
| predict/guess:prev:0.1 @100 | 0.80 | 0.87 | 88% | 1.44 |
| predict/guess:cur:1:0.3 @100 | 0.80 | 0.95 | 62% | 1.16 |
| default @10000 | 0.81 | 0.85 | 88% | 1.13 |
| predict @1000 | 0.81 | 0.83 | 75% | 1.68 |
| predict/guess:prev:0.1 @1000 | 0.83 | 0.84 | 81% | 1.42 |
| predict/guess:base @100 | 0.84 | 0.86 | 69% | 1.25 |
| predict @100 | 0.86 | 0.86 | 69% | 2.61 |
| predict/guess:prev:0.3:0.5 @100 | 0.89 | 0.94 | 81% | 1.54 |
| pcfr+/guess:base | 0.91 | 0.94 | 69% | 1.78 |
| pcfr+/guess:prev:0.3 | 0.93 | 0.97 | 56% | 1.34 |
| local @100 | 0.94 | 0.99 | 50% | 1.48 |
| default @100 | 0.94 | 1.00 | 50% | 1.17 |
| auto:1 | 0.94 | 0.98 | 50% | 1.26 |
| local @1 | 0.95 | 0.97 | 56% | 1.26 |
| local @1000 | 0.95 | 1.00 | 44% | 1.14 |
| pcfr+/guess:base:0.3 | 0.96 | 1.00 | 56% | 1.51 |
| auto:10 | 0.96 | 0.98 | 69% | 1.24 |
| default | 1.00 | 1.00 | 0% | 1.00 |
| auto:100 | 1.03 | 1.03 | 31% | 1.53 |
| floor:10 | 1.06 | 0.99 | 56% | 1.80 |
| plus/floor:3 | 1.06 | 1.07 | 38% | 1.66 |
| linear | 1.13 | 1.13 | 31% | 1.79 |
| linear/local | 1.14 | 1.17 | 25% | 1.64 |
| pcfr+ | 1.14 | 1.02 | 50% | 6.79 |
| plus/floor:1 | 1.17 | 1.17 | 25% | 1.85 |
| floor:1 | 1.18 | 1.17 | 31% | 1.87 |
| floor:3 | 1.20 | 1.16 | 25% | 2.08 |
| pdcfr+/guess:prev:0.3 | 1.22 | 1.33 | 12% | 1.87 |
| es predict/guess:base | 1.24 | 1.00 | 50% | 21.75 |
| es default | 1.25 | 1.18 | 19% | 2.20 |
| cfr | 1.25 | 1.21 | 25% | 2.76 |
| floor:0.3 | 1.25 | 1.32 | 38% | 2.25 |
| pdcfr+/guess:base:0.3 | 1.28 | 1.24 | 38% | 2.56 |
| plus | 1.28 | 1.39 | 31% | 2.29 |
| es predict/guess:prev:0.3 | 1.29 | 1.06 | 44% | 7.86 |
| dcfr/local | 1.29 | 1.32 | 12% | 2.31 |
| es local @1 | 1.35 | 1.24 | 25% | 2.49 |
| mmd @1 | 1.75 | 1.31 | 25% | 19.57 |
| mmd-moving @100 | 2.19 | 2.01 | 19% | 13.61 |
| mmd @100 | 4.88 | 3.03 | 0% | 100.46 |
| mmd:3:1 @100 | 5.87 | 3.99 | 0% | 93.32 |
| es mmd @100 | 8.97 | 5.57 | 0% | 163.89 |
| mmd @1000 | 12.25 | 9.34 | 0% | 232.97 |
| mmd:0.3:0.3 @100 | 21.13 | 12.61 | 0% | 610.05 |

**Rung 2: the best 15 and the references, 5 seeds at 10^8 nodes**

| Candidate | Ratio to default (geo. mean) | Median | Ahead on | Worst |
|---|---|---|---|---|
| predict @1000 | 0.77 | 0.77 | 88% | 1.29 |
| predict/guess:prev:0.3 @100 | 0.79 | 0.94 | 75% | 1.15 |
| predict/guess:base @1000 | 0.81 | 0.88 | 75% | 1.13 |
| predict/guess:base:0.3 @1000 | 0.81 | 0.81 | 88% | 1.21 |
| predict/guess:base:0.3 @100 | 0.84 | 0.98 | 62% | 1.16 |
| predict/guess:cur:1:0.3 @1000 | 0.84 | 0.90 | 75% | 1.24 |
| predict/guess:prev:0.3 @1000 | 0.85 | 0.82 | 88% | 1.28 |
| predict/guess:prev @1000 | 0.87 | 0.85 | 62% | 1.42 |
| predict/guess:prev:0.3:0.5 @1000 | 0.87 | 0.86 | 75% | 1.45 |
| predict/guess:cur:1:0.3 @100 | 0.88 | 1.02 | 44% | 1.27 |
| predict/guess:prev:0.1 @1000 | 0.90 | 0.88 | 75% | 2.14 |
| predict/guess:prev:0.1 @100 | 0.91 | 0.95 | 62% | 1.34 |
| predict/guess:prev @100 | 0.93 | 0.98 | 56% | 1.28 |
| predict/guess:base @100 | 0.96 | 0.95 | 69% | 1.46 |
| default @10000 | 0.98 | 0.97 | 62% | 1.18 |
| default | 1.00 | 1.00 | 0% | 1.00 |
| es predict | 1.01 | 1.11 | 44% | 1.45 |
| pcfr+ | 1.26 | 1.35 | 25% | 2.21 |
| cfr | 1.36 | 1.39 | 12% | 2.59 |
| es default | 1.38 | 1.34 | 19% | 2.50 |

Rank correlation of rung 1's means with rung 2's, over the 20 in both: 0.68

**Confirmation: 39 held-out games, seeds 11-15 at 10^8 nodes**

`predict @1000` (marked *) was added after the planned stages had run: it was a reference, so the plan kept it out of confirmation, though it led rung 2. The last two columns compare each finalist with it.

| Candidate | Ratio to default | 95% interval | Ahead on | Worst | Best | Ratio to `predict @1000` | 95% interval |
|---|---|---|---|---|---|---|---|
| predict @1000* | 0.71 | 0.59–0.85 | 82% | 4.17 | 0.17 | – | – |
| predict/guess:cur:1:0.3 @1000 | 0.75 | 0.63–0.88 | 77% | 2.38 | 0.16 | 1.06 | 0.94–1.21 |
| predict/guess:base:0.3 @1000 | 0.81 | 0.72–0.90 | 74% | 1.40 | 0.30 | 1.15 | 0.96–1.37 |
| predict/guess:prev:0.3 @100 | 0.81 | 0.72–0.91 | 69% | 1.57 | 0.29 | 1.15 | 0.98–1.30 |
| predict/guess:base:0.3 @100 | 0.85 | 0.75–0.96 | 56% | 1.46 | 0.26 | 1.21 | 1.04–1.40 |
| predict/guess:base @1000 | 0.92 | 0.83–1.03 | 79% | 2.99 | 0.53 | 1.30 | 1.04–1.64 |

**Confirmation by family** (geometric-mean ratio to the default)

| Candidate | classic | dice | duel | goofspiel | matrix | signal | transformed |
|---|---|---|---|---|---|---|---|
| predict @1000 | 0.76 | 1.61 | 0.51 | 0.96 | 0.33 | 0.64 | 1.03 |
| predict/guess:base @1000 | 0.80 | 0.87 | 1.33 | 0.89 | 1.04 | 0.66 | 0.94 |
| predict/guess:base:0.3 @100 | 0.96 | 1.24 | 0.89 | 0.95 | 0.48 | 0.91 | 0.91 |
| predict/guess:base:0.3 @1000 | 0.75 | 0.99 | 0.80 | 0.98 | 0.70 | 0.65 | 0.93 |
| predict/guess:cur:1:0.3 @1000 | 0.83 | 1.15 | 0.66 | 0.95 | 0.37 | 0.76 | 0.96 |
| predict/guess:prev:0.3 @100 | 0.93 | 0.67 | 0.62 | 1.12 | 0.50 | 0.91 | 1.05 |

**Which output scored, in confirmation** (share of runs where the last iterate beat the average)

- `dcfr:2:0.5:1` `os:0.6/predict` batch 1000: 0% of 195 runs
- `dcfr:2:0.5:1/predict` `os:0.6/predict` batch 1000: 0% of 195 runs
- `dcfr:2:0.5:1/predict/guess:base` `os:0.6/predict` batch 1000: 0% of 195 runs
- `dcfr:2:0.5:1/predict/guess:base:0.3` `os:0.6/predict` batch 100: 0% of 195 runs
- `dcfr:2:0.5:1/predict/guess:base:0.3` `os:0.6/predict` batch 1000: 0% of 195 runs
- `dcfr:2:0.5:1/predict/guess:cur:1:0.3` `os:0.6/predict` batch 1000: 1% of 195 runs
- `dcfr:2:0.5:1/predict/guess:prev:0.3` `os:0.6/predict` batch 100: 0% of 195 runs
