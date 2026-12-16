# E8: choosing the guess from the probed noise

**The probe's variance-to-signal ratio against `/predict`'s ratio to `/guess:base:0.3`**, selection games (positive: the baseline's guess was better)

| Game | Variance / signal | `/predict` over `/guess:base:0.3` |
|---|---|---|
| `matrix:seed=28` | 0 | 0.74 |
| `matrix:seed=38` | 0 | 0.30 |
| `duel:seed=903+drop:0.5:854` | 1 | 1.26 |
| `kuhn+mistake:15:0.25:971` | 3 | 0.65 |
| `duel:seed=24` | 9 | 1.10 |
| `kuhn` | 13 | 0.86 |
| `kuhn:3` | 13 | 0.86 |
| `kuhn:5` | 25 | 0.81 |
| `signal:seed=72` | 41 | 0.82 |
| `signal:seed=60` | 65 | 0.96 |
| `kuhn:8` | 65 | 1.30 |
| `kuhn:13` | 101 | 1.06 |
| `signal:seed=1` | 235 | 1.01 |
| `leduc` | 689 | 1.13 |
| `leduc:ranks=3` | 689 | 1.13 |
| `duel:seed=27` | 910 | 1.02 |
| `goofspiel:4:order=random:info=bids:payoff=winloss` | 1220 | 1.07 |
| `liars-dice:sides=4:dice=1-1:wild=1` | 1287 | 1.14 |
| `leduc:suits=3` | 1393 | 1.05 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 1825 | 1.16 |
| `liars-dice:sides=3:dice=1-2:wild=1` | 2276 | 1.77 |
| `goofspiel:5:order=fixed:info=bids:payoff=points` | 2949 | 1.15 |
| `leduc:ranks=4` | 3671 | 1.13 |
| `leduc:ranks=6` | 9390 | 0.95 |
| `leduc:ranks=8` | 10539 | 0.99 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 21145 | 4.02 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 25351 | 3.17 |

Rank correlation over the 27 games: +0.59. On the held-out games: +0.59.

Chosen threshold, by the lowest geometric mean on the selection games: variance/signal 65 (`/predict` below it).

**Held out: 37 games, seeds 11-15** (ratio to the default; the two games also on E6's ladder left out)

| Choice | Geo. mean | 95% interval | Worst | Selection games |
|---|---|---|---|---|
| always `/predict` | 0.67 | 0.57–0.78 | 1.50 | 0.90 |
| always `/guess:base:0.3` | 0.81 | 0.72–0.91 | 1.40 | 0.84 |
| by the probe (T 65) | 0.66 | 0.56–0.76 | 1.26 | 0.77 |
| the better of the two, known afterwards | 0.62 | 0.53–0.72 | 1.26 | 0.76 |

The probe picks `/predict` on 24 of the 37 held-out games.

**Other thresholds** (geometric mean, and worst, of the ratio to the default)

| Threshold | Selection games | Held out | Held out, worst |
|---|---|---|---|
| 10 | 0.79 | 0.65 | 1.33 |
| 30 | 0.78 | 0.67 | 1.26 |
| 100 | 0.78 | 0.66 | 1.26 |
| 300 | 0.78 | 0.66 | 1.26 |
| 1000 | 0.79 | 0.66 | 1.41 |
| 3000 | 0.82 | 0.66 | 1.41 |
| 10000 | 0.82 | 0.67 | 1.50 |
| 20000 | 0.82 | 0.67 | 1.50 |
