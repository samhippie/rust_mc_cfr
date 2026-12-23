# Topic 35: the new sampled rule on unused games

## Choosing C

Half B (80 unsettled games) and topic 34's 90 settled ones, 8 seeds, 10^7 nodes. Gains over the recommended rule.

| Hold | Unsettled | Settled | Both kinds equally |
|---|---|---|---|
| A (hold 10) | 3.37 (3.02 to 3.76) | 2.94 (2.23 to 3.98) | 3.15 |
| C = 0.03 | 3.73 (3.31 to 4.23) | 2.24 (1.69 to 3.04) | 2.89 |
| C = 0.1 | 4.27 (3.74 to 4.89) | 2.43 (1.83 to 3.31) | 3.22 |
| C = 0.3 | 4.61 (4.05 to 5.26) | 2.46 (1.84 to 3.42) | 3.37 |
| C = 1 | 4.56 (4.06 to 5.15) | 2.35 (1.79 to 3.16) | 3.27 |

Best C: **C = 0.3**.

## New games

120 unsettled and 60 settled games, 16 seeds, 10^7 nodes.

**Average strategy**

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| **P1** A over the recommended rule, unsettled | **3.37 (3.09 to 3.69)** | 3.38 | 1 of 120 | 1 | 1.35x, `duel:seed=3759` |
| **P1** A over the recommended rule, settled | **3.28 (2.23 to 5.01)** | 1.64 | 9 of 60 | 2 | 3.19x, `duel:seed=4477+skew:1:2436` |
| **P1** A over the recommended rule, all | **3.34 (2.90 to 3.89)** | 2.71 | 10 of 180 | 3 | 3.19x, `duel:seed=4477+skew:1:2436` |
| **P2** B over A, unsettled | **1.44 (1.36 to 1.52)** | 1.35 | 17 of 120 | 1 | 2.52x, `duel:seed=2540` |
| **P2** B over A, settled | **0.86 (0.80 to 0.93)** | 0.92 | 38 of 60 | 12 | 2.84x, `duel:seed=6368` |
| **P2** B over A, all | **1.21 (1.15 to 1.28)** | 1.11 | 55 of 180 | 13 | 2.84x, `duel:seed=6368` |
| B over the recommended rule, unsettled | **4.84 (4.34 to 5.42)** | 4.72 | 0 of 120 | 0 | 0.82x, `duel:seed=2540` |
| B over the recommended rule, settled | **2.82 (1.94 to 4.26)** | 1.45 | 12 of 60 | 0 | 1.85x, `duel:seed=4477+skew:1:2436` |
| B over the recommended rule, all | **4.04 (3.49 to 4.72)** | 3.15 | 12 of 180 | 0 | 1.85x, `duel:seed=4477+skew:1:2436` |

**Better of average and last strategy, cut at 10^-12 of the range**

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| **P1** A over the recommended rule, unsettled | **3.61 (3.17 to 4.19)** | 3.41 | 1 of 120 | 1 | 1.35x, `duel:seed=3759` |
| **P1** A over the recommended rule, settled | **2.43 (1.42 to 4.57)** | 1.00 | 0 of 60 | 0 | 1.00x, `duel:seed=1618+depth:5` |
| **P1** A over the recommended rule, all | **3.16 (2.56 to 3.98)** | 2.63 | 1 of 180 | 1 | 1.35x, `duel:seed=3759` |
| **P2** B over A, unsettled | **1.47 (1.38 to 1.57)** | 1.37 | 17 of 120 | 1 | 2.52x, `duel:seed=2540` |
| **P2** B over A, settled | **1.00 (0.94 to 1.06)** | 1.00 | 2 of 60 | 0 | 6.61x, `signal:seed=2822` |
| **P2** B over A, all | **1.29 (1.23 to 1.36)** | 1.09 | 19 of 180 | 1 | 6.61x, `signal:seed=2822` |
| B over the recommended rule, unsettled | **5.29 (4.51 to 6.39)** | 4.89 | 0 of 120 | 0 | 0.82x, `duel:seed=2540` |
| B over the recommended rule, settled | **2.43 (1.39 to 4.64)** | 1.00 | 1 of 60 | 0 | 6.61x, `signal:seed=2822` |
| B over the recommended rule, all | **4.08 (3.27 to 5.23)** | 3.08 | 1 of 180 | 0 | 6.61x, `signal:seed=2822` |

Worse by 3 standard errors under A: `duel:seed=3759` (1.35x), `duel:seed=4477+skew:1:2436` (3.19x), `duel:seed=7699` (2.88x).

By family (A and B over the recommended rule):

| Family | Kind | Games | A | B |
|---|---|---|---|---|
| duel | unsettled | 30 | 2.61 | 3.51 |
| duel | settled | 20 | 1.37 | 1.21 |
| leduc | unsettled | 37 | 2.99 | 3.94 |
| leduc | settled | 5 | 6.88 | 7.93 |
| liars-dice | unsettled | 5 | 12.55 | 19.54 |
| liars-dice | settled | 9 | 7.79 | 4.63 |
| signal | unsettled | 48 | 3.77 | 5.99 |
| signal | settled | 26 | 4.12 | 3.75 |

## Size or visits

Unsettled games. Visits: of the median chance node in the run's budget, expected.

| Tree nodes | Games and budgets | A | B |
|---|---|---|---|
| 0 to 100 | 3 | 3.35 (2.17 to 5.18) | 2.28 (1.48 to 3.51) |
| 100 to 500 | 24 | 5.05 (4.03 to 6.36) | 8.73 (6.90 to 11.10) |
| 500 to 3,000 | 44 | 3.64 (3.15 to 4.19) | 6.44 (5.60 to 7.46) |
| 3,000 to 10,000 | 34 | 2.72 (2.44 to 3.04) | 3.22 (2.83 to 3.68) |
| above 10,000 | 37 | 2.84 (2.01 to 4.32) | 3.00 (2.11 to 4.62) |

| Visits of the median chance node | Games and budgets | A | B |
|---|---|---|---|
| 0 to 30 | 6 | 1.59 (1.30 to 1.99) | 1.62 (1.32 to 2.03) |
| 30 to 300 | 9 | 2.29 (1.74 to 3.10) | 2.53 (1.98 to 3.38) |
| 300 to 3,000 | 17 | 2.20 (1.93 to 2.49) | 2.49 (2.12 to 2.91) |
| 3,000 to 30,000 | 54 | 2.57 (2.30 to 2.87) | 3.32 (2.92 to 3.80) |
| 30,000 to 300,000 | 9 | 5.36 (2.65 to 13.28) | 6.26 (3.53 to 15.21) |
| above 300,000 | 47 | 5.75 (4.62 to 7.57) | 10.14 (8.11 to 13.26) |

Rank correlation of the gain on the new unsettled games with:

|  | tree nodes | visits of the median chance node | chance's share of the variance |
|---|---|---|---|
| A | -0.47 | 0.51 | -0.34 |
| B | -0.58 | 0.68 | -0.43 |

The same with the other of the two held fixed (partial rank correlation): A: size -0.14, visits 0.26; B: size -0.12, visits 0.45.

The larger games with ten times the budget: A gains more in 9 of 11, B in 10.

## Larger games

4 seeds.

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| A over the recommended rule, 10^7 nodes | **2.47 (1.39 to 6.14)** | 1.47 | 0 of 11 | 0 | 0.92x, `goofspiel:5+noise:0.1:5527` |
| A over the recommended rule, 10^8 nodes | **4.37 (1.86 to 14.31)** | 1.97 | 0 of 11 | 0 | 0.71x, `leduc:ranks=4:rounds=3:cap=1` |
| B over the recommended rule, 10^7 nodes | **2.55 (1.45 to 6.16)** | 1.52 | 0 of 11 | 0 | 0.88x, `goofspiel:5+noise:0.1:5527` |
| B over the recommended rule, 10^8 nodes | **4.86 (2.05 to 16.43)** | 2.29 | 0 of 11 | 0 | 0.68x, `duel:seed=5096:stages=3:types=4` |
| B over A, 10^7 nodes | **1.04 (1.01 to 1.06)** | 1.02 | 3 of 11 | 0 | 1.01x, `duel:seed=6410:stages=4` |
| B over A, 10^8 nodes | **1.11 (1.01 to 1.23)** | 1.05 | 3 of 11 | 0 | 1.24x, `liars-dice:sides=3:dice=2-2` |

| Game | Tree nodes | Visits at 10^8 | Recommended rule's NashConv at 10^8 | A at 10^7 | A at 10^8 | B at 10^7 | B at 10^8 |
|---|---|---|---|---|---|---|---|
| `leduc:ranks=7:cap=1` | 60,607 | 18,940 | 1.2e-02 | 1.53 | 1.85 | 1.52 | 1.92 |
| `leduc:ranks=4:rounds=3:cap=1` | 145,657 | 2,288 | 2.4e-02 | 1.47 | 1.40 | 1.64 | 1.55 |
| `leduc:ranks=7:table=4127` | 166,531 | 11,138 | 2.8e-02 | 1.63 | 2.32 | 1.65 | 2.36 |
| `liars-dice:sides=5:dice=1-1+skew:1:4410` | 51,176 | 2,611,230 | 5.5e-02 | 257.26 | 1931.34 | 254.50 | 3180.87 |
| `liars-dice:sides=3:dice=2-2` | 294,877 | 1,141,571 | 6.1e-01 | 3.91 | 20.42 | 4.14 | 16.43 |
| `goofspiel:4:order=random:info=winners+noise:0.1:7121` | 68,245 | 272 | 6.8e-03 | 1.61 | 1.59 | 1.82 | 2.29 |
| `goofspiel:5+noise:0.1:5527` | 74,157 | 76 | 9.0e-03 | 1.08 | 1.55 | 1.13 | 2.07 |
| `duel:seed=5096:stages=3:types=4` | 322,049 | 193 | 1.2e-02 | 1.19 | 1.50 | 1.21 | 1.48 |
| `duel:seed=6410:stages=4` | 699,476 | 3 | 3.9e-02 | 1.43 | 2.79 | 1.41 | 2.93 |
| `signal:seed=9058:rounds=2:ranks=6` | 134,947 | 10,308 | 6.2e-03 | 1.30 | 2.33 | 1.35 | 2.48 |
| `signal:seed=3829:ranks=9` | 371,791 | 6,674 | 4.1e-02 | 1.44 | 1.97 | 1.47 | 1.94 |

## Where the gain comes from (added after seeing the above; no verdict)

The variant for noisy games is `/predict/guess:base:0.3`, the plain old default `dcfr:2:0.5:1`, both with ordinary draws.

**New games**, 8 seeds for the two references

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| The noisy variant over the recommended rule, unsettled | **0.87 (0.81 to 0.92)** | 0.95 | 81 of 120 | 20 | 11.59x, `duel:seed=8576` |
| The noisy variant over the recommended rule, settled | **1.03 (0.95 to 1.12)** | 1.00 | 32 of 60 | 1 | 2.93x, `liars-dice:sides=3:dice=1-1:wild=0+drop:0.5:6052` |
| The noisy variant over the recommended rule, dice | **1.29 (0.96 to 1.75)** | 1.13 | 4 of 14 | 1 | 2.93x, `liars-dice:sides=3:dice=1-1:wild=0+drop:0.5:6052` |
| The noisy variant over the recommended rule, all but dice | **0.89 (0.85 to 0.93)** | 0.95 | 109 of 166 | 20 | 11.59x, `duel:seed=8576` |
| A over the noisy variant, unsettled | **3.84 (3.49 to 4.23)** | 3.92 | 0 of 120 | 0 | 0.86x, `leduc:ranks=4:cap=1+mistake:100:0.5:8823` |
| A over the noisy variant, settled | **3.11 (2.10 to 4.71)** | 1.87 | 10 of 60 | 1 | 6.51x, `duel:seed=4477+skew:1:2436` |
| A over the noisy variant, dice | **7.19 (3.91 to 14.79)** | 4.94 | 0 of 14 | 0 | 0.75x, `liars-dice:sides=2:dice=1-1:wild=1+dup:1:0.25:3639+drop:0.25:7763` |
| A over the noisy variant, all but dice | **3.38 (2.91 to 3.94)** | 3.08 | 10 of 166 | 1 | 6.51x, `duel:seed=4477+skew:1:2436` |
| B over the noisy variant, unsettled | **5.50 (4.93 to 6.14)** | 6.07 | 0 of 120 | 0 | 0.78x, `leduc:ranks=4:cap=1+mistake:100:0.5:8823` |
| B over the noisy variant, settled | **2.67 (1.84 to 4.01)** | 1.41 | 12 of 60 | 0 | 3.17x, `duel:seed=4477+skew:1:2436` |
| B over the noisy variant, dice | **6.12 (3.11 to 12.73)** | 5.38 | 3 of 14 | 0 | 1.17x, `liars-dice:sides=2:dice=1-1:wild=0+skew:2:5319` |
| B over the noisy variant, all but dice | **4.20 (3.60 to 4.93)** | 4.20 | 9 of 166 | 0 | 3.17x, `duel:seed=4477+skew:1:2436` |

A over the better of the two rules in each game: unsettled 3.17 (2.91 to 3.46), settled 2.79 (1.93 to 4.23), behind in 12 of 180.

A over the recommended rule without the dice games: unsettled 3.18 (2.94 to 3.44), settled 2.81 (1.88 to 4.44).

| New dice games | Gain |
|---|---|
| the plain old default over the recommended rule | 1.16 (0.93 to 1.52) |
| A over the plain old default | 7.98 (4.37 to 15.52) |

**Larger games**, gains over each game's best rule with ordinary draws (of the recommended one, the noisy variant and the plain old default), 4 seeds

| Game | Best ordinary rule, 10^7 | A | B | A over the plain old default | Best ordinary rule, 10^8 | A | B | A over the plain old default |
|---|---|---|---|---|---|---|---|---|
| `leduc:ranks=7:cap=1` | recommended | 1.53 | 1.52 | 1.59 | recommended | 1.85 | 1.92 | 2.02 |
| `leduc:ranks=4:rounds=3:cap=1` | noisy | 1.34 | 1.50 | 1.35 | recommended | 1.40 | 1.55 | 1.51 |
| `leduc:ranks=7:table=4127` | noisy | 1.51 | 1.52 | 1.58 | noisy | 2.25 | 2.29 | 2.34 |
| `liars-dice:sides=5:dice=1-1+skew:1:4410` | plain | 102.49 | 101.39 | 102.49 | noisy | 185.23 | 305.08 | 301.84 |
| `liars-dice:sides=3:dice=2-2` | noisy | 2.99 | 3.16 | 3.51 | noisy | 6.98 | 5.62 | 10.27 |
| `goofspiel:4:order=random:info=winners+noise:0.1:7121` | noisy | 1.49 | 1.68 | 1.86 | noisy | 1.54 | 2.22 | 1.99 |
| `goofspiel:5+noise:0.1:5527` | noisy | 0.90 | 0.94 | 1.06 | plain | 1.19 | 1.58 | 1.19 |
| `duel:seed=5096:stages=3:types=4` | plain | 1.05 | 1.06 | 1.05 | noisy | 1.35 | 1.34 | 1.39 |
| `duel:seed=6410:stages=4` | plain | 1.27 | 1.25 | 1.27 | plain | 1.77 | 1.87 | 1.77 |
| `signal:seed=9058:rounds=2:ranks=6` | noisy | 1.29 | 1.34 | 1.35 | recommended | 2.33 | 2.48 | 2.54 |
| `signal:seed=3829:ranks=9` | noisy | 1.28 | 1.31 | 1.39 | plain | 1.87 | 1.85 | 1.87 |

| Mean | 10^7 nodes | 10^8 | 10^7, without dice | 10^8, without dice |
|---|---|---|---|---|
| A over the best ordinary rule | 2.06 (1.27 to 4.37) | 2.95 (1.68 to 6.38) | 1.28 (1.16 to 1.39) | 1.69 (1.50 to 1.90) |
| B over the best ordinary rule | 2.13 (1.31 to 4.46) | 3.28 (1.85 to 7.82) | 1.33 (1.20 to 1.45) | 1.86 (1.68 to 2.07) |
| A over the plain old default (the draws and the hold alone) | 2.20 (1.35 to 4.58) | 3.36 (1.78 to 7.88) | 1.37 (1.24 to 1.50) | 1.80 (1.58 to 2.04) |
| A over the recommended rule | 2.47 (1.39 to 5.97) | 4.37 (1.85 to 13.64) | 1.40 (1.30 to 1.50) | 1.87 (1.66 to 2.12) |

