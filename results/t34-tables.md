# Topic 34: every draw spread, and the strategy held still

## Choosing H on half B

80 games, 10^7 nodes, 8 seeds. Gains over the same rule with independent draws.

- `dcfr:2:0.5:1/predict`: best H is **1000**.
- `dcfr:2:0.5:1`: best H is **250**.

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| `dcfr:2:0.5:1/predict` `+even:each` | **1.36 (1.29 to 1.44)** | 1.33 | 9 of 80 | 1 | 1.77x, `duel:seed=9` |
| `dcfr:2:0.5:1/predict` `+even:all`, H = 1 | **1.73 (1.56 to 1.92)** | 1.66 | 16 of 80 | 6 | 2.16x, `signal:seed=68` |
| `dcfr:2:0.5:1/predict` `+even:all`, H = 10 | **2.69 (2.41 to 3.00)** | 2.51 | 4 of 80 | 1 | 1.57x, `duel:seed=9` |
| `dcfr:2:0.5:1/predict` `+even:all`, H = 25 | **2.99 (2.65 to 3.36)** | 3.04 | 3 of 80 | 2 | 1.36x, `duel:seed=69` |
| `dcfr:2:0.5:1/predict` `+even:all`, H = 100 | **3.83 (3.34 to 4.39)** | 3.74 | 1 of 80 | 1 | 1.24x, `duel:seed=69` |
| `dcfr:2:0.5:1/predict` `+even:all`, H = 250 | **4.46 (3.87 to 5.14)** | 4.14 | 0 of 80 | 0 | 0.97x, `duel:seed=69` |
| `dcfr:2:0.5:1/predict` `+even:all`, H = 1000 | **5.08 (4.36 to 5.93)** | 4.60 | 0 of 80 | 0 | 0.80x, `signal:seed=65` |
| `dcfr:2:0.5:1` `+even:each` | **1.49 (1.41 to 1.58)** | 1.43 | 5 of 80 | 0 | 1.32x, `duel:seed=41` |
| `dcfr:2:0.5:1` `+even:all`, H = 1 | **3.15 (2.80 to 3.52)** | 3.42 | 2 of 80 | 0 | 1.20x, `signal:seed=68` |
| `dcfr:2:0.5:1` `+even:all`, H = 10 | **4.20 (3.72 to 4.76)** | 3.89 | 0 of 80 | 0 | 0.72x, `goofspiel:4:info=winners+reveal:0.5` |
| `dcfr:2:0.5:1` `+even:all`, H = 25 | **4.86 (4.21 to 5.63)** | 4.24 | 0 of 80 | 0 | 0.63x, `signal:seed=890+skew:1:891` |
| `dcfr:2:0.5:1` `+even:all`, H = 100 | **5.42 (4.68 to 6.26)** | 5.39 | 0 of 80 | 0 | 0.63x, `signal:seed=890+skew:1:891` |
| `dcfr:2:0.5:1` `+even:all`, H = 250 | **5.71 (4.93 to 6.60)** | 6.11 | 0 of 80 | 0 | 0.62x, `duel:seed=49` |
| `dcfr:2:0.5:1` `+even:all`, H = 1000 | **4.74 (4.07 to 5.55)** | 4.20 | 2 of 80 | 0 | 1.08x, `duel:seed=41` |

## Fresh games

194 games, 10^7 nodes.

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| **P1** `cfr`: everything over `+even:each` | **1.10 (0.99 to 1.21)** | 1.28 | 61 of 194 | 54 | 14.18x, `signal:seed=6675+depth:3` |
| `cfr`: `+even:each` over independent | **2.25 (2.12 to 2.39)** | 2.16 | 11 of 194 | 0 | 1.73x, `duel:seed=8818` |
| `cfr`: everything over independent | **2.49 (2.17 to 2.84)** | 3.35 | 44 of 194 | 33 | 11.36x, `signal:seed=6675+depth:3` |
| **P2r** `dcfr:2:0.5:1/predict`: everything over `+even:each` | **0.79 (0.62 to 1.00)** | 1.29 | 85 of 194 | 68 | 513.27x, `signal:seed=2938+mistake:100:0.5:2433` |
| **P2r** `dcfr:2:0.5:1/predict`: everything over independent | **1.25 (0.97 to 1.63)** | 2.34 | 68 of 194 | 59 | 100.90x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1/predict`: `+even:each` over independent | **1.59 (1.44 to 1.78)** | 1.31 | 42 of 194 | 0 | 1.81x, `duel:seed=2659` |
| `dcfr:2:0.5:1/predict`: the hold alone, independent draws | **0.45 (0.38 to 0.53)** | 0.92 | 116 of 194 | 61 | 88.95x, `signal:seed=6675+depth:3` |
| **P2** `dcfr:2:0.5:1`: everything over `+even:each` | **1.68 (1.43 to 1.98)** | 2.15 | 61 of 194 | 48 | 42.33x, `signal:seed=2938+mistake:100:0.5:2433` |
| **P2** `dcfr:2:0.5:1`: everything over independent | **2.93 (2.39 to 3.58)** | 3.06 | 51 of 194 | 37 | 23.33x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1`: `+even:each` over independent | **1.74 (1.55 to 1.97)** | 1.35 | 37 of 194 | 0 | 1.67x, `duel:seed=2612` |
| **P3** `dcfr:2:0.5:1`: the hold alone, independent draws | **0.75 (0.68 to 0.81)** | 1.01 | 92 of 194 | 49 | 23.76x, `signal:seed=6675+depth:3` |
| the old default with `+even:each` over the recommended rule as it is | **1.46 (1.30 to 1.65)** | 1.19 | 52 of 194 | 9 | 4.06x, `duel:seed=2659` |
| the old default with everything over the recommended rule as it is | **2.45 (2.03 to 2.96)** | 2.64 | 52 of 194 | 38 | 23.33x, `signal:seed=6675+depth:3` |
| the old default with everything over the recommended rule with everything | **1.96 (1.74 to 2.19)** | 1.53 | 57 of 194 | 36 | 4.73x, `duel:seed=2659` |
| `cfr`, external, with everything over the recommended rule as it is | **0.12 (0.09 to 0.17)** | 0.47 | 114 of 194 | 102 | 2636.10x, `signal:seed=6675+depth:3` |

### By kind of game

E4's test (plain CFR's last iterate after 5,000 full passes under 10^-12 of the range) finds a pure equilibrium in 91 of the 194 games. Half B, where H was chosen, has none of these. The split was made after seeing the table above.

**103 mixed games**

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| **P1** `cfr`: everything over `+even:each` | **1.64 (1.54 to 1.75)** | 1.60 | 2 of 103 | 1 | 4.19x, `duel:seed=5554+mistake:30:1:1772` |
| `cfr`: `+even:each` over independent | **2.57 (2.41 to 2.75)** | 2.40 | 0 of 103 | 0 | 0.93x, `liars-dice:sides=2:dice=1-1:wild=0+dup:1:0.5:4392+reveal:0.3` |
| `cfr`: everything over independent | **4.20 (3.85 to 4.59)** | 3.81 | 1 of 103 | 1 | 1.69x, `duel:seed=5554+mistake:30:1:1772` |
| **P2r** `dcfr:2:0.5:1/predict`: everything over `+even:each` | **3.10 (2.65 to 3.61)** | 3.08 | 9 of 103 | 7 | 19.34x, `duel:seed=5554+mistake:30:1:1772` |
| **P2r** `dcfr:2:0.5:1/predict`: everything over independent | **4.77 (4.11 to 5.51)** | 4.47 | 1 of 103 | 1 | 10.68x, `duel:seed=5554+mistake:30:1:1772` |
| `dcfr:2:0.5:1/predict`: `+even:each` over independent | **1.54 (1.45 to 1.64)** | 1.51 | 11 of 103 | 0 | 1.81x, `duel:seed=2659` |
| `dcfr:2:0.5:1/predict`: the hold alone, independent draws | **1.03 (0.97 to 1.08)** | 1.07 | 41 of 103 | 3 | 12.16x, `duel:seed=5554+mistake:30:1:1772` |
| **P2** `dcfr:2:0.5:1`: everything over `+even:each` | **3.97 (3.52 to 4.47)** | 4.66 | 4 of 103 | 3 | 1.82x, `duel:seed=5554+mistake:30:1:1772` |
| **P2** `dcfr:2:0.5:1`: everything over independent | **7.03 (6.16 to 8.04)** | 7.71 | 0 of 103 | 0 | 0.70x, `duel:seed=5554+mistake:30:1:1772` |
| `dcfr:2:0.5:1`: `+even:each` over independent | **1.77 (1.65 to 1.91)** | 1.69 | 3 of 103 | 0 | 1.54x, `duel:seed=2659` |
| **P3** `dcfr:2:0.5:1`: the hold alone, independent draws | **1.03 (1.00 to 1.06)** | 1.04 | 31 of 103 | 6 | 2.64x, `duel:seed=2659` |
| the old default with `+even:each` over the recommended rule as it is | **1.25 (1.16 to 1.34)** | 1.23 | 22 of 103 | 9 | 4.06x, `duel:seed=2659` |
| the old default with everything over the recommended rule as it is | **4.94 (4.37 to 5.58)** | 4.94 | 1 of 103 | 1 | 1.40x, `duel:seed=5554+mistake:30:1:1772` |
| the old default with everything over the recommended rule with everything | **1.04 (0.93 to 1.15)** | 1.01 | 51 of 103 | 32 | 4.73x, `duel:seed=2659` |
| `cfr`, external, with everything over the recommended rule as it is | **1.09 (0.92 to 1.27)** | 1.42 | 33 of 103 | 21 | 59.27x, `duel:seed=6012` |

**91 pure games**

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| **P1** `cfr`: everything over `+even:each` | **0.70 (0.59 to 0.82)** | 0.66 | 59 of 91 | 53 | 14.18x, `signal:seed=6675+depth:3` |
| `cfr`: `+even:each` over independent | **1.94 (1.75 to 2.15)** | 1.69 | 11 of 91 | 0 | 1.73x, `duel:seed=8818` |
| `cfr`: everything over independent | **1.37 (1.09 to 1.72)** | 1.29 | 43 of 91 | 32 | 11.36x, `signal:seed=6675+depth:3` |
| **P2r** `dcfr:2:0.5:1/predict`: everything over `+even:each` | **0.17 (0.12 to 0.23)** | 0.14 | 76 of 91 | 61 | 513.27x, `signal:seed=2938+mistake:100:0.5:2433` |
| **P2r** `dcfr:2:0.5:1/predict`: everything over independent | **0.28 (0.19 to 0.41)** | 0.19 | 67 of 91 | 58 | 100.90x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1/predict`: `+even:each` over independent | **1.65 (1.35 to 2.08)** | 1.12 | 31 of 91 | 0 | 1.67x, `duel:seed=2612` |
| `dcfr:2:0.5:1/predict`: the hold alone, independent draws | **0.18 (0.14 to 0.24)** | 0.18 | 75 of 91 | 58 | 88.95x, `signal:seed=6675+depth:3` |
| **P2** `dcfr:2:0.5:1`: everything over `+even:each` | **0.64 (0.51 to 0.79)** | 0.65 | 57 of 91 | 45 | 42.33x, `signal:seed=2938+mistake:100:0.5:2433` |
| **P2** `dcfr:2:0.5:1`: everything over independent | **1.09 (0.79 to 1.50)** | 0.82 | 51 of 91 | 37 | 23.33x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1`: `+even:each` over independent | **1.70 (1.35 to 2.20)** | 1.09 | 34 of 91 | 0 | 1.67x, `duel:seed=2612` |
| **P3** `dcfr:2:0.5:1`: the hold alone, independent draws | **0.52 (0.44 to 0.61)** | 0.65 | 61 of 91 | 43 | 23.76x, `signal:seed=6675+depth:3` |
| the old default with `+even:each` over the recommended rule as it is | **1.74 (1.39 to 2.24)** | 1.12 | 30 of 91 | 0 | 1.67x, `duel:seed=2612` |
| the old default with everything over the recommended rule as it is | **1.11 (0.80 to 1.54)** | 0.84 | 51 of 91 | 37 | 23.33x, `signal:seed=6675+depth:3` |
| the old default with everything over the recommended rule with everything | **4.01 (3.53 to 4.55)** | 4.13 | 6 of 91 | 4 | 2.44x, `leduc+reveal:0.5+depth:3` |
| `cfr`, external, with everything over the recommended rule as it is | **0.01 (0.01 to 0.02)** | 0.01 | 81 of 91 | 81 | 2636.10x, `signal:seed=6675+depth:3` |

NashConv over the payoff range (geometric means, cut at 10^-15), and the share of the pure games' runs whose last iterate is under 10^-12:

| Configuration | Mixed: average | last iterate | Pure: average | last iterate | Pure: runs solved by the last iterate |
|---|---|---|---|---|---|
| `cfr es 1` | 6.5e-04 | 2.9e-02 | 2.6e-05 | 3.3e-14 | 88% |
| `cfr es+even:each 1` | 2.6e-04 | 1.6e-02 | 1.3e-05 | 8.5e-15 | 92% |
| `cfr es+even:opp 30/hold:30` | 1.6e-04 | 9.5e-03 | 1.9e-05 | 4.0e-15 | 95% |
| `dcfr:2:0.5:1 os:0.6+even:all/predict 1000/hold:250` | 3.4e-05 | 1.3e-03 | 1.9e-07 | 1.3e-15 | 99% |
| `dcfr:2:0.5:1 os:0.6+even:each/predict 1000` | 1.4e-04 | 5.3e-03 | 1.2e-07 | 1.8e-15 | 98% |
| `dcfr:2:0.5:1 os:0.6/predict 1000` | 2.4e-04 | 1.2e-02 | 2.0e-07 | 5.8e-15 | 94% |
| `dcfr:2:0.5:1 os:0.6/predict 1000/hold:250` | 2.3e-04 | 9.2e-03 | 3.9e-07 | 6.6e-15 | 93% |
| `dcfr:2:0.5:1/predict os:0.6+even:all/predict 1000/hold:1000` | 3.5e-05 | 5.7e-04 | 7.5e-07 | 1.3e-15 | 99% |
| `dcfr:2:0.5:1/predict os:0.6+even:each/predict 1000` | 1.1e-04 | 2.4e-03 | 1.2e-07 | 1.6e-15 | 98% |
| `dcfr:2:0.5:1/predict os:0.6/predict 1000` | 1.7e-04 | 7.7e-03 | 2.1e-07 | 5.8e-15 | 94% |
| `dcfr:2:0.5:1/predict os:0.6/predict 1000/hold:1000` | 1.6e-04 | 3.2e-03 | 1.1e-06 | 4.2e-15 | 95% |

Everything over independent draws, by family, mixed games only (the recommended rule, the old default, `cfr` with external sampling):

| Family | Games | Recommended | Old default | `cfr`, external |
|---|---|---|---|---|
| duel | 26 | 4.20 | 6.32 | 6.00 |
| leduc | 30 | 4.03 | 6.00 | 3.42 |
| leduc+noise | 1 | 2.04 | 2.09 | 2.83 |
| leduc+skew | 1 | 2.01 | 2.21 | 1.96 |
| liars-dice | 4 | 8.34 | 24.56 | 4.03 |
| signal | 41 | 5.78 | 7.92 | 4.03 |

Median million nodes a second (runs side by side):

| Configuration | Speed |
|---|---|
| `cfr es 1` | 47.8 |
| `cfr es+even:each 1` | 47.7 |
| `cfr es+even:opp 30/hold:30` | 46.4 |
| `dcfr:2:0.5:1 os:0.6+even:all/predict 1000/hold:250` | 24.5 |
| `dcfr:2:0.5:1 os:0.6+even:each/predict 1000` | 21.7 |
| `dcfr:2:0.5:1 os:0.6/predict 1000` | 21.7 |
| `dcfr:2:0.5:1 os:0.6/predict 1000/hold:250` | 23.9 |
| `dcfr:2:0.5:1/predict os:0.6+even:all/predict 1000/hold:1000` | 21.2 |
| `dcfr:2:0.5:1/predict os:0.6+even:each/predict 1000` | 18.6 |
| `dcfr:2:0.5:1/predict os:0.6/predict 1000` | 18.6 |
| `dcfr:2:0.5:1/predict os:0.6/predict 1000/hold:1000` | 17.7 |

## Little or no hold (added after seeing the fresh games' results; no verdict)

Every draw spread. Gains over the same rule with independent draws, 8 seeds.

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| `dcfr:2:0.5:1/predict`, H = 1, mixed | **1.93 (1.78 to 2.09)** | 2.02 | 7 of 103 | 4 | 2.91x, `duel:seed=8692` |
| `dcfr:2:0.5:1/predict`, H = 1, pure | **1.92 (1.50 to 2.51)** | 1.23 | 27 of 91 | 0 | 2.39x, `liars-dice:sides=2:dice=1-2:wild=1+noise:0.3:7300+dup:1:0.25:4465` |
| `dcfr:2:0.5:1/predict`, H = 1, all | **1.93 (1.70 to 2.20)** | 1.55 | 34 of 194 | 4 | 2.91x, `duel:seed=8692` |
| `dcfr:2:0.5:1/predict`, H = 1000, mixed | **4.77 (4.12 to 5.53)** | 4.47 | 1 of 103 | 1 | 10.68x, `duel:seed=5554+mistake:30:1:1772` |
| `dcfr:2:0.5:1/predict`, H = 1000, pure | **0.28 (0.19 to 0.40)** | 0.19 | 67 of 91 | 58 | 100.90x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1/predict`, H = 1000, all | **1.25 (0.97 to 1.61)** | 2.34 | 68 of 194 | 59 | 100.90x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1`, H = 1, mixed | **4.16 (3.87 to 4.50)** | 4.03 | 0 of 103 | 0 | 0.62x, `leduc:bets=1-3+skew:2:3440+noise:0.1:1113` |
| `dcfr:2:0.5:1`, H = 1, pure | **1.98 (1.53 to 2.63)** | 1.15 | 26 of 91 | 0 | 2.36x, `liars-dice:sides=2:dice=1-2:wild=1+noise:0.3:7300+dup:1:0.25:4465` |
| `dcfr:2:0.5:1`, H = 1, all | **2.94 (2.56 to 3.39)** | 3.06 | 26 of 194 | 0 | 2.36x, `liars-dice:sides=2:dice=1-2:wild=1+noise:0.3:7300+dup:1:0.25:4465` |
| `dcfr:2:0.5:1`, H = 10, mixed | **4.91 (4.37 to 5.50)** | 5.08 | 0 of 103 | 0 | 0.71x, `leduc:ranks=4:cap=1+mistake:30:1:2066+drop:0.25:2949` |
| `dcfr:2:0.5:1`, H = 10, pure | **2.84 (2.14 to 3.87)** | 1.46 | 12 of 91 | 0 | 1.92x, `leduc+drop:0.25:9152+depth:3` |
| `dcfr:2:0.5:1`, H = 10, all | **3.80 (3.26 to 4.45)** | 2.77 | 12 of 194 | 0 | 1.92x, `leduc+drop:0.25:9152+depth:3` |
| `dcfr:2:0.5:1`, H = 250, mixed | **7.03 (6.15 to 8.06)** | 7.71 | 0 of 103 | 0 | 0.70x, `duel:seed=5554+mistake:30:1:1772` |
| `dcfr:2:0.5:1`, H = 250, pure | **1.09 (0.79 to 1.51)** | 0.82 | 51 of 91 | 37 | 23.33x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1`, H = 250, all | **2.93 (2.39 to 3.57)** | 3.06 | 51 of 194 | 37 | 23.33x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1`, H = 1, over the recommended rule as it is, mixed | **2.88 (2.68 to 3.09)** | 2.70 | 1 of 103 | 0 | 1.02x, `duel:seed=2659` |
| `dcfr:2:0.5:1`, H = 1, over the recommended rule as it is, pure | **2.02 (1.57 to 2.65)** | 1.19 | 29 of 91 | 0 | 1.82x, `leduc+drop:0.25:9152+depth:3` |
| `dcfr:2:0.5:1`, H = 1, over the recommended rule as it is, all | **2.44 (2.15 to 2.79)** | 2.09 | 30 of 194 | 0 | 1.82x, `leduc+drop:0.25:9152+depth:3` |
| `dcfr:2:0.5:1`, H = 10, over the recommended rule as it is, mixed | **3.39 (3.05 to 3.78)** | 3.04 | 0 of 103 | 0 | 0.94x, `signal:seed=3916` |
| `dcfr:2:0.5:1`, H = 10, over the recommended rule as it is, pure | **2.90 (2.20 to 3.91)** | 1.54 | 12 of 91 | 0 | 1.92x, `leduc+drop:0.25:9152+depth:3` |
| `dcfr:2:0.5:1`, H = 10, over the recommended rule as it is, all | **3.15 (2.73 to 3.66)** | 2.31 | 12 of 194 | 0 | 1.92x, `leduc+drop:0.25:9152+depth:3` |
| `dcfr:2:0.5:1`, H = 250, over the recommended rule as it is, mixed | **4.94 (4.38 to 5.59)** | 4.94 | 1 of 103 | 1 | 1.40x, `duel:seed=5554+mistake:30:1:1772` |
| `dcfr:2:0.5:1`, H = 250, over the recommended rule as it is, pure | **1.11 (0.81 to 1.55)** | 0.84 | 51 of 91 | 37 | 23.33x, `signal:seed=6675+depth:3` |
| `dcfr:2:0.5:1`, H = 250, over the recommended rule as it is, all | **2.45 (2.02 to 2.97)** | 2.64 | 52 of 194 | 38 | 23.33x, `signal:seed=6675+depth:3` |

## P4: rarely visited chance nodes

29 games, 10^6 nodes, 32 seeds.

| Gain | Mean (90% band over games) | Median game | Games that lose | by 3 standard errors | Worst loss |
|---|---|---|---|---|---|
| `cfr` `es+common` over independent | **3.04 (2.45 to 3.77)** | 3.27 | 2 of 29 | 0 | 1.01x, `goofspiel:4:order=random:info=bids:payoff=points` |
| `cfr` `es+even:each` over independent | **2.04 (1.85 to 2.24)** | 2.10 | 0 of 29 | 0 | 0.81x, `goofspiel:4:order=random:info=bids:payoff=points` |
| **P4** `cfr` `es+even:each:depth` over independent | **3.48 (2.81 to 4.34)** | 3.53 | 0 of 29 | 0 | 0.93x, `goofspiel:4:order=random:info=bids:payoff=points` |
| `cfr` `es+even:opp:depth` over independent | **3.63 (2.89 to 4.55)** | 3.81 | 0 of 29 | 0 | 0.89x, `goofspiel:4:order=random+skew:0.5:224` |
| `cfr`: streams per depth over `+common` | **1.14 (1.11 to 1.18)** | 1.12 | 1 of 29 | 1 | 1.22x, `duel:seed=48` |
| `dcfr:2:0.5:1/predict` `os:0.6+common/predict` over independent | **1.02 (1.00 to 1.05)** | 1.01 | 10 of 29 | 0 | 1.22x, `duel:seed=33` |
| `dcfr:2:0.5:1/predict` `os:0.6+even:each/predict` over independent | **1.05 (1.02 to 1.08)** | 1.04 | 9 of 29 | 0 | 1.26x, `duel:seed=33` |
| `dcfr:2:0.5:1/predict` `os:0.6+even:each:depth/predict` over independent | **1.01 (0.99 to 1.03)** | 1.00 | 15 of 29 | 0 | 1.16x, `duel:seed=33` |
| `dcfr:2:0.5:1/predict` `os:0.6+even:all:depth/predict` over independent | **1.01 (0.99 to 1.04)** | 0.98 | 17 of 29 | 1 | 1.13x, `duel:seed=51` |
| `dcfr:2:0.5:1/predict`: streams per depth over `+common` | **0.99 (0.96 to 1.01)** | 0.98 | 19 of 29 | 1 | 1.23x, `duel:seed=72` |

## Other budgets

12 of the fresh games. Gains over independent draws.

Pure among them: `duel:seed=4965+noise:0.03:9389`, `duel:seed=7406+depth:6`, `duel:seed=8282`, `liars-dice:sides=2:dice=1-1:wild=1+reveal:0.7+dup:1:0.25:3884`, `liars-dice:sides=2:dice=1-1:wild=1+skew:2:7369+noise:0.3:3222`, `liars-dice:sides=3:dice=1-1:wild=0+skew:2:9266`, `signal:seed=5487`, `signal:seed=6741`.

| Configuration | Games | 10^6 nodes | 10^7 | 10^8 |
|---|---|---|---|---|
| `dcfr:2:0.5:1/predict os:0.6+even:each/predict 1000` | mixed (4) | 1.97 (1.53 to 2.52) | 1.78 (1.35 to 2.47) | 1.40 (0.89 to 2.11) |
| `dcfr:2:0.5:1/predict os:0.6+even:each/predict 1000` | pure (8) | 0.92 (0.84 to 1.02) | 0.92 (0.84 to 1.02) | 0.85 (0.68 to 1.09) |
| `dcfr:2:0.5:1/predict os:0.6+even:all/predict 1000/hold:1000` | mixed (4) | 2.08 (1.77 to 2.60) | 7.24 (5.01 to 10.70) | 8.41 (5.13 to 19.92) |
| `dcfr:2:0.5:1/predict os:0.6+even:all/predict 1000/hold:1000` | pure (8) | 0.22 (0.11 to 0.45) | 0.22 (0.11 to 0.44) | 0.20 (0.09 to 0.42) |
| `cfr es+even:each 1` | mixed (4) | 2.25 (2.00 to 2.55) | 1.88 (1.49 to 2.27) | 2.81 (2.06 to 3.65) |
| `cfr es+even:each 1` | pure (8) | 1.64 (1.32 to 2.08) | 1.64 (1.30 to 2.07) | 1.65 (1.16 to 2.35) |
| `cfr es+even:opp 30/hold:30` | mixed (4) | 2.70 (2.23 to 3.04) | 3.34 (2.67 to 3.89) | 5.63 (4.74 to 6.69) |
| `cfr es+even:opp 30/hold:30` | pure (8) | 1.37 (0.81 to 2.33) | 1.31 (0.82 to 2.11) | 1.28 (0.69 to 2.35) |

## Every choice over the recommended rule as it is

The last three columns score a run by the better of its average and last iterate, as E5 did, cut at 10^-12 of the range.

| Configuration | Half B, average | Fresh, mixed, average | Fresh, pure, average | Fresh, mixed, better of the two | Fresh, pure, better | Games that lose by 3 standard errors, better |
|---|---|---|---|---|---|---|
| `dcfr:2:0.5:1/predict os:0.6+even:each/predict 1000` | 1.36 (1.29 to 1.44) | 1.54 (1.45 to 1.64) | 1.65 (1.34 to 2.09) | 1.93 (1.49 to 2.65) | 2.31 (1.48 to 3.79) | 0 |
| `dcfr:2:0.5:1/predict os:0.6+even:all/predict 1000` | 1.73 (1.56 to 1.91) | 1.93 (1.78 to 2.09) | 1.92 (1.50 to 2.51) | 2.55 (1.91 to 3.65) | 2.55 (1.52 to 4.60) | 4 |
| `dcfr:2:0.5:1/predict os:0.6+even:all/predict 1000/hold:1000` | 5.08 (4.37 to 5.93) | 4.77 (4.11 to 5.51) | 0.28 (0.19 to 0.40) | 6.42 (4.67 to 9.42) | 2.68 (1.56 to 5.01) | 1 |
| `dcfr:2:0.5:1 os:0.6+even:each/predict 1000` | 1.20 (1.13 to 1.26) | 1.25 (1.16 to 1.35) | 1.74 (1.39 to 2.24) | 1.65 (1.24 to 2.38) | 2.17 (1.46 to 3.38) | 9 |
| `dcfr:2:0.5:1 os:0.6+even:all/predict 1000` | 2.53 (2.30 to 2.78) | 2.88 (2.68 to 3.09) | 2.02 (1.57 to 2.66) | 3.80 (2.77 to 5.69) | 2.69 (1.51 to 5.26) | 0 |
| `dcfr:2:0.5:1 os:0.6+even:all/predict 1000/hold:10` | 3.37 (3.03 to 3.77) | 3.39 (3.05 to 3.77) | 2.90 (2.19 to 3.93) | 4.22 (3.24 to 5.84) | 2.78 (1.63 to 5.12) | 0 |
| `dcfr:2:0.5:1 os:0.6+even:all/predict 1000/hold:250` | 4.58 (4.05 to 5.20) | 4.94 (4.37 to 5.61) | 1.11 (0.81 to 1.54) | 7.10 (4.94 to 10.91) | 2.66 (1.57 to 4.91) | 1 |

## P4 by kind of game

| `cfr` over `es` | mixed duels (6) | pure duels (18) | Goofspiel (5) |
|---|---|---|---|
| `es+common` | 2.22 (2.00 to 2.49) | 4.59 (3.80 to 5.62) | 1.01 (1.00 to 1.02) |
| `es+even:each` | 2.22 (2.02 to 2.44) | 2.27 (2.04 to 2.52) | 1.26 (1.25 to 1.27) |
| `es+even:each:depth` | 2.67 (2.39 to 3.05) | 5.23 (4.30 to 6.39) | 1.10 (1.09 to 1.12) |
| `es+even:opp:depth` | 2.65 (2.33 to 3.03) | 5.56 (4.53 to 6.88) | 1.15 (1.13 to 1.16) |

