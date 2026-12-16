# E6: sampled prediction across game sizes

Each entry is NashConv at 10^8 nodes (the median over 5 seeds of the lower of the average's and the last iterate's) over the default's, `dcfr:2:0.5:1 os/predict` batched 1,000. Below 1 is better.

| Game | Infosets | predict | predict/fit | guess:base:0.3 | default @10000 | predict @10000 | Default's NashConv |
|---|---|---|---|---|---|---|---|
| `kuhn:3` | 12 | 0.89 | 1.02 | 1.04 | 0.90 | 0.77 | 2.98e-04 |
| `kuhn:5` | 20 | 0.57 | 0.85 | 0.70 | 0.97 | 0.80 | 6.37e-04 |
| `kuhn:8` | 32 | 0.79 | 1.04 | 0.61 | 1.06 | 0.65 | 6.24e-04 |
| `kuhn:13` | 52 | 0.87 | 0.88 | 0.82 | 0.85 | 0.80 | 8.43e-04 |
| `liars-dice:sides=2:dice=1-1:wild=1` | 32 | – | – | – | – | – | pure equilibrium: every one reaches 1e-15 |
| `liars-dice:sides=3:dice=1-1:wild=1` | 192 | – | – | – | – | – | pure equilibrium: every one reaches 1e-15 |
| `liars-dice:sides=4:dice=1-1:wild=1` | 1024 | 0.76 | 0.75 | 0.67 | 0.80 | 0.65 | 1.75e-03 |
| `liars-dice:sides=5:dice=1-1:wild=1` | 5120 | 4.50 | 2.84 | 1.12 | 0.77 | 2.34 | 1.32e-02 |
| `liars-dice:sides=6:dice=1-1:wild=1` | 24576 | 3.35 | 1.44 | 1.06 | 0.90 | 2.59 | 1.90e-01 |
| `leduc:ranks=3` | 288 | 0.88 | 0.87 | 0.78 | 0.98 | 0.88 | 9.83e-03 |
| `leduc:ranks=4` | 504 | 0.95 | 1.03 | 0.84 | 0.99 | 0.66 | 8.99e-03 |
| `leduc:ranks=6` | 1116 | 0.97 | 1.02 | 1.01 | 0.96 | 0.79 | 1.54e-02 |
| `leduc:ranks=8` | 1968 | 0.99 | 1.03 | 1.00 | 0.97 | 0.83 | 2.17e-02 |
| `goofspiel:3:order=random:info=bids:payoff=points` | 546 | – | – | – | – | – | pure equilibrium: every one reaches 1e-15 |
| `goofspiel:4:order=random:info=bids:payoff=points` | 34952 | 1.02 | 0.84 | 0.88 | 1.16 | 0.86 | 1.91e-02 |

**Rank correlation with the number of infosets**, over the 12 games with mixed equilibria (positive: worse in bigger games)

- predict: +0.79
- predict/fit: +0.20
- guess:base:0.3: +0.50
- default @10000: +0.03
- predict @10000: +0.56

**Geometric means over the mixed games**, under 500 infosets and the rest

| Candidate | Under 500 | 500 or more | All | Worst |
|---|---|---|---|---|
| predict | 0.79 | 1.40 | 1.10 | 4.50 |
| predict/fit | 0.93 | 1.16 | 1.06 | 2.84 |
| guess:base:0.3 | 0.78 | 0.93 | 0.86 | 1.12 |
| default @10000 | 0.95 | 0.93 | 0.93 | 1.16 |
| predict @10000 | 0.78 | 1.05 | 0.93 | 2.59 |
