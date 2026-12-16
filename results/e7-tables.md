# E7: shrinking the guess by its noise

**Selection: 27 games with mixed equilibria (E6's ladder and E5's panel), seeds 1-5 at 10^8 nodes**

Ratio of NashConv to the default's, `dcfr:2:0.5:1 os/predict` batched 1,000 (below 1 is better).

| Candidate | Geo. mean | Median | Ahead on | Worst | 5-sided dice | 6-sided dice |
|---|---|---|---|---|---|---|
| predict | 0.90 | 0.87 | 81% | 4.50 | 4.50 | 3.35 |
| guess:base:0.3 | 0.84 | 0.84 | 78% | 1.21 | 1.12 | 1.06 |
| shrink:0.3 | 0.96 | 0.95 | 67% | 1.77 | 1.77 | 1.37 |
| shrink:1 | 0.95 | 0.95 | 59% | 1.61 | 1.24 | 1.61 |
| shrink:3 | 0.95 | 0.99 | 52% | 1.63 | 0.57 | 1.02 |

Chosen by the rule set in advance: `shrink:1` (the lowest geometric mean).

**Confirmation: 39 held-out games, seeds 11-15 at 10^8 nodes**

`goofspiel:4:order=random:info=bids:payoff=points` and `liars-dice:sides=5:dice=1-1:wild=1` are also on E6's ladder, which E7 selected on (and E5's result on the dice prompted E6), so the last column leaves them out.

| Candidate | Ratio to default | 95% interval | Ahead on | Worst | Without the overlap |
|---|---|---|---|---|---|
| predict | 0.71 | 0.59–0.84 | 82% | 4.17 | 0.67 |
| guess:base:0.3 | 0.81 | 0.72–0.90 | 74% | 1.40 | 0.81 |
| shrink:1 | 0.80 | 0.69–0.92 | 72% | 1.64 | 0.79 |

- `shrink:1` over `predict`: 1.14 (95% interval 0.98–1.32), ahead on 31%, behind on 69%
- `shrink:1` over `guess:base:0.3`: 1.00 (95% interval 0.82–1.18), ahead on 36%, behind on 64%

**Confirmation by family** (geometric-mean ratio to the default)

| Candidate | classic | dice | duel | goofspiel | matrix | signal | transformed |
|---|---|---|---|---|---|---|---|
| predict | 0.76 | 1.61 | 0.51 | 0.96 | 0.33 | 0.64 | 1.03 |
| guess:base:0.3 | 0.75 | 0.99 | 0.80 | 0.98 | 0.70 | 0.65 | 0.93 |
| shrink:1 | 0.95 | 0.93 | 0.90 | 1.01 | 0.34 | 0.89 | 0.95 |
