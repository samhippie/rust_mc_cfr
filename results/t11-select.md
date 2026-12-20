# Topic 11, P4: trait trees against E8's probe

Written by analysis/t11_select.py. Ratios are to the default (geometric mean = 10^mean log ratio); intervals bootstrap the held-out games (analysis/e8.py boot). Trait features: topic 08's at the CFR average after 100 full iterations (log oracle variance / signal, log rare_lit, log rare_max). Trees: exhaustive search, depth 1 or 2, lowest geometric mean on the fitting games.

## (a) The guess: /predict or /guess:base:0.3

Fitted on E7's 27 selection games (seeds 1-5), scored on E5's 37 held-out games (seeds 11-15).

| choice | geo. mean | 95% interval | worst | note |
|---|---|---|---|---|
| probe (E8's rule) | 0.66 | 0.56-0.76 | 1.26 | (probe < 1.81 ? predict : guess:base:0.3); selection 0.77; picks predict on 24 of 37 |
| trait tree, depth 1 | 0.66 | 0.57-0.77 | 1.26 | (oracle < 1.87 ? predict : guess:base:0.3); selection 0.76; picks predict on 23 of 37 |
| trait tree, depth <= 2 (P4) | 0.67 | 0.57-0.78 | 1.37 | (oracle < 1.29 ? (oracle < 0.83 ? predict : guess:base:0.3) : (oracle < 1.87 ? predict : guess:base:0.3)); selection 0.76; picks predict on 19 of 37 |
| oracle ratio alone (topic 08 P5) | 0.66 | 0.57-0.77 | 1.26 | (oracle < 1.87 ? predict : guess:base:0.3); selection 0.76; picks predict on 23 of 37 |
| always /predict | 0.67 | 0.57-0.78 | 1.50 |  |
| always /guess:base:0.3 | 0.81 | 0.72-0.91 | 1.40 |  |
| the better, afterwards | 0.62 | 0.53-0.72 | 1.26 |  |

Held-out games where the depth-2 trait tree and the probe pick the same: 81%.

## (b) The estimator: os:0.6/predict or es/predict (dcfr:2:0.5:1, batch 1000)

E4's 192 mixed games, NashConv at 10^8 nodes; fitted on half A (96), scored on half B (96). ES beats OS by 1.5x or more on 3 of half B's games.

| choice | geo. mean | 95% interval | worst | note |
|---|---|---|---|---|
| probe threshold | 1.02 | 0.94-1.09 | 2.13 | (probe < 2.55 ? os (default) : es); half A 0.99; picks es on 30 of 96 |
| trait tree, depth 1 | 0.97 | 0.91-1.00 | 1.00 | (rare_max < 3.02 ? os (default) : es); half A 0.95; picks es on 1 of 96 |
| trait tree, depth <= 2 (P4) | 0.99 | 0.91-1.05 | 2.72 | (rare_lit < 0.33 ? (rare_max < 2.06 ? os (default) : es) : (rare_lit < 0.38 ? es : os (default))); half A 0.94; picks es on 8 of 96 |
| always os (default) | 1.00 | 1.00-1.00 | 1.00 |  |
| always es | 1.20 | 1.09-1.30 | 2.72 |  |
| the better, afterwards | 0.93 | 0.86-0.98 | 1.00 |  |
