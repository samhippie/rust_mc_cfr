# A stand-in for sharpness from a short run

192 mixed games, 1000 iterations of `pdcfr+` (`lab trace`). The stand-in is the least NashConv over distance to the run's end, over the payoff range, among the average's checkpoints from 1% to 50% of the run. The LP's sharpness exists for 136 of them (at most 400 sequences a player). The score is `pdcfr+`'s log NashConv over the payoff range after 5,000 iterations (E9).

**Against the LP's sharpness** (136 games): rank correlation +0.82; the short run's own NashConv, -0.71.

**Rank correlation with the score at 5,000 iterations**

| Games | Number | LP sharpness | Stand-in | Short run's NashConv |
|---|---|---|---|---|
| with an LP | 136 | -0.63 | -0.42 | +0.82 |
| too big for the LP | 56 | - | -0.52 | +0.91 |
| all | 192 | - | -0.47 | +0.86 |

**Share of the score's rank variance explained** (rank regression)

| Games | Number | LP sharpness | Stand-in | Short run's NashConv | Short run's and stand-in |
|---|---|---|---|---|---|
| with an LP | 136 | 0.40 | 0.18 | 0.68 | 0.68 |
| with an LP, not done at 1,000 | 52 | 0.19 | 0.00 | 0.41 | 0.41 |
| all | 192 | - | 0.22 | 0.74 | 0.74 |
| all, not done at 1,000 | 87 | - | 0.02 | 0.49 | 0.50 |
