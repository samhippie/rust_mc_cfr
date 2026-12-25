# Topic 56, step 2: do small games predict which recipe is better on large games?

Written by `experiments/t56_small_tables.py`. Plan: `research_topics_6/56-how-many-games-for-a-verdict.md` in claude-scratch, amendments 17 to 26. The eight recipes of step 1 on eight small games. *Right:* the recipe that is better on the mean of the small games is also better in the large game. Only the large games' counting pairs of step 1. Brackets: 90% band, small and large games redrawn.

*Many:* 4,000 games a round. *Few:* as many as give the large games' visits per node. *Many, read early:* the round at which its visits per node equal the large games' at the end.

## Verdicts

| Small games | Right, all pairs | Right, pairs with the same share of uniform play | Chance, all pairs |
|---|---|---|---|
| **Many** | 81% (68% to 87%) | 67% (55% to 78%) | 50% (40% to 61%) |
| **Few** | 67% (53% to 80%) | 64% (53% to 76%) | 50% (40% to 60%) |
| Many, read early | 62% (49% to 67%) | 73% (58% to 78%) | 50% (41% to 59%) |
| *Few* less *many*, points | -14 (-23 to +1) | **-4 (-16 to +11)** | |
| Seven other large games (step 1) | 86% | 76% | |

- **First line, all pairs: we go on as before.**
- **Second line, pairs with the same share (amendment 26): it doesn't matter here, we go on as before.**

**Note, added by hand after the check:** the chance column shuffles the large games one by one, too, which removes their agreement with each other and makes the band too narrow. With the large games as they are it is 28% to 71% (all pairs) and 31% to 68% (same share). Many reaches 81% by chance in 0.3% of the shufflings, few 67% in 10%.

Lines inside a band: *many* 70%; *few* 60%, 70%; difference of all pairs not 15; difference of the pairs with the same share -5%, 0%, 5%.

## The large games one by one

| Large game | Counting pairs | Many | Few | Many, early | With the same share | Many | Few | Many, early |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=3035` | 25 | 80% | 76% | 60% | 11 | 64% | 73% | 64% |
| `duel:seed=8941` | 22 | 64% | 45% | 45% | 10 | 40% | 40% | 40% |
| `duel:seed=7036` | 23 | 70% | 52% | 43% | 10 | 40% | 50% | 50% |
| `duel:seed=1938` | 23 | 83% | 57% | 48% | 7 | 57% | 43% | 57% |
| `signal:seed=1938` | 26 | 85% | 81% | 77% | 12 | 75% | 83% | 92% |
| `signal:seed=3169` | 23 | 70% | 78% | 83% | 11 | 64% | 73% | 82% |
| `signal:seed=9566` | 21 | 95% | 67% | 57% | 5 | 100% | 80% | 100% |
| `signal:seed=1934` | 15 | 100% | 80% | 80% | 6 | 100% | 67% | 100% |

## Beside the deciding numbers

| Small against large | Many | Few | Same share: many | Same share: few | Few less many, same share | First line | Second line |
|---|---|---|---|---|---|---|---|
| **Last network, round 800 (decides)** | 81% (68% to 87%) | 67% (53% to 80%) | 67% | 64% | -4 (-16 to +11) | before | same |
| Round 200 against round 200 | 58% (46% to 72%) | 68% (47% to 76%) | 49% | 74% | +25 (+0 to +35) | between | open |
| Averaged weights, round 800 | 80% (65% to 84%) | 65% (54% to 80%) | 56% | 57% | +0 (-15 to +12) | before | same |

| Small games | From the same family's four | From the other family's four | Same share, all pairs in one pot | Small games predict each other (seven others) |
|---|---|---|---|---|
| Many | 88% | 71% | 64% | 74% |
| Few | 76% | 65% | 64% | 72% |
| Many, read early | 62% | 62% | 71% | 76% |

### How far a win carries over, counted forward (no line)

Sorted by the size of the win in the small games, the mean over all eight. *Fits:* pairs of the large games in which the same recipe is better, out of ALL pairs, not only counting ones. One pair of recipes gives eight pairs, one in each large game, so these aren't independent.

| Better in the small games | Many | Few | Many, read early | Same share: many | Same share: few | Same share: many, read early |
|---|---|---|---|---|---|---|
| 1.25 to 1.5 times | 81% (39 of 48) | 45% (25 of 56) | 60% (43 of 72) | 75% (24 of 32) | 44% (7 of 16) | 78% (25 of 32) |
| 1.5 to 2 times | 74% (53 of 72) | 80% (45 of 56) | 77% (49 of 64) | 65% (26 of 40) | 75% (12 of 16) | 81% (26 of 32) |
| 2 to 3 times | 93% (52 of 56) | 79% (38 of 48) | 50% (8 of 16) | 100% (8 of 8) | 69% (22 of 32) | 62% (5 of 8) |
| 3 times or more | 100% (16 of 16) | 88% (21 of 24) | no pair | no pair | 62% (5 of 8) | no pair |
| *Less than 1.25 times, not counted: pairs of recipes* | 4 of 28 | 5 of 28 | 9 of 28 | 2 of 12 | 3 of 12 | 3 of 12 |

### How near the lines

- Pairs that count from 1.2 times on: many 80%, few 67%; with the same share 67% and 64%.
- Pairs that count from 1.3 times on: many 81%, few 67%; with the same share 68% and 63%.
- Without one small game (few less many with the same share, points; few; many): `duel:seed=8916+noise:0.3:9954` -4, 68%, 81%; `duel:seed=2325` -4, 67%, 81%; `duel:seed=4100+noise:0.1:7168` -4, 67%, 81%; `duel:seed=3946` -4, 67%, 81%; `signal:seed=6614` -4, 67%, 81%; `signal:seed=6773` -11, 67%, 84%; `signal:seed=2167` -4, 67%, 81%; `signal:seed=3118` -4, 78%, 85%.
- Without one large game (few less many with the same share, points; few; many): `duel:seed=3035` -6, 66%, 81%; `duel:seed=8941` -4, 70%, 83%; `duel:seed=7036` -6, 69%, 82%; `duel:seed=1938` -2, 68%, 80%; `signal:seed=1938` -6, 65%, 80%; `signal:seed=3169` -6, 65%, 82%; `signal:seed=9566` -2, 67%, 79%; `signal:seed=1934` +0, 65%, 78%.

## The switches, small against large

*Effect:* error with the higher value over error with the lower one, geometric mean. Above 1 the higher value is worse. *Fits:* large games that have the sign of the small games' mean.

| Switch | Large games | Many | Few | Many, early | Fits: many | Few | Many, early |
|---|---|---|---|---|---|---|---|
| Pull, 0.1 to 0.4 | 0.55 (0.44 to 0.68) | 0.63 (0.47 to 0.90) | 0.51 (0.42 to 0.62) | 0.61 (0.42 to 0.88) | 7 of 8 | 7 of 8 | 7 of 8 |
| Passes, 1 to 4 | 1.01 (0.93 to 1.11) | 0.85 (0.76 to 0.94) | 0.94 (0.76 to 1.15) | 0.83 (0.78 to 0.89) | 5 of 8 | 5 of 8 | 5 of 8 |
| Rate, 0.001 to 0.003 | 1.10 (0.96 to 1.25) | 0.95 (0.76 to 1.16) | 0.88 (0.70 to 1.09) | 1.03 (0.96 to 1.12) | 4 of 8 | 4 of 8 | 4 of 8 |
| Uniform play in the copy, 0 to 5% | 0.39 (0.32 to 0.48) | 0.48 (0.31 to 0.80) | 0.68 (0.47 to 0.97) | 1.06 (0.99 to 1.15) | 8 of 8 | 8 of 8 | 0 of 8 |

| Many, game by game | `duel:seed=8916+noise:0.3:9954` | `duel:seed=2325` | `duel:seed=4100+noise:0.1:7168` | `duel:seed=3946` | `signal:seed=6614` | `signal:seed=6773` | `signal:seed=2167` | `signal:seed=3118` |
|---|---|---|---|---|---|---|---|---|
| Pull, 0.1 to 0.4 | 0.32 | 0.68 | 2.65 | 0.55 | 0.37 | 0.54 | 0.59 | 0.70 |
| Passes, 1 to 4 | 0.82 | 0.88 | 1.36 | 1.36 | 0.75 | 0.59 | 0.62 | 0.71 |
| Rate, 0.001 to 0.003 | 0.46 | 1.24 | 0.84 | 0.97 | 0.88 | 1.46 | 0.68 | 1.59 |
| Uniform play in the copy, 0 to 5% | 0.61 | 0.27 | 1.17 | 0.69 | 0.23 | 0.17 | 0.24 | 2.28 |

| Few, game by game | `duel:seed=8916+noise:0.3:9954` | `duel:seed=2325` | `duel:seed=4100+noise:0.1:7168` | `duel:seed=3946` | `signal:seed=6614` | `signal:seed=6773` | `signal:seed=2167` | `signal:seed=3118` |
|---|---|---|---|---|---|---|---|---|
| Pull, 0.1 to 0.4 | 0.32 | 0.38 | 0.73 | 0.41 | 0.46 | 0.38 | 0.62 | 1.05 |
| Passes, 1 to 4 | 0.82 | 1.34 | 0.59 | 1.82 | 0.87 | 0.90 | 1.12 | 0.56 |
| Rate, 0.001 to 0.003 | 0.72 | 0.62 | 0.52 | 1.07 | 1.11 | 1.22 | 1.90 | 0.53 |
| Uniform play in the copy, 0 to 5% | 0.59 | 0.37 | 0.95 | 0.47 | 0.75 | 0.30 | 0.77 | 2.63 |

## The games

| Small game | Nodes | Places | Nodes a game passes | Visits per node and round, many | Few: games a round | Its visits per node | Early round |
|---|---|---|---|---|---|---|---|
| `duel:seed=8916+noise:0.3:9954` | 236 | 14 | 8.0 | 136 | 80 | 2.71 | 15 |
| `duel:seed=2325` | 220 | 26 | 8.0 | 145 | 64 | 2.33 | 14 |
| `duel:seed=4100+noise:0.1:7168` | 361 | 6 | 5.0 | 55 | 176 | 2.44 | 36 |
| `duel:seed=3946` | 204 | 14 | 8.0 | 157 | 64 | 2.51 | 13 |
| `signal:seed=6614` | 376 | 30 | 4.5 | 48 | 208 | 2.49 | 42 |
| `signal:seed=6773` | 505 | 16 | 4.2 | 34 | 304 | 2.56 | 60 |
| `signal:seed=2167` | 226 | 20 | 4.2 | 75 | 128 | 2.41 | 27 |
| `signal:seed=3118` | 325 | 8 | 4.3 | 52 | 192 | 2.51 | 38 |

The large games have 1.4 to 4.3 visits per node and round, geometric mean 2.51, counted under uniform play.

## Errors at round 800, % of the payoff range, geometric mean of the two seeds

| Many: recipe | Pull | Passes | Rate | Uniform play | `duel:seed=8916+noise:0.3:9954` | `duel:seed=2325` | `duel:seed=4100+noise:0.1:7168` | `duel:seed=3946` | `signal:seed=6614` | `signal:seed=6773` | `signal:seed=2167` | `signal:seed=3118` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1 | 1 | 0.001 | 0% | 6.36 | 2.53 | 0.15 | 2.33 | 7.98 | 3.47 | 4.68 | 0.13 |
| 2 | 0.4 | 1 | 0.001 | 5% | 0.48 | 0.86 | 0.40 | 0.79 | 0.53 | 0.26 | 0.31 | 0.25 |
| 3 | 0.1 | 4 | 0.001 | 5% | 3.63 | 0.84 | 0.10 | 1.92 | 2.02 | 0.80 | 0.45 | 0.47 |
| 4 | 0.4 | 4 | 0.001 | 0% | 0.73 | 1.93 | 0.15 | 1.08 | 1.23 | 1.07 | 2.00 | 0.22 |
| 5 | 0.1 | 1 | 0.003 | 5% | 0.78 | 1.09 | 0.04 | 0.96 | 0.89 | 0.85 | 0.89 | 1.57 |
| 6 | 0.4 | 1 | 0.003 | 0% | 1.06 | 2.94 | 0.15 | 1.09 | 3.91 | 6.27 | 1.18 | 0.33 |
| 7 | 0.1 | 4 | 0.003 | 0% | 0.92 | 5.12 | 0.15 | 2.77 | 4.22 | 2.43 | 0.92 | 0.17 |
| 8 | 0.4 | 4 | 0.003 | 5% | 0.46 | 0.51 | 0.52 | 1.16 | 0.44 | 0.28 | 0.28 | 0.24 |
| Uniform play in the whole game | | | | | 7.9 | 7.5 | 16.6 | 4.3 | 20.3 | 14.9 | 13.5 | 18.8 |

| Few: recipe | Pull | Passes | Rate | Uniform play | `duel:seed=8916+noise:0.3:9954` | `duel:seed=2325` | `duel:seed=4100+noise:0.1:7168` | `duel:seed=3946` | `signal:seed=6614` | `signal:seed=6773` | `signal:seed=2167` | `signal:seed=3118` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1 | 1 | 0.001 | 0% | 11.69 | 21.32 | 6.00 | 17.38 | 5.28 | 5.63 | 3.45 | 0.99 |
| 2 | 0.4 | 1 | 0.001 | 5% | 3.55 | 1.29 | 0.57 | 2.30 | 1.33 | 0.92 | 1.94 | 0.75 |
| 3 | 0.1 | 4 | 0.001 | 5% | 10.03 | 11.98 | 0.22 | 14.88 | 4.33 | 3.09 | 2.99 | 2.19 |
| 4 | 0.4 | 4 | 0.001 | 0% | 5.49 | 11.71 | 0.31 | 14.82 | 3.62 | 4.65 | 4.15 | 0.94 |
| 5 | 0.1 | 1 | 0.003 | 5% | 8.78 | 5.29 | 0.35 | 9.96 | 7.57 | 4.91 | 8.73 | 2.21 |
| 6 | 0.4 | 1 | 0.003 | 0% | 4.88 | 5.74 | 0.15 | 7.74 | 3.35 | 5.37 | 4.08 | 0.82 |
| 7 | 0.1 | 4 | 0.003 | 0% | 11.09 | 7.62 | 0.25 | 23.26 | 3.74 | 8.86 | 8.70 | 0.08 |
| 8 | 0.4 | 4 | 0.003 | 5% | 1.32 | 2.54 | 1.28 | 6.53 | 1.78 | 0.71 | 3.53 | 0.81 |
| Uniform play in the whole game | | | | | 7.9 | 7.5 | 16.6 | 4.3 | 20.3 | 14.9 | 13.5 | 18.8 |
