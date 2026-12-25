# Topic 56, step 1: does a verdict on a training recipe hold for the next game?

Written by `experiments/t56_tables.py`. Plan: `research_topics_6/56-how-many-games-for-a-verdict.md` in claude-scratch. Eight recipes for a small network, eight large games, two seeds. An error is NashConv over the payoff range. *Right:* the recipe that is better on the mean of the other games is also better in this game. Only pairs count that differ by at least 1.25 times in the game, the same way in both seeds.

## Verdict

**86% right (72% to 86%), predicted from seven other games. Line: 75%. So: step 2.** **The band spans the line**, so the other verdict isn't ruled out. In brackets the 90% band over the games.

Predicted only from games of other shapes (amendment 16): **81%** (69% to 84%), chance 50% (36% to 64%). This falls on the same side of the line. Its band spans the line.

## Right pairs by the number of other games

| Other games | 1 | 2 | 4 | 7 |
|---|---|---|---|---|
| Right pairs | 74% | 78% | 81% | 86% |

- **Ceiling:** the other seed of the same game has the same sign in 89% (86% to 93%) of the pairs that differ by 1.25 times in one seed.
- **The same pairs, predicted from the other seven games:** 83%. This is the number to hold against the ceiling, because the share above leaves out pairs whose seeds disagree.
- **Chance:** 50% (36% to 63%) with the recipes shuffled within each game. 0.0% of the shufflings are as high as the share found.

![Share of right pairs by the number of other games](t56-curve.png)

## Game by game

| Game | Nodes | Places | Counting pairs of 28 | Right, from seven others | Right, from other shapes | Ceiling's pairs of 56 | Other seed | Other games |
|---|---|---|---|---|---|---|---|---|
| `duel:seed=3035` | 10,292 | 86 | 25 | 88% | 80% | 48 | 96% | 85% |
| `duel:seed=8941` | 10,292 | 86 | 22 | 77% | 68% | 43 | 95% | 79% |
| `duel:seed=7036` | 10,797 | 628 | 23 | 74% | 65% | 49 | 92% | 73% |
| `duel:seed=1938` | 11,309 | 628 | 23 | 91% | 78% | 44 | 95% | 89% |
| `signal:seed=1938` | 18,271 | 528 | 26 | 85% | 85% | 48 | 96% | 85% |
| `signal:seed=3169` | 14,257 | 120 | 23 | 83% | 83% | 50 | 84% | 78% |
| `signal:seed=9566` | 18,901 | 1,440 | 21 | 95% | 95% | 50 | 82% | 90% |
| `signal:seed=1934` | 18,901 | 1,440 | 15 | 93% | 93% | 41 | 73% | 83% |

Built alike, with other payoffs: `duel:seed=3035` and `duel:seed=8941`, `duel:seed=7036` and `duel:seed=1938`, `signal:seed=9566` and `signal:seed=1934`.

Pairs that differ by 1.25 times but whose seeds disagree, in all games together: 8.

## Beside the deciding number

| Errors | Share | Band | By the same line | Only from other shapes | Ceiling | Same pairs, other games | Chance | From 1, 2, 4 games |
|---|---|---|---|---|---|---|---|---|
| **Last network, round 800 (decides)** | 86% | 72% to 86% | step 2, band spans the line | 81% (69% to 84%) | 89% | 83% | 50% | 74%, 78%, 81% |
| Mean of the readings at rounds 760 to 800 | 87% | 73% to 89% | step 2, band spans the line | 81% (72% to 87%) | 88% | 83% | 50% | 76%, 80%, 83% |
| Round 200 | 72% | 57% to 83% | stop, band spans the line | 71% (54% to 82%) | 80% | 71% | 50% | 61%, 67%, 71% |
| Averaged weights, round 800 | 82% | 68% to 84% | step 2, band spans the line | 81% (65% to 83%) | 87% | 80% | 50% | 73%, 77%, 79% |

| Family | From its own three other games | From all seven others | From the other family's four |
|---|---|---|---|
| `duel` | 86% | 83% | 74% |
| `signal` | 86% | 89% | 71% |

### How near the line

- Pairs that count from 1.2 times on: 85%. From 1.3 times on: 87%.
- Without one game: 83% (`duel:seed=3035`), 84% (`duel:seed=8941`), 84% (`duel:seed=7036`), 81% (`duel:seed=1938`), 86% (`signal:seed=1938`), 84% (`signal:seed=3169`), 80% (`signal:seed=9566`), 84% (`signal:seed=1934`).

## Each switch alone

*Effect:* error with the higher value over error with the lower one, geometric mean over the recipes, seeds and games. Above 1 the higher value is worse. A switch can't be told here from the other three together.

| Switch | Low | High | Games whose sign the other seven give | Effect | Band | `duel:seed=3035` | `duel:seed=8941` | `duel:seed=7036` | `duel:seed=1938` | `signal:seed=1938` | `signal:seed=3169` | `signal:seed=9566` | `signal:seed=1934` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pull | 0.1 | 0.4 | 7 of 8 | 0.55 | 0.44 to 0.68 | 0.37 | 0.86 | 1.06 | 0.98 | 0.25 | 0.35 | 0.55 | 0.53 |
| Passes over a batch | 1 | 4 | 0 of 8 | 1.01 | 0.93 to 1.11 | 1.63 | 1.34 | 0.99 | 1.17 | 0.69 | 0.90 | 0.90 | 0.78 |
| Rate | 0.001 | 0.003 | 4 of 8 | 1.10 | 0.96 to 1.26 | 0.98 | 1.22 | 0.69 | 0.89 | 1.58 | 1.75 | 1.03 | 1.00 |
| Uniform play in the copy | 0 | 0.05 | 8 of 8 | 0.39 | 0.32 to 0.48 | 0.48 | 0.58 | 0.36 | 0.21 | 0.37 | 0.56 | 0.26 | 0.50 |

| Games whose sign the other seven give | Pull | Passes | Rate | Uniform play |
|---|---|---|---|---|
| Rounds 760 to 800 | 6 of 8, effect 0.57 | 0 of 8, effect 1.01 | 5 of 8, effect 1.09 | 8 of 8, effect 0.40 |
| Round 200 | 6 of 8, effect 0.72 | 5 of 8, effect 0.82 | 2 of 8, effect 0.99 | 7 of 8, effect 0.65 |
| Averaged weights | 6 of 8, effect 0.61 | 3 of 8, effect 0.93 | 0 of 8, effect 1.01 | 8 of 8, effect 0.36 |

## Errors at round 800, % of the payoff range, geometric mean of the two seeds

| Recipe | Pull | Passes | Rate | Uniform play | `duel:seed=3035` | `duel:seed=8941` | `duel:seed=7036` | `duel:seed=1938` | `signal:seed=1938` | `signal:seed=3169` | `signal:seed=9566` | `signal:seed=1934` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1 | 1 | 0.001 | 0% | 10.12 | 1.97 | 3.00 | 2.66 | 3.50 | 1.62 | 10.33 | 9.17 |
| 2 | 0.4 | 1 | 0.001 | 5% | 1.70 | 0.96 | 0.90 | 0.51 | 0.23 | 0.34 | 1.84 | 3.00 |
| 3 | 0.1 | 4 | 0.001 | 5% | 5.85 | 0.95 | 0.39 | 0.53 | 0.95 | 1.09 | 4.51 | 7.69 |
| 4 | 0.4 | 4 | 0.001 | 0% | 4.07 | 1.11 | 1.04 | 1.80 | 0.48 | 0.73 | 7.54 | 7.46 |
| 5 | 0.1 | 1 | 0.003 | 5% | 3.22 | 0.68 | 0.25 | 0.29 | 1.58 | 2.25 | 4.15 | 9.01 |
| 6 | 0.4 | 1 | 0.003 | 0% | 2.68 | 1.28 | 0.80 | 1.89 | 1.49 | 1.31 | 10.74 | 10.33 |
| 7 | 0.1 | 4 | 0.003 | 0% | 15.25 | 3.14 | 1.61 | 2.63 | 2.69 | 2.71 | 11.60 | 8.82 |
| 8 | 0.4 | 4 | 0.003 | 5% | 2.91 | 1.62 | 0.78 | 0.57 | 0.36 | 0.51 | 1.38 | 1.90 |
| Uniform play in the whole game | | | | | 19.1 | 6.6 | 1.5 | 2.5 | 17.5 | 22.7 | 20.3 | 17.9 |

## The pull in payoffs

The setting times the spread of the advantages, mean over rounds 701 to 800 and both seeds. The payoffs' range is 2.

| Recipe | Setting | `duel:seed=3035` | `duel:seed=8941` | `duel:seed=7036` | `duel:seed=1938` | `signal:seed=1938` | `signal:seed=3169` | `signal:seed=9566` | `signal:seed=1934` |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1 | 0.052 | 0.046 | 0.053 | 0.044 | 0.010 | 0.012 | 0.014 | 0.030 |
| 2 | 0.4 | 0.208 | 0.182 | 0.213 | 0.176 | 0.031 | 0.060 | 0.089 | 0.099 |
| 3 | 0.1 | 0.052 | 0.046 | 0.053 | 0.044 | 0.007 | 0.014 | 0.023 | 0.023 |
| 4 | 0.4 | 0.208 | 0.183 | 0.213 | 0.176 | 0.028 | 0.053 | 0.067 | 0.082 |
| 5 | 0.1 | 0.052 | 0.046 | 0.053 | 0.044 | 0.007 | 0.012 | 0.023 | 0.025 |
| 6 | 0.4 | 0.208 | 0.183 | 0.213 | 0.176 | 0.024 | 0.055 | 0.077 | 0.098 |
| 7 | 0.1 | 0.052 | 0.045 | 0.053 | 0.044 | 0.007 | 0.014 | 0.017 | 0.024 |
| 8 | 0.4 | 0.208 | 0.182 | 0.213 | 0.176 | 0.030 | 0.060 | 0.095 | 0.105 |
