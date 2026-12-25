# Topic 51: stopped after the first five draws

Written by `experiments/t51_why.py`. **Only spreads were looked at, no effect.** *Spread:* standard deviation of ln between the five draws. *Chance's reach:* exp(1.96 × spread / √20). The plan stops the topic if it is over 1.5.

## The spreads the plan asks for

|  | Measure | Spread | Chance's reach, 20 draws |  | Reach, 90% band from the spread's own uncertainty | Spread without one of the draws | Draws needed for 1.5 |
|---|---|---|---|---|---|---|---|
| P1. Five cards over three | lag | 1.53 | **1.96** | **over 1.5** | 1.55 to 4.92 | 1.27 to 1.71 | 55 |
| P1. Five cards over three | raw | 0.75 | **1.39** | fine | 1.24 to 2.18 | 0.56 to 0.85 | 14 |
| P2. Three raises over one | lag | 1.01 | **1.56** | **over 1.5** | 1.33 to 2.87 | 0.79 to 1.17 | 25 |
| P2. Three raises over one | raw | 0.58 | **1.29** | fine | 1.18 to 1.83 | 0.33 to 0.67 | 8 |

## Where it comes from

Network at equal practice, by shape. All are spreads of ln.

| Shape | Network's error, between draws | Exact update's error, between draws | Lag, between draws | Correlation of the two errors | Network's error, between the two seeds of a draw |
|---|---|---|---|---|---|
| 3 cards, 1 raise | 0.64 | 1.42 | 2.00 | -0.88 | 0.45 |
| 5 cards, 1 raise | 0.34 | 0.57 | 0.59 | +0.22 | 0.10 |
| 3 cards, 3 raises | 0.93 | 0.33 | 0.95 | +0.11 | 0.77 |
| 5 cards, 3 raises | 0.32 | 0.35 | 0.51 | -0.15 | 0.18 |

Each half of P1 and P2 alone, and the two predictions the plan sets no limit for:

|  | Spread of the lag | Spread of the raw error |
|---|---|---|
| Five cards over three, 1 raise | 1.91, reach 2.31 | 0.56, reach 1.28 |
| Five cards over three, 3 raises | 1.35, reach 1.81 | 1.00, reach 1.55 |
| Three raises over one, 3 cards | 1.39, reach 1.84 | 0.69, reach 1.35 |
| Three raises over one, 5 cards | 0.95, reach 1.52 | 0.62, reach 1.31 |
| P3 | 1.08, reach 1.61 | 1.08, reach 1.61 |
| P4 | 0.35, reach 1.17 | 0.35, reach 1.17 |

Among the five draws 2 pairs have the same three-card games but for the cards' names (35945 and 83994, 46302 and 59824). The exact update's errors there are equal to 4e-13, as they must be. The network's differ with a spread of 0.53 (mean of two seeds each).

Games with an exact level under 10⁻⁶ of the payoff range: 0 of 20.

## The games

460 seeds looked at for 20 draws: 362 had a tree that was there already, 78 were settled. 18 of the 20 have a random table.

Different trees among all 460 seeds with three cards and one raise: 104. Of the 98 tested, unsettled: 24, all with a first bet of 1, 4. New unsettled trees among the last 150 seeds: 2.

But for the cards' names, the 20 three-card games are **4** (bets 1-1 4 times, bets 1-2 6 times, bets 1-3 4 times, bets 1-4 6 times), and all of them are the ordinary game where the higher card wins: 20 of 20. The 20 five-card games are 20, of which 2 follow a ranking.

68.7 core-minutes in all.
