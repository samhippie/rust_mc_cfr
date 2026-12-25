# Topic 51, tables

Written by `experiments/t51_tables.py tables`; how every number is made is described there. *Raw error:* the network's NashConv over the payoff range, geometric mean over passes 801 to 1,000. *Lag:* that over the exact update's in the same game. *Practice:* 43 games an infoset and pass. *Band:* 90%, over the draws.

## Verdicts

|  | Lag | Raw error | Holds, against | Verdict | Stored games |
|---|---|---|---|---|---|
| **P1.** Five cards over three | 1.13 (1.00 to 1.26) | 1.40 (1.22 to 1.62) | at least 1.5, at most 1.15 | **undecided** | rank correlation with the lag +0.59; 2.1 times in one fit |
| **P2.** Three raises over one | 0.59 (0.54 to 0.63) | 1.23 (1.00 to 1.49) | at least 1.5, at most 1.15 | **undecided** | +0.18; 1.9 times in one fit |
| **P3.** P1's ratio, network over table | 1.12 (1.03 to 1.20) | 1.12 (1.03 to 1.20) | at least 1.3, at most 1.1 | **undecided** |  |
| **P4.** 61,920 games over 5,160, smallest shape | 0.69 (0.60 to 0.78) | 0.69 (0.60 to 0.78) | at most 0.67, at least 0.87 | **undecided** | 5 times more games a pass: 0.63 to 0.83, two games |
| **P5.** The share's part of the mean ln hole factor | 69% gone (27% to 108%) | factors 1.10 (1.05 to 1.17) without, 1.03 (0.99 to 1.07) with it | at least 50%, at most 20%; only if the factor without it is at least 1.65 | **no verdict** | four picked games, pull 0.1: factors 1.7 to 4.8 |

Games without a lag, because the exact update is under 10⁻⁶ of the payoff range: 0. P3 and P4 compare runs on the same game, so lag and raw error are one number there.

Chance's reach by the spread of all these draws (lag, raw error): P1 1.15 and 1.19, P2 1.10 and 1.28, P3 1.10 and 1.10, P4 1.18 and 1.18.

### With and without a random table, and by kind

*By kind:* the band if whole kinds of three-card games are redrawn, not single draws (t51_traits.py). No verdict uses it.

|  |  | With a table, draws | Without, each draw | Band by kind | Draws above 1 | Lowest and highest draw | Spread of ln between draws |
|---|---|---|---|---|---|---|---|
| P1 | lag | 1.16 (1.02 to 1.31), 10 | 1.14 and 0.83 | 1.00 to 1.26 | 8 of 12 | 0.72 to 1.53 | 0.25 |
| P1 | raw | 1.44 (1.24 to 1.69), 10 | 1.53 and 0.99 | 1.23 to 1.62 | 9 of 12 | 0.96 to 2.72 | 0.31 |
| P2 | lag | 0.59 (0.53 to 0.64), 10 | 0.57 and 0.59 | 0.54 to 0.63 | 0 of 12 | 0.39 to 0.74 | 0.17 |
| P2 | raw | 1.30 (1.04 to 1.58), 10 | 0.66 and 1.25 | 1.00 to 1.48 | 9 of 12 | 0.47 to 2.13 | 0.43 |
| P3 | lag | 1.13 (1.05 to 1.22), 10 | 1.30 and 0.82 | 1.03 to 1.20 | 9 of 12 | 0.82 to 1.42 | 0.17 |
| P3 | raw | 1.13 (1.05 to 1.22), 10 | 1.30 and 0.82 | 1.03 to 1.20 | 9 of 12 | 0.82 to 1.42 | 0.17 |
| P4 | lag | 0.66 (0.56 to 0.75), 10 | 0.86 and 0.90 | 0.60 to 0.78 | 0 of 12 | 0.34 to 0.97 | 0.29 |
| P4 | raw | 0.66 (0.56 to 0.75), 10 | 0.86 and 0.90 | 0.60 to 0.78 | 0 of 12 | 0.34 to 0.97 | 0.29 |
| P5 | hole factor, plain | 1.11 (1.04 to 1.18), 10 | 1.03 and 1.17 | 1.05 to 1.17 | 11 of 12 | 0.93 to 1.46 | 0.12 |
| P5 | hole factor, share | 1.03 (0.98 to 1.07), 10 | 1.02 and 1.11 | 0.99 to 1.07 | 8 of 12 | 0.90 to 1.23 | 0.08 |

Different games but for the cards' names: 12 among the 12 with three cards, 12 among the 12 with five (either number of raises).

## Errors by shape and arm

Geometric means over 12 draws and two seeds.

| Shape | Arm | Games a pass | Exact update | Raw error | Averaged weights | Lag | Seconds a run |
|---|---|---|---|---|---|---|---|
| 3 cards, 1 raise | practice | 5,160 | 3.76e-03 | 8.61e-03 | 7.17e-03 | 2.29 | 16 |
| 3 cards, 1 raise | table | 5,160 | 3.76e-03 | 5.68e-03 | 5.28e-03 | 1.51 | 8 |
| 3 cards, 1 raise | games | 61,920 | 3.76e-03 | 5.94e-03 | 5.33e-03 | 1.58 | 19 |
| 5 cards, 1 raise | practice | 13,760 | 3.50e-03 | 1.11e-02 | 9.23e-03 | 3.18 | 21 |
| 5 cards, 1 raise | table | 13,760 | 3.50e-03 | 5.74e-03 | 5.45e-03 | 1.64 | 9 |
| 5 cards, 1 raise | games | 61,920 | 3.50e-03 | 8.13e-03 | 6.80e-03 | 2.32 | 23 |
| 3 cards, 3 raises | practice | 22,704 | 5.90e-03 | 9.74e-03 | 8.97e-03 | 1.65 | 26 |
| 3 cards, 3 raises | table | 22,704 | 5.90e-03 | 7.23e-03 | 7.03e-03 | 1.22 | 11 |
| 3 cards, 3 raises | games | 61,920 | 5.90e-03 | 8.45e-03 | 7.83e-03 | 1.43 | 29 |
| 5 cards, 3 raises | practice | 61,920 | 9.79e-03 | 1.48e-02 | 1.17e-02 | 1.52 | 51 |
| 5 cards, 3 raises | table | 61,920 | 9.79e-03 | 1.13e-02 | 9.42e-03 | 1.16 | 22 |
| 5 cards, 3 raises | plain | 61,920 | 9.79e-03 | 2.19e-02 | 1.86e-02 | 2.23 | 51 |
| 5 cards, 3 raises | share | 61,920 | 9.79e-03 | 1.15e-02 | 9.59e-03 | 1.18 | 51 |

## How common are holes?

61,920 games a pass on every shape, pull 0.1. *Hole factor:* the error after pass 1,000 over that with exact play at the rare places.

|  | Shape | Runs with a factor of at least 1.5 | Draws, mean of both seeds | Mean factor (band) | Largest | Rare places, mean |
|---|---|---|---|---|---|---|
| network | 3 cards, 1 raise | 0 of 24 | 0 | 1.00 (1.00 to 1.00) | 1.0 | 9 of 120 |
| network | 5 cards, 1 raise | 0 of 24 | 0 | 1.00 (1.00 to 1.00) | 1.0 | 17 of 320 |
| network | 3 cards, 3 raises | 0 of 24 | 0 | 1.01 (1.00 to 1.02) | 1.2 | 132 of 528 |
| network | 5 cards, 3 raises | 0 of 24 | 0 | 1.02 (1.01 to 1.04) | 1.2 | 516 of 1440 |
| averaged weights | 3 cards, 1 raise | 0 of 24 | 0 | 1.00 (1.00 to 1.00) | 1.0 | 8 of 120 |
| averaged weights | 5 cards, 1 raise | 0 of 24 | 0 | 1.00 (1.00 to 1.00) | 1.0 | 15 of 320 |
| averaged weights | 3 cards, 3 raises | 0 of 24 | 0 | 1.01 (1.00 to 1.02) | 1.1 | 127 of 528 |
| averaged weights | 5 cards, 3 raises | 0 of 24 | 0 | 1.02 (1.01 to 1.03) | 1.1 | 500 of 1440 |

The other arms (rare counts by their own games a pass, so not comparable between shapes):

| Arm | Shape | Runs with a factor of at least 1.5 | Mean factor (band) | Rare places, mean |
|---|---|---|---|---|
| practice | 3 cards, 1 raise | 0 of 24 | 1.00 (1.00 to 1.00) | 17 of 120 |
| practice | 5 cards, 1 raise | 0 of 24 | 1.00 (1.00 to 1.00) | 29 of 320 |
| practice | 3 cards, 3 raises | 0 of 24 | 1.04 (1.02 to 1.07) | 152 of 528 |
| practice | 5 cards, 3 raises | 0 of 24 | 1.02 (1.01 to 1.04) | 516 of 1440 |
| plain | 5 cards, 3 raises | 1 of 24 | 1.10 (1.05 to 1.17) | 730 of 1440 |
| share | 5 cards, 3 raises | 1 of 24 | 1.03 (0.99 to 1.07) | 584 of 1440 |

## Exploring: the gauge

The last network's error over that of its averaged weights, geometric mean over the readings after pass 800. No line was set.

| Arm | 3 cards, 1 raise | 5 cards, 1 raise | 3 cards, 3 raises | 5 cards, 3 raises |
|---|---|---|---|---|
| practice | 1.20 (1.13 to 1.28) | 1.21 (1.17 to 1.24) | 1.09 (1.02 to 1.14) | 1.27 (1.19 to 1.36) |
| table | 1.08 (1.02 to 1.13) | 1.05 (1.02 to 1.08) | 1.03 (0.98 to 1.07) | 1.21 (1.14 to 1.27) |
| games | 1.11 (1.05 to 1.21) | 1.20 (1.15 to 1.24) | 1.08 (1.02 to 1.14) |  |
| plain |  |  |  | 1.18 (1.13 to 1.23) |
| share |  |  |  | 1.20 (1.15 to 1.26) |

| How the gauge changes | Five cards over three | Three raises over one |
|---|---|---|
| network, equal practice | 1.09 (1.04 to 1.14) | 0.98 (0.92 to 1.03) |
| network, equal games | 1.12 (1.07 to 1.18) | 1.02 (0.94 to 1.09) |
| table, equal practice | 1.07 (1.02 to 1.12) | 1.05 (0.98 to 1.11) |

More games (61,920 over equal practice): 3 cards, 1 raise 0.93 (0.89 to 0.97), 5 cards, 1 raise 0.99 (0.95 to 1.03), 3 cards, 3 raises 0.99 (0.98 to 1.01).

## Exploring: how often exact play mixes

Solutions with a NashConv of at most 3e-07 of the payoff range. *Share:* of play at places where no action has 98%.

| Shape | Games that mix | Share, median and range | Mixing places reached, median |
|---|---|---|---|
| 3 cards, 1 raise | 12 of 12 | 0.39 (0.16 to 0.65) | 20 of 120 |
| 5 cards, 1 raise | 12 of 12 | 0.50 (0.29 to 0.61) | 78 of 320 |
| 3 cards, 3 raises | 12 of 12 | 0.53 (0.15 to 0.75) | 66 of 528 |
| 5 cards, 3 raises | 12 of 12 | 0.64 (0.44 to 0.67) | 238 of 1440 |

Rank correlation of the share with what the network does at equal practice, bands over the draws:

|  | All 48 games | Mean of the four shapes | 3 cards, 1 raise | 5 cards, 1 raise | 3 cards, 3 raises | 5 cards, 3 raises |
|---|---|---|---|---|---|---|
| lag | -0.32 (-0.59 to +0.00) | +0.05 (-0.27 to +0.37) | -0.22 | -0.07 | +0.04 | +0.46 |
| raw | +0.54 (+0.37 to +0.68) | +0.41 (+0.10 to +0.63) | +0.12 | +0.65 | +0.46 | +0.41 |
| gauge | +0.31 (+0.11 to +0.51) | +0.33 (+0.15 to +0.48) | +0.37 | +0.36 | +0.29 | +0.32 |

219.3 core-minutes in all.

## Exploring: the old form beside the new one

Cards without replacement (first version, stopped: with three cards the public card shows both players everything) and with it. No line, never pooled. Equal practice; bands are 90% over the draws.

|  | Old form, lag | Old form, raw error | New form, lag | New form, raw error |
|---|---|---|---|---|
| Five cards over three, both numbers of raises | 1.30 (0.45 to 3.75), 5 draws | 4.97 (3.05 to 8.20), 5 draws | 1.13 (1.00 to 1.26), 12 draws | 1.40 (1.22 to 1.62), 12 draws |
| with one raise | 0.37 (0.11 to 1.38), 5 draws | 2.39 (1.69 to 3.50), 5 draws | 1.39 (1.12 to 1.67), 12 draws | 1.29 (0.99 to 1.67), 12 draws |
| with three raises | 4.49 (1.88 to 10.73), 5 draws | 10.34 (5.30 to 20.97), 5 draws | 0.92 (0.82 to 1.03), 12 draws | 1.52 (1.31 to 1.78), 12 draws |
| the same with a table | 0.85 (0.62 to 1.19), 5 draws | 3.25 (2.43 to 4.44), 5 draws | 1.01 (0.95 to 1.07), 12 draws | 1.26 (1.16 to 1.37), 12 draws |
| network over table (P3's) | 1.53 (0.76 to 3.30), 5 draws | 1.53 (0.76 to 3.30), 5 draws | 1.12 (1.03 to 1.20), 12 draws | 1.12 (1.03 to 1.20), 12 draws |
| Three raises over one | 0.49 (0.25 to 0.96), 5 draws | 2.46 (1.70 to 3.52), 5 draws | 0.59 (0.54 to 0.63), 12 draws | 1.23 (1.00 to 1.49), 12 draws |
| More games, smallest shape (old 13.8 times, new 12 times) | 0.81 (0.63 to 1.02), 5 draws | 0.81 (0.63 to 1.02), 5 draws | 0.69 (0.60 to 0.78), 12 draws | 0.69 (0.60 to 0.78), 12 draws |

| Form | Shape | Draws | Exact update | Its spread of ln | Raw error of the network | Draws without a lag |
|---|---|---|---|---|---|---|
| old | 3 cards, 1 raise | 5 | 4.10e-04 | 1.42 | 6.82e-03 | 0 |
| old | 5 cards, 1 raise | 5 | 2.62e-03 | 0.57 | 1.63e-02 | 0 |
| old | 3 cards, 3 raises | 5 | 3.44e-03 | 0.33 | 8.09e-03 | 0 |
| old | 5 cards, 3 raises | 5 | 7.93e-03 | 0.35 | 8.36e-02 | 0 |
| new | 3 cards, 1 raise | 12 | 3.76e-03 | 0.27 | 8.61e-03 | 0 |
| new | 5 cards, 1 raise | 12 | 3.50e-03 | 0.37 | 1.11e-02 | 0 |
| new | 3 cards, 3 raises | 12 | 5.90e-03 | 0.27 | 9.74e-03 | 0 |
| new | 5 cards, 3 raises | 12 | 9.79e-03 | 0.36 | 1.48e-02 | 0 |

Hole factors in both forms (network; the old draws' weren't asked for):

| Form | Arm | Shape | Runs with a factor of at least 1.5 | Mean factor (band) | Largest | Rare places, mean |
|---|---|---|---|---|---|---|
| old | equal games | 3 cards, 1 raise | 3 of 10 | 1.25 (1.00 to 1.56) | 2.1 | 31 |
| old | equal games | 5 cards, 1 raise | 0 of 10 | 1.01 (1.00 to 1.02) | 1.0 | 24 |
| old | equal games | 3 cards, 3 raises | 5 of 10 | 2.73 (1.56 to 5.13) | 14.2 | 288 |
| old | equal games | 5 cards, 3 raises | 10 of 10 | 5.60 (2.89 to 10.29) | 17.9 | 526 |
| old | plain | 5 cards, 3 raises | 10 of 10 | 4.38 (2.71 to 6.83) | 27.2 | 690 |
| old | share | 5 cards, 3 raises | 9 of 10 | 4.35 (2.72 to 6.96) | 22.1 | 608 |
| new | equal games | 3 cards, 1 raise | 0 of 24 | 1.00 (1.00 to 1.00) | 1.0 | 9 |
| new | equal games | 5 cards, 1 raise | 0 of 24 | 1.00 (1.00 to 1.00) | 1.0 | 17 |
| new | equal games | 3 cards, 3 raises | 0 of 24 | 1.01 (1.00 to 1.02) | 1.2 | 132 |
| new | equal games | 5 cards, 3 raises | 0 of 24 | 1.02 (1.01 to 1.04) | 1.2 | 516 |
| new | plain | 5 cards, 3 raises | 1 of 24 | 1.10 (1.05 to 1.17) | 1.6 | 730 |
| new | share | 5 cards, 3 raises | 1 of 24 | 1.03 (0.99 to 1.07) | 1.5 | 584 |

Raw error on the largest shape (not asked for):

| Form |  | Ratio | Draws below 1 |
|---|---|---|---|
| old | `share` over `plain` (both pull 0.027) | 0.71 (0.56 to 0.90) | 4 of 5 |
| old | `plain` over pull 0.1 | 0.73 (0.53 to 1.00) | 4 of 5 |
| old | `share` over pull 0.1 | 0.52 (0.38 to 0.72) | 5 of 5 |
| new | `share` over `plain` (both pull 0.027) | 0.53 (0.46 to 0.60) | 12 of 12 |
| new | `plain` over pull 0.1 | 1.47 (1.20 to 1.82) | 3 of 12 |
| new | `share` over pull 0.1 | 0.78 (0.70 to 0.87) | 9 of 12 |

## Lookup: does the public card show both players everything? (amendment 24)

The 30 games topics 45 and 46 trained on, from the lowest exact level up. Counted from the rules, deal by deal, and again from every last-round infoset of the trees: both agree.

| Game | Group in topic 45 | Deck | Public cards | Raises | Both know everything after the public card | Infosets | Exact level | Hole factor, topic 46 |
|---|---|---|---|---|---|---|---|---|
| 40228 | low | 2 ranks, 2 suits, with replacement | 1 | 1 | never | 56 | 2.5e-04 |  |
| 84636 | low | 4 ranks, 2 suits | 0 | 1 | never (no public card) | 16 | 4.6e-04 |  |
| 35482 | low | 3 ranks, 3 suits | 0 | 1 | never (no public card) | 12 | 4.9e-04 |  |
| 92571 | low | 4 ranks, 3 suits | 0 | 1 | never (no public card) | 16 | 5.9e-04 |  |
| 62889 | low | 5 ranks, 3 suits | 0 | 1 | never (no public card) | 20 | 6.1e-04 |  |
| 23030 | low | 3 ranks, 2 suits | 0 | 3 | never (no public card) | 24 | 1.1e-03 |  |
| 68366 | part 2 | 3 ranks, 2 suits, with replacement | 1 | 1 | never | 120 | 1.9e-03 |  |
| 65691 | part 2 | 3 ranks, 2 suits | 1 | 1 | never | 120 | 2.2e-03 |  |
| 34013 | part 2 | 4 ranks, 1 suit | 1 | 1 | never | 160 | 2.4e-03 |  |
| 94266 | ordinary | 5 ranks, 3 suits | 0 | 3 | never (no public card) | 40 | 2.4e-03 |  |
| 91737 | ordinary | 5 ranks, 1 suit | 1 | 1 | never | 260 | 2.5e-03 |  |
| 37633 | ordinary | 2 ranks, 3 suits, with replacement | 1 | 1 | never | 56 | 2.5e-03 |  |
| 11336 | ordinary | 3 ranks, 1 suit | 1 | 3 | **always** | 360 | 2.7e-03 |  |
| 58237 | ordinary | 5 ranks, 1 suit | 1 | 1 | never | 260 | 2.8e-03 |  |
| 43233 | ordinary | 4 ranks, 1 suit, with replacement | 1 | 1 | never | 208 | 2.9e-03 |  |
| 92021 | part 2 | 4 ranks, 1 suit | 1 | 2 | never | 384 | 3.1e-03 |  |
| 66549 | part 2 | 3 ranks, 1 suit, with replacement | 1 | 1 | never | 120 | 3.9e-03 |  |
| 35081 | part 2 | 3 ranks, 2 suits | 1 | 1 | never | 120 | 4.2e-03 |  |
| 85726 | part 2 | 5 ranks, 1 suit | 1 | 2 | never | 630 | 5.9e-03 | 3.90 |
| 45055 | part 2 | 5 ranks, 1 suit | 1 | 3 | never | 1160 | 6.6e-03 | 4.80 |
| 25284 | part 2 | 4 ranks, 2 suits | 1 | 1 | never | 208 | 6.7e-03 |  |
| 39499 | part 2 | 3 ranks, 2 suits | 1 | 2 | never | 288 | 6.9e-03 |  |
| 25286 | part 2 | 5 ranks, 1 suit | 1 | 2 | never | 630 | 7.4e-03 | 3.37 |
| 35546 | part 2 | 2 ranks, 2 suits | 1 | 3 | never (one of the two knows in 67% of deals) | 240 | 7.8e-03 |  |
| 60568 | part 2 | 2 ranks, 2 suits | 1 | 3 | never (one of the two knows in 67% of deals) | 240 | 8.3e-03 |  |
| 39293 | part 2 | 4 ranks, 1 suit | 1 | 2 | never | 384 | 8.8e-03 | 1.70 |
| 13655 | part 2 | 3 ranks, 2 suits | 1 | 2 | never | 288 | 1.1e-02 |  |
| 87111 | part 2 | 4 ranks, 1 suit | 1 | 2 | never | 384 | 1.3e-02 |  |
| 30423 | part 2 | 4 ranks, 1 suit | 1 | 3 | never | 704 | 1.7e-02 |  |
| 29985 | part 2 | 3 ranks, 2 suits | 1 | 2 | never | 288 | 1.7e-02 |  |

