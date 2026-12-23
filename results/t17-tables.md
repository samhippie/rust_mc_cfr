# Topic 17: which new games stop the recommended rule

Reads results/t17-*.csv(.gz) (experiments/t17_games.py, t17_runs.py, t17_traits.py). Levels are log10 of NashConv over the range, the better of
the answer and the last iterate, not below -13; solved = at or below -11. Every rate is per unsettled game.

## The games

| Family | Drawn | Didn't fit | Settled | Unsettled | Nodes, median (most) |
|---|---|---|---|---|---|
| signal | 442 | 88 | 108 | 200 | 1891 (55891) |
| duel | 492 | 55 | 187 | 200 | 941 (49221) |
| leduc | 256 | 9 | 19 | 200 | 9577 (51905) |

## The screen: one copy, 5,000 iterations

| Family | Unsolved: R/sparse | RSHALF | UCF | Two rules three orders apart | Chosen | Confirmed |
|---|---|---|---|---|---|---|
| signal | 41 | 37 | 21 | 23 | 41 | 41 |
| duel | 83 | 72 | 66 | 25 | 83 | 45 |
| leduc | 130 | 121 | 60 | 76 | 131 | 45 |

## The classes at 50,000 iterations

| Family | full-prediction stall | UCF stuck | pace fault | copy-sensitive | In any |
|---|---|---|---|---|---|
| signal | 6 | 5 | 2 | 7 | 15 |
| duel | 5 | 19 | 2 | 5 | 27 |
| leduc | 2 | 5 | 2 | 4 | 8 |
| all | 13 | 29 | 6 | 16 | 50 |

## P1: where full-prediction stalls come from

13 members: {'signal': 6, 'duel': 5, 'leduc': 2}. Signal and Leduc 62%, duels 38% (14% to 68%). **Against.** Weighted back to the full families, duels are 44%.

## P4: how often UCF is stuck

Weighted back to the full families; bands as in `share`.

| Games | Unsettled | Confirmed | UCF stuck among them | Rate: full-prediction stall | Rate: UCF stuck | Rate: pace fault | Rate: copy-sensitive |
|---|---|---|---|---|---|---|---|
| signal | 200 | 41 | 5 | 3.0% (0.9% to 5.6%) | 2.5% (0.6% to 4.9%) | 1.0% (0.0% to 2.6%) | 3.5% (1.2% to 6.3%) |
| duel | 200 | 45 | 19 | 4.6% (1.0% to 9.0%) | 17.5% (11.3% to 24.5%) | 1.8% (0.0% to 4.9%) | 4.6% (1.0% to 9.0%) |
| leduc | 200 | 45 | 5 | 2.9% (0.0% to 7.6%) | 7.3% (1.5% to 14.0%) | 2.9% (0.0% to 7.6%) | 5.8% (1.4% to 12.0%) |
| all | 600 | 131 | 29 | 3.5% (1.6% to 5.7%) | 9.1% (6.1% to 12.2%) | 1.9% (0.5% to 3.7%) | 4.6% (2.4% to 7.2%) |
| at most 350 sequences a player (topic 33's limit) | 471 | 80 | 20 | 2.6% (0.9% to 4.8%) | 8.3% (5.2% to 11.8%) | 1.4% (0.0% to 3.2%) | 3.8% (1.5% to 6.5%) |

UCF is stuck on 9.1% (6.1% to 12.2%). **Holds.**

Games the screen didn't choose, 60 at random: UCF is stuck on 0, unsolved in one copy on 0.

## P3: do the classes overlap?

Row's members that are also in the column's class.

|  | Members | full-prediction stall | UCF stuck | pace fault | copy-sensitive |
|---|---|---|---|---|---|
| full-prediction stall | 13 |  | 1 (8%) | 0 (0%) | 1 (8%) |
| UCF stuck | 29 | 1 (3%) |  | 6 (21%) | 6 (21%) |
| pace fault | 6 | 0 (0%) | 6 (100%) |  | 3 (50%) |
| copy-sensitive | 16 | 1 (6%) | 6 (38%) | 3 (19%) |  |

Largest overlap beside the expected exception: 38% of `copy-sensitive` are in `UCF stuck`. Pace faults that are copy-sensitive: 50%. **Neither way.**

UCF stuck, five copies each: unsolved in all of them on 23 of 29; of the three copies that didn't choose them, 9 of 87 runs are solved.

## Is it UCF or the game?

The games UCF is stuck on, and which other rule solves both of its copies.

| Family | UCF stuck | R/sparse solves it | RSHALF | UCF without the pace | No run of any rule solves it |
|---|---|---|---|---|---|
| signal | 5 | 0 | 0 | 2 | 3 |
| duel | 19 | 2 | 3 | 2 | 15 |
| leduc | 5 | 0 | 0 | 2 | 2 |
| all | 29 | 2 | 3 | 6 | 20 |

Unsolved in both copies on the 131 confirmed games: R/sparse 67, RSHALF 50, UCF 29.

## P2: can it be seen coming?

| Class | Halves | Members: fitted, judged | Tree model's AUC | Best single trait | UCF's level at 1,000 | Verdict |
|---|---|---|---|---|---|---|
| full-prediction stall | fitted on even | 6, 7 | 0.50 (0.42 to 0.65) | 0.78 (`pdcfr100_gap_near_0.001`) | 0.81 (0.72 to 0.89) | none: under 12 |
| full-prediction stall | reversed | 7, 6 | 0.52 (0.42 to 0.69) | 0.71 (`pdcfr100_support_wouldbe`) | 0.71 (0.54 to 0.84) | none: under 12 |
| UCF stuck | fitted on even | 10, 19 | 0.59 (0.48 to 0.70) | 0.83 (`cfr100_evpi_max`) | 0.87 (0.82 to 0.91) | none: under 12 |
| UCF stuck | reversed | 19, 10 | 0.56 (0.41 to 0.71) | 0.76 (`cfr100_evpi_max`) | 0.91 (0.85 to 0.95) | none: under 12 |

full-prediction stall, fitted on even (AUC on its own half 0.95):

```
|--- cfr100_evpi <= 0.023
|   |--- cfr100_support_wouldbe <= 0.560
|   |   |--- tree_uniform_nash_conv <= 0.198
|   |   |   |--- class: True
|   |   |--- tree_uniform_nash_conv >  0.198
|   |   |   |--- class: False
|   |--- cfr100_support_wouldbe >  0.560
|   |   |--- class: False
|--- cfr100_evpi >  0.023
|   |--- class: False
```

full-prediction stall, reversed (AUC on its own half 0.94):

```
|--- pdcfr100_nash_conv <= -2.900
|   |--- class: False
|--- pdcfr100_nash_conv >  -2.900
|   |--- tree_uniform_std <= 0.204
|   |   |--- class: False
|   |--- tree_uniform_std >  0.204
|   |   |--- tree_infosets <= 98.000
|   |   |   |--- class: False
|   |   |--- tree_infosets >  98.000
|   |   |   |--- class: True
```

UCF stuck, fitted on even (AUC on its own half 0.91):

```
|--- cfr100_evpi_max <= 0.090
|   |--- pdcfr100_nash_conv <= -4.034
|   |   |--- class: False
|   |--- pdcfr100_nash_conv >  -4.034
|   |   |--- tree_uniform_draw <= 0.228
|   |   |   |--- class: True
|   |   |--- tree_uniform_draw >  0.228
|   |   |   |--- class: False
|--- cfr100_evpi_max >  0.090
|   |--- pdcfr100_support_played <= 0.816
|   |   |--- class: False
|   |--- pdcfr100_support_played >  0.816
|   |   |--- class: True
```

UCF stuck, reversed (AUC on its own half 0.95):

```
|--- tree_uniform_nash_conv <= 0.070
|   |--- pdcfr100_evpi_max <= 0.042
|   |   |--- rule_edge <= 0.831
|   |   |   |--- class: True
|   |   |--- rule_edge >  0.831
|   |   |   |--- class: True
|   |--- pdcfr100_evpi_max >  0.042
|   |   |--- class: False
|--- tree_uniform_nash_conv >  0.070
|   |--- tree_infosets <= 203.000
|   |   |--- class: False
|   |--- tree_infosets >  203.000
|   |   |--- pdcfr100_gap_near_0.001 <= 0.178
|   |   |   |--- class: True
|   |   |--- pdcfr100_gap_near_0.001 >  0.178
|   |   |   |--- class: False
```

### The early sign (after the fact)

UCF's level in the screen. Games weighted back to the full families.

| Iterations | Still above | Games | Of the stuck games | Stuck among them |
|---|---|---|---|---|
| 1,000 | 10^-11 | 49% | 100% | 19% |
| 1,000 | 10^-8 | 44% | 100% | 21% |
| 1,000 | 10^-6 | 33% | 85% | 23% |
| 5,000 | 10^-11 | 25% | 100% | 36% |
| 5,000 | 10^-8 | 24% | 97% | 37% |
| 5,000 | 10^-6 | 6% | 29% | 48% |

### What the stuck duels share (after the fact, the best of about 70 traits)

| Hidden types a player can be | Duels | Confirmed | UCF stuck | Rate, weighted | Even places | Odd places |
|---|---|---|---|---|---|---|
| 1 | 70 | 5 | 1 | 3% | 5% | 0% |
| 2 | 67 | 15 | 5 | 14% | 10% | 20% |
| 3 | 63 | 25 | 13 | 34% | 22% | 41% |

## The odd games

Levels at 50,000, by copy. `no pace` is UCF without the pace.

| Game | Nodes | Classes | R/sparse 2, 3 | RSHALF 2, 3 | UCF 2 to 6 | no pace 2, 3 |
|---|---|---|---|---|---|---|
| `duel:seed=1689` | 361 | full-prediction stall, UCF stuck | -8.1, -8.1 | -13.0, -13.0 | -8.8, -8.9, -8.9, -9.0, -9.0 | -7.2, -7.5 |
| `duel:seed=8977` | 5140 | UCF stuck, pace fault | -13.0, -13.0 | -13.0, -13.0 | -6.6, -7.1, -6.8, -6.7, -7.5 | -13.0, -13.0 |
| `duel:seed=4451` | 11309 | copy-sensitive | -13.0, -13.0 | -13.0, -13.0 | -13.0, -8.2, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `duel:seed=7570` | 5140 | copy-sensitive | -11.9, -11.9 | -13.0, -13.0 | -7.9, -11.4, -13.0, -12.6, -13.0 | -8.1, -9.1 |
| `duel:seed=9347` | 11309 | UCF stuck | -8.2, -8.1 | -9.5, -9.8 | -9.1, -9.1, -9.2, -8.7, -9.9 | -10.1, -9.0 |
| `duel:seed=3447` | 11053 | UCF stuck | -7.5, -7.5 | -7.9, -7.9 | -8.7, -8.8, -8.3, -8.7, -8.8 | -7.9, -7.8 |
| `duel:seed=5530` | 25444 | UCF stuck | -7.7, -7.7 | -7.6, -7.6 | -8.1, -8.6, -8.1, -8.1, -8.0 | -7.6, -7.9 |
| `duel:seed=8230+mistake:100:0.5:5641` | 1019 | copy-sensitive | -11.2, -11.2 | -10.5, -10.5 | -10.1, -11.5, -13.0, -7.8, -8.2 | -7.8, -13.0 |
| `duel:seed=6204` | 9325 | UCF stuck | -7.4, -7.4 | -7.4, -7.4 | -8.0, -6.9, -7.1, -7.5, -7.1 | -7.6, -7.3 |
| `duel:seed=7969` | 4373 | UCF stuck | -7.3, -7.2 | -7.6, -7.6 | -10.3, -8.0, -8.3, -8.0, -8.3 | -8.3, -8.5 |
| `duel:seed=3748+skew:1:3973` | 4373 | full-prediction stall | -7.1, -7.1 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `duel:seed=6910` | 20129 | full-prediction stall | -7.6, -7.5 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `duel:seed=8831` | 9838 | UCF stuck | -7.1, -7.1 | -7.2, -7.2 | -7.2, -7.0, -7.3, -6.6, -7.4 | -7.2, -7.2 |
| `duel:seed=2768` | 172 | UCF stuck, copy-sensitive | -8.9, -8.9 | -8.9, -8.9 | -10.5, -10.1, -11.2, -10.7, -10.1 | -10.9, -11.7 |
| `duel:seed=1128` | 813 | UCF stuck | -7.3, -7.3 | -7.4, -6.5 | -7.4, -7.6, -7.5, -7.5, -7.5 | -7.3, -6.4 |
| `duel:seed=4201` | 8380 | copy-sensitive | -10.2, -12.2 | -13.0, -13.0 | -7.4, -13.0, -7.4, -12.1, -7.5 | -8.4, -7.4 |
| `duel:seed=6572+drop:0.5:8468` | 49221 | UCF stuck | -7.2, -7.2 | -9.4, -9.4 | -9.1, -9.0, -7.5, -9.1, -8.4 | -7.4, -7.4 |
| `duel:seed=6880+dup:1:0.5:3837` | 440 | full-prediction stall | -8.1, -8.1 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -8.1, -8.8 |
| `duel:seed=5910` | 8380 | UCF stuck | -7.5, -7.4 | -8.6, -8.6 | -8.1, -7.8, -7.6, -8.0, -7.5 | -7.2, -7.2 |
| `duel:seed=5787+mistake:100:0.5:6256` | 9529 | UCF stuck | -6.5, -6.5 | -6.3, -6.5 | -6.4, -6.5, -6.5, -6.4, -6.5 | -6.2, -6.7 |
| `duel:seed=1690` | 24098 | UCF stuck, pace fault | -13.0, -13.0 | -13.0, -13.0 | -10.1, -6.1, -8.6, -6.1, -5.7 | -13.0, -13.0 |
| `duel:seed=8327` | 9109 | UCF stuck | -7.2, -7.2 | -7.5, -7.5 | -7.5, -7.6, -7.6, -7.6, -7.6 | -7.6, -7.6 |
| `duel:seed=1505` | 361 | UCF stuck | -7.3, -7.3 | -7.2, -7.2 | -7.6, -7.7, -7.6, -7.6, -7.7 | -7.5, -7.5 |
| `duel:seed=1346` | 8380 | UCF stuck | -6.7, -6.7 | -7.0, -7.0 | -7.5, -7.2, -7.1, -7.1, -7.2 | -7.1, -7.1 |
| `duel:seed=5067` | 361 | UCF stuck | -6.2, -6.2 | -6.9, -6.9 | -7.1, -7.7, -7.1, -7.1, -7.1 | -6.4, -6.4 |
| `duel:seed=2126+skew:1:4425` | 25444 | full-prediction stall | -8.4, -8.4 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `duel:seed=3105` | 361 | UCF stuck | -8.2, -8.2 | -9.2, -9.2 | -9.2, -9.9, -10.3, -10.0, -9.4 | -10.1, -9.8 |
| `leduc:ranks=4:cap=1+skew:1:2880` | 9577 | UCF stuck, copy-sensitive | -7.5, -7.5 | -8.3, -8.2 | -8.9, -8.6, -13.0, -13.0, -8.9 | -13.0, -8.7 |
| `leduc:bets=2-2+mistake:15:0.5:8216` | 11231 | UCF stuck, pace fault, copy-sensitive | -7.2, -7.4 | -8.0, -9.0 | -7.3, -8.9, -13.0, -13.0, -11.2 | -13.0, -13.0 |
| `leduc:cap=1+mistake:15:1:1876` | 5071 | UCF stuck, pace fault | -7.3, -7.3 | -7.3, -7.3 | -7.1, -7.0, -7.0, -7.0, -7.0 | -13.0, -13.0 |
| `leduc:bets=2-2+noise:0.03:8029` | 9451 | UCF stuck | -7.1, -7.0 | -7.1, -7.2 | -7.4, -7.3, -7.4, -7.5, -7.3 | -7.4, -7.3 |
| `leduc:bets=2-2+mistake:30:0.25:6046` | 10409 | UCF stuck | -7.6, -7.4 | -7.6, -7.9 | -7.5, -7.8, -7.7, -8.8, -7.8 | -9.4, -10.2 |
| `leduc:ranks=4:cap=1+mistake:15:1:6468+dup:1:0.5:9046` | 36659 | full-prediction stall | -8.6, -8.6 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `leduc:suits=3:cap=1+noise:0.03:1194+noise:0.1:3549` | 14257 | full-prediction stall, copy-sensitive | -8.0, -7.8 | -13.0, -13.0 | -13.0, -13.0, -13.0, -8.6, -13.0 | -13.0, -13.0 |
| `leduc:suits=3:cap=1+mistake:30:1:3602` | 20593 | copy-sensitive | -13.0, -13.0 | -13.0, -13.0 | -8.4, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=4448` | 9745 | UCF stuck | -6.1, -6.3 | -6.5, -6.5 | -6.8, -7.0, -6.9, -7.0, -7.0 | -6.5, -6.4 |
| `signal:seed=6029` | 55351 | full-prediction stall | -7.8, -7.8 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=8232` | 38881 | copy-sensitive | -6.4, -6.4 | -6.5, -6.5 | -13.0, -8.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=3009+noise:0.03:2107` | 181 | full-prediction stall | -7.6, -7.6 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=5637+skew:0.5:3921` | 18901 | full-prediction stall | -7.2, -7.2 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=4592+dup:1:0.5:3481` | 17501 | copy-sensitive | -13.0, -13.0 | -13.0, -13.0 | -10.6, -13.0, -13.0, -10.9, -13.0 | -13.0, -13.0 |
| `signal:seed=2336` | 38881 | full-prediction stall | -7.1, -7.2 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=8029+noise:0.3:5552` | 9451 | copy-sensitive | -6.5, -6.6 | -6.6, -7.0 | -13.0, -8.6, -13.0, -8.3, -8.4 | -8.0, -8.5 |
| `signal:seed=5745+noise:0.03:3308` | 757 | full-prediction stall | -7.0, -7.0 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=9534+skew:1:9762` | 39361 | copy-sensitive | -7.6, -7.2 | -10.9, -10.1 | -10.6, -13.0, -8.2, -8.0, -8.0 | -9.6, -11.4 |
| `signal:seed=3066+noise:0.03:8102` | 14257 | UCF stuck | -7.1, -7.1 | -7.2, -7.2 | -7.6, -7.6, -7.7, -7.3, -7.5 | -8.0, -7.7 |
| `signal:seed=1777+skew:2:8787` | 3781 | UCF stuck, copy-sensitive | -6.3, -6.3 | -6.7, -6.7 | -7.6, -7.0, -6.8, -6.7, -11.4 | -7.2, -6.8 |
| `signal:seed=7858` | 9745 | UCF stuck, pace fault, copy-sensitive | -8.4, -8.3 | -9.3, -13.0 | -9.1, -9.3, -9.0, -9.7, -13.0 | -13.0, -13.0 |
| `signal:seed=3772` | 38881 | full-prediction stall | -7.0, -7.0 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=3402` | 18901 | UCF stuck, pace fault, copy-sensitive | -8.1, -8.1 | -8.2, -8.1 | -8.4, -8.9, -8.7, -8.6, -13.0 | -13.0, -13.0 |

## The old odd games, by the same definitions

They enter none of the counts above.

| Game | Known for | Class now | R/sparse 2, 3 | RSHALF 2, 3 | UCF 2 to 6 | no pace 2, 3 |
|---|---|---|---|---|---|---|
| `signal:seed=5` | full-prediction stall | full-prediction stall | -7.2, -7.2 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=63` | full-prediction stall | none | -7.3, -7.3 | -10.1, -7.4 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `leduc+skew:2:883+drop:0.25:838` | full-prediction stall | full-prediction stall | -7.5, -7.5 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=890+skew:1:891` | full-prediction stall | full-prediction stall, copy-sensitive | -6.7, -6.7 | -13.0, -13.0 | -13.0, -8.6, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=29` | full-prediction stall | none | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=43` | full-prediction stall | none | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=44` | full-prediction stall | full-prediction stall | -8.3, -8.2 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `leduc:bets=2-2` | cap | none | -7.1, -6.9 | -7.6, -8.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `signal:seed=9` | growth | UCF stuck | -8.8, -7.6 | -8.5, -8.5 | -6.9, -7.4, -7.2, -7.6, -7.8 | -7.9, -7.6 |
| `leduc+noise:0.1:953+skew:2:122` | growth | UCF stuck | -7.2, -7.2 | -7.5, -7.6 | -7.7, -7.7, -7.3, -7.6, -7.5 | -7.6, -7.6 |
| `duel:seed=24` | pace or rounding | UCF stuck, pace fault, copy-sensitive | -13.0, -13.0 | -13.0, -13.0 | -9.2, -8.9, -13.0, -13.0, -9.6 | -13.0, -13.0 |
| `duel:seed=42` | pace or rounding | none | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -13.0 |
| `duel:seed=27` | pace or rounding | copy-sensitive | -7.4, -7.4 | -6.9, -6.9 | -8.3, -13.0, -13.0, -11.8, -13.0 | -7.4, -7.8 |
| `signal:seed=554+mistake:30:1:257` | pace or rounding | UCF stuck, pace fault, copy-sensitive | -13.0, -13.0 | -13.0, -13.0 | -9.0, -10.1, -13.0, -13.0, -9.2 | -13.0, -13.0 |
| `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` | pace or rounding | none | -13.0, -13.0 | -13.0, -13.0 | -13.0, -13.0, -13.0, -13.0, -13.0 | -13.0, -8.6 |
| `duel:seed=7770` | UCF stuck (topic 33) | full-prediction stall, UCF stuck | -7.3, -7.3 | -12.6, -12.7 | -7.7, -7.7, -7.4, -7.5, -7.8 | -7.6, -7.3 |
| `duel:seed=9170` | UCF stuck (topic 33) | UCF stuck | -7.2, -7.2 | -8.3, -8.3 | -7.6, -7.6, -7.7, -7.5, -7.7 | -7.1, -7.1 |
| `leduc+skew:2:3876` | UCF stuck (topic 33) | UCF stuck | -6.6, -6.6 | -6.7, -6.7 | -7.1, -6.5, -7.2, -6.9, -7.1 | -6.8, -6.7 |
| `leduc:bets=2-2+skew:0.5:9487` | UCF stuck (topic 33) | UCF stuck | -6.8, -6.8 | -7.0, -7.0 | -7.0, -6.8, -6.6, -6.9, -6.7 | -6.9, -6.7 |
| `leduc:cap=1+mistake:30:0.5:6725` | UCF stuck (topic 33) | UCF stuck, pace fault | -7.6, -7.6 | -7.8, -7.7 | -7.7, -7.2, -9.8, -7.2, -7.2 | -13.0, -13.0 |
| `leduc:cap=1+noise:0.03:3357` | UCF stuck (topic 33) | UCF stuck, copy-sensitive | -6.8, -6.8 | -7.2, -7.2 | -7.9, -7.9, -13.0, -13.0, -13.0 | -7.9, -7.9 |
| `signal:seed=2003` | UCF stuck (topic 33) | UCF stuck | -6.2, -6.2 | -6.4, -6.4 | -7.1, -7.1, -7.0, -7.1, -7.2 | -7.1, -7.1 |

