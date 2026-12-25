# Topic 53: are games that are hard for a table also hard for a small network?

Written by `experiments/t53_tables.py`. Plan: `research_topics_6/53-hard-for-every-player.md` in claude-scratch. Errors are NashConv over the payoff range.

## Part 2

**Verdict: shared.** Partial rank correlation +0.86 (+0.76 to +0.92) over 60 games, tree size and family taken out; in brackets the 90% band.
Lines: *shared* from +0.35 with the band above 0, *a network's own kind of hard* up to +0.15.

| Family alone | Number | By the same line |
|---|---|---|
| `signal` | +0.91 (+0.69 to +0.97) | shared |
| `duel` | +0.85 (+0.61 to +0.95) | shared |
| changed Leduc | +0.85 (+0.61 to +0.96) | shared |

It isn't a case of `signal` alone.

### Near a line

- part 3: the better sign is right in 9 of 12, the line is 9. Which sign is right depends here only on what it said, since no game has a hole

### Beside it

Partial rank correlations, made the same way. Without a line, except for UCF as a forecast: useful from +0.35.

| What | All | `signal` | `duel` | changed Leduc |
|---|---|---|---|---|
| **network and table at pass 1,000 (decides)** | +0.86 (+0.76 to +0.92) | +0.91 (+0.69 to +0.97) | +0.85 (+0.61 to +0.95) | +0.85 (+0.61 to +0.96) |
| the same, mean of the readings after pass 800 | +0.90 (+0.82 to +0.94) | +0.92 (+0.73 to +0.99) | +0.92 (+0.79 to +0.98) | +0.93 (+0.75 to +0.98) |
| both at pass 300 | +0.83 (+0.70 to +0.93) | +0.69 (+0.38 to +0.90) | +0.90 (+0.75 to +1.00) | +0.87 (+0.66 to +0.96) |
| network at pass 1,000, table at pass 300 | +0.53 (+0.37 to +0.67) | +0.37 (-0.05 to +0.68) | +0.46 (+0.06 to +0.78) | +0.79 (+0.54 to +0.90) |
| both without folds where a call can't lose | +0.88 (+0.77 to +0.94) | +0.95 (+0.80 to +0.98) | +0.85 (+0.61 to +0.95) | +0.85 (+0.61 to +0.96) |
| network without those folds, table as it is | +0.88 (+0.77 to +0.94) | +0.95 (+0.80 to +0.98) | +0.85 (+0.61 to +0.95) | +0.85 (+0.61 to +0.96) |
| both over uniform play's error | +0.84 (+0.70 to +0.93) | +0.95 (+0.84 to +0.98) | +0.85 (+0.64 to +0.96) | +0.87 (+0.71 to +0.94) |
| averaged weights of both | +0.89 (+0.76 to +0.97) | +0.91 (+0.76 to +0.98) | +0.81 (+0.46 to +0.99) | +0.93 (+0.74 to +0.99) |
| network, and UCF after 100 passes | +0.59 (+0.43 to +0.71) | +0.69 (+0.42 to +0.84) | +0.46 (+0.04 to +0.70) | +0.86 (+0.65 to +0.94) |
| table, and UCF after 100 passes | +0.55 (+0.37 to +0.68) | +0.64 (+0.35 to +0.79) | +0.27 (-0.16 to +0.60) | +0.70 (+0.38 to +0.86) |
| network, and the exact update at pass 1,000 | +0.69 (+0.45 to +0.85) | +0.81 (+0.57 to +0.93) | +0.61 (+0.14 to +0.90) | +0.81 (+0.59 to +0.92) |
| the network's lag, and the table's error | +0.00 (-0.22 to +0.22) | +0.50 (+0.01 to +0.74) | -0.38 (-0.68 to +0.01) | +0.07 (-0.32 to +0.48) |
| the network's lag and the table's lag | +0.79 (+0.67 to +0.87) | +0.66 (+0.36 to +0.85) | +0.69 (+0.32 to +0.92) | +0.66 (+0.31 to +0.89) |
| the network's lag and the table's error, after pass 800 | +0.08 (-0.17 to +0.31) | +0.46 (+0.05 to +0.74) | -0.02 (-0.43 to +0.41) | +0.08 (-0.35 to +0.52) |
| the network's two seeds with each other | +0.91 (+0.83 to +0.96) | +0.80 (+0.44 to +0.98) | +0.85 (+0.59 to +0.96) | +0.97 (+0.89 to +0.99) |
| the table's two seeds with each other | +0.97 (+0.94 to +0.98) | +0.94 (+0.81 to +0.98) | +0.96 (+0.86 to +0.99) | +0.96 (+0.88 to +0.99) |

Plain rank correlations over the 60 games, nothing taken out: network and table +0.88, network and nodes +0.38, table and nodes +0.36, network's lag and nodes +0.16.

### How large the errors are

Geometric means at pass 1,000. *Lag:* over the exact update's error in the same game, without the games where that is under 1e-06 of the range.

| Family | Games | Uniform play | UCF, 100 passes | Exact update | Table | Network | Network, averaged weights | Table's lag | Network's lag | Without a lag |
|---|---|---|---|---|---|---|---|---|---|---|
| `signal` | 20 | 0.19 | 0.00016 | 0.0027 | 0.0035 | 0.0053 | 0.0048 | 1.3 | 2 | 0 |
| `duel` | 20 | 0.077 | 0.0002 | 0.0042 | 0.0063 | 0.0079 | 0.0072 | 1.5 | 1.9 | 0 |
| changed Leduc | 20 | 0.18 | 0.00077 | 0.0046 | 0.0064 | 0.011 | 0.0087 | 1.4 | 2.3 | 0 |
| all | 60 | 0.14 | 0.00029 | 0.0037 | 0.0052 | 0.0077 | 0.0067 | 1.4 | 2 | 0 |

Two of the games are used ones with their hidden states numbered in another way, which the hash misses: `signal:seed=8988` is `signal:seed=3991` and `84636`, `signal:seed=1190` is `signal:seed=7022`. Without them the deciding number is +0.86 (+0.75 to +0.92).

### Holes in these games

Error at least 1.5 times that with exact play at rarely visited places, geometric mean of two seeds, pass 1,000. No line.

| Family | Network | Its averaged weights | Table | Network's hole factor, typical |
|---|---|---|---|---|
| `signal` | 1 of 20 | 1 of 20 | 0 of 20 | 1.1 |
| `duel` | 0 of 20 | 0 of 20 | 0 of 20 | 1 |
| changed Leduc | 0 of 20 | 0 of 20 | 0 of 20 | 1 |

| Game | Infosets | Hole factor | Averaged weights | Table | Network's error | Always wins, raises | Habit factor |
|---|---|---|---|---|---|---|---|
| `signal:seed=3876` | 1160 | 12.34 | 13.14 | 1.00 | 0.1143 | 210 places, 3 raises | 46.9 |

Both signs on the 40 poker games of part 2 (`signal` and Leduc; found beside, no test):

| Sign | Yes | No |
|---|---|---|
| Plain rule | 1 of 16 have a hole | 0 of 24 |
| Habit factor | 1 of 8 (3 or more) | 0 of 28 (under 1.5) |
|  | 0 of 4 (between) |  |

## Part 3

**Verdict: habit factor.** 12 fresh games where the signs disagree, 0 with a hole. Right: the plain rule in 3, the habit factor in 9. The line is three quarters, 9 of 12.

| Game | Infosets | Always wins, raises | Plain rule | Habit factor | Exact update's error | Hole factor (seeds) | Averaged weights | Rare places | Network's error | Right |
|---|---|---|---|---|---|---|---|---|---|---|
| `signal:seed=58866` | 132 | 40 places, 2 | yes | 1, no | 0.012 | 1.00 (1.00, 1.00) | 1.00 | 4 | 0.0139 | habit factor |
| `signal:seed=93371` | 504 | 20 places, 2 | yes | 1, no | 0.0068 | 1.00 (1.01, 1.00) | 1.00 | 67 | 0.0109 | habit factor |
| `signal:seed=72924` | 132 | 40 places, 2 | yes | 1.19, no | 0.007 | 1.00 (1.00, 1.00) | 1.00 | 0 | 0.0092 | habit factor |
| `signal:seed=45250` | 160 | 24 places, 1 | no | 24.3, yes | 0.0028 | 1.00 (1.00, 1.00) | 1.00 | 10 | 0.0105 | plain rule |
| `signal:seed=83526` | 780 | 20 places, 2 | yes | 1.12, no | 0.012 | 1.00 (1.00, 1.00) | 1.00 | 91 | 0.0275 | habit factor |
| `signal:seed=97919` | 160 | 24 places, 1 | no | 8.73, yes | 0.0016 | 1.00 (1.00, 1.00) | 1.00 | 8 | 0.0113 | plain rule |
| `signal:seed=33843` | 780 | 20 places, 2 | yes | 1, no | 0.0065 | 1.00 (1.00, 1.00) | 1.00 | 166 | 0.0485 | habit factor |
| `signal:seed=34139` | 528 | 84 places, 3 | yes | 1.29, no | 0.0057 | 1.00 (1.00, 1.00) | 1.00 | 156 | 0.0069 | habit factor |
| `signal:seed=34370` | 288 | 20 places, 2 | yes | 1.11, no | 0.0093 | 1.00 (1.00, 1.00) | 1.00 | 46 | 0.0317 | habit factor |
| `signal:seed=42109` | 780 | 20 places, 2 | yes | 1.02, no | 0.0088 | 1.03 (1.03, 1.02) | 1.02 | 125 | 0.0507 | habit factor |
| `signal:seed=39816` | 780 | 20 places, 2 | yes | 1.16, no | 0.0068 | 1.00 (1.00, 1.00) | 1.00 | 189 | 0.0214 | habit factor |
| `signal:seed=74799` | 260 | 30 places, 1 | no | 4.72, yes | 0.0058 | 1.00 (1.00, 1.00) | 1.00 | 18 | 0.0080 | plain rule |

## Added after seeing the results

Partial rank correlations as above, 2,000 redrawings:

| What | Number |
|---|---|
| network's seed 1 and table's seed 2 (other random games) | +0.83 (+0.71 to +0.91) |
| network's seed 2 and table's seed 1 | +0.85 (+0.75 to +0.91) |
| network and table, the exact update's error taken out too | +0.74 (+0.57 to +0.83) |
| network and table, Leduc games that differ only by noise as one (49 games) | +0.86 (+0.75 to +0.93) |
| the network's error over the table's, and the table's error | -0.23 (-0.45 to +0.00) |

The network's error over the table's: `signal` 1.5, `duel` 1.3, changed Leduc 1.7, all 1.5; between 0.83 and 18.

Both signs on all 52 fresh poker games of parts 2 and 3 (part 3's were picked for disagreeing, so this is no rate for games by lot). In brackets the games they were found on.

| Sign | Holes if yes | Holes if no |
|---|---|---|
| Plain rule | 1 of 25 (14 of 16) | 0 of 27 (2 of 58) |
| Habit factor | 1 of 11 (16 of 22) | 0 of 37 (0 of 52) |

## The games

Drawn, and why some were passed over (the first reason that applies, in the order of the columns).

|  | Drawn | counts | not new | size | settled | no choice | can't be read | held back | not built | over the quota |
|---|---|---|---|---|---|---|---|---|---|---|
| `signal` | 84 | 20 | 13 | 31 | 10 | 0 | 10 | 0 | 0 | 0 |
| `duel` | 96 | 20 | 2 | 47 | 19 | 0 | 8 | 0 | 0 | 0 |
| changed Leduc | 120 | 20 | 8 | 19 | 9 | 0 | 64 | 0 | 0 | 0 |
| part 3's seeds | 452 | 141 | 105 | 181 | 25 | 0 | 0 | 0 | 0 | 0 |

Part 3's 141 exact runs, plain rule against habit factor:

| Plain rule | Under 1.5 | Between | 3 or more |
|---|---|---|---|
| yes | 9 | 1 | 31 |
| no | 97 | 0 | 3 |
