# Topic 26: re-solving one turn on games with known answers

NashConv over the payoff range throughout. eta is for payoffs on a range of 2.

## The tests

1. Free solves of one-turn games (41 games, 164 starting policies, two seeds each): largest NashConv 1.0e-09.
2. eta = 1e-6 (136 games): largest change of a probability, anchored 5.0e-07, gadget 5.0e-07.
3. Against a plain second implementation (460 policies on 115 games): largest difference of a probability anchored 10: 2.2e-07, gadget 10: 2.2e-07, anchored 100: 1.2e-04, gadget 100: 1.6e-05.

## The games and starting policies

95 games with more than one real turn: signal 51, kuhn 17, duel 11, leduc 11, goofspiel 2, liars-dice 2, ocp 1.

| Starting policy | NashConv, median | 10% to 90% | Games under 1e-05 (left out of shares) |
|---|---|---|---|
| equilibrium | 2.4e-07 | 1.5e-07 to 6.9e-07 | 95 |
| cfr100 | 3.7e-03 | 1.4e-03 to 7.8e-03 | 0 |
| mmd0.05 | 1.2e-02 | 7.3e-03 to 2.3e-02 | 0 |
| mmd0.0125 | 2.1e-03 | 9.6e-04 to 5.9e-03 | 0 |

Regularised solves: 75624 groups solved, 1 above the tolerance, largest gap 4.7e-08.

The equilibria: NashConv median 2.4e-07, largest 4.8e-06. Largest gain of one infoset's change where the opponent comes by more than its slips: 95% of games at most 5.3e-04, largest 1.0e-01 (signal:seed=38). Games with an infoset only reached by slips that is off by over 0.001: 45.

## P1: from the equilibrium, only where both players come

| Solve | eta | Games that rise by under 0.001 | 95% interval | Median rise | 90% | Largest | Sequential games | Simultaneous |
|---|---|---|---|---|---|---|---|---|
| anchored | 100 | **100%** | 100 to 100% | -1.2e-07 | 3.2e-08 | 1.1e-04 | 100% of 82 | 100% of 13 |
| anchored | 10 | **100%** | 100 to 100% | -1.2e-07 | -2.8e-17 | 1.2e-05 | 100% of 82 | 100% of 13 |
| free, median of 5 seeds |  | **14%** | 7 to 21% | 1.5e-02 | 5.3e-02 | 1.5e-01 | 6% of 82 | 62% of 13 |
| free, worst of 5 |  | **12%** | 5 to 19% | 2.1e-02 | 6.2e-02 | 1.5e-01 | 5% of 82 | 54% of 13 |
| free, best of 5 |  | **17%** | 9 to 25% | 1.1e-02 | 4.0e-02 | 1.5e-01 | 9% of 82 | 69% of 13 |
| gadget | 100 | **100%** | 100 to 100% | -1.2e-07 | -1.1e-17 | 8.3e-07 | 100% of 82 | 100% of 13 |

Free: 5 games are under or over the line depending on the seed.

| Family | Games | Anchored: share under 0.001, median rise | Free: the same |
|---|---|---|---|
| duel | 11 | 100%, -2.8e-17 | 73%, 2.2e-09 |
| goofspiel | 2 | 100%, -8.4e-07 | 0%, 1.2e-01 |
| kuhn | 17 | 100%, -1.1e-07 | 12%, 1.5e-02 |
| leduc | 11 | 100%, -1.1e-07 | 9%, 1.9e-02 |
| liars-dice | 2 | 100%, -2.2e-06 | 100%, 2.5e-04 |
| ocp | 1 | 100%, -2.1e-07 | 0%, 6.7e-03 |
| signal | 51 | 100%, -1.3e-07 | 0%, 1.9e-02 |

Everywhere instead (nothing gated):

| Solve | eta | Games that rise by under 0.001 | Median rise | 90% | Largest |
|---|---|---|---|---|---|
| anchored | 10 | 81% | -6.2e-08 | 2.4e-03 | 5.1e-02 |
| anchored | 100 | 87% | -8.8e-08 | 3.3e-03 | 3.1e-02 |
| gadget | 10 | 88% | -6.0e-08 | 1.2e-03 | 3.2e-02 |
| gadget | 100 | 95% | -1.0e-07 | 1.6e-04 | 1.3e-02 |
| free |  | 13% | 1.8e-02 | 5.4e-02 | 2.5e-01 |

## P2: what a solve does to the rough policies

| Policy | Solve | eta | Where | Games | Median cut | 95% interval | Games that rise | by over 0.001 | Largest rise |
|---|---|---|---|---|---|---|---|---|---|
| cfr100 | gadget | 100 | all | 95 | **0.55** | 0.44 to 0.64 | 14% | 7% | 1.4e-02 |
| cfr100 | gadget | 10 | all | 95 | 0.41 | 0.32 to 0.46 | 5% | 1% | 2.6e-03 |
| cfr100 | anchored | 100 | all | 95 | -0.15 | -0.39 to 0.16 | 54% | 42% | 7.6e-02 |
| cfr100 | anchored | 10 | all | 95 | 0.40 | 0.27 to 0.51 | 21% | 11% | 3.1e-02 |
| cfr100 | free |  | all | 95 | -2.41 | -3.33 to -1.41 | 82% | 76% | 1.7e-01 |
| cfr100 | gadget | 100 | both | 95 | 0.55 | 0.44 to 0.64 | 14% | 7% | 1.4e-02 |
| cfr100 | anchored | 100 | both | 95 | -0.15 | -0.39 to 0.16 | 54% | 42% | 7.6e-02 |
| cfr100 | free |  | both | 95 | -2.41 | -3.33 to -1.41 | 82% | 76% | 1.7e-01 |
| mmd0.05 | gadget | 100 | all | 95 | **0.49** | 0.44 to 0.58 | 2% | 0% | 4.4e-04 |
| mmd0.05 | gadget | 10 | all | 95 | 0.24 | 0.21 to 0.25 | 0% | 0% | -7.8e-05 |
| mmd0.05 | anchored | 100 | all | 95 | 0.37 | 0.07 to 0.44 | 36% | 27% | 2.5e-02 |
| mmd0.05 | anchored | 10 | all | 95 | 0.33 | 0.30 to 0.36 | 2% | 1% | 1.2e-03 |
| mmd0.05 | free |  | all | 95 | -0.30 | -0.49 to 0.26 | 55% | 53% | 2.1e-01 |
| mmd0.05 | gadget | 100 | both | 95 | 0.49 | 0.44 to 0.58 | 2% | 0% | 4.4e-04 |
| mmd0.05 | anchored | 100 | both | 95 | 0.37 | 0.07 to 0.44 | 36% | 27% | 2.5e-02 |
| mmd0.05 | free |  | both | 95 | -0.30 | -0.49 to 0.26 | 55% | 53% | 2.1e-01 |
| mmd0.0125 | gadget | 100 | all | 95 | **0.33** | 0.23 to 0.39 | 23% | 14% | 1.8e-02 |
| mmd0.0125 | gadget | 10 | all | 95 | 0.11 | 0.09 to 0.13 | 9% | 1% | 1.7e-03 |
| mmd0.0125 | anchored | 100 | all | 95 | -0.71 | -1.33 to -0.03 | 62% | 54% | 7.8e-02 |
| mmd0.0125 | anchored | 10 | all | 95 | 0.10 | 0.06 to 0.13 | 24% | 1% | 1.5e-02 |
| mmd0.0125 | free |  | all | 95 | -4.12 | -5.65 to -2.71 | 78% | 77% | 2.7e-01 |
| mmd0.0125 | gadget | 100 | both | 95 | 0.33 | 0.23 to 0.39 | 23% | 14% | 1.8e-02 |
| mmd0.0125 | anchored | 100 | both | 95 | -0.71 | -1.33 to -0.03 | 62% | 54% | 7.8e-02 |
| mmd0.0125 | free |  | both | 95 | -4.06 | -5.65 to -2.63 | 77% | 75% | 1.1e-01 |

| Family | Games | Gadget 100, cfr100: median cut | Gadget 100, mmd0.05: median cut | Gadget 100, mmd0.0125: median cut |
|---|---|---|---|---|
| duel | 11 | 0.36 (9% rise) | 0.78 (0% rise) | 0.66 (0% rise) |
| goofspiel | 2 | 0.09 (50% rise) | 0.56 (0% rise) | -1.04 (50% rise) |
| kuhn | 17 | 0.60 (6% rise) | 0.53 (0% rise) | 0.37 (12% rise) |
| leduc | 11 | 0.64 (18% rise) | 0.36 (0% rise) | 0.01 (45% rise) |
| liars-dice | 2 | 0.91 (0% rise) | 0.83 (0% rise) | 0.88 (0% rise) |
| ocp | 1 | 0.80 (0% rise) | 0.81 (0% rise) | 0.74 (0% rise) |
| signal | 51 | 0.45 (16% rise) | 0.46 (4% rise) | 0.24 (27% rise) |

The gadget's opt-out for an opponent with no decision in the turn (here it has one; the ML session's rule gives it none), eta 100:

| Policy | Median cut with it | without | Games that rise with it | without |
|---|---|---|---|---|
| cfr100 | 0.55 | 0.30 | 14% | 36% |
| mmd0.05 | 0.49 | 0.43 | 2% | 17% |
| mmd0.0125 | 0.33 | 0.06 | 23% | 49% |

CFR after 100 iterations, the game as it is (0) and two copies with exact ties broken:

| Copy | Gadget 100: median cut | Gadget 10 | Anchored 100 |
|---|---|---|---|
| 0 | 0.55, 14% rise | 0.41, 5% rise | -0.15, 54% rise |
| 1 | 0.48, 18% rise | 0.38, 5% rise | -0.15, 53% rise |
| 2 | 0.48, 15% rise | 0.38, 4% rise | -0.10, 52% rise |

Not in the brief: the gadget's solution (eta 100) played only at some of the turns. The games in which some path has at least three real turns, and the others:

| Real turns | Policy | Games | All turns: median cut | First only | Last only | All but the last | Last first, then the rest solved with its values |
|---|---|---|---|---|---|---|---|
| 3 or more | cfr100 | 47 | 0.29, 23% rise | 0.00, 49% rise | 0.13, 4% rise | 0.11, 34% rise | 0.34, 17% rise |
| 3 or more | mmd0.05 | 47 | 0.41, 4% rise | 0.22, 15% rise | 0.02, 4% rise | 0.39, 4% rise | 0.41, 6% rise |
| 3 or more | mmd0.0125 | 47 | 0.23, 36% rise | 0.04, 36% rise | 0.00, 19% rise | 0.13, 36% rise | 0.23, 36% rise |
| 2 | cfr100 | 48 | 0.64, 4% rise | 0.46, 8% rise | 0.09, 6% rise | 0.46, 8% rise | 0.67, 4% rise |
| 2 | mmd0.05 | 48 | 0.55, 0% rise | 0.44, 0% rise | 0.02, 15% rise | 0.43, 0% rise | 0.57, 0% rise |
| 2 | mmd0.0125 | 48 | 0.37, 10% rise | 0.32, 12% rise | 0.00, 42% rise | 0.30, 12% rise | 0.36, 15% rise |

## P3: does depth limit it? Share of NashConv left after the gadget at eta 100

| Policy | Rank correlation with decisions per game, all | signal games | with the most real turns, all | signal | with infosets, all | signal |
|---|---|---|---|---|---|---|
| cfr100 | **0.52** (0.34 to 0.67), n 95 | **0.67** (0.47 to 0.81), n 51 | 0.42 | 0.62 | 0.36 | 0.51 |
| mmd0.05 | **0.17** (-0.07 to 0.39), n 95 | **0.55** (0.29 to 0.75), n 51 | 0.40 | 0.46 | 0.17 | 0.39 |
| mmd0.0125 | **0.20** (-0.02 to 0.42), n 95 | **0.59** (0.32 to 0.78), n 51 | 0.38 | 0.42 | 0.20 | 0.43 |

| Most real turns | Games | Decisions per game, median | Share left, cfr100 | Share left, mmd0.05 | Share left, mmd0.0125 |
|---|---|---|---|---|---|
| 2 | 48 | 2.4 | 0.36 | 0.45 | 0.63 |
| 3 | 17 | 2.6 | 0.31 | 0.33 | 0.47 |
| 4 | 29 | 4.3 | 0.89 | 0.64 | 1.04 |
| 6 | 1 | 6.8 | 1.46 | 0.68 | 1.07 |

### P3a: the duels of topic 31, CFR after 100 iterations

| Solve | eta | Share left: 2 stages | 3 | 4 | 4 over 2 | 95% interval | NashConv left: 2 stages | 3 | 4 | Games that rise: 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gadget | 100 | 0.017 | 0.016 | 0.016 | **0.96** | 0.65 to 3.99 | 2.3e-05 | 2.1e-05 | 3.0e-05 | 2 | 2 | 2 |
| gadget | 10 | 0.375 | 0.338 | 0.375 | **1.00** | 0.78 to 1.24 | 4.9e-04 | 6.6e-04 | 9.6e-04 | 1 | 0 | 0 |
| anchored | 100 | 0.004 | 0.004 | 0.003 | **0.78** | 0.50 to 5.10 | 5.2e-06 | 6.2e-06 | 6.8e-06 | 7 | 10 | 7 |

Before the solve, median NashConv: 2.2e-03 at 2, 3.0e-03 at 3, 3.7e-03 at 4 stages. Games starting under 1e-05: 0, 0, 0.

Not in the brief: the duels whose two-stage equilibrium hardly mixes (under 0.02 expected decisions without an action at 99%) and the others. Expected mixed decisions, median 0.00, of 4 decisions.

| Equilibrium | Games | Solve | eta | Share left: 2 stages | 3 | 4 | 4 over 2 | 95% interval | Games where 4 is above 2 |
|---|---|---|---|---|---|---|---|---|---|
| hardly mixes | 36 | gadget | 100 | 0.008 | 0.006 | 0.007 | 0.78 | 0.60 to 1.61 | 19 |
| hardly mixes | 36 | gadget | 10 | 0.267 | 0.275 | 0.265 | 0.99 | 0.76 to 1.38 | 11 |
| hardly mixes | 36 | anchored | 100 | 0.001 | 0.001 | 0.001 | 1.01 | 0.47 to 2.93 | 23 |
| mixes | 14 | gadget | 100 | 0.634 | 0.618 | 0.709 | 1.12 | 0.91 to 1.39 | 5 |
| mixes | 14 | gadget | 10 | 0.851 | 0.828 | 0.829 | 0.97 | 0.89 to 1.10 | 8 |
| mixes | 14 | anchored | 100 | 1.011 | 1.270 | 1.059 | 1.05 | 0.85 to 1.54 | 6 |

## P4: independent noise on the values after the turn, gadget at eta 100

| Policy | Games | Median gain, exact values | noise 0.1 x NashConv | noise 0.3 x NashConv | noise 1 x NashConv | noise 3 x NashConv | noise 10 x NashConv | The median gain is gone at | Share of noisy entries, median |
|---|---|---|---|---|---|---|---|---|---|
| cfr100 | 95 | 0.55 | 0.54 (0.44 to 0.62) | 0.51 (0.40 to 0.62) | 0.45 (0.29 to 0.62) | 0.35 (-0.05 to 0.56) | -0.31 (-1.20 to 0.17) | **5.67** | 0.17 |
| mmd0.05 | 95 | 0.49 | 0.49 (0.44 to 0.57) | 0.47 (0.43 to 0.54) | 0.43 (0.37 to 0.48) | 0.33 (0.10 to 0.40) | -0.45 (-0.65 to -0.07) | **4.98** | 0.17 |
| mmd0.0125 | 95 | 0.33 | 0.32 (0.21 to 0.39) | 0.30 (0.19 to 0.34) | 0.20 (0.13 to 0.29) | 0.13 (-0.01 to 0.19) | -0.38 (-1.02 to -0.07) | **4.04** | 0.17 |

Groups above the tolerance: 0 of 189765.

## P5: the solving player's beliefs without the opponent's past play

| Policy | eta | Games | Rank correlation of loss and divergence | poker-type only | Poker-type games that lose over 0.001 | that win over 0.001 | Median loss there | Median divergence there (nats) | Median cut, true beliefs | chance only |
|---|---|---|---|---|---|---|---|---|---|---|
| equilibrium | 100 | 95 | **0.27** (0.06 to 0.48) | 0.26 | **31%** of 80 | 0% | 5.1e-04 | 0.067 |  |  |
| cfr100 | 100 | 95 | **0.58** (0.45 to 0.70) | 0.55 | **44%** of 80 | 1% | 6.1e-04 | 0.059 | 0.55 | 0.30 |
| mmd0.05 | 100 | 95 | **0.25** (0.06 to 0.43) | 0.30 | **18%** of 80 | 0% | 5.6e-04 | 0.037 | 0.49 | 0.47 |
| mmd0.0125 | 100 | 95 | **0.20** (-0.03 to 0.40) | 0.24 | **19%** of 80 | 0% | 4.5e-04 | 0.058 | 0.33 | 0.10 |
| equilibrium | 10 | 95 | **0.23** (-0.00 to 0.43) | 0.20 | **57%** of 80 | 0% | 1.9e-03 | 0.067 |  |  |
| cfr100 | 10 | 95 | **0.42** (0.23 to 0.57) | 0.42 | **66%** of 80 | 1% | 2.2e-03 | 0.059 | 0.41 | -0.25 |
| mmd0.05 | 10 | 95 | **0.37** (0.15 to 0.58) | 0.42 | **74%** of 80 | 0% | 2.7e-03 | 0.037 | 0.24 | 0.07 |
| mmd0.0125 | 10 | 95 | **0.28** (0.08 to 0.48) | 0.31 | **64%** of 80 | 0% | 2.0e-03 | 0.058 | 0.11 | -0.45 |

Groups above the tolerance: 0 of 67472.

## Games in which one turn is the whole game (not in any verdict)

| Policy | anchored 10 | anchored 100 | free | gadget 10 | gadget 100 | gadget, no opt-out without a decision 100 | start |
|---|---|---|---|---|---|---|---|
| equilibrium | 1.5e-07 | 1.0e-07 | 1.0e-09 | 1.7e-07 | 1.2e-07 | 1.2e-07 | 2.8e-07 |
| cfr100 | 1.1e-03 | 3.5e-04 | 1.0e-09 | 1.3e-03 | 3.2e-04 | 3.2e-04 | 3.5e-03 |
| mmd0.05 | 8.5e-03 | 1.7e-03 | 1.0e-09 | 9.6e-03 | 2.0e-03 | 2.0e-03 | 1.5e-02 |
| mmd0.0125 | 2.4e-03 | 8.0e-04 | 1.0e-09 | 2.5e-03 | 6.6e-04 | 6.6e-04 | 3.3e-03 |
