# Topic 04 tables

Written by `analysis/t04_reveal.py`. Reads experiments/t04_reveal.py's results: t04-cases.csv (test cases), t04-reveal.csv, t04-infosets.csv and t04-games.csv (the 136 LP games), t04-extra-*.csv (P4's extra games). All values are over the game's payoff range except in the test-case table (the game's own units). "Shown" means `refine:PLAYER:WHEN:WHAT`; WHEN = 0 is the root, eH the player's last H decisions. G > 0 means G_min above TOL. Halves: E9's split (analysis/e10.py `halves`) restricted to the 136, as topics 01 and 02 took them. Gzips the CSVs.

Half B: 67 of the 136 games.

## Test cases

In each game's own units. Shown everything at the root (WHAT = all; `chance` for the repeated games, where P1 is shown the state and P2's moves stay simultaneous). `G_published` is G against the published equilibrium's P2 (call when the hand's level, (b + 1/2)/n, is above 2/5).

| Game | Shown to | v (P1) | dv | G_min | G (vertex) | G (interior) | G (published P2) | dv / G_min |
|---|---|---|---|---|---|---|---|---|
| minipoker | 1 | 0.0556 | 0.0556 | 0.167 | 0.167 | 0.167 | – | 0.333 |
| minipoker | 2 | 0.0556 | 0.0556 | 0.167 | 0.167 | 0.167 | – | 0.333 |
| one-card:10 | 1 | 0.1 | 0.15 | 0.153 | 0.243 | 0.217 | 0.21 | 0.978 |
| one-card:10 | 2 | 0.1 | 0.1 | 0.22 | 0.22 | 0.22 | 0.22 | 0.455 |
| one-card:20 | 1 | 0.1 | 0.149 | 0.157 | 0.27 | 0.225 | 0.225 | 0.947 |
| one-card:20 | 2 | 0.1 | 0.1 | 0.23 | 0.23 | 0.23 | 0.23 | 0.435 |
| one-card:40 | 1 | 0.1 | 0.15 | 0.161 | 0.339 | 0.283 | 0.232 | 0.929 |
| one-card:40 | 2 | 0.1 | 0.1 | 0.235 | 0.235 | 0.235 | 0.235 | 0.426 |
| one-card:80 | 1 | 0.1 | 0.15 | 0.163 | 0.348 | 0.294 | 0.236 | 0.919 |
| one-card:80 | 2 | 0.1 | 0.1 | 0.237 | 0.238 | 0.237 | 0.238 | 0.421 |
| am1:stages=1 | 1 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | – | 1 |
| am1:stages=1 | 2 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | – | 1 |
| am1:stages=2 | 1 | 0.25 | 0.125 | 0.25 | 0.25 | 0.25 | – | 0.5 |
| am1:stages=2 | 2 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | – | 1 |
| am1:stages=3 | 1 | 0.25 | 0.0833 | 0.25 | 0.25 | 0.25 | – | 0.333 |
| am1:stages=3 | 2 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | – | 1 |
| am1:stages=4 | 1 | 0.25 | 0.0714 | 0.25 | 0.25 | 0.25 | – | 0.286 |
| am1:stages=4 | 2 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | – | 1 |
| am1:stages=5 | 1 | 0.25 | 0.0571 | 0.25 | 0.25 | 0.25 | – | 0.229 |
| am1:stages=5 | 2 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | – | 1 |
| am2:stages=1 | 1 | -0 | 2 | 2 | 2 | 2 | – | 1 |
| am2:stages=1 | 2 | -0 | 0 | 0 | 1 | 0 | – | – |
| am2:stages=2 | 1 | -0 | 1 | 2 | 2 | 2 | – | 0.5 |
| am2:stages=2 | 2 | -0 | 0 | 0 | 1 | 0 | – | – |
| am2:stages=3 | 1 | -0 | 1 | 2 | 2 | 2 | – | 0.5 |
| am2:stages=3 | 2 | -0 | 0 | 0 | 1 | 0 | – | – |
| am2:stages=4 | 1 | -0 | 1 | 2 | 2 | 2 | – | 0.5 |
| am2:stages=4 | 2 | -0 | 0 | 0 | 0.75 | 0 | – | – |

Aumann–Maschler repeated games (P1 shown the state): the long-game limit of dv is cav u − u at the prior (computed here on a grid of 201 priors):

- am1: u(1/2) = 0.25, cav u(1/2) = 0.25, so cav u − u = 0 at p = 1/2.
- am2: u(1/2) = -0, cav u(1/2) = 1, so cav u − u = 1 at p = 1/2.

## P1: the bound 0 ≤ dv ≤ G_min ≤ G(σ*)

| Set | Refinements | Games | dv < 0 | dv > G_min | G_min > G(vertex) | G_min > G(interior) | max dv − G_min | max |check_pi| |
|---|---|---|---|---|---|---|---|---|
| 136 LP games | 1364 | 136 | 0 | 0 | 0 | 0 | 9.51e-17 | 1.53e-16 |
| extra games | 98 | 8 | 0 | 0 | 0 | 0 | 0 | 2.08e-17 |

Violations count beyond 1e-07 of the range. `check_pi`: the clairvoyant best response at WHEN = 0 (all) computed directly on the original tree minus the one on the Rust-refined tree. The opponent's sequences mapped one to one in every refinement: True.

Monotone in depth (a check): of 274 steps WHEN = d → d+1, G_min rose in 0, dv in 0, G(vertex) in 0.

## P3: tightness dv / G by when the state is shown

| Games | Shown at, bound | (game, player) | G > 0 | median dv/G | share ≥ 0.8 | share < 0.5 | share = 1 |
|---|---|---|---|---|---|---|---|
| all 136 | root, G_min | 272 | 234 | 0.51 | 0.107 | 0.479 | 0.047 |
| all 136 | root, G_star | 272 | 239 | 0.457 | 0.0837 | 0.556 | 0.0335 |
| half B | root, G_min | 134 | 117 | 0.511 | 0.12 | 0.47 | 0.0684 |
| half B | root, G_star | 134 | 119 | 0.458 | 0.0924 | 0.555 | 0.042 |

Paired, where the player makes at least two decisions on some path and both G's are positive:

| Games | Bound | Late showing | (game, player) | median dv/G root | median dv/G late | late ≥ 0.8 | root < 0.5 | late tighter | late looser | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|
| all 136 | G_min | e1 (last decision) | 119 | 0.506 | 0.419 | 0.0504 | 0.487 | 0.252 | 0.714 | 2.05e-07 |
| all 136 | G_min | latest eH with G > 0 | 135 | 0.506 | 0.419 | 0.0815 | 0.481 | 0.23 | 0.689 | 1.61e-08 |
| all 136 | G_star | e1 (last decision) | 127 | 0.48 | 0.364 | 0.0394 | 0.543 | 0.252 | 0.669 | 2.97e-07 |
| all 136 | G_star | latest eH with G > 0 | 135 | 0.495 | 0.4 | 0.0741 | 0.526 | 0.252 | 0.667 | 4.11e-07 |
| half B | G_min | e1 (last decision) | 53 | 0.542 | 0.533 | 0.0377 | 0.453 | 0.283 | 0.66 | 0.000529 |
| half B | G_min | latest eH with G > 0 | 63 | 0.542 | 0.522 | 0.0794 | 0.429 | 0.238 | 0.635 | 5.63e-05 |
| half B | G_star | e1 (last decision) | 56 | 0.504 | 0.5 | 0.0357 | 0.5 | 0.286 | 0.643 | 0.00285 |
| half B | G_star | latest eH with G > 0 | 63 | 0.51 | 0.5 | 0.0794 | 0.476 | 0.27 | 0.635 | 0.00137 |

Where D ≥ 2: G_min(e1)/G_min(root), the share of the clairvoyant gain that showing the state only at the last decisions keeps: median 0.51 over 150 (game, player); dv(e1)/dv(root): median 0.35.

dv / G_min against WHEN = d over the player's longest path D (WHEN = d, rows with G_min > 0, D ≥ 2):

| d / D | rows | median | mean |
|---|---|---|---|
| (-0.01, 0.0] | 150 | 0.519 | 0.534 |
| (0.0, 0.34] | 62 | 0.4 | 0.438 |
| (0.34, 0.5] | 105 | 0.339 | 0.374 |
| (0.5, 0.67] | 7 | 0.44 | 0.503 |
| (0.67, 1.0] | 26 | 0.125 | 0.135 |

At the root, by family (all 136):

| Family | (game, player) | G > 0 | median dv/G_min | median dv | median G_min |
|---|---|---|---|---|---|
| classic | 20 | 20 | 0.504 | 0.029 | 0.0598 |
| dice | 4 | 2 | 1 | 0.25 | 0.25 |
| duel | 58 | 44 | 0.281 | 0.00112 | 0.0162 |
| matrix | 38 | 19 | 0.512 | 0.0065 | 0.0173 |
| signal | 88 | 88 | 0.544 | 0.0318 | 0.0549 |
| transformed | 64 | 61 | 0.551 | 0.0118 | 0.0207 |

## P2: G(d) by depth, by family

Per (game, player) with D ≥ 2 (D = the most own decisions on a path) and G_min(0) > 0. `left after 1`: G_min(1)/G_min(0), the share of the root's clairvoyant gain still there when the state is shown only from the player's second decision; `mean G(d)/G(0)`: over d = 0..D−1; `left at D−1`: from the last level.

| Family | (game, player) | median D | median left after 1 | median mean G(d)/G(0) | median left at D−1 | share none lost at d = 1 | median revealing share |
|---|---|---|---|---|---|---|---|
| classic | 16 | 2 | 0.705 | 0.792 | 0.458 | 0 | 0.904 |
| dice | 2 | 2.5 | 0 | 0.417 | 0 | 0 | 0.963 |
| duel | 14 | 2 | 0.505 | 0.75 | 0.5 | 0 | 0 |
| signal | 78 | 2 | 0.727 | 0.757 | 0.361 | 0.218 | 0.875 |
| transformed | 40 | 2 | 0.649 | 0.713 | 0.427 | 0.125 | 0.75 |

Spearman over (game, player), all (n = 150): `left after 1` against the share of multi-history infosets whose histories differ in what the opponent saw (topic 01's 'revealing' + 'both'): +0.33; against the share with hidden opponent actions: -0.07.

Spearman over (game, player), half B (n = 73): `left after 1` against the share of multi-history infosets whose histories differ in what the opponent saw (topic 01's 'revealing' + 'both'): +0.32; against the share with hidden opponent actions: -0.16.

dv(1)/dv(0) over the same rows where dv(0) > 0: median 0.569.

## P4: shown the other player's private state at the root: poker against Goofspiel info=winners

| Group | WHAT | Shown to | Games | median dv | max dv | median G_min | share dv > 0 |
|---|---|---|---|---|---|---|---|
| goofspiel info=bids | all | 1 | 3 | 0 | 0 | 0 | 0 |
| goofspiel info=bids | all | 2 | 3 | 0.00888 | 0.5 | 0.0249 | 0.667 |
| goofspiel info=bids | chance | 1 | 3 | 0 | 0 | 0 | 0 |
| goofspiel info=bids | chance | 2 | 3 | 0 | 0 | 0 | 0 |
| goofspiel info=bids | past | 1 | 3 | 0 | 0 | 0 | 0 |
| goofspiel info=bids | past | 2 | 3 | 0 | 0 | 0 | 0 |
| goofspiel info=winners | all | 1 | 5 | 0 | 0.0122 | 0 | 0.2 |
| goofspiel info=winners | all | 2 | 5 | 0.154 | 0.5 | 0.439 | 0.6 |
| goofspiel info=winners | chance | 1 | 5 | 0 | 0 | 0 | 0 |
| goofspiel info=winners | chance | 2 | 5 | 0 | 0 | 0 | 0 |
| goofspiel info=winners | past | 1 | 5 | 0 | 0.0122 | 0 | 0.2 |
| goofspiel info=winners | past | 2 | 5 | 0 | 0.00954 | 0 | 0.2 |
| liar's dice | all | 1 | 3 | 0.5 | 0.556 | 0.5 | 1 |
| liar's dice | all | 2 | 3 | 0 | 0 | 0 | 0 |
| liar's dice | chance | 1 | 3 | 0.5 | 0.556 | 0.5 | 1 |
| liar's dice | chance | 2 | 3 | 0 | 0 | 0 | 0 |
| liar's dice | past | 1 | 3 | 0.5 | 0.556 | 0.5 | 1 |
| liar's dice | past | 2 | 3 | 0 | 0 | 0 | 0 |
| poker (kuhn, leduc, signal) | all | 1 | 81 | 0.0333 | 0.0813 | 0.0611 | 1 |
| poker (kuhn, leduc, signal) | all | 2 | 81 | 0.02 | 0.0625 | 0.0425 | 1 |
| poker (kuhn, leduc, signal) | chance | 1 | 81 | 0.0333 | 0.0813 | 0.0611 | 1 |
| poker (kuhn, leduc, signal) | chance | 2 | 81 | 0.02 | 0.0625 | 0.0425 | 1 |
| poker (kuhn, leduc, signal) | past | 1 | 81 | 0.0333 | 0.0813 | 0.0611 | 1 |
| poker (kuhn, leduc, signal) | past | 2 | 81 | 0.02 | 0.0625 | 0.0425 | 1 |

Goofspiel rows:

| Game | Shown to | WHAT | dv | G_min | G (vertex) |
|---|---|---|---|---|---|
| goofspiel:3 | 1 | all | 0 | 0 | 0 |
| goofspiel:3 | 1 | chance | 0 | 0 | 0 |
| goofspiel:3 | 1 | past | 0 | 0 | 0 |
| goofspiel:3 | 2 | all | 0 | 0 | 0 |
| goofspiel:3 | 2 | chance | 0 | 0 | 0 |
| goofspiel:3 | 2 | past | 0 | 0 | 0 |
| goofspiel:3:info=winners | 1 | all | 0 | 0 | 0 |
| goofspiel:3:info=winners | 1 | chance | 0 | 0 | 0 |
| goofspiel:3:info=winners | 1 | past | 0 | 0 | 0 |
| goofspiel:3:info=winners | 2 | all | 0 | 0 | 0 |
| goofspiel:3:info=winners | 2 | chance | 0 | 0 | 0 |
| goofspiel:3:info=winners | 2 | past | 0 | 0 | 0 |
| goofspiel:3:info=winners:order=random | 1 | all | 0 | 0 | 0 |
| goofspiel:3:info=winners:order=random | 1 | chance | 0 | 0 | 0 |
| goofspiel:3:info=winners:order=random | 1 | past | 0 | 0 | 0 |
| goofspiel:3:info=winners:order=random | 2 | all | 0 | 0 | 0.0417 |
| goofspiel:3:info=winners:order=random | 2 | chance | 0 | 0 | 0 |
| goofspiel:3:info=winners:order=random | 2 | past | 0 | 0 | 0 |
| goofspiel:4 | 1 | all | 0 | 0 | 0 |
| goofspiel:4 | 1 | chance | 0 | 0 | 0 |
| goofspiel:4 | 1 | past | 0 | 0 | 0 |
| goofspiel:4 | 2 | all | 0.5 | 0.5 | 0.5 |
| goofspiel:4 | 2 | chance | 0 | 0 | 0 |
| goofspiel:4 | 2 | past | 0 | 0 | 0 |
| goofspiel:4:info=winners | 1 | all | 0 | 0 | 0.0833 |
| goofspiel:4:info=winners | 1 | chance | 0 | 0 | 0 |
| goofspiel:4:info=winners | 1 | past | 0 | 0 | 0 |
| goofspiel:4:info=winners | 2 | all | 0.5 | 0.5 | 0.5 |
| goofspiel:4:info=winners | 2 | chance | 0 | 0 | 0 |
| goofspiel:4:info=winners | 2 | past | 0 | 0 | 0.143 |
| goofspiel:4:info=winners+drop:0.25:997 | 1 | all | 0.0122 | 0.0976 | 0.0976 |
| goofspiel:4:info=winners+drop:0.25:997 | 1 | chance | 0 | -1.73e-18 | 0 |
| goofspiel:4:info=winners+drop:0.25:997 | 1 | past | 0.0122 | 0.0488 | 0.0488 |
| goofspiel:4:info=winners+drop:0.25:997 | 2 | all | 0.154 | 0.439 | 0.439 |
| goofspiel:4:info=winners+drop:0.25:997 | 2 | chance | 0 | -1.73e-18 | 0 |
| goofspiel:4:info=winners+drop:0.25:997 | 2 | past | 0.00954 | 0.0732 | 0.0732 |
| goofspiel:4:info=winners+drop:0.5:821 | 1 | all | 0 | 0 | 0 |
| goofspiel:4:info=winners+drop:0.5:821 | 1 | chance | 0 | 0 | 0 |
| goofspiel:4:info=winners+drop:0.5:821 | 1 | past | 0 | 0 | 0 |
| goofspiel:4:info=winners+drop:0.5:821 | 2 | all | 0.5 | 0.5 | 0.5 |
| goofspiel:4:info=winners+drop:0.5:821 | 2 | chance | 0 | 0 | 0 |
| goofspiel:4:info=winners+drop:0.5:821 | 2 | past | 0 | 0 | 0 |
| goofspiel:4:order=random+mistake:30:0.25:927+depth:4 | 1 | all | 0 | 3.7e-18 | 0 |
| goofspiel:4:order=random+mistake:30:0.25:927+depth:4 | 1 | chance | 0 | 3.7e-18 | 0 |
| goofspiel:4:order=random+mistake:30:0.25:927+depth:4 | 1 | past | 0 | 3.7e-18 | 0 |
| goofspiel:4:order=random+mistake:30:0.25:927+depth:4 | 2 | all | 0.00888 | 0.0249 | 0.0249 |
| goofspiel:4:order=random+mistake:30:0.25:927+depth:4 | 2 | chance | 0 | 3.7e-18 | 0 |
| goofspiel:4:order=random+mistake:30:0.25:927+depth:4 | 2 | past | 0 | 3.7e-18 | 0 |

| Game | Shown to | dv | G_min | G (vertex) |
|---|---|---|---|---|
| kuhn | 1 | 0.0417 | 0.0972 | 0.0972 |
| kuhn | 2 | 0.0139 | 0.0417 | 0.0417 |
| leduc | 1 | 0.0198 | 0.0553 | 0.0564 |
| leduc | 2 | 0.0136 | 0.0493 | 0.0515 |

## What is shown: chance only, past moves, everything (root, 136 games)

| Family | (game, player) | median dv chance | median dv past | median dv all | G>0 chance | G>0 past | G>0 all |
|---|---|---|---|---|---|---|---|
| classic | 20 | 0.029 | 0.029 | 0.029 | 1 | 1 | 1 |
| dice | 4 | 0.25 | 0.25 | 0.25 | 0.5 | 0.5 | 0.5 |
| duel | 58 | 2.99e-07 | 2.99e-07 | 0.00112 | 0.517 | 0.517 | 0.759 |
| matrix | 38 | 0 | 0 | 0.0065 | 0 | 0 | 0.5 |
| signal | 88 | 0.0318 | 0.0318 | 0.0318 | 1 | 1 | 1 |
| transformed | 64 | 0.00879 | 0.0101 | 0.0118 | 0.875 | 0.906 | 0.953 |

## P5: local clairvoyance gap EVPI(I) against purity

Infosets with two or more actions that the profile reaches (reach > 1e-9). Pure: one action above 1e-6 (at star_int, the interior equilibrium: pure there means pure in every equilibrium). EVPI over the range. 'Belief on one': several histories, but the profile puts all the belief (chance and opponent reach) on one of them (entropy below 1e-9), so EVPI is nil by construction.

| Profile | Games | Infosets | n | EVPI < 1e-06 | share pure | EVPI ≥ 1e-06 | share mixed |
|---|---|---|---|---|---|---|---|
| star_int | all 136 | all infosets | 6493 | 2441 | 0.57 | 4052 | 0.626 |
| star_int | all 136 | one history | 390 | 390 | 0.29 | 0 | – |
| star_int | all 136 | several, belief on one | 115 | 115 | 0.617 | 0 | – |
| star_int | all 136 | several, belief spread | 5988 | 1936 | 0.623 | 4052 | 0.626 |
| star_int | half B | all infosets | 3126 | 1175 | 0.577 | 1951 | 0.663 |
| star_int | half B | one history | 267 | 267 | 0.225 | 0 | – |
| star_int | half B | several, belief on one | 36 | 36 | 0.694 | 0 | – |
| star_int | half B | several, belief spread | 2823 | 872 | 0.68 | 1951 | 0.663 |
| star | all 136 | all infosets | 5353 | 1892 | 0.797 | 3461 | 0.517 |
| star | all 136 | one history | 347 | 347 | 0.369 | 0 | – |
| star | all 136 | several, belief on one | 98 | 98 | 0.929 | 0 | – |
| star | all 136 | several, belief spread | 4908 | 1447 | 0.891 | 3461 | 0.517 |
| star | half B | all infosets | 2573 | 943 | 0.744 | 1630 | 0.556 |
| star | half B | one history | 237 | 237 | 0.27 | 0 | – |
| star | half B | several, belief on one | 42 | 42 | 0.952 | 0 | – |
| star | half B | several, belief spread | 2294 | 664 | 0.901 | 1630 | 0.556 |

Concentration: per game, the top 10% of reached infosets by reach × EVPI (at star_int) hold a median 0.59 of the game's summed reach × EVPI (10th–90th percentile 0.29–1.00, 136 games with any); by family: classic 0.51, dice 0.78, duel 0.62, matrix 1.00, signal 0.44, transformed 0.61.

Mixed infosets with EVPI below the threshold at star_int, by family: classic 123, dice 11, duel 262, matrix 19, signal 462, transformed 173; 277 of 1050 have one history, 44 several histories with the belief on one.

## G at a rough profile against G at σ* (root, all)

| Games | Profile | (game, player) with G(vertex) > 0 | Spearman with G(vertex) | Spearman with G_min | median ratio to G(vertex) | 10% | 90% |
|---|---|---|---|---|---|---|---|
| all 136 | cfr100 | 239 | 0.956 | 0.951 | 0.962 | 0.692 | 1.02 |
| all 136 | pdcfr100 | 239 | 0.973 | 0.969 | 0.992 | 0.788 | 1.04 |
| all 136 | star_int | 239 | 0.989 | 0.988 | 1 | 0.932 | 1.03 |
| half B | cfr100 | 119 | 0.971 | 0.963 | 0.968 | 0.708 | 1.03 |
| half B | pdcfr100 | 119 | 0.983 | 0.98 | 0.989 | 0.808 | 1.07 |
| half B | star_int | 119 | 0.99 | 0.988 | 1 | 0.902 | 1.03 |

## Theory checks

Both players shown everything at the root (the perfect-information version), 136 games: v_both − v is positive in 72, negative in 59, nil in 5. The sandwich −dv_2 ≤ v_both − v ≤ dv_1 (so −G_2 ≤ v_both − v ≤ G_1) fails below in 0 and above in 0.

G_min(root) = 0 for both players in 0 games: v_both = v in 0; with no mixed reached infoset at the interior equilibrium in 0.

G_min(root) = 0 for at least one player in 38 games.

