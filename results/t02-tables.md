# Topic 02: cheap and local sharpness

136 LP-solvable mixed games; reference: analysis/sharpness.py's sharpness. Outcome: E9's `pdcfr+` average NashConv after 5,000 iterations over the range (log10, floor 1e-16). E9's half split restricted to the 136: 69 on half A, 67 on half B. Sharpness against the outcome: half A -0.68 (69), half B -0.66 (67).

## P1. Payoff-perturbation stability

Every terminal payoff gets normal noise of deviation S times the payoff range, S in [1e-06, 1e-05, 0.0001, 0.001], 8 seeds per S; each player's LP is re-solved and the perturbed solution's L-infinity distance to the original equilibrium set (all strategies guaranteeing within 1e-9 of the range of the value) found by an LP. Stability: per S, the median over seeds of distance / S, the larger of the two players'; the estimator is its geometric mean over the four S. Flat games should move more, so the expected sign against sharpness is negative.

| S | Spearman with log sharpness (136) | Median distance / S | Share of (game, seed, player) not moved (< 1e-9) |
|---|---|---|---|
| 1e-06 | -0.68 (136) | 5.84 | 0.9% |
| 1e-05 | -0.72 (136) | 6.05 | 0.5% |
| 0.0001 | -0.71 (136) | 7.39 | 0.5% |
| 0.001 | -0.78 (136) | 7.27 | 0.3% |
| geometric mean over S | -0.76 (136) | 6.89 | |

Linearity (distance proportional to S): median over games of stability at one S over the S before: 1.08, 1.08, 1.05. Product of stability and sharpness (constant if the two were equivalent up to a factor): median 0.00894, 10th to 90th percentile 0.000684 to 0.0608.

## P2. Run slope of `pdcfr+` with restarts

`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse`, `lab run --est full --steps 20000 --points 200`. The curve: log10 of the better of the average's and the last iterate's NashConv over the range at each checkpoint, as a running minimum (what the restart rule can return). Window: the last 20% of the run before it reaches -13 (the floor), or of the whole run if it never does. Linear phase (fixed before looking): at least 5 checkpoints in the window, an OLS fit with negative slope, R^2 >= 0.9, and a fitted drop of at least 0.2 decades across the window. Rate: minus the slope, decades per 1,000 iterations.

| Budget | Games | Reach the floor | Linear phase | Flat (drop < 0.2) | Not linear | Too few points | Spearman of log rate with log sharpness, linear games | Same, all games with a fit |
|---|---|---|---|---|---|---|---|---|
| 5,000 | 136 | 116 | 73 | 14 | 49 | 0 | +0.35 (73) | +0.62 (136) |
| 20,000 | 136 | 126 | 77 | 7 | 52 | 0 | +0.45 (77) | +0.62 (136) |

Elasticity on the 73 linear games at 5,000 (OLS slope of log rate on log sharpness; restarted first-order LP methods have rates proportional to sharpness, slope 1): 0.18. Window ends (the floor or 5,000): median 606 iterations, on the linear games 427.

**By quarter of sharpness, 5,000 iterations** (games: linear / reach the floor; median rate where linear)

| Quarter | Games | Linear | Reach the floor | Median rate (decades per 1,000) |
|---|---|---|---|---|
| flattest | 34 | 8 | 17 | 8.47 |
| second | 34 | 15 | 31 | 18.4 |
| third | 34 | 23 | 34 | 45.8 |
| sharpest | 34 | 27 | 34 | 43.1 |

## P4. Face sharpness

sharpness.py's measurement on the game restricted to the interior equilibrium's support for both players (own sequences outside it held at 0, the opponent's constraints for sequences outside it dropped), Lu & Yang's local constant after identification. The restricted value equals the full one in every game (largest gap 1.2e-16 of the range). The support is the whole game in 9 games.

log10(face / global sharpness): median +0.04, 10th to 90th percentile -0.00 to +0.60; face sharper in 73, flatter in 1, equal in 62. Spearman with the global: +0.96 (136).

| Measure | Half A | Half B | All | Half B, last iterate | Half B, games where the face differs |
|---|---|---|---|---|---|
| global sharpness | -0.68 (69) | -0.66 (67) | -0.67 (136) | -0.63 (67) | -0.41 (35) |
| face sharpness | -0.64 (69) | -0.65 (67) | -0.65 (136) | -0.63 (67) | -0.42 (35) |

|Spearman| of face minus global on half B, 90% bootstrap interval over B's games: -0.05 to +0.03.

## P3. Is flatness local? Punishability per infoset

At the interior equilibrium (star_int, with the opponent's star_int a strictly complementary pair), for each infoset with at least two actions that its own player reaches and each direction toward a pure action: the rate at which the player's guarantee falls, exactly (the opponent's best responses to x* are the strategies inside the opponent's interior support; one LP), per unit of the sequence-space L-infinity move ('move', P3 as posed) and per unit of distance from the equilibrium set ('dist': the distance to the set's affine hull, one LP; the local sharpness along that direction). A direction whose distance is under 1e-9 of its move stays in the set (free). An infoset's punishability is its least rate over the directions that are not free. Concentration: sort a game's infosets by punishability and take the share of the sum of own reach / punishability held by the 10% least punishable (rounded up); under an even spread it would be k/n, about 10%.

7498 infosets (own reach above 1e-9, two actions or more) in the 136 games; 900 have only free directions and 1681 at least one.

| Quarter of sharpness | Games | With >= 10 infosets | Median infosets | Median k/n | Median share, move | Share >= 0.8 (move) | Same, >= 10 infosets | Median share, dist | Share >= 0.8 (dist), >= 10 infosets | Median share, move, unweighted | Median share, move, cf reach | Median share, cheap profile |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flattest | 34 | 28 | 95 | 0.10 | 0.37 | 5 of 34 | 5 of 28 | 0.30 | 1 of 28 | 0.32 | 0.25 | 0.54 |
| second | 34 | 27 | 24 | 0.12 | 0.34 | 4 of 34 | 3 of 27 | 0.32 | 1 of 27 | 0.32 | 0.32 | 0.39 |
| third | 34 | 29 | 14 | 0.13 | 0.33 | 1 of 34 | 0 of 29 | 0.33 | 0 of 29 | 0.33 | 0.38 | 0.39 |
| sharpest | 34 | 10 | 2 | 0.50 | 0.55 | 4 of 34 | 0 of 10 | 0.53 | 0 of 10 | 0.55 | 0.56 | 0.54 |

Flattest quarter, games with at least 10 infosets (28): share (move) median 0.41, 10th to 90th percentile 0.24 to 0.94; share (dist) median 0.31, 0.23 to 0.67.

**The cheap map** (`pdcfr+`'s last iterate after 1,000 iterations, one best-response pass per direction, eps = 1e-4, rates under 1e-9 dropped) against the exact one (move), per game with at least 5 infosets defined in both (104 games): median Spearman over infosets +0.87; median overlap of the two least punishable 10% 53% (mean 60%).

**Theory check.** The L-infinity sharpness alpha is the least rate per unit distance over all directions, so alpha <= the least punishability (dist) in every game; sharpness.py's measure is at least alpha/2, and where the equilibrium is unique at most alpha (the minimising direction's largest coordinate leaves the set's bounding box by its full distance), and then the move and the distance agree. So on unique equilibria sharpness <= least punishability. Unique here: width at 1e-6 under 0.2 of the growth (a unique point's width is growth/9): 41 games.

| log10(least punishability / sharpness) | Unique: min | median | max | Others: min | median | max |
|---|---|---|---|---|---|---|
| move | +0.04 | +0.67 | +2.91 | -7.67 | +0.48 | +2.35 |
| dist | +0.04 | +0.80 | +2.91 | -0.84 | +0.64 | +2.35 |
| cheap | -0.19 | +0.66 | +2.91 | -4.03 | +0.40 | +2.05 |

## P5. Hoffman constants

The equilibrium set of each player's LP as a system over z = (x, q) with payoffs over the range: x >= 0, F'q - A'x <= 0, q_0 >= v, Ex = e. Its Hoffman constant H (residual and distance in L-infinity) from Pena, Vera & Zuluaga's characterisation, H = 1 / min g(J) over the maximal row sets J for which {G_J w < 0, C w = 0} is feasible, g(J) = min ||G_J'y + C'u||_1 over y >= 0 summing to 1 (an LP); the maximal J are found as complements of minimal transversals of the infeasible sets (Berge). Exact within 30 s per player, else a lower bound on H from the sets found feasible plus 100 sets {i : G_i w < 0} for random w with Cw = 0 (feasible by construction). Games with at most 100 sequences (both players). 1/H is a sharpness constant for the whole family of right-hand sides, and the lab's sharpness is at least 1/(2H) (a check).

Attempted on 87 games; exact on 48 (largest exact: 34 rows).

| Games | Number | Median sharpness x H | Within 10x (sharpness x H <= 10) | 100x or more | Min sharpness x H (>= 0.5 expected) |
|---|---|---|---|---|---|
| exact | 48 | 23.9 | 16 | 11 | 2.37 |
| lower bound on H only | 39 | 10.4 | 19 | 11 | 0.000279 |

For the lower-bound games sharpness x H is itself only a lower bound, and a weak one: it is below 0.5, which the true H cannot be, in 15 of them, so they decide nothing.

**Against the outcome** (Spearman with `pdcfr+`'s 5,000-iteration NashConv), exact games only:

| Measure | All exact | Half A | Half B |
|---|---|---|---|
| 1/H | -0.66 (48) | -0.56 (25) | -0.65 (23) |
| sharpness | -0.70 (48) | -0.63 (25) | -0.73 (23) |

Spearman of 1/H with sharpness, exact games: +0.74 (48).

## P6. Do the flat infosets crawl?

E16's crawl test (pokesim-tabular's `shrink_check`), applied to `lab cycle` records of the lab's games: from T = 1,000, two-iteration means of the behaviour strategy at T, T+200 and T+400; an infoset crawls if its own reach is above 1e-3, its second move (L1) is above 1e-3 and at least 0.8 of the first, and the two moves' cosine is above 0.9. E16 ran it on pokesim's e10 under `pdcfr+` with a quarter of the prediction and no restarts; e10 (8.5 million nodes, a million infosets) is far too big for the LP or a per-infoset pass here, so this uses the 136 games, with the same rule and, as checks, plain `pdcfr+` and `pdcfr+/gainp:10:0.6`. Least punishable 10%: by star_int's punishability among the game's infosets that have one. Chance: the share of the infosets that could crawl (own reach above 1e-3 in the record, punishability defined) that lie in that 10%; 10,000 permutations within games for the p-value.

| Rule, ranking | Games with crawlers | Crawlers | With punishability | In the least punishable 10% | Expected by chance | p (as many or more) | p (as few or fewer) | Median percentile of crawlers' punishability among the infosets that could crawl | Crawlers with a free direction | Same, all directions free |
|---|---|---|---|---|---|---|---|---|---|---|
| `pdcfr+/guess:cur:1:0.25`, punish | 30 | 217 | 211 | 22 (10%) | 24.0 (11%) | 0.708 | 0.372 | 0.50 | 9 | 6 |
| `pdcfr+/guess:cur:1:0.25`, punish_dist | 30 | 217 | 211 | 19 (9%) | 22.5 (11%) | 0.84 | 0.231 | 0.52 | 9 | 6 |
| `pdcfr+`, punish | 32 | 290 | 274 | 42 (15%) | 31.1 (11%) | 0.021 | 0.986 | 0.41 | 21 | 16 |
| `pdcfr+/gainp:10:0.6`, punish | 32 | 211 | 211 | 30 (14%) | 24.6 (12%) | 0.134 | 0.908 | 0.42 | 3 | 0 |

**The gain's k against punishability.** `/gainp`'s running k (the projected fit of how an infoset's regrets answer its own moves, median over the window) at the infosets where it is positive, against star_int's punishability: pooled over 5822 infosets in 136 games, Spearman +0.46; within games (at least 5 such infosets, 103 games) median +0.21.

## Every estimator against the LP's sharpness and against the outcome

Spearman (games). The outcome is E9's `pdcfr+` average NashConv at 5,000 (lower is better), so a good sharpness estimator correlates negatively with it; 'Sign' is the sign a measure should have against sharpness (stability and the short run's NashConv run the other way). Last column: the last iterate's NashConv at 5,000 as the outcome, half B.

| Estimator | Sign | With LP sharpness | Outcome, half A | Outcome, half B | Outcome, all | Last iterate, half B |
|---|---|---|---|---|---|---|
| LP sharpness (reference) | + | +1.00 (136) | -0.68 (69) | -0.66 (67) | -0.67 (136) | -0.63 (67) |
| Face sharpness (P4) | + | +0.96 (136) | -0.64 (69) | -0.65 (67) | -0.65 (136) | -0.63 (67) |
| Perturbation stability (P1) | - | -0.76 (136) | +0.43 (69) | +0.60 (67) | +0.52 (136) | +0.61 (67) |
| Run slope, linear games (P2, 5,000) | + | +0.35 (73) | -0.47 (37) | -0.59 (36) | -0.52 (73) | -0.49 (36) |
| Run slope, every fit (5,000) | + | +0.62 (136) | -0.66 (69) | -0.74 (67) | -0.69 (136) | -0.67 (67) |
| Least punishability (move), exact at star_int (P3) | + | +0.76 (136) | -0.41 (69) | -0.26 (67) | -0.34 (136) | -0.30 (67) |
| Least punishability (dist), exact at star_int | + | +0.80 (136) | -0.37 (69) | -0.27 (67) | -0.33 (136) | -0.36 (67) |
| Least punishability, cheap (pdcfr+ 1,000, one pass) | + | +0.82 (136) | -0.53 (69) | -0.38 (67) | -0.46 (136) | -0.42 (67) |
| E10's stand-in (NashConv / distance to the run's end) | + | +0.82 (136) | -0.58 (69) | -0.59 (67) | -0.59 (136) | -0.50 (67) |
| 1/H, exact games (P5) | + | +0.74 (48) | -0.56 (25) | -0.65 (23) | -0.66 (48) | -0.45 (23) |
| `pdcfr+`'s own NashConv after 1,000 (E10) | - | -0.71 (136) | +0.78 (69) | +0.86 (67) | +0.81 (136) | +0.83 (67) |
