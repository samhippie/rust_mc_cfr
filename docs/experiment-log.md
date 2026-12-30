> **The lab's former README, kept whole since 28 December 2026.** The short one is [README.md](../README.md). Paths here start at the repository's folder, not at `docs/`. Recommendations in the text are of their time: the rules to use now stand in the README.

An implementation of Monte Carlo Counterfactual Regret Minimization in rust

It trains strategies for two-player zero-sum games with Monte Carlo CFR (external or
outcome sampling) or full-width CFR, and measures how close they are to a Nash equilibrium
with an exact best response.

## Running

```
cargo run --release -- kuhn
cargo run --release -- leduc --iterations 20000000 --eval-every 2000000
cargo run --release -- liars-dice --iterations 20000000 --algorithm dcfr
cargo run --release -- leduc --sampling outcome --iterations 100000000
cargo run --release -- leduc --full-width --algorithm dcfr --iterations 1000
cargo run --release -- leduc --full-width --algorithm pdcfr+ --restarts --predict-scale 0.25 --iterations 5000
cargo run --release -- leduc --max-seconds 60 --eval-every 1000000 --eval-growth 2
cargo run --release -- kuhn --strategy        # print the learned strategy
cargo run --release -- leduc --human          # play against it
cargo run --release -- --help
```

`rust-toolchain.toml` pins the Rust version (rustup installs it on first use). The crate
uses edition 2024 and has no dependencies.

Every `--eval-every` traversals, training pauses and prints a line:

```
iterations, seconds, br_value_p1, br_value_p2, nash_conv, exploitability, profile_value_p1
```

`br_value_pN` is what player N gets by best responding to the other player's average strategy.
NashConv is their sum, 0 at an equilibrium; exploitability is NashConv / 2 (OpenSpiel's convention).
`profile_value_p1` is what P1 gets when both play the average strategy, which should approach the game value.
The line ends with the evaluation's time and the number of infosets in the regret table.
`--max-seconds` and `--max-infosets` end training early (evaluations don't count toward the
time), with a last report then.

## Games

| Game | | Infosets | P1 game value |
|---|---|---|---|
| `kuhn` | Kuhn poker: 3 cards, one bet | 12 | -1/18 ≈ -0.0556 |
| `leduc` | Leduc hold'em: 6 cards, 2 rounds, public card | 288 | ≈ -0.0856 |
| `liars-dice` | Liar's dice, one six-sided die each, sixes wild | 24,576 | -0.0271318 (OpenSpiel's) |
| `ocp` | Gordon's One Card Poker, 13 cards, random dealer | 104 | 0 (by symmetry) |
| `rps`, `matrix`, `double-matrix` | Matrix games | | |
| `tictactoe` | Perfect information | | 0 |
| `skulls` | Skull, 1 skull and 2 flowers each | millions | |

Kuhn, Leduc and Liar's dice follow OpenSpiel's `kuhn_poker`, `leduc_poker` and `liars_dice`.
The tests check the exact best response against OpenSpiel's reference values
(NashConv of the uniform random policy: 0.91667 in Kuhn, 4.74722 in Leduc)
and against Kuhn's known equilibrium.

Typical results on a 32-thread machine with the default settings (the trainer on all 32
threads, not means over seeds, so Leduc's differs a little from the next table's 0.0048):

| Game | Traversals | Seconds | Exploitability |
|---|---|---|---|
| Kuhn | 2M | 0.5 | 0.001 |
| Leduc | 20M | 9 | 0.0045 |
| Liar's dice | 20M | 22 | 0.0018 |
| One Card Poker | 10M | 1 | 0.0003 |

## Algorithms

`--algorithm` picks how regrets and the average strategy accumulate:

- `cfr` (default): plain sums
- `linear`: iteration t weighted by t (Linear CFR)
- `dcfr`: Discounted CFR with α = 1.5, β = 0, γ = 2 (Brown & Sandholm 2019)
- `plus`: regrets floored at 0 and a linear average (CFR+ style)

These schemes come from full-width CFR, where an iteration updates every infoset. With
sampling, `--batch N` groups N traversals per player into one iteration: discounts and
average-strategy weights only advance once per batch. (Players still alternate every traversal.)

Leduc, 20M traversals, mean exploitability over 8 seeds (single-threaded runs from
`lab run`, which is the same algorithm; a seed's result is within about ±0.001 of the mean):

| Batch | `cfr` | `linear` | `dcfr` | `plus` |
|---|---|---|---|---|
| 1 | 0.0048 | 0.0046 | 0.0070 | 0.0069 |
| 100 | | 0.0045 | 0.0061 | 0.0069 |
| 1,000 | | 0.0048 | 0.0059 | 0.0069 |
| 10,000 | | 0.0045 | 0.0056 | 0.0069 |
| 100,000 | | 0.0048 | 0.0046 | 0.0069 |

- `linear` doesn't care about the batch, and ties plain `cfr` at this length: weighting by the
  traversal or by the batch differs only in the first few batches. (Earlier versions of this
  table had `linear` at 0.0073 with batch 1. That was a bug: infosets caught up on at most
  64 missed discounts, so rarely visited ones kept old regrets at nearly full weight.)
- `dcfr` is hurt by small batches. With β = 0 it halves negative regrets on every
  iteration, which per traversal is close to flooring them; batching brings it level with
  `cfr`, not ahead.
- `plus` doesn't change with batching, because it floors regrets after every update, not
  every iteration. CFR+ is known not to combine well with sampling.
- `profile_value_p1` landing near the game value isn't evidence of convergence: a profile
  can match the game value without being an equilibrium.

`--sampling outcome` samples one path per traversal (Lanctot et al. 2009): the updating player
explores uniformly with probability `--epsilon` (default 0.6), and updates are importance
weighted. A traversal costs one path, so it scales to long games where external sampling's
cost grows exponentially with the updating player's decisions, but it's noisier per
traversal: on Leduc it reaches about 0.016 after 20M traversals, against external sampling's
0.0048.

`--full-width` runs CFR without sampling: the game tree is walked once into flat arrays, and
each iteration is a forward and a backward pass over them per player. It needs the whole tree
in memory, so it's only for games with exact exploitability, but where the tree fits it
converges fastest of everything here.

Full-width has two more algorithms, `pcfr+` and `pdcfr+`: predictive regret matching, where
each infoset plays its regrets plus the ones its last iteration added (Farina, Kroer &
Sandholm 2021; Xu et al. 2024). Their last iterate is usually far closer to equilibrium than
their average, so with them the report is of the best strategy the run has: the average, the
strategy the next iteration would play, or the point of the last restart. In the lab's
experiments below `pdcfr+` is the best full-width rule on most games.

`--restarts` (with `plus`, `pcfr+` or `pdcfr+`) restarts the run when it finds a strategy with
half the exploitability the last restart had: the average since that restart, or an
extrapolation of the latest iterates. It helps on the games where `pdcfr+` crawls, those
whose equilibrium is flat (see "Restarts and extrapolation" below). Each check is an exact
exploitability, about an iteration's work, and counts as an iteration in `--iterations`.
In code: `FullWidth::new(&game, RegretConfig::predictive_discounted_plus()).predictive()
.with_restarts(Restarts::default())`, then `best_exploitability()`.

`--predict-scale F` (with `pcfr+` or `pdcfr+`) multiplies the prediction by F. On some games
whose equilibrium plays an action rarely, the whole prediction overshoots there every other
iteration, and the last iterate swings back and forth for good: a restart doesn't end that,
a smaller step does (see E12 below). With `--restarts`, 0.25 did best on the lab's small
games: 0.22 times the NashConv of the restarts alone after 50,000 iterations, on the games
where `pdcfr+` stalls. On Leduc, `--restarts --predict-scale 0.25` reaches 2e-12 in 5,000
iterations, where `--restarts` alone is at 2e-4. On bigger games it is a gamble: on E12's
six it was far ahead on some and far behind on others, so where two runs are affordable,
run with and without it. In code, `.predictive_scaled(0.25)` in place of `.predictive()`.

`--switch S:F[:M]` (with `--restarts` and `pcfr+` or `pdcfr+`) switches the whole run between
the prediction's scale and S whenever F times as many iterations as the run had at its last
restart or switch, counted as at least M (default 100), pass without a restart. `--switch
0.25:3` is the lab's `/switch:0.25:3` (E13): about half the restarts' NashConv on small
games, and even with them on the six big games where the quarter lost two by orders of
magnitude, but it only switches when restarts stop, so it stays on the full scale where
they keep coming (E14). `--warmup N` (with `--restarts`) makes no checks before iteration N
(E14's `/warmup:100`). In code, `.with_switch(0.25, 3.0, 100)` and `.with_warmup(100)` after
`.with_restarts(...)`; `FullWidth::switches` counts the switches.

`--gain M:C` (with `pcfr+` or `pdcfr+`) scales the prediction per infoset instead: by at
most C/g - 1/2, where g is the infoset's gain in E12's cycle model (how fast its regrets
fall per unit its strategy moves, a running mean over M iterations, over its accumulated
regret), so only the infosets that would cycle at the full scale predict less. `--gain
10:0.3` with `--restarts` is the lab's `/gain:10:0.3/...` (E15), ahead of `--switch 0.25:3`
on every set of the lab's games it ran on and over pokesim's three endgames. `--trend` (with
`--restarts`) adds E12's trend restart as a third candidate: the iterate's drift
extrapolated until a sequence reaches zero, taken when it is no worse than the last restart
(E15's `/trend`). In code, `.with_gain(10, 0.3)` after `.predictive_scaled(...)`, and
`.with_trend()` after `.with_restarts(...)`. `--gainp M:C` is the gain with E16's projected
fit, which reads the gain the model means (the lab's `/gainp`; `.with_projected_gain(10, 0.6)`
in code). At two actions it reads between one and two times the plain fit's gain (two where
the action that swings is rarely played), so the same margin takes a larger C: the lab chose
`--gainp 10:0.6`. Without restarts it is the best start on pokesim's endgames; with them
`--gain 10:0.3` stayed the default until E17's pace. Both take flags after C (`--gainp
10:0.6:pooled`): `pooled` fits k as one ratio of running means, so a pass that barely moves
counts for little (`.with_pooled_gain()`), and `mass` lifts an infoset's regrets where g > 2C
(`.with_gain_lift()`), each after `with_gain` or `with_projected_gain`. Neither is in a
default: in the lab's E18 the lift with the pace froze runs on stalled games.

`--pace LO[:HI[:RATE]][:undo]` (with `--gain` or `--gainp`) sets a step size per infoset from
the same gain: where an infoset's g is below LO it crawls, so its regret sums shrink, by at
most a factor RATE (0.5) a pass, and its steps grow; with HI, where g is above HI they grow.
With `undo` (and `--restarts`) each restart takes back what the pace did since the last
one. `--restarts --gainp 10:0.6 --pace 0.1:undo` is the lab's
`/gainp:10:0.6/pace:0.1:undo/...` and its best rule since E17: against `--restarts --gain
10:0.3` it has 0.0011 times the NashConv on 18 fresh big games and 0.013 times over
pokesim's three endgames, where it solves e9 to 2e-14. In code, `.with_pace(0.1, None, 0.5)`
after `.with_projected_gain(10, 0.6)`, then `.with_pace_undone_at_restarts()` after
`.with_restarts(...)`; `FullWidth::paced_down` and `paced_up` count the shrinks and lifts.
`--pace-cap CAP` holds what the pace shrinks an infoset, all told, to CAP times since the
last restart (with `undo`) or the start (the lab's `/pacecap:CAP`, E18; `.with_pace_cap(100.0)`
after `.with_pace(...)`). With FREE, `--pace-cap CAP:FREE` holds it only for shrinks where g
is FREE or more (the lab's E19; `.with_pace_cap_free(0.001)` after `.with_pace_cap(...)`).

**The recommended full-width rule since 2026-12-24** is UC:

```
--algorithm pdcfr+ --restarts --gainp 10:0.6 --pace 0.1:undo --pace-cap 100
```

In the lab it is
`pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse`.
From E19 until then it was UCF, the same with `--pace-cap 100:0.001`, and result files and
scripts up to topic 42 mean UCF by "recommended". UC leaves out UCF's exemption from the cap
(FREE), because UCF does no better with it (topic 42, `results/t42-tables.md`):

| Runs solved | Runs | UCF | UC |
|---|---|---|---|
| Signal games, duels and Leduc, 5,000 iterations | 596 | 453 | 453 |
| 127 harder ones of these, 50,000 | 254 | 195 | 197 |
| Four large Leduc games | 20 | 17 | 17 |
| Topic 41's games (a rare event neither player sees) | 150 | 113 | 132 |

- It is as good and simpler, not better in general. The fewer failures on topic 41's games
  (18 against 37) are on the games that gave the idea.
- **Thinly tested on large Goofspiel and liar's dice**, which topic 42 doesn't have: three
  copies on each of four games, where UC solves 9 of 12 and UCF 10
  (`results/rep2-tables.md` and E18's and E19's runs). Look there first if UC disappoints,
  and try `100:0.001`.
- It may be slower on some large games: on `leduc:ranks=9+mistake:10:0.5` it took 2.2, 0.73
  and 1.38 times UCF's iterations on the three copies where the two differ.
- It doesn't cure the fault of `undo`, whose lifts can throw a run out. On topic 41's games 18
  of 150 runs still fail; UCF without the undo fails 2.

E19 compared UCF with the rule above (`--pace 0.1:undo` without a cap): 0.96 and 0.73 times
the NashConv on the two halves of the lab's 192 mixed games, 0.21 on the 14 hard ones, 0.66 on
the 69 stalled ones and 0.17 on E11's six big games. It was 1.45 times behind on the 18 fresh
big games, all of it from one game (`leduc:ranks=9+mistake:10:0.5`), and level over pokesim's
three endgames (0.85). These are single runs. Over several copies a game, UCF, UC and that rule
are a tie on the 192 and on the six big games.

A full-width run repeats exactly from one run to the next. (Before E11 the parallel tree walk
put subtrees in the order its threads finished, so results varied in their last bits, and
restarts magnified that to the third digit on liar's dice.)

## How it works

- `src/game/`: the `Game` trait and the games. A game reports whose turn it is and their legal
  actions, applies actions, returns P1's reward at the end, and hashes each player's infoset
  (what that player can see) into an `Infoset`. Chance events (deals, dice) are exposed through
  `chance_outcomes`, so exact best response can enumerate them; sampling draws one in place
  with `resolve_chance`, which a game can override with a cheaper draw from the same
  distribution, using the generator the traversal lends it.
- `src/cfr.rs`: one external-sampling MCCFR traversal. Players alternate by iteration. The
  updating player tries every action and records regrets (action value minus the current
  strategy's value); the opponent and chance are sampled, and the opponent's current strategy
  is added to its average strategy. Current strategies come from regret matching. A traversal
  changes its game in place (cloning only for the updating player's extra actions) and reuses
  its buffers, so once they have grown it allocates nothing of its own.
- `src/rng.rs`: `FastRng`, a small generator each traversal owns, and sampling from a strategy.
  It stands in for a thread-local generator like `rand::thread_rng()`, whose lookup on every node is slow (on
  windows-gnu, every thread-local access also hits a process-wide atomic).
- `src/regret/`: where regrets and average strategies live, behind the `RegretProvider` /
  `RegretHandler` traits. Handlers read into and add from the caller's buffers. The default
  `SharedRegretProvider` is a lock-striped table (512 locks, each player's infosets on their
  own) every thread reads and writes directly. Keys are already hashes, so the tables hash
  them with one cheap mix (`KeyMap`) rather than SipHash. `CompactRegretProvider`
  (`--store compact`) is the same table with each infoset's values packed in big chunks
  (regrets as f32) instead of a `Vec<f64>` each: about half the memory with both tables in
  RAM, and about a quarter with the average strategy on disk (next).
  `DiskStrategyProvider` (`--strategy-dir D`) keeps the average strategy, which training only
  adds to, in a RAM buffer that a background thread writes to sorted run files in `D` when it
  passes `--strategy-buffer-mb`, merging runs as they pile up; a lookup adds up the buffer and
  the runs. `HashRegretProvider` (`--store channel`) keeps the table
  on provider threads and talks to workers over channels; it's about 10x slower with many
  threads. `RegretConfig` does the discounting; discounts are applied once per iteration,
  catching up lazily on iterations an infoset missed.
- `src/best_response.rs`: exact best response. The tree is walked once (in parallel, over
  subtrees) into flat arrays, parents before children, and kept for later reports. For each
  infoset of the best responder, it picks the action with the highest value summed over the
  infoset's histories, weighted by how likely chance and the opponent are to reach them; each
  node's value is computed once. The original recursive version is kept in the tests as a
  reference.
- `src/full_width.rs`: full-width CFR on the same flat tree.
- `src/mcts_exploit.rs` (`--mcts N`): approximate best response with MCTS against the fixed
  strategy, for games too big to walk (Skulls). It can miss the best response, so it tends to
  underestimate exploitability.
- `src/lib.rs`: the command-line driver. Worker threads take iteration numbers from a shared
  counter and stop at a barrier for each evaluation.

Other crates can use it as a library: implement `game::Game` for their game, then call
`parse_args` and `train` (the same driver as the command line), or use `cfr` and
`best_response` directly. The Pokémon engine in `../pokesim` does this.

## The lab

`cargo run --release --bin lab -- <command>` is a workbench for comparing CFR variants on
games small enough to hold as a tree (`src/lab/`). Where the trainer above runs one big job
on every thread, the lab runs many small ones side by side: each run uses one thread,
repeats exactly from its seed, and reports exact NashConv along the way against the work
done, counted in nodes visited as well as seconds.

```
lab info kuhn leduc liars-dice
lab run --games leduc --algos cfr,linear,dcfr,plus --est full --steps 1000
lab run --games leduc,liars-dice --algos cfr,dcfr:2:0.5:3 --est es,os:0.4 \
        --batch 1,1000 --seeds 1-30 --touches 100000000 --jobs 4 --out results/sweep.csv
lab export leduc leduc.tree        # then --games file:leduc.tree
lab features leduc goofspiel:4     # features for predicting performance (CSV)
lab trace --games leduc --steps 1000   # a run's distance to where it ends (CSV)
lab cycle --games leduc --algos pdcfr+ --steps 30000 --window 40 --out c.csv
                                   # every action's strategy and regrets over 40 iterations (CSV)
```

`lab run` does every combination of what it's given. With `--out`, curves are appended to a
CSV file and runs the file already holds are skipped, so a sweep can be stopped, resumed or
widened. It runs at below-normal priority. A run is known by its settings alone, not by the
code's version or by what a signal file (`--pace-signal`) or a tree file holds: use a new `--out`
file after any change to the code, a generator or such a file.

- `tree.rs`: `GameTree`, a game as flat arrays with infosets numbered densely, built from
  any `Game` or read from a file, and `Evaluator`, exact best responses on it.
- `solver.rs`: the update rules under full passes, external sampling or outcome sampling.
  Full passes match `full_width` bit for bit, except `pdcfr+`: `full_width` holds its α of 2.3 as
  an f32, so don't compare single runs of the two (Leduc after 100 passes: 3.97e-2 there, 4.10e-2
  here). Sampling is `cfr`'s algorithm, about 10 times faster on arrays.
- `games/`: the games by name, with their rules as parameters, and the generators.
- `transform.rs`: changes to any game's tree, written after a `+`.
- `features.rs`: `lab features`, a game's features in three tiers by cost: the tree alone,
  a solved game (2,000 iterations of full-width PDCFR+) and a short probe (plain CFR's first
  1,000 full-width iterations).
- `runner.rs`: runs, checkpoints and the job pool. `--engine reference` runs `cfr` itself
  on one thread instead, to check the lab against it.

The update rules (`--algos`), all with full passes and all but `/sim` with sampling too,
except that the five from `/guess` to `mmd...` are for sampling only (but for
`/guess:cur:1:SCALE`), and `/chop`, `/restart`, `/greedy` and the modifiers of
`/restart-avg` other than `/cap` and `/trigger:double` (so `/rescale` and `/mass` too) for
full passes only:

| Rule | What it is |
|---|---|
| `cfr`, `linear`, `dcfr`, `plus` | As in the trainer. `dcfr:ALPHA:BETA:GAMMA` sets the exponents, `-` for none, a trailing `+` to floor |
| `plus/delay:N` | CFR+ as published: the first N iterations are left out of the average (Tammelin 2014) |
| `pcfr+` | Predictive CFR+: plays regret matching+ on the regrets plus the last iteration's, quadratic averaging (Farina, Kroer & Sandholm 2021) |
| `dcfr+`, `pdcfr+` | Discounted and floored (α 1.5, γ 4), and that with prediction (α 2.3, γ 5) (Xu et al. 2022, 2024) |
| `hs-dcfr[:GAMMA]`, `hs-pcfr+[:GAMMA]` | Hyperparameter schedules: exponents that move over the run, γ from 30 or 15 (Zhang, McAleer & Sandholm 2026) |
| `mmd[:ETA:ALPHA]`, `mmd-fixed`, `mmd-moving` | Magnetic mirror descent at every infoset: annealed, at a fixed temperature, or with a magnet that follows the iterates (Sokota et al. 2023) |
| `RULE/sim`, `RULE/predict` | Both players update from the same strategies in one walk; prediction added to any rule |
| `RULE/initial:F` | Once the first iteration (or clock period) ends, everything so far is multiplied by F: Initial Discount MCCFR, which used 1/10 (Brown & Sandholm 2019) |
| `RULE/local` | Each infoset is discounted and its strategies weighted by its own count of iterations visited, not the global clock (new; the same as the global clock with full passes) |
| `RULE/predict/guess:SOURCE[:SMOOTH[:SCALE]]` | Where sampled prediction's guess comes from: `cur` (the regrets this iteration has added so far, or the last one's: the default), `prev` (the last finished iteration's, averaged over iterations with weight SMOOTH on the newest), `base` (the regrets the baseline implies, with no sampled value in them); SCALE multiplies the guess (new). With full passes, only `guess:cur:1:SCALE`: the last iteration's regrets times SCALE (new; E12) |
| `pdcfr+/pull:C` | With full passes, in place of the guess: each pass t pulls the regret sums towards their own running average by the share C/(t + 2C). That works as a prediction with a long memory: it counts the regrets of about the last 1/(2C + 1) of the run once more, where `guess:cur:1:0.5` counts half of the last pass's. Use 23 (15 to 50 do about as well). Goes with `/delay` and `/sim` only, and the trainer doesn't have it (new; theory topic 54, `results/th54-lab.md`) |
| `RULE/predict/fit` | Each infoset multiplies its `cur` guess by a least-squares fit of how well its past guesses predicted the next iteration's regrets, kept within [0, 1] (new) |
| `RULE/predict/shrink[:K]` | Each infoset multiplies its `cur` guess by signal² / (signal² + K·noise²), from the running mean and variance of its actions' regrets over the iterations it was visited in; no guess before two such iterations (new) |
| `RULE/adapt:M[:LOW]` | With full passes and prediction: each infoset multiplies its guess by how well the guess it played predicted the regrets the pass added (least squares, within [−1, 1]), averaged over about M iterations and kept within [LOW, 1]. A cycle of period two shows as a fit near −1 (new; E13) |
| `RULE/flip:M[:LOW]` | With full passes and prediction: each infoset cuts its guess toward LOW by the share of iterations (over about M) whose played actions flip back and forth with period two (new; E13) |
| `pdcfr+/gain:M[:C[:mass][:pooled]]/...` | With full passes and prediction: a prediction scale per infoset from E12's cycle model. Each pass fits k, how fast the infoset's instant regret falls per unit its strategy moves (a running mean over the last M passes), and the gain g = k / S over its accumulated positive regret S; the scale is min(1, C / g - 1/2), zero at g ≥ 2C, so an infoset that would cycle with period two at the full scale (g > 2/3) predicts less. With `mass`, where g > 2C the regrets are multiplied by g / 2C instead (new; E15). With `pooled`, k is one ratio of running means, the fit's numerator over its denominator \|Δσ\|², over about the last M passes that moved, with a restart's own move left out: a pass that barely moves then counts for little, where the running mean of each pass's ratio took it at full weight (new; E18) |
| `pdcfr+/gainp:M[:C[:mass][:pooled]]/...` | `/gain` with k measured through the normalisation the strategy follows: σ = R⁺/S has the Jacobian (I − σ1ᵀ)/S on its support, so k = −Δσ·(Δr − m(1·Δr))/\|Δσ\|², m the mean of the two strategies. The plain fit reads half the gain where a rarely played action carries a cycle; with this one cycles set in at C = 1, as the model says (new; E16) |
| `pdcfr+/gain:M:C/pace:LO[:HI[:RATE]][:refund][:undo]/...` | With `/gain` or `/gainp`: a step size per infoset from the same gain. Under regret matching+ an infoset's step is about 1/S, and in the cycle model its error shrinks by \|1 − g\| a pass, so g far below 1 means it crawls (its S, built up early in the run, is far too large for the regrets it gets now) and g above 2 that it cycles. After each pass, where 0 < g < LO its regrets are multiplied by max(g/LO, RATE, \|r\|₁/S) if that is below 1, \|r\|₁ the regrets the pass added: g rises to LO, but its steps grow by at most a factor 1/RATE a pass (RATE 0.5 unless given), and its sum never falls below what one pass adds. With HI (0 for none), where g > HI they are multiplied by g/HI, which brings g down to HI. Only the accumulated regrets are scaled, so the fit of k still sees the game's own regrets and the guess moves the infoset at its new pace at once; `Solver::paced_down` and `paced_up` count the shrinks and lifts. With `:undo` (and `/restart-avg`), each infoset keeps the product of the factors its pace applied since the last restart, and a restart divides its sum by it: the restart takes back the pace's shrinking, which the pace then redoes where the infoset still crawls (new; E17). With `:refund` (and HI), where g > HI the regrets are multiplied only by as much as gives back what the pace took since the last restart (or the start), min(g/HI, 1/product) (new; E18) |
| `.../pace:...:undo/pacehold:F[:MIN]/...` | With `/pace` undone at restarts: when the run goes F times as many iterations as it had at its last restart or reanchor (at least MIN, 100) without another, as `/switch` reads it, every infoset's sum is divided by its product of pace factors, as a restart would, and the pace shrinks nothing until the next restart or reanchor. Where restarts keep coming the pace works as before; once they stop the run goes on as the gain alone would (new; E18) |
| `.../pace:.../pacecap:CAP/...` | With `/pace`: no infoset's regrets are shrunk more than CAP times all told, since the last restart with `:undo` or the start without; each shrink's factor is raised to at least 1/(CAP · product). Once restarts stop, the pace can keep shrinking an infoset that drifts (to 1e-11 on `leduc:bets=2-2`), which keeps it drifting (new; E18) |
| `.../pace:...:undo/undopeak/...` | With `/pace` undone at restarts: a restart multiplies an infoset's sum S by peak / S, kept within [1, the plain undo's factor], where peak is the largest S has been since the last restart, read each pass after the update and before the pace acts. The plain undo overshoots where the sum regained regret after its shrinks (new; topic 20) |
| `.../pace:...:undo/undoadd/...` | With `/pace` undone at restarts: a restart multiplies an infoset's sum S by (S + taken) / S, kept within the same bounds, where taken is the regret the pace took since the last restart, discounted each pass as the regrets are (new; topic 20) |
| `.../pace:...:undo/undowin:A:B/...` | With `/pace` undone at restarts, alone or with one of the two above: only restarts after an iteration t with A ≤ t < B (`inf` for no end; the `step` in `--events`) lift the sums; at the others the pace's product still starts again at 1 (new; topic 20) |
| `.../gain:M:C/fitmin:X/...` | With `/gain` or `/gainp`, not `:pooled`: a pass enters the fit of k where the infoset's strategy moved by more than X (L2), in place of 1e-9; X at most 1e-9 (new; topic 20) |
| `.../gain:M:C/fitskip/...` | With `/gain` or `/gainp`, not `:pooled`, and restarts: each infoset's first pass after a restart, whose move is the restart's, is left out of the fit of k, as `:pooled` does (new; topic 20) |
| `RULE/restart-avg:F/.../switch:SCALE:G[:MIN]` | With full passes, prediction and exact checks: whenever G times the iterations of the last restart (or reanchor, or switch; counted as at least MIN, 100 unless given) pass without another, the guess's scale switches between the rule's and SCALE (new; E13) |
| `RULE/floor:K` | Regrets are floored at −K times the root mean square of the action's recent updates, where `+` floors at 0 (new) |
| `mmd...` under sampling | Each infoset collects the reach-weighted mean of its sampled action values over an iteration and takes MMD's step at its next visit; annealing counts the infoset's own steps (new) |
| `RULE/chop:K` | For floored rules: each infoset's regrets, and the point a predictive rule plays, are projected onto {R ≥ 0, ΣR ≥ K·s}, where s is the largest regret vector (L1) an iteration has added at the infoset: Smooth Predictive RM+'s chopped orthant (Farina et al. 2023), scaled per infoset (new) |
| `RULE/restart:K` | For floored rules: when every regret at an infoset is at most K·s, they are all set to K·s and the next guess is dropped: Stable Predictive RM+'s restart (Farina et al. 2023), scaled per infoset (new) |
| `RULE/sim/greedy[:F]` | Greedy weights (Zhang, Lerer & Brown 2022): each iteration's regrets and strategies get the weight that minimises the regret-matching potential of the weighted average regret over both players' infosets, at least F (1) times the mean weight so far; needs `/sim`, as the guarantee needs one weight for both players, and no discounting or prediction |
| `RULE/restart-avg:F[:G]` | For floored rules: restart from the average of the strategies played since the last restart when its exact NashConv is at most F times the NashConv at that restart (the scheme of restarted first-order LP solvers: Applegate et al. 2023). A restart sets each infoset's regrets to the new strategy times their sum as it stood, and drops the guess. If the current iterate is better still, only the average starts again. Checks come a factor G (1.2) apart in iterations since the last restart; each is an exact NashConv and counts as an iteration in `--steps` (new here for CFR, as far as the literature review goes). Under sampling (any rule but `mmd` and `/local`; new in E12) the average since the last restart is weighted as the run's average is, checks are counted in clock iterations and each costs two passes over the tree in the nodes budget, and a restart first brings every infoset's discounts up to date, then gives the infoset's positive regret total to the new strategy's actions in its shares, leaving negative regrets on the others as they were |
| `RULE/restart-avg:F/extrapolate:M:S` | Also tries an extrapolation as the point to restart from: the affine combination of the last M snapshots of the realisation plans played, taken every S iterations, whose combined step is smallest (reduced rank extrapolation, a form of Anderson acceleration). The exact NashConv decides whether it is used (new) |
| `RULE/restart-avg:F/.../observe` | Leaves the regrets alone: a candidate that would be restarted from only becomes the run's answer |
| `RULE/restart-avg:F/.../sparse` | A candidate gets no weight on an action the current iterate doesn't play, so a restart never brings back an action the run has dropped (new; E11) |
| `RULE/restart-avg:F/.../rollback:R` | Keeps the regrets from before each restart and goes back to them if the run then goes R times the last stretch between restarts (at least 100 iterations) without another (new; E11) |
| `RULE/restart-avg:F/.../cap:K` | At most K restarts (not counting those where the iterate won and only the average started again); after that, no more checks (new; E12) |
| `RULE/restart-avg:F/.../trend` | A third candidate, E12's trend restart: the iterate's plans (the mean of its last two, which cancels a cycle of period two) extrapolated along their drift since about half the iterations since the last restart ago, until the first sequence reaches zero; taken when it is no worse than the last restart, not at F (new; E15) |
| `RULE/restart-avg:F/.../warmup:N` | No checks before iteration (or traversal) N; restarts then start as if the run began there, with the NashConv at N to beat and the average from N on (new; E14) |
| `RULE/restart-avg:F/.../freecheck[:every]` | Checks that score nothing, for full passes: the regrets the passes added since the last restart, summed as they came, tell the exact NashConv of the average of the plays that met (P1's after its update, P2's before), and the last passes' regrets that of the last such pair, by one walk over the infosets. An extrapolation is read from its snapshots' regrets. No check counts as an iteration. It differs from the scored checks in what it compares: the average before `/sparse` cuts it (what is left of it can't be read), and no extrapolation that `/sparse` or a weight below 0 changes. Right to about 1e-16 of the payoff range, plus about 1e-17 for each iteration since the restart. With `:every`, a check after every iteration. Goes with `/extrapolate`, `/sparse`, `/cap`, `/warmup`, a gain and a pace (new; theory side batch 3, T56 and F7; an option, no recommended rule) |
| `RULE/restart-avg:F/.../rescale` | A restart scales each infoset's regret sum by the restart point's NashConv over the current iterate's (at most 1), so the regrets are as large as the error left; full passes only (new; E12) |
| `RULE/restart-avg:F/.../mass:K[:R]` | A restart multiplies each infoset's regret sum by K, so what the run adds next moves the strategy a Kth as much; with R, only a restart whose candidate has at most 1/R of the current iterate's NashConv (the sign of a cycling last iterate), which needs exact checks; full passes only (new; E12) |
| `RULE/restart-avg:F/.../trigger:bound`, `.../trigger:double[:N]` | Restarts without exact checks. `bound` restarts when the regret bound on the average's NashConv (each infoset's largest total of instantaneous regrets since the restart, summed over infosets, over the iterations: Zinkevich et al. 2007; exact for `/sim`) has fallen to F times its value at the last restart; `double` restarts after N (10) iterations, then doubles the stretch after every restart. Neither goes with `/extrapolate`, `/observe` or `/rollback`; under sampling, only `double` (new; E12) |

For rules with a gain (`/gain`, `/gainp`: UC, UCF) the last iterate the lab reports differs slightly from
the strategy the next pass plays: the report sizes the guess before the discounts still owed, the pass
after them. The reported NashConv belongs to the reported strategy.

NashConv after 10,000 iterations, the average strategy and then the last iterate
(`results/phase2-full-width.csv` has the curves):

| Rule | Leduc | Liar's dice, 4 sides | 5 sides | 6 sides |
|---|---|---|---|---|
| `cfr` | 4.2e-3, 0.86 | 3.6e-4, 1.0e-2 | 4.4e-4, 3.6e-2 | 6.6e-4, 5.6e-2 |
| `cfr/sim` | 2.0e-2, 3.2 | | | 8.1e-3, 0.70 |
| `dcfr` | 1.6e-5, 1.1e-2 | 8.6e-6, 4.1e-3 | 5.3e-6, 3.3e-3 | 2.2e-6, 1.0e-3 |
| `plus` | 1.4e-5, 7.7e-3 | 1.0e-5, 6.3e-3 | 9.1e-6, 4.0e-3 | 4.7e-6, 1.3e-3 |
| `dcfr+` | 8.2e-6, 3.4e-3 | 1.3e-5, 5.5e-3 | 4.3e-6, 3.4e-3 | 1.1e-6, 8.2e-4 |
| `pcfr+` | 3.3e-5, 2.7e-5 | 2.9e-9, 0 | 5.9e-6, 4.5e-15 | 8.5e-5, 8.3e-5 |
| `pdcfr+` | 6.0e-6, 2.4e-5 | 6.0e-16, 0 | 2.0e-12, 6.2e-17 | 2.0e-4, 6.0e-4 |
| `hs-dcfr:30` | 1.1e-5, 5.4e-3 | 2.7e-6, 4.6e-3 | 8.1e-6, 6.0e-3 | 2.0e-6, 1.3e-3 |
| `hs-pcfr+:30` | 5.0e-5, 2.7e-5 | 9.6e-16, 0 | 9.9e-6, 4.5e-15 | 1.3e-4, 8.3e-5 |
| `mmd:1:5` on Leduc, `mmd:2:1` on dice | 7.5e-2, 3.4e-2 | 1.3e-2, 2.2e-3 | 1.9e-2, 7.3e-3 | 2.4e-2, 9.6e-3 |
| `mmd-moving` | 1.5e-2, 7.3e-2 | 1.3e-2, 3.8e-4 | 1.4e-2, 6.9e-2 | 1.6e-2, 5.3e-2 |

- The predictive rules' last iterate converges, and once it does they leave the rest
  behind by many orders of magnitude. When that happens depends on the game: after a few
  hundred iterations with 4-sided dice, a few thousand with 5, and not yet by 10,000 with
  6 or (for the average) on Leduc. Until then DCFR and CFR+ are ahead.
- Simultaneous updates halve an iteration's cost and lose far more than that.
- The schedules' average weighs iteration t by t^γ(t), which is what reproduces the
  paper's ordering (a larger starting γ is better). As the paper prints the average, a
  sum that shrinks by (t / (t + 1))^γ each iteration, the ordering comes out reversed;
  `/eq3` selects that form.
- MMD has the step sizes and temperatures its paper gives for Leduc and for 4-sided
  dice. It is a last-iterate method, and on exact feedback it is far behind the CFR
  family, as the paper also found against CFR+.

Sampling (`--est`): external (`es`), outcome (`os[:EPSILON]`) and chance sampling (`cs`),
each optionally with a baseline after a slash: a value per history and action used as a
control variate, which leaves the estimates unbiased and cuts their variance. `learned` is
a decaying average of what was sampled below (Schmid et al. 2019, kept per history as
Davis et al. 2020 do), `mean` a plain average, `predict` Davis et al.'s predictive
baseline. `--batch` sets the discount clock: traversals per iteration, `nodes:N`, and
`/stop:T` to stop discounting at iteration T. `lab probe` measures a scheme's noise.

`+even` after the scheme spreads random draws evenly over a node's visits, in place of
independent ones: chance's, with `+even:all` the players' too. `/hold:H` after a batch adds
up the regrets of H traversals before the strategies move; the batch is only the clock.

**Sample or take full passes?** If the tree fits in memory, take full passes: half prediction
(`--algos pdcfr+/guess:cur:1:0.5 --est full`) for a rough answer, UC (above) for an exact one.
Sampling is ahead while there is time for fewer than about five full passes, about ten from
100,000 nodes on. It stays ahead longer only where a pass is dear for its size and a sampled
node isn't, as in our long chains. These borders were read off after the runs, from few games.

**The recommended rule for sampled runs since 2026-12-26** (tables only) tries every move of the
learning player and samples the rest:

```
lab run --algos dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10
```

It replaces the same rule following one path, `--est os:0.6+even:all/predict`, recommended from
2026-12-23 until then. That one stays the fallback for games in which a traversal that tries
every move doesn't finish. Every move against one path (topic 70, `results/t70-tables.md`,
NashConv of the average, 123 games not used before, 125 to 2.1 million nodes):

- At equal time it is ahead in 308 of 309 comparisons, with 0.21 of the error (geometric mean).
- At equal work (nodes visited over nodes in the tree, here 10) it has 0.47 of the error in
  games of 1,000 to 60,000 nodes and 0.27 in games of 100,000 to 500,000.
- At equal work it can fall behind late: in chains of four stages it has 1.2 times the error at
  a work of 100.

Two things its words don't show (numbers from follow-up F10 on 34 other games,
`results/f10-verdicts.json`):

- With a hold above 1, `/predict` keeps the last value sampled below a move, the same as
  `/learned:1`. The baseline as published needs `hold:1`, and had 1.14 times the error.
- The batch counts traversals, not nodes, and one that tries every move visits many. So the
  discounts' clock may tick only a few times in a run: about 200 times in 10^7 nodes there, 7
  times in topic 70's longer games (medians). A hint, seen only afterwards: for a long game or
  a short run `--batch 100/hold:10` is worth a try.

Not known: runs beyond about 100 visits a node, games with many moves over many turns, and trees
too large for memory, where neither the draws nor the baseline can be kept for every node.

**The figures below were measured with one path,** against the rule before it:
`dcfr:2:0.5:1/predict` with `os:0.6/predict` and batch 1,000, which result files and scripts up to
topic 35 mean by "recommended" (from then until topic 70 they mean one path). Against that rule,
one path has (`results/t35-tables.md`, 10^7 nodes unless stated):

- 3.3 times less NashConv in the geometric mean over 180 games no rule had been chosen on, and
  2.7 times on the median game. It is behind on 10 of them, by 3.2 times at worst.
- Less to offer where plain CFR's last strategy settles exactly: 1.6 times on the median game.
- Less in larger games (50,000 nodes and up). Without the dice games, which gain far more, it
  is 1.4 times at 10^7 nodes and 1.9 times at 10^8: nodes that are visited only a few times
  have little to spread.
- A cost in memory: every node keeps its own sequence of draws. It isn't for function
  approximation, where nodes have no table to keep one in.

Leduc, 300M nodes visited, NashConv of the average (geometric mean of 4 seeds;
`results/phase3-sampled-leduc.csv`):

| Sampling | `cfr` | `linear` | `dcfr` | `plus` | `pcfr+` |
|---|---|---|---|---|---|
| `es` | 1.06e-2 | 1.23e-2 | 1.63e-2 | 1.71e-2 | 1.62e-2 |
| `es/predict` | 6.1e-3 | 6.8e-3 | 8.1e-3 | 8.7e-3 | 8.8e-3 |
| `es/predict`, batch 10,000 | | 6.6e-3 | 7.0e-3 | 8.7e-3 | 7.4e-3 |
| `os` | 2.18e-2 | 2.49e-2 | 5.25e-2 | 4.71e-2 | 4.91e-2 |
| `os/learned` | 7.2e-3 | 8.1e-3 | 9.9e-3 | 9.5e-3 | 9.6e-3 |
| `os/predict` | 6.8e-3 | 6.8e-3 | 9.9e-3 | 9.2e-3 | 9.4e-3 |
| `cs` | 1.65e-2 | 1.77e-2 | 1.83e-2 | 1.82e-2 | 1.85e-2 |
| `cs/predict` | 9.8e-3 | 1.09e-2 | 9.0e-3 | 9.2e-3 | 9.3e-3 |

Liar's dice with 4 sides, the same budget (`results/phase3-sampled-dice4.csv`):

| Sampling | `cfr` | `linear` | `dcfr` | `plus` | `pcfr+` |
|---|---|---|---|---|---|
| `es` | 2.1e-3 | 2.6e-3 | 4.6e-3 | 5.1e-3 | 4.9e-3 |
| `es/predict` | 2.0e-3 | 2.3e-3 | 4.1e-3 | 4.0e-3 | 4.2e-3 |
| `os/predict` | 1.2e-3 | 8.4e-4 | 1.6e-3 | 1.6e-3 | 1.7e-3 |
| `os/predict`, batch 1,000 | | 1.1e-3 | 9.6e-4 | 1.6e-3 | 1.0e-3 |

- A baseline helps every rule: about 1.7 times with external sampling and 3 to 5 times with
  outcome sampling, which it brings level with external sampling on Leduc and well ahead
  of it on the dice. The learned and predictive baselines are close; the predictive one
  is slightly ahead with outcome sampling.
- Under sampling the rules that win with full passes (DCFR, CFR+, PCFR+) still don't beat
  plain CFR at this budget, with or without a baseline. Batching narrows the gap. Sampled
  PCFR+ keeps none of its full-pass lead on the dice.
- Stopping the discount clock early (`10000/stop:100`, `1/stop:100000`) removes DCFR's
  per-traversal penalty and lands it level with plain CFR (12 seeds: 5.6e-3 against 5.7e-3).
- `lab probe` on Leduc (CFR's strategy after 1M traversals, held there): the variance of
  one traversal's regrets, summed over every action, is about 330 for external sampling,
  250 with either baseline; 16,000 for outcome sampling, 1,700 to 2,400 with one; 360 for
  chance sampling, 110 with the predictive baseline. The variance of the game's value as
  one traversal estimates it falls from 5 to 60 without a baseline to 1e-3 or less with
  one: the rest of the regrets' variance is which infosets a traversal happens to reach,
  which no baseline can remove.

### The game space

Games take their rules as parameters, generators draw games from a seed, and transforms
change any game's tree; `lab` with no command lists them all. Every tree is checked when
it is made: perfect recall, the same actions at every history of an infoset, chance
probabilities summing to 1.

| Family | Parameters |
|---|---|
| `kuhn:N`, `leduc:KEY=V:..` | One poker family: `ranks`, `suits`, `rounds` (1 to 3, a public card before each after the first), `bets` (raise sizes, `2-4`), `cap`, `ante`, `independent=1` (cards dealt with replacement), `table=SEED` (a seeded showdown table). With no parameters, Kuhn's and Leduc's trees exactly |
| `liars-dice:sides=N:dice=A-B:wild=0` | Sides, dice per player (may differ), wild face on or off |
| `goofspiel:N:order=random:info=winners:payoff=points` | Cards; prize order fixed or random; bids revealed or only who won; win/loss or points |
| `signal:seed=S` | Generator: a poker-family game with rules drawn from the seed (any poker key overrides) |
| `duel:seed=S` | Generator: hidden types, simultaneous choices, chance moves of a shared level, a score at a stage limit; keys `stages`, `actions`, `types`, `levels`, `see`, `draw`, `stay`, `spread` (how far apart the actions are), `edge` (how much the types matter) |
| `matrix:seed=S` | Random matrix games: `rows`, `cols`, `dist=normal\|uniform\|sign`, `rank` |

Transforms, applied in order: `leduc+mistake:10:0.5+noise:0.1`.

| Transform | Effect |
|---|---|
| `scale:K`, `clip:A`, `draw:D` | Payoffs times K, clipped to ±A, within D of 0 made 0 |
| `noise:S[:SEED]` | Normal noise on each payoff (breaks ties) |
| `depth:K` | The game ends K edges down; cut nodes pay their value under uniform play |
| `skew:S[:SEED]` | Chance probabilities reweighted by exp(S·g), g normal |
| `reveal:P` | With probability P, drawn first and seen by both, the game is played with perfect information |
| `mistake:M[:Q[:SEED]]` | At a share Q of infosets, an extra action that loses M at once |
| `dup:K[:Q[:SEED]]`, `drop[:Q[:SEED]]` | Extra copies of the first action (the actor remembers which it took), or the last action removed |
| `mix:P:SCALE:GAME` | A first chance node picks this game with probability P, else GAME scaled |

A first look (`results/phase4-smoke.csv`; one run each, 1000 full iterations, so a smoke
test rather than a result): DCFR and PCFR+ beat CFR by one to four orders of magnitude on
every new game. A mistake action worth 100 at every infoset of Leduc hurts CFR+ and PCFR+
thirtyfold against a mistake worth 10 (NashConv 1.7e-2 and 1.3e-2) but not DCFR (3.8e-4), whose
negative regrets are not floored: a floored mistake comes back into play whenever the
other actions' regrets fall to zero too. This is the effect the DCFR paper describes.

Discounted schemes magnify rounding: walking Leduc's tree in a different order (which
`FullWidth::new` does from one thread count to another) moves Linear CFR's exploitability
after 200 iterations by a quarter. Compare such curves over a range of iterations, not at a
single one.

### Experiments

`experiments/e1.sh` runs E1, which replicates the experiments the literature review suggested.
`analysis/e1.py` turns its CSV files into `results/e1-tables.md` and `results/plots/`.
The analysis needs pandas and matplotlib. E1 took 2 h 26 min on 4 threads, about 10
core-hours, nearly all of it E1c. Values are NashConv. Medians carry 95% bootstrap
intervals, and a ratio is the geometric mean over seeds of a run's NashConv over plain
MCCFR's on the same seed.

**E1b, Li, Chen and Huang's small-budget protocol** (external sampling on Leduc, 100 seeds).
The 2026 preprint's figures come out closely. Their numbers are NashConv: vanilla 0.395 at
3×10^5 nodes, against 0.392 here.

| Leduc, ratio to plain MCCFR | 10^4 nodes | 10^5 | 3×10^5 | 1.5×10^6 |
|---|---|---|---|---|
| `linear`, per traversal | 0.89 | 0.78 | 0.90 | 1.01 |
| `dcfr`, per traversal | 0.91 | 0.99 | 1.15 | 1.34 |
| `plus` | 0.91 | 1.01 | 1.17 | 1.35 |
| `linear`, `nodes:10000/stop:40` (discount early, then stop) | 1.00 | 0.77 | 0.90 | 0.92 |
| `dcfr`, `nodes:3000/stop:40` | 0.89 | 0.88 | 0.89 | 0.91 |
| `cfr/initial:0.1`, `nodes:10000` (Initial Discount MCCFR) | 1.00 | 0.88 | 0.91 | 0.96 |

- **Linear:** its gain over vanilla is 11% at 10^4 nodes and 22% at 10^5, then gone by
  1.5×10^6. The preprint reports 12.6%, 21.5% and "narrows".
- **DCFR:** per-traversal DCFR is harmful from 3×10^5 on.
- **Kuhn:** nothing beats vanilla. Linear is 1.1 to 1.2 times worse and DCFR 1.3 to 1.4;
  the stopped clocks come back to about 1.0. The preprint likewise found neither helps on
  Kuhn.
- **Stopping the clock:** stopping the discount clock early is the one change that is
  still ahead at 1.5×10^6, by about 9%. Initial Discount helps a little.

**E1c, the faster rules under sampling, with and without the predictive baseline**
(30 seeds; 3×10^8 nodes, 10^8 for Goofspiel). The VR-MCCFR prediction is that CFR+ starts
to help once a baseline cuts the variance. Whether it holds depends on the game:

| Game | Best configuration | Faster rules against plain MCCFR at the same sampling |
|---|---|---|
| Leduc | `cfr`, `es/predict` (NashConv 2.96e-3) | All behind, with or without a baseline: `linear` 1.07–1.23, `dcfr` batched 1.2–1.4, `pcfr+` 1.3–1.5, `plus` 1.4–2.1. The baseline narrows `plus`'s gap (outcome sampling: 2.14 to 1.39) without closing it |
| Liar's dice, 4 sides | `dcfr`, batch 1,000, `os/predict` (4.97e-4) | Ahead only with outcome sampling and the baseline: `dcfr` batched 0.79, `linear` 0.78, `pcfr+` batched 0.95. Behind with external sampling |
| Goofspiel, 4 cards | `pdcfr+`, `es/predict` (3e-15) | With the baseline, every floored, discounted or predictive rule is ahead by 10^2 to 10^10. Without one, per-traversal `dcfr`, `pcfr+` and `plus` are 8 to 13 times behind, while `dcfr` batched is 50 times ahead |

- **Batching:** batching the clock (1,000 traversals) helps DCFR in every case and PCFR+ in
  most. It changes nothing for `plus`, as the review predicted for linear weighting.
- **Goofspiel is degenerate:** fixed-order 4-card Goofspiel has a pure equilibrium (my
  inference). Every rule's last iterate there has NashConv 0, and the value one traversal
  estimates has no variance at a warmed-up strategy. Rules that weight recent iterates win
  hugely on such a game, so it shows the effect rather than a typical case. Use
  `info=winners` or `order=random` for a Goofspiel with mixed play.

**E1a, full passes on Goofspiel.** The predictive rules lead on all five variants, as
reported for non-poker games. `pdcfr+` and `hs-pcfr+` reach NashConv 1e-14 or less by
10,000 iterations, where `dcfr` gets to 5e-6 to 7e-5 and `cfr` to about 1e-3. Magnetic
mirror descent is last on the average. On the variants with mixed play its last iterate
beats CFR's.

**E1d, estimator variance.**

- **Outcome against external sampling:** an outcome-sampled traversal's regrets are 4 to 120
  times noisier than an externally sampled one's. That is 3 to 16 times noisier per node
  visited.
- **The predictive baseline:** it cuts outcome sampling's variance 2.6 to 11 times and
  external sampling's 1.1 to 1.9 times. It also leaves the game value's estimate almost
  noiseless.
- **Variance doesn't pick the estimator:** variance per node visited doesn't predict which
  estimator converges faster. On 4-sided dice it favours external sampling threefold, yet
  outcome sampling with the baseline converged nearly twice as fast. Phase 6's features should
  not lean on it alone.
- **A large `max_z` isn't bias:** on the dice under outcome sampling, `max_z` reaches 10^6
  from an action no sampled path reached in 10^6 traversals (gap 1e-3, no variance), not
  from bias.

`experiments/e2.py` runs E2, a search over DCFR's exponents (α, β, γ), the discount clock,
outcome sampling's ε and the baselines. `analysis/e2.py` writes `results/e2-tables.md` and
`results/plots/e2c-grid.png`. E2 took 6 h 29 min on 4 threads, about 26 core-hours. The grid
is α ∈ {-, 0.5, 1, 1.5, 2, 3}, β ∈ {floor, 0, 0.5, 1, -} and γ ∈ {0, 1, 2, 4}: 120 rules,
240 with `/predict`.

**E2c, the grid with full passes** (5,000 iterations, six games). The fast settings are
large α, γ 4 and prediction, nearly everywhere:

| Game | Best of 240 | NashConv | `dcfr`'s rank | `pcfr+`'s rank | `cfr`'s rank |
|---|---|---|---|---|---|
| Kuhn | `dcfr:3:-:4/predict` | 2.4e-15 | 111 | 16 | 186 |
| Leduc | `dcfr:2:-:2+` | 1.0e-5 | 3 | 52 | 158 |
| One-card poker | `dcfr:3:1:4/predict` | 3.4e-16 | 65 | 20 | 198 |
| Liar's dice, 4 sides | `dcfr:-:0.5:4/predict` | 9.6e-13 | 65 | 34 | 150 |
| Goofspiel 4, `info=winners` | `dcfr:2:0:4/predict` | 2.5e-14 | 82 | 20 | 163 |
| Goofspiel 4, `order=random` | `dcfr:3:-:4+/predict` | 4.0e-14 | 94 | 16 | 175 |

- **Prediction:** it lowers log10 NashConv by 2 to 2.7 on average on every game but Leduc,
  where it changes nothing.
- **γ:** γ 4 is best and γ 0 worst everywhere except Leduc, where γ matters little.
- **α:** α 0.5 is the worst setting on every game, by more than any other choice.
- **β:** never discounting negative regrets (β "-") hurts on Leduc and Goofspiel. Floor, 0
  and 0.5 are about equal.
- **Leduc is the odd one out:** the published DCFR exponents rank 3rd there but 65th to 111th
  elsewhere. Its rule ranking correlates 0.56 to 0.69 with the other games', where the others
  agree with each other at 0.81 to 0.94. Tuning on Leduc, as the DCFR paper did, picks a rule
  for Leduc.

**E2a, the grid and the clock under sampling.** Each game and estimator (`es/predict`,
`os:0.6/predict`) ran successive halving over 120 rules × 4 clocks (1, 100, 1,000 and
10,000 traversals): 4 seeds at 3×10^6 nodes, the best quarter with 8 seeds at 3×10^7, the
best fifth of those with 30 seeds at 3×10^8.

| Ratio to plain MCCFR at 3×10^8 nodes | Best rule found | Published `dcfr` (batch 1 / 1,000) | `plus` | `linear` |
|---|---|---|---|---|
| Leduc, `es/predict` | 0.87 (`dcfr:-:1:0` @ 1,000) | 1.47 / 1.22 | 1.49 | 1.23 |
| Leduc, `os:0.6/predict` | 0.72 (`dcfr:-:1:0` @ 100) | 1.42 / 1.19 | 1.39 | 1.06 |
| Liar's dice 4, `es/predict` | 0.84 (`dcfr:-:0.5:1` @ 10,000) | 1.89 / 1.18 | 1.95 | 0.98 |
| Liar's dice 4, `os:0.6/predict` | 0.64 (`dcfr:2:0.5:1` @ 10,000) | 1.23 / 0.79 | 1.35 | 0.78 |
| Goofspiel 4 winners, `es/predict` | 0.82 (`dcfr:1.5:0.5:1` @ 1) | 1.13 / 1.05 | 0.97 | 1.26 |
| Goofspiel 4 winners, `os:0.6/predict` | 0.60 (`dcfr:-:0.5:1` @ 100) | 0.87 / 0.89 | 0.79 | 1.16 |

- **Under sampling the good settings turn over:** γ 0 or 1 and β 0.5 or 1 win. Only 3 of the
  177 finalists have γ 4, which is the best value with full passes. Floored regrets (7) and
  β "-" (10) also barely survive.
- **The gain is modest:** tuned DCFR beats plain MCCFR by 13 to 18% with external sampling
  and 28 to 40% with outcome sampling. The published exponents and CFR+ are mostly behind.
- **Clock:** batching 100 to 10,000 traversals per discount step wins in 5 of the 6 cases.
- **The order of the finalists isn't settled:** the top 8 in each case overlap within their
  intervals. Rung 1's ranks of the finalists correlate 0.02 to 0.57 with rung 3's, rung 2's
  0.36 to 0.69; the finalists are close, which caps these numbers. The factor pattern above
  is stable; the exact winner is not.

**E2b, ε and the baselines** (10 seeds at 10^8 nodes; `cfr` and `linear` per traversal,
`dcfr` batched 1,000; Leduc, liar's dice 4 and Goofspiel 4 winners).

- **Baselines:** at ε 0.4 or more, any baseline cuts outcome sampling's NashConv 2 to 5
  times. For external sampling the cut is at most 2.3 times, and with `cfr` or `linear` on
  liar's dice there is none.
- **ε:** without a baseline ε 0.4 to 0.6 is best and ε 0.1 is 1.5 to 7.5 times worse. With a
  learned or mean baseline the curve flattens: ε 0.4 to 1 are close, and with batched `dcfr`
  even ε 0.1 is fine.
- **The learned baseline's rate** (0.1 to 0.9) makes no consistent difference.
- **The predictive baseline can fail at small ε:** at ε 0.1 it is worse than no baseline on
  liar's dice (0.082 against 0.039 for `cfr`, 0.62 against 0.013 for batched `dcfr`). I
  haven't found why yet. At ε ≥ 0.4 it is as good as the others.
- **Which estimator:** on Leduc external sampling with a baseline is best. On liar's dice and
  Goofspiel outcome sampling with a baseline beats it by about 2 times.

`experiments/e3.py` runs E3, which changes one rule of a base game at a time: a mistake
action's size, a draw band, the chance the game is revealed and payoff noise on Leduc;
Leduc's ranks and Kuhn's cards; the dice's sides and count. Each of the 32 games ran 7 rules
with full passes (5,000 iterations) and 5 under sampling (`es/predict` and `os/predict`,
20 seeds at 10^8 nodes): `cfr`, `linear`, `plus`, `dcfr` batched 1,000, and E2a's typical
winner `dcfr:2:0.5:1` batched 1,000. `analysis/e3.py` writes `results/e3-tables.md` and
`results/plots/e3-*.png`. E3 took 1 h 46 min on 4 threads, about 7 core-hours.

- **Some knobs make the game degenerate.** Any draw band on Leduc (which zeroes the ±1
  outcomes) and 3-sided liar's dice have pure equilibria: every rule's last iterate reaches
  NashConv 0. Plain MCCFR's average then converges at rate 1/T, and discounted rules faster,
  up to 1/T^3: on draw-band Leduc they end hundreds to a million times ahead, on 3-sided dice
  2 to 700 times. `plus` is the exception under sampling on 3-sided dice: 10 to 30 times
  *behind*.
- **Revealing the game helps the faster rules steadily.** As the chance of a
  perfect-information game rises from 0 to 0.9, `dcfr:2:0.5:1`'s ratio to plain MCCFR falls
  from 0.67 to 0.18 under outcome sampling and from 0.90 to 0.50 under external sampling.
  `linear`, `plus` and batched `dcfr` follow it. Under outcome sampling, plain MCCFR gets
  *worse* the moment any reveal is added (NashConv 0.013 to 0.029 at P 0.1): the revealed
  copies' infosets are rarely sampled, and the rules that forget their early iterates do
  better there.
- **Mistake actions:** with full passes, going from a mistake worth 10 to one worth 100 makes
  `cfr` 3 times worse, `plus` 12 times and `dcfr` 4 times. That bears out the DCFR paper's
  argument against floored regrets, though less sharply than the Phase 4 smoke test. Under outcome
  sampling the faster rules' lead grows with the mistake (`dcfr:2:0.5:1` 0.67 to 0.40). A
  mistake of 1 or 3 is not a mistake in Leduc: it ends the game for less than folding after
  a bet costs, so it gets played and changes the game's value.
- **Bigger decks favour plain MCCFR under sampling.** On Kuhn from 3 to 13 cards `plus` goes
  from 1.1 to 2.4–2.6 times behind and batched `dcfr` from 1.1 to 1.3–1.5. On Leduc from 3 to 6
  ranks `plus` goes from 1.4 to 2.1 under external sampling. `linear` is the exception: under
  outcome sampling on Leduc it improves with the ranks (1.05 to 0.70).
- **Part of Leduc's oddity in E2c is its three ranks.** With full passes on 3 ranks `pcfr+`
  and `pdcfr+` are 9 times behind `dcfr`; on 4 to 6 ranks they draw level with it (within
  2 times). They still don't win by orders of magnitude, as they do on Kuhn of any size
  (`pdcfr+` about 1e-15 at 3 to 13 cards) and on the dice.
- **Payoff noise:** small noise (up to 0.3, against payoffs of 1 to 13) changes little.
  Noise of 3 makes `plus` 1.9 to 2.6 times behind and batched `dcfr` 1.2 to 1.6.
- **Rate:** where the game is not degenerate, the slope of log NashConv against log nodes is
  -0.5 to -0.7 with external sampling and -0.5 to -1.2 with outcome sampling. Outcome
  sampling is still in its early, faster phase at 10^8 nodes on most of these games.

`experiments/e4.py` runs E4, a sweep over a corpus of 276 games of 20 to 100,000 nodes,
written to `results/e4-corpus.csv` with each game's `lab info`: 70 generated poker games
(`signal`), 70 generated simultaneous-move duels (`duel`), 20 matrix games, 12 classic poker
games and variants, 14 liar's dice and 20 Goofspiel variants, and 70 transformed games (a
random base game with one or two random transforms). Each game ran the 7 rules of E3 with
full passes (5,000 iterations) and 12 sampled configurations (5 seeds at 10^8 nodes): `cfr`
with `es` and `os` with and without the predictive baseline, and `linear`, `plus`, `dcfr`
batched 1,000 and `dcfr:2:0.5:1` batched 1,000 with `es/predict` and `os/predict`.
`analysis/e4.py` writes `results/e4-tables.md`, `results/plots/e4-ratios.png` and
`results/e4-targets.csv`, the dataset for predicting performance: per game and configuration,
the median NashConv over seeds at 10^6, 10^7 and 10^8 nodes, divided by the game's payoff
range, and the median log-log slope. E4 took 4 hours on 4 threads, about 16 core-hours; the
full passes took 8 minutes of it.

- **Many generated games are degenerate.** A game counts as degenerate when plain CFR's last
  iterate reaches relative NashConv 10^-12, which happens only with a pure equilibrium: 84 of
  the 276, among them half the duels, 9 of the 14 dice games and 11 of the 20 Goofspiels, but
  none of the classic games and 1 of the 20 matrix games. The tables below report the other
  192 separately where it matters.
- **The predictive rules' last iterates converge.** With full passes, `pcfr+`, `pdcfr+` and
  `dcfr:3:0.5:4/predict` reach relative NashConv 10^-12 at the last iterate in 119 to 128 of
  the 192 mixed games. No rule without prediction does in more than 3 of them.
- **With full passes `pdcfr+` wins** on 194 of the 276 games, and in every family its median
  is 10^-10.7 to 10^-15 (the floor), against 10^-3.6 to 10^-4.4 for `cfr`. Its rival is
  `dcfr:3:0.5:4/predict`, best on 45 games. `pcfr+` is far behind both (10^-7.8 to 10^-10.4).
- **Under sampling one configuration is a fair default.** On the 192 mixed games,
  `dcfr:2:0.5:1 os/predict` batched 1,000 is within 1.5 times of the best of the twelve on
  75% of them, with a median of 1.12 times the best. `linear os/predict` comes next (1.30,
  66%). Plain MCCFR with outcome sampling and no baseline is 4.7 times behind the best in the
  median.
- **Its failures follow the payoffs.** Its three worst cases (6 to 36 times behind the best)
  are liar's dice with a mistake worth 30 or 100, or with a reveal and skewed payoffs; the
  other outcome-sampling configurations fail on the same games, and `cfr os/predict` also on
  a Goofspiel with a mistake worth 100. External sampling wins all of them: a large payoff
  at a rarely sampled leaf is what outcome sampling handles worst.
- **Outcome sampling wins most mixed games:** the best configuration samples outcomes on 64 to
  100% of the games in every family but the classic games (50%).
- **The predictive baseline always helps outcome sampling,** 2 to 3.8 times in every family
  and 14 times on the duels. With external sampling it helps 1.2 to 1.6 times, except on
  the duels (11 times) and the dice (no change).
- **Discounting is worth less on mixed games than the all-games table suggests.** Across all
  the duels every discounting rule is 2 to 6 times ahead of plain MCCFR, but that comes from
  the degenerate ones. On the mixed games, with the same estimator, `dcfr:2:0.5:1` is 0.51 to
  0.95 times plain MCCFR's NashConv under outcome sampling (1.19 on the matrix games) and
  0.83 to 1.14 under external sampling; `linear` is 0.79 to 1.22; `plus` is level or behind in
  every family but the Goofspiels (up to 2.2 times behind).
- **Rate:** on the mixed games the median slope of log NashConv against log nodes from 10^6
  to 10^8 is -0.50 to -0.67 for every configuration.

### Predicting performance

`experiments/features.py` measures every game in E4's corpus. It runs `lab features`; short
sampled runs of three configurations at 10^6 nodes on other seeds than E4's; and `lab probe`'s
variance of the sampled regrets. That took about 15 minutes on 4 threads. `analysis/predict.py`
fits models of E4's NashConv at 10^8 nodes (log10, over the payoff range) for each of the 12
configurations, and writes `results/predict-tables.md` and `results/plots/predict-scatter.png`.
The test that counts holds out a whole family: fit on six, predict the seventh.

- **Accuracy:** with every feature, gradient-boosted trees predict a held-out family's
  NashConv within 3 times on 79% of the mixed games' predictions (median error 1.7 times),
  64% on all games. Without the probe it is 63%, from the tree alone 43%, and a constant per
  configuration manages 20%. Ridge regression trails the trees in every tier (49% with
  every feature).
- **The MCCFR bound's shape** (NashConv ∝ M √A / √traversals, one constant per
  configuration) is barely better than the constant. Its term correlates with the results (ρ
  0.58 to 0.84), but the slope is 0.5 to 0.9, not 1: the bound overstates how much bigger
  games suffer. The residuals fall with every measure of size (ρ about -0.6) and rise with how
  much the equilibrium mixes (ρ +0.4).
- **What the trees use:** chiefly whether plain CFR's last iterate settles (the degenerate
  games), then PDCFR+'s NashConv after 100 full-width iterations, the tree's size and the
  equilibrium's entropy. Spotting a degenerate game takes the probe: plain CFR's last
  iterate after 1,000 iterations gets 99% right. Tree features get 75%, which barely beats
  always guessing "mixed" (70%).
- **Choosing a configuration on mixed games doesn't beat the default,** and can't with this
  data. The models choose best when trained on how configurations differ on a game, not on
  each one's level. With every feature they choose within 1.5 times of the best on 71% of a
  held-out family's mixed games, against 65% for the configuration that does best on the
  other families. Within the same families they tie the default. The noise sets the
  ceiling: choosing with the real results on two of E4's seeds and scoring on the other three
  lands within 1.5 times on 73% of the mixed games, and the default scored the same way on
  74%. Across those games the twelve configurations are mostly within noise of each other
  at 5 seeds.
- **On all games, including the degenerate ones, choosing pays.** Holding out a family,
  the trees with every feature choose within 1.5 times on 67% of games, against 50% for the
  default.
- **Running the three sampled probes for 10^6 nodes and keeping the best** does worse than
  the default: 67% within 1.5 times on mixed games and 47% on all.

### New sampled algorithms (E5)

`experiments/e5.py` tests the modifiers in the rule table's last rows (`/guess`, `/local`,
`/floor`, sampled MMD) and a batch tied to each game's sampling noise (`auto:C`: C times
`probe`'s variance over signal, snapped to 1, 3, 10, …). It compares 54 sampled configurations
with the default, `dcfr:2:0.5:1 os/predict` batched 1,000, game by game on the same seeds. A
run scores the lower NashConv of its average and its last iterate. The stages are set in
advance:

- **Rung 1:** all 54 candidates on a panel of 16 games, 3 seeds at 3×10^7 nodes.
- **Rung 2:** the best 15 and five references, 5 seeds at 10^8 nodes.
- **Confirmation:** the best 5 of rung 2 that beat the default, on 39 held-out mixed games
  from E4's corpus, seeds 11–15 at 10^8 nodes.

One reference, `dcfr:2:0.5:1/predict` (predictive regret matching with no new guess), led
rung 2 but was kept out of confirmation by the plan, so it was run on the held-out games
afterwards. `analysis/e5.py` writes `results/e5-tables.md` and `results/plots/e5-confirm.png`.
E5 took about an hour on 4 threads.

- **Adding `/predict` to the default beats it,** and the new guesses don't beat that. On the
  held-out games `dcfr:2:0.5:1/predict os/predict` batched 1,000 has 0.71 times the default's
  NashConv (geometric mean, 95% interval 0.59–0.85), ahead on 82% of them. The five
  finalists, all `/predict` with a `/guess`, have 0.75 to 0.92 times the default's but 1.06
  to 1.30 times plain `/predict`'s.
- **Plain `/predict` has a weak spot.** It is 1.6 times behind the default on the dice games
  and 4.2 times on its worst game. `/guess:base:0.3` (the baseline's guess, smoothed) gives up
  some of the mean (0.81) to stay level on the dice (0.99), and its worst game is 1.4 times
  behind.
- **The other modifiers don't help.** Per-infoset clocks (`/local`) are level with the global
  clock (0.94–0.95 in rung 1, ahead on about half the games). The noise floor makes `dcfr`
  worse (1.06–1.25); it narrows `plus`'s gap (1.28 to 1.06 with `/floor:3`) without closing
  it. A batch set from the noise does no better than a fixed 1,000 (0.94–1.03).
- **Sampled MMD fails:** 1.75 times behind the default at best, and up to 21 times on
  average with other batches and temperatures.
- **Guesses hurt external sampling** (1.24–1.29 in rung 1, up to 22 times behind on one
  game), and help `pcfr+` (1.14 to 0.91 with `/guess:base`) but not `pdcfr+` (1.22–1.28).
- **The average scores, not the last iterate,** in all but 1% of confirmation runs.
- **The rungs agree only roughly:** the rank correlation of rung 1's means with rung 2's is
  0.68, and plain `/predict` rose from 14th to 1st.

### Prediction across game sizes (E6)

On E5's 55 games, `/predict`'s gain over the default shrank as games grew (rank correlation
+0.72 with the number of infosets). `experiments/e6.py` tests that on a ladder of sizes:
Kuhn with 3 to 13 cards, liar's dice (one die each, wild ones) with 2 to 6 sides, Leduc with
3 to 8 ranks and Goofspiel (random order, bids seen) with 3 and 4 cards: 12 to 34,952
infosets. Each runs the default, `/predict`, `/predict/fit`, `/predict/guess:base:0.3`, and the
default and `/predict` batched 10,000, all `os/predict`, at 5 seeds and 10^8 nodes. The 2- and
3-sided dice and 3-card Goofspiel have pure equilibria and are left out of the means.
`analysis/e6.py` writes `results/e6-tables.md` and `results/plots/e6-ladder.png`. E6 took
about 10 minutes on 4 threads.

- **What breaks `/predict` is noise, not size.** It is 3.4 and 4.5 times behind the default
  on the 6- and 5-sided dice, but level on Leduc up to 1,968 infosets and on 4-card Goofspiel
  (34,952). The 5-sided dice have by far the highest variance-to-signal ratio `lab probe`
  measured in Phase 6 among the ladder's games: about 21,000, against 700 to 1,800 for
  3-rank Leduc, 4-card Goofspiel and the 4-sided dice (the rest weren't probed).
- **`/fit` halves the damage and costs the small games.** It is 2.8 and 1.4 times behind on
  the 5- and 6-sided dice, but gives up most of `/predict`'s gain under 500 infosets (0.93
  against 0.79). The fit measures how one iteration's regrets predict the next, while within
  a batch the guess is mostly the regrets the iteration has added so far, so it shrinks the
  guess where it helps too.
- **`/guess:base:0.3` is the safe choice:** 0.86 times the default over the mixed games (0.78
  under 500 infosets, 0.93 above), and at worst 1.12 times. The baseline's guess has no
  sampled value in it, so the noise can't blow it up. In E5's confirmation it was 0.81 times
  the default with a worst case of 1.4, against `/predict`'s 0.71 and 4.2.
- **A batch of 10,000** helps `/predict` on Leduc (0.66–0.83) but not on the noisy dice (2.3
  and 2.6). The default batched 10,000 is 0.93 times the default, at worst 1.16.

### Shrinking the guess by its noise (E7)

`/shrink:K` aims at what E6 found: it scales each infoset's guess by signal² / (signal² +
K·noise²), from the running mean and variance of its actions' regrets per iteration visited.
`experiments/e7.py` sets the test in advance. It selects K from 0.3, 1 and 3 by the lowest
geometric-mean ratio to the default over 27 games with mixed equilibria (E6's ladder and E5's
panel, seeds 1–5), then runs that K on E5's 39 held-out games (seeds 11–15) against E5's runs of
the default, `/predict` and `/guess:base:0.3`. Two held-out games are also on E6's ladder
(4-card Goofspiel and the 5-sided dice), so the results are also given without them.
`analysis/e7.py` writes `results/e7-tables.md`. E7 took about 15 minutes on 4 threads.

- **`/shrink` fixes the blow-ups but not the trade-off.** `/shrink:1` was chosen (0.95 times the
  default in selection, at worst 1.61; `/shrink:3` tied on the mean). On the held-out games it
  has 0.80 times the default's NashConv (95% interval 0.69–0.92), at worst 1.64. That is
  1.14 times plain `/predict` (0.98–1.32) and level with `/guess:base:0.3` (1.00, 0.82–1.18),
  which was also better in selection (0.84, at worst 1.21).
- **The two keep different gains.** `/shrink` keeps `/predict`'s gain on the matrix games
  (0.34 against 0.33) and loses most of it on the classic poker games, the duels and the
  generated poker games (0.89–0.95 against 0.51–0.76). `/guess:base:0.3` keeps more of those
  (0.65–0.80) and gives up part of the matrix games' (0.70). A small game's guess is noisy from
  one iteration to the next and still worth adding, so the measured noise shrinks it where it
  helps.
- **So the robust sampled choice is still `/guess:base:0.3`,** and the fastest on average is
  still plain `/predict`. (Among rules with independent draws. The recommendation has
  changed since: see "The lab".)

### Choosing the guess from the probe (E8)

`analysis/e8.py` tests a rule that needs no new solver: probe the game with `lab probe`
(outcome sampling, after 10,000 traversals of plain CFR, as in Phase 6), then run
`dcfr:2:0.5:1/predict` if the variance-to-signal ratio is below a threshold and
`/predict/guess:base:0.3` otherwise. The threshold is chosen on E7's selection games (seeds
1–5) and tested on E5's held-out games (seeds 11–15) without the two also on E6's ladder. The
only new runs are the ladder's probes (`results/e8-probe.csv`, under a second on 4 threads).
It writes `results/e8-tables.md`.

- **The noise predicts which guess wins.** The rank correlation of the probe's ratio with
  `/predict`'s ratio to `/guess:base:0.3` is +0.59 on the selection games and +0.59 on the
  held-out ones. `/predict` loses by 3 to 4 times only on the two games above 20,000 (the 5-
  and 6-sided dice); between 100 and 4,000 the baseline's guess is usually ahead by 1.0 to
  1.8 times.
- **The rule gets most of what hindsight would.** Its threshold came out at 65. On the 37
  held-out games it has 0.66 times the default's NashConv (95% interval 0.56–0.76), at worst
  1.26. Always `/predict` has 0.67 (worst 1.50), always `/guess:base:0.3` 0.81 (worst 1.40),
  and picking the better of the two for each game afterwards 0.62 (worst 1.26). On the
  selection games, which hold the noisy dice, the rule has 0.77 against `/predict`'s 0.90.
- **The threshold hardly matters:** anything from 30 to 300 gives 0.66 on the held-out games
  with a worst case of 1.26. Higher thresholds lose the worst case first (1.41 at 1,000, 1.50
  from 10,000).

### Stabilised predictive RM+ and greedy weights (E9)

With full passes `pdcfr+` stops short of the floating-point floor on 69 of E4's 192 games
with mixed equilibria, some with only 4 to 6 infosets. On some of them its last iterate
plateaus, the instability Farina et al. (2023) describe for predictive RM+. `experiments/e9.py`
runs their two fixes, adapted per infoset (`/chop:K`, `/restart:K`, K 0.01 and 0.1, on `pdcfr+`
and `pcfr+`), and greedy weights (`cfr/sim/greedy`, floors 1 and 0.5, against `cfr/sim`), on all
192 games at 5,000 iterations, E4's budget. E4's predictive rules are rerun as references,
bit-identical to E4's runs. Each modifier's K is chosen on a seeded half of the games and
reported on the other. `analysis/e9.py` writes `results/e9-tables.md`. E9 took about 15
minutes on 4 threads.

- **The fixes don't help.** On the reporting half, where neither run reaches the floor, the
  chosen variants have 0.96 to 1.73 times their base rule's NashConv, and each reaches the
  floor on the same number of games as its base, give or take one. Single games move a long
  way either way (a variant reaching the floor where its base stopped at 1e-6, or the
  reverse), but those moves split evenly: ahead on 5–10% of the games, behind on 3–10%.
  The run's outcome is that sensitive to small changes in the arithmetic.
- **A five-game screen agreed:** on the duels where `pdcfr+`'s last iterate plateaus, every
  variant plateaus at the same level, so those stalls aren't the near-zero instability the
  fixes are for. The one gain was `/restart:0.01` on Leduc (6.9e-5 against 1.4e-4), which
  doesn't generalise.
- **`pdcfr+` stays the full-pass rule to use:** it is at the floor on 118 of the 192 games,
  `pcfr+` also on 118 and `dcfr:3:0.5:4/predict` on 111, and where neither is at the floor
  those two are 4.2 and 3.2 times behind it.
- **Greedy weights help simultaneous CFR, but simultaneous updates cost more than that.**
  `cfr/sim/greedy:0.5` has 0.80 times `cfr/sim`'s NashConv on the reporting half (ahead on
  69% of games). But `cfr/sim` is about 6 times behind alternating `cfr` (median log10
  NashConv -2.0 against -2.8), and every regret-matching rule without prediction is many
  orders of magnitude behind `pdcfr+`. Weighting each player separately, so alternation can
  stay, does not converge (0.146 on Kuhn after 2,000 iterations): the guarantee needs one
  weight for both players.

### Why PDCFR+ stalls: the equilibrium's sharpness

`analysis/equilibria.py` solves a small game exactly: it builds the sequence form from
`lab export`'s tree and solves the LP with scipy's HiGHS. For each player it also finds the
range each sequence's probability spans over all equilibrium strategies, and the actions no
equilibrium plays that tie the best one. `analysis/sharpness.py` uses it to measure each
game's sharpness: how fast a strategy's guaranteed value falls, over the payoff range, as it
leaves the equilibrium set. It takes this from how the ranges of near-optimal strategies grow
between 10^-6 and 10^-5 of the payoff range below the value, which leaves out the size of the
equilibrium set itself. It covers the 136 of E4's mixed games with at most 400 sequences a
player (a few minutes on 4 processes) and writes `results/sharpness.csv` and
`results/sharpness.md`.

- **The stalls are long slow phases, not a floor.** Run to 300,000 iterations, `pdcfr+` on
  `duel:seed=11` crawls from about 1,000 to 10,000 iterations (the last iterate from 2e-4
  only to 3e-5), then speeds up and reaches the floating-point floor. On `duel:seed=24` and `duel:seed=64` it is still
  crawling (average 2e-10, last iterate 1e-8 to 3e-8).
- **They aren't the usual suspects.** The stuck duels have unique equilibria, and no action
  outside the equilibrium ties the best: neither a set of equilibria nor a failure of
  strict complementarity explains them.
- **Sharpness does.** Its rank correlation with `pdcfr+`'s log NashConv after 5,000
  iterations is -0.67 for the average and -0.62 for the last iterate (size: +0.32 and
  +0.42). By quarters of sharpness, the last iterate reaches the floor on 97% of the
  sharpest games, then 91%, 74%, and 24% of the flattest. The three duels measure 7.6e-4
  (converges after its plateau), 6.9e-5 and 1.3e-5 (still crawling); Kuhn and a fast matrix
  game about 1e-2; Leduc 2.7e-5.
- **It governs the linear-rate methods only.** Holding the number of infosets fixed (partial
  rank correlation), sharpness still correlates -0.52 to -0.63 with `pdcfr+`, `pcfr+` and
  `dcfr:3:0.5:4/predict`, but +0.14 to +0.40 with `cfr` and `cfr/sim`, whose rate is
  sublinear anyway. That is what the theory of linear last-iterate rates in saddle-point
  problems predicts: the rate's constant depends on a sharpness-like property of the
  problem, which a flat equilibrium makes tiny.
- **So no update rule tried up to E9 fixes it** (E10, below, restarts the run instead). In a flat game a strategy
  far from the equilibrium already guarantees nearly the value, so a stalled run is still
  close in NashConv: the flattest quarter's median is 10^-6.1 of the payoff range for the
  average after 5,000 iterations.

### Restarts and extrapolation for flat equilibria (E10)

Three follow-ups to the diagnosis above: a stand-in for sharpness that needs no LP, the
step-size explanation, and rules that restart the run from a better point.

**A stand-in for sharpness.** `lab trace` reports, at each checkpoint of a full-pass run, the
NashConv and the largest gap between a sequence's probability there and in the strategy the
run ends with. NashConv is at least the sharpness times the distance to the equilibria, so
the smallest ratio along the way bounds the sharpness from above (as far as the run's end
stands in for an equilibrium). `analysis/trace_sharpness.py` takes it from 1,000 iterations
of `pdcfr+` on all 192 mixed games (22 seconds) and writes `results/trace-sharpness.md`:

- **It ranks games as the LP does:** rank correlation +0.82 with the LP's sharpness on the
  136 games that have one. Which checkpoints to use was picked by that correlation among a
  dozen close variants (0.67 to 0.82).
- **It is not the best predictor of a longer run.** For `pdcfr+`'s score after 5,000
  iterations, the short run's own NashConv at 1,000 does better than either measure of
  sharpness: rank correlation +0.82 on the 136 games, against -0.63 for the LP's sharpness
  and -0.42 for the stand-in, and +0.91 against -0.52 on the 56 games too big for the LP.
  Among the 87 games not finished at 1,000 it explains 49% of the rank variance; the
  stand-in adds 1 point to that. Sharpness explains the stalls, but to flag a slow game a
  short run's NashConv is enough.

**Not the step size.** `analysis/prototype.py` is a sequence-form prototype of predictive CFR
for small games, with the exact equilibrium from the LP to measure distance against. Its
`pcfr+` matches `lab run`'s. On the stuck duels the regrets' sum at an infoset stays at 1.3
to 1.8 times the largest regret vector an iteration added, all run long: the effective step
does not shrink. Forcing a longer step (a cap on the regrets' sum, a constant discount, or
optimistic gradient ascent with step 2 in those units) makes the iterates cycle at 10^-2 to
10^-4 without converging. Rescaling an infoset's payoffs changes nothing in regret matching,
so diagonal preconditioning has nothing to act on.

**Restarts.** Restarted first-order LP solvers get a better dependence on sharpness by
restarting from the running average when its gap has fallen enough. `/restart-avg` does that
with CFR's average and the exact NashConv, and `/extrapolate` adds an extrapolated point as a
second candidate: once the support is found the iterates follow a linear recurrence, which a
few snapshots can solve for its fixed point. In the prototype, on five small stuck games,
extrapolated restarts reached rounding error within 1,000 iterations on two duels where
`pdcfr+` was at 10^-4 to 10^-5; restarts from the average alone helped less, and later.
Restarting with each infoset's regret sum kept, not reset to a fixed level, mattered:
a fixed level cost several orders of magnitude on one game early on. Extrapolating the
regrets themselves did no better than extrapolating the plans.

`experiments/e10.py` runs the rules on all 192 mixed games with full passes and a budget of
5,000 iterations, a restart rule's checks included (19 minutes on 4 threads for both rounds). A run scores
the lower NashConv of its answer (its average, or its last restart point if better) and its
last iterate. The rule is chosen on E9's half A of the games and reported on half B
(`results/e10-tables.md`). The first round held seven `pcfr+` variants, set in advance; the
second, set after the first round's results on both halves were seen, added checks further
apart and `/observe`. `pcfr+` and `pdcfr+` rerun bit-identically to E9 (6,144 of 6,144
checkpoints).

| On half B, against `pdcfr+` | Games | NashConv ratio, geo. mean | Median | Ahead | Behind | Worst | At the floor: `pdcfr+`, rule |
|---|---|---|---|---|---|---|---|
| Round 1: `pcfr+/restart-avg:0.5/extrapolate:20:10`, 5,000 | 96 | 0.10 | 1 | 25% | 23% | 4.9e8 | 55, 62 |
| ... where `pdcfr+` stops short of the floor | 38 | 0.0019 | 0.55 | 55% | 42% | 407 | 0, 11 |
| ... at 1,000 iterations | 96 | 0.39 | 1 | 23% | 48% | 5.1e4 | 42, 32 |
| Both rounds: `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10`, 5,000 | 96 | 0.074 | 1 | 29% | 11% | 221 | 55, 70 |
| ... where `pdcfr+` stops short of the floor | 38 | 0.0014 | 0.11 | 66% | 29% | 221 | 0, 12 |
| ... without the two games developed on | 94 | 0.11 | 1 | 28% | 12% | 221 | 55, 68 |
| ... larger than 400 sequences a player | 29 | 0.13 | 1 | 31% | 21% | 11 | 12, 15 |
| ... at 1,000 iterations | 96 | 0.053 | 1 | 33% | 28% | 56 | 42, 44 |

- **Extrapolated restarts take more games to the floor and lose on fewer.** The rule chosen
  over both rounds has a fourteenth of `pdcfr+`'s NashConv on the reporting half as a
  geometric mean, reaches the floor on 70 of 96 games against 55, and is behind on 11%. The
  median is 1 because most games are at the floor either way. Its second-round choice was
  made with the first round's half-B results known, so its numbers are less clean than the
  first round's.
- **The extrapolation does most of it.** `pcfr+/restart-avg:0.5` alone has 0.50 times
  `pdcfr+`'s NashConv on half B and the same count at the floor as `pcfr+` (58).
- **The restart matters, not only the answer.** With `/observe` the run is untouched and
  the candidates are only kept as answers: mean log10 NashConv -11.8 on half B, against
  -11.6 for `pdcfr+` and -12.7 for the restarting rule.
- **Checks cost early.** With checks a factor 1.2 apart the first-round rule is behind
  `pdcfr+` on 48% of games at 1,000 iterations, and 1.9 times its NashConv on the larger
  games. A factor of 1.5 and `pdcfr+` as the base bring that to 28% behind.
- **A restart can throw a run off.** On `signal:seed=53` plain `pcfr+`'s last iterate drops
  from 10^-3 to 10^-12 between 1,800 and 3,200 iterations; the first-round rule restarts
  before that and is still at 10^-6 at 5,000. The chosen rule's worst loss is 221 times
  (`signal:seed=43`: 10^-4.6 against 10^-7.0).
- **Flat games improve but aren't solved.** By quarter of the LP's sharpness (136 games),
  from flattest to sharpest, the chosen rule reaches the floor on 32%, 82%, 97% and 100%
  against `pdcfr+`'s 21%, 68%, 88% and 94%; the flattest quarter's median NashConv goes
  from 10^-5.6 to 10^-7.5.

### Guards, longer budgets and bigger games (E11)

`experiments/e11.py` follows E10 up in three parts, and `analysis/e11.py` writes
`results/e11-tables.md`. The long runs took 34 minutes on 4 threads and the big games about 18.
`pcfr+`, `pdcfr+` and both restart rules rerun bit-identically to E10's and the guard runs'
checkpoints (4,968 of 4,968).

**Guards against bad restarts.** Two were tried on E10's rule,
`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10`, on the 192 mixed games at 5,000 iterations.
`/rollback:R` goes back to the regrets from before a restart if the run then goes R times
the last stretch between restarts without another. `/sparse` gives a candidate no weight on
an action the current iterate has dropped. The guard with the lowest mean log NashConv on
half A was to be reported on half B.

- **Neither removes the bad restarts.** `/sparse` was chosen (-12.84 against the unguarded
  rule's -12.80 on half A). On half B it has 0.89 times the unguarded rule's NashConv, ahead
  on 15% of games and behind on 16%; its worst loss to `pdcfr+` is 190 times against 221, and
  on half A both still lose one game by ten orders of magnitude.
- **Rolling back is worse than not.** `/rollback:2` and `/rollback:4` have 1.6 and 1.3 times
  the unguarded rule's NashConv on half B, because they also undo restarts that were about
  to pay off (`signal:seed=1` loses five orders of magnitude).
- **A bad restart can't be told from a good one when it happens.** On `signal:seed=4`, where
  the rule loses most, the restarts' log looks like a winning game's until plain `pdcfr+`
  drops from 6e-3 to 3e-8 between 1,800 and 3,200 iterations: a long stretch, then two
  restarts that each halve the NashConv. What the restart cost was a fast phase that had
  not started yet.
- **Splitting the budget doesn't help either.** Running `pdcfr+` for 1,778 iterations and the
  restart rule for 3,162, and taking the better, has 0.38 times `pdcfr+`'s NashConv at 5,000
  on half B against the restart rule's 0.074, and loses a game by ten orders where the
  restart rule's worst is 221 times.

**50,000 iterations**, on the 69 games where `pdcfr+` stops short of the floor at 5,000:

| At the floor, of 69 | 5,000 | 10,000 | 17,783 | 31,623 | 50,000 |
|---|---|---|---|---|---|
| `pdcfr+` | 0 | 11 | 14 | 17 | 22 |
| `pcfr+` | 3 | 11 | 12 | 15 | 20 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` | 19 | 28 | 32 | 32 | 37 |
| ... with `/sparse` | 18 | 28 | 32 | 36 | 34 |

- **The gain lasts.** At 50,000 the restart rule has 0.0047 times `pdcfr+`'s NashConv over
  the 69 games (0.0087 on half B's 38), is ahead on 58% and behind on 12%; its mean log10
  NashConv is -12.8 against -10.5. At 5,000 iterations it is about where `pdcfr+` is after
  four to eight times as many (mean log10 -9.0, which `pdcfr+` passes between 17,783 and
  31,623; 19 games at the floor, which it passes between 31,623 and 50,000).
- **Most early losses heal, and one new one appears.** The three games where the rule was 10
  times or more behind at 5,000 are all at the floor by 50,000. But on
  `signal:seed=280+mistake:30:0.5:335+noise:0.03:555` it is at 10^-6.1 where `pdcfr+` has
  reached the floor. With `/sparse` that game is fine and the one large loss is
  `liars-dice:sides=5:dice=1-1:wild=1` (10^-7.0 against the floor). Each variant is 10 times
  or more behind on 1 or 2 of the 69 games and 10 times or more ahead on 26 or 27.
- **Even with restarts, 32 of the 69 are not at the floor after 50,000 iterations.**

**Bigger games**, six of 0.3 to 8.4 million nodes at 2,000 iterations (the corpus's largest
has 92,620): Leduc with 10 and 13 ranks, liar's dice with 7 and 8 sides and with two dice
against one, and 6-card Goofspiel.

- **Restarts don't help while the run is still far from an equilibrium.** Every rule is at
  10^-5 to 10^-3 on five of the six. The unguarded rule is behind `pdcfr+` on all six, 1.8
  times as a geometric mean: its checks use up iterations, and its restarts are onto
  averages that still play dropped actions.
- **`/sparse` removes that cost.** It has 0.85 times `pdcfr+`'s NashConv on the five games
  other than Goofspiel (from 0.54 to 1.16), and on 6-card Goofspiel 2.8e-8 against 5.3e-6.
  That makes it the version to use by default, which `FullWidth`'s `Restarts::default()` does.

### The open questions after E11 (E12)

`experiments/e12.py` takes up E11's four open questions, `analysis/e12_resist.py`,
`analysis/e12_cycle.py` and `analysis/e12_trend.py` hold the diagnosis of the games restarts
don't solve, and `analysis/e12.py` writes `results/e12-tables.md`. New in the lab for it:
`lab run --events FILE` logs every restart check (when, the NashConv at the last restart,
each candidate's and the iterate's, how far the candidate is from the iterate, and how far
the extrapolation reaches), the modifiers `/cap`, `/trigger`, `/rescale` and `/mass`, a
scaled prediction with full passes (`/guess:cur:1:SCALE`) and restarts under sampling (in
the table above). Logging
changes nothing: the E10 and E11 runs it repeated came out bit-identical (176 of 176
checkpoints), as did 192 of 192 after the trigger code went in. Here R is
`pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10` and R/sparse that with `/sparse`.

**Big games, longer.** E11's six games of 0.3 to 8.4 million nodes, run 2.5 to 25 times
longer than its 2,000 iterations, one run per thread (5 hours of runs). log10 NashConv
at the end of each game's budget. The last three columns came after Q4's fix (below, 5
more hours): R/sparse with a quarter and with half of the prediction, and `pdcfr+` with
half.

| Game | Iterations | `pdcfr+` | R | R/sparse | Quarter | Half | `pdcfr+`, half |
|---|---|---|---|---|---|---|---|
| 6-card Goofspiel | 5,000 | -9.95 | -5.89 | -14.90 | -5.76 | -5.48 | -7.05 |
| Liar's dice, 8 sides | 10,000 | -5.16 | -5.88 | -4.97 | -6.98 | -11.07 | -6.09 |
| Leduc, 13 ranks | 20,000 | -5.77 | -6.00 | -5.97 | -6.03 | -6.10 | -5.96 |
| Liar's dice, 7 sides | 20,000 | -6.03 | -15.00 | -14.46 | -7.39 | -6.93 | -6.45 |
| Leduc, 10 ranks | 50,000 | -6.05 | -5.82 | -6.04 | -8.62 | -7.39 | -7.26 |
| Liar's dice, two dice against one | 50,000 | -15.00 | -15.00 | -15.00 | -15.00 | -8.45 | -15.00 |

- **Later on, restarts pay off on some big games.** On 7-sided liar's dice both restart rules
  are at the floor or nearly by 20,000 iterations, where `pdcfr+` is at 10^-6; on 6-card
  Goofspiel R/sparse is at 10^-14.9 by 5,000 against 10^-10. On Leduc with 10 and 13 ranks
  the three end within a factor of 2 of each other, and on 8-sided dice R is 5 times ahead
  of `pdcfr+` and R/sparse 1.5 times behind: all still at 10^-5 to 10^-6, where restarts
  didn't help at 2,000 either.
- **A restart can freeze a run.** On liar's dice with two dice against one, an extrapolated
  restart at 9,073 iterations lands on a point at 1.0e-7 that reaches far beyond its
  snapshots (the extrapolation's weights sum to 10^5 in absolute value). Then the average,
  the extrapolation and the iterate all stay at 1.01e-7 for 27,000 iterations, while
  `pdcfr+` goes from 3e-9 to 1e-12. The restart kept each infoset's regret total, built up
  while the run's NashConv was four times higher, and the regrets added after it look too
  small to move the strategy: with the total scaled down (next) the run moves again. All
  three rules reach the floor by 50,000.
- **Scaling the regrets down at a restart does not fix that.** `/rescale` multiplies each
  infoset's regret total by the candidate's NashConv over the iterate's, so that the next
  regrets move the strategy as much as before. The frozen game moves again but is at 2.4e-8
  at 20,000, against `pdcfr+`'s 1.2e-12: with the smaller total the iterate wanders away
  from each point it restarts from (from 4.4e-7 to 8.6e-5). On the 192 mixed games at
  5,000 iterations it has 16 and 75 times R/sparse's NashConv on halves A and B. It is
  for full passes only: under sampling the iterate's NashConv is mostly noise, and scaling
  by it made Leduc three times worse.

**Restarts without exact checks.** Full passes, the 192 mixed games at 5,000 iterations, on
E9's half B. `/trigger:bound` restarts when the regret bound on the average since the last restart has
halved, `/trigger:double` on a doubling schedule; neither evaluates anything, and neither
can use an extrapolation, which only an exact check can vouch for.

| On half B, against `pdcfr+` | NashConv ratio, geo. mean | Ahead | Behind | Worst | At the floor, of 96 |
|---|---|---|---|---|---|
| R/sparse (exact checks, extrapolation) | 0.066 | 26% | 14% | 190 | 67 |
| `pdcfr+/restart-avg:0.5:1.5/sparse` (exact checks) | 0.33 | 22% | 21% | 182 | 61 |
| ... `/trigger:bound` | 0.53 | 28% | 20% | 1.2e10 | 57 |
| ... `/trigger:double` | 0.85 | 22% | 23% | 7.7e5 | 55 |
| `pdcfr+/restart-avg:0.5:1.5/trigger:bound` (without `/sparse`) | 1.37 | 22% | 29% | 1.2e7 | 52 |
| `pdcfr+` | 1 | | | | 55 |

- **The regret bound keeps part of the gain for nothing.** Without evaluations it gets
  about half of what exact checks get without extrapolation (0.53 against 0.33), and two
  more games to the floor than `pdcfr+`.
- **But it loses big more often.** Over all 192 games the bound trigger and the doubling
  schedule are each 10 times or more behind `pdcfr+` on 9 games, against 3 for exact checks
  (and 24 and 14 games 10 times or more ahead, against 27). The worst losses are the games
  where every restart rule loses, such as `signal:seed=4` (by ten orders of magnitude), where
  a restart cuts off a fast phase that hasn't started yet.
- **Most of the restart rule's gain is the extrapolation,** and that needs exact checks.

**Restarts under sampling.** `dcfr:2:0.5:1/predict` with outcome sampling, the predictive
baseline and batch 1,000 (E5's recommendation), on E5's 16-game panel, seeds 1 to 5, 10^8
nodes. An exact check costs two passes over the tree, in the nodes budget.

| Against the same rule without restarts | NashConv ratio, geo. mean | 95% interval (over games) | Wilcoxon p | Games ahead | Restarts a run, median |
|---|---|---|---|---|---|
| `/restart-avg:0.5:1.5` (exact checks) | 0.81 | 0.65 to 0.96 | 0.04 | 11 of 16 | 6 (from 84 checks) |
| `/restart-avg:0.5:1.5/trigger:double` | 0.92 | 0.80 to 1.03 | 0.12 | 12 of 16 | 9 |

- **Sampled restarts work, modestly.** With exact checks they have 0.81 times the NashConv
  (worst 2.8 times behind, best 8 times ahead); the doubling schedule is within noise. Each
  check evaluates the whole tree, so this needs a game small enough for that, where full
  passes are faster still: it shows the restarts carry over to sampling more than it offers
  a sampled default. Rerunning the panel with every check logged repeated the runs exactly
  (296 of 296 checkpoints).

**Telling a bad restart beforehand.** Two sweeps on the 192 mixed games at 5,000 iterations.
The first runs `pdcfr+` and R/sparse five times per game, as they are and with the regrets
scaled by 1 - k 10^-12 (k = 1 to 4) after the first iteration (`/initial:F`), to see how
much of a result is chance. The second runs R/sparse with `/cap:K` for every K up to the
most restarts a game had (36), so that each restart's own effect is the change it makes
when it is the last (capped at K against K - 1).

- **Runs aren't chaotic.** The spread of log10 NashConv over the five runs is 0 on the
  median game, above 0.1 on 10% of games for `pdcfr+` and 12% for R/sparse, and above 1
  on 1% for each. R/sparse's three big losses (`liars-dice:sides=5:dice=1-1:wild=1`,
  `signal:seed=4`, `signal:seed=43`, each 10 times or more behind `pdcfr+`) hold in all 25
  pairings of the perturbed runs: they are systematic, not bad luck.
- **Most restarts barely matter on their own, and most harm heals.** Of 2,542 restarts on
  191 games, 78% change the result by less than 1.26 times, 15% help (3% by 10 times or
  more) and 6% hurt. 28 make it 10 times worse or more, on 12 games, and 9 of those games
  still end at the floor without a cap: later restarts undo the harm. The lasting damage
  is on the three games above, from early restarts: the first costs 7.5 orders of
  magnitude on the 5-sided dice and 1.9 on `signal:seed=43`, and on `signal:seed=4` the
  second and eighth cost 4.6 and 4.2.
- **Nothing a check sees tells a harmful restart apart.** The features: the candidate's
  NashConv over the anchor, over the iterate's and over the payoff range, whether it is
  extrapolated and how far the extrapolation reaches, the iterations since the last
  restart, the iteration, the restarts so far, the candidate's distance from the iterate,
  the probability it moves onto and off actions, and how many actions the iterate's support
  changed since the last check. The best features on half A (AUC 0.74 to 0.76) are at
  0.45 to 0.49 on half B, and a depth-2 tree fit on half A scores 0.48 on half B.
- **Early restarts are a little riskier.** The first (median iteration 6) is harmful 2.1%
  of the time against about 1% later, and the second is slightly harmful on average. Not
  restarting in the first few dozen iterations might save two of the three losses, but
  would also give up the first restart's average gain; untested.

**The games restarts don't solve.** Of E11's 69 stalled games, R/sparse brings 54 to 1e-13 of
the payoff range by 50,000 iterations, R 53 and `pdcfr+` 31. The 14 that neither restart
rule solves are "hard" here. `analysis/e12_resist.py` and `analysis/e12_cycle.py` diagnose
them on the sequence-form prototype (`analysis/prototype.py`), which knows the exact
equilibrium from the LP.

- **What sets them apart is near-ties more than flatness.** At the LP's equilibrium, the
  closest unplayed action falls short of the best (in counterfactual value, with a best
  response below it, over the range) by a median 8.2e-7 on the hard games and at most
  5.3e-6, against a median 2.1e-5 on the solved ones. Every game with a larger margin is
  solved, but 12 of the 39 solved games have margins as small. The sharpness measures split
  them worse: of the solved games, 20 of 44 (sharpness at the points PDCFR+ visits), 22 of
  32 (E9's) and 21 of 55 (E10's stand-in) are at or below the hard games' largest value.
- **They converge in the end, by a plateau and a collapse.** Run to a million iterations
  (2.5 hours on two threads), R/sparse brings 9 of the 14 to the floor and `pdcfr+` 7.
  Every run is at 0.8 to 7 times 10^-7 at 50,000 iterations and creeps down from there; on
  13 of the 16 that converge, NashConv then falls from above 1e-9 to below 1e-13 between
  two checkpoints a factor 1.78 apart, and on all within three. Where both rules converge (7 games),
  restarts get there in 0.18 to 1 times `pdcfr+`'s iterations, median 1, because they
  rarely fire on a plateau: on `duel:seed=53` R/sparse doesn't restart between iteration
  288 and 700,201.
- **Nothing measured says how long the plateau lasts.** Over the 14, Kendall's tau of the
  iteration either rule converges at (not yet counting as last) with the margin, the
  sharpness measures and the size is within 0.24 of zero (p at least 0.26).
- **The plateau ends when the support settles.** On the five games traced to the end
  (`settle`), the last iterate's NashConv starts its fall at the checkpoint where the set
  of actions it plays (at infosets its final iterate reaches) stops changing, or at the
  next one, and passes 1e-13 of the range within four more (a factor of at most 1.8 in
  iterations). Until then it plays a sequence or two that its final iterate doesn't, or
  misses some.
  - *Correction (2026-12-21; topic 01's follow-up 4, `results/f01-audit.md`):* rerun in the
    lab's discount order, the fall starts at that checkpoint or the next one in 4 of 5 runs
    (on `leduc+skew:2:883+drop:0.25:838` it comes two checkpoints later). On the cycling games
    the checkpoint is also aliased by the cycle: the plateau checkpoints that already play the
    final set are mostly of one parity, so which one counts as settled depends partly on where
    the grid lands. The collapse iterations themselves agree within one checkpoint.
- **On most of them the plateau is a cycle, on the rest a drift.** After 20,000 iterations
  (`analysis/e12_cycle.py check`), on 10 of the 14 the last iterate cycles with period two:
  its realisation plans move 0.08 to 1 (L1) in one iteration and come back to within 3e-6
  to 0.07 in two, and the midpoint of two successive iterates has 3 to 1,550 times less
  NashConv than the better of them. On the three duels and `leduc:bets=2-2` it drifts
  instead, the same way every iteration while NashConv barely changes: on `duel:seed=53`
  it stays at 8.9e-8 from iteration 1,000 to 100,000 while the distance to the end point
  falls from 2.06 to 1.51. In E11's lab runs, `pdcfr+`'s last iterate is 100 times or more
  worse than its average at 10,000 iterations on 9 of the 14 hard games, against 6 of the
  38 solved games not yet at the floor.
  - *Correction (2026-12-21; topic 01's follow-up 4, `results/f01-audit.md`):* read "10 of
    the 14" as 9 or 10. `signal:seed=30` was in a period-2 cycle at 20,000 in the recorded run
    only. Rerun in the lab's discount order its plans move 0.033 in one iteration and 0.030 in
    two, and in a rounding copy (payoffs x (1 + 1e-10)) 0.034 and 0.045: a drift by this test.
    It seems to switch between cycling and drifting. The other 13 kinds hold in both reruns.
- **What the cycle is.** On `leduc+skew:2:883+drop:0.25:838` at 30,000 iterations, at one
  infoset of player 2, the equilibrium plays an action 0.31% of the time. After an
  iteration that doesn't play it, the action's regret is 0.0074, about what 0.31% takes
  against the other action's 2.37, but the prediction adds that iteration's 0.0074 again,
  so the iterate plays it 0.62%. At that share the action's regret for the iteration is
  -0.0081, the floor clips its total to 0, and the next iteration doesn't play it at all:
  one iteration's swing is as large as the whole regret the action needs.
- **A restart doesn't break the cycle.** Restarting at 20,000 iterations from the average
  or from the midpoint of the last two iterates puts the iterate at 5e-6 to 3e-7 of the
  range, 50 to 800 times better, and within 1 to 10 iterations it is back on the cycle
  (`restart`). The equilibrium isn't stable under PDCFR+'s step there, so a rule that
  restarts from the average can only land next to it again and again.
- **Neither the prediction nor the floor alone.** In the prototype to 100,000 iterations
  (`predict`), without the prediction the last iterate stays 750 to 6,200 times above the
  average on the four cycling games tried, and `leduc+skew:2:883+drop:0.25:838` no longer
  converges; with the mean of the last two iterations' regrets as the prediction, which
  cancels a cycle of period two, nothing changes (610 to 1,770 times). Without the
  prediction the plateau is a drift rather than a cycle: at 20,000 iterations on the three
  games checked (`MODE=none ... check`), the plans move 1.6 to 2.1 times as far in two
  iterations as in one, and the midpoint is no better than the iterate. In the lab,
  without the floor and with negative regrets kept (β none), the last iterate tracks the
  average, but both converge far more slowly: 10^-3.8 to 10^-4.8 at 100,000 iterations on
  7 of the 14, against about 10^-7 with the floor. With negative regrets discounted
  instead (β 0 or 0.5), it behaves as with the floor.
- **A model of one infoset says when it cycles.** If the action's regret for an iteration
  falls by k for each unit of share it plays, and the infoset's regrets sum to S, the share
  follows a linear recurrence that diverges, in a cycle of period two until the floor
  stops it, when g = k/S is above 2/(1 + 2θ), θ being the prediction's scale: 2/3 as
  published, 1 with half the prediction, 2 without (`analysis/e12_cycle.py model`). At the
  infoset above g is 1.05, and the model's cycle is the one observed, 0.62% and 0. A
  restart that keeps each infoset's regret sum keeps g; a larger S, which makes each
  iteration's regrets move the strategy less, or a smaller θ should end the cycle. As the
  model says for g just above 1, with half the prediction the three games checked still
  cycle at 20,000 iterations (`MODE=theta:0.5 ... check`), with half the swing on the two
  Leduc games and a midpoint only 5 times better than the iterate on `leduc:cap=1`
  (against 224 with the full prediction).
- **Smaller steps break it.**
  - In the prototype, a restart from the midpoint at 20,000 iterations with each infoset's
    regret sum tripled reaches 2.8e-14 three thousand iterations later on
    `leduc+skew:2:883+drop:0.25:838`, against 62,555 iterations without; ten times is
    slower and a hundred times worse. On `leduc:cap=1` it keeps the iterate 5 to 30 times
    below the cycle, without ending it in 3,000 iterations.
  - In the prototype, half the prediction brings `leduc+skew:2:883+drop:0.25:838` to the
    floor at 42,170 iterations against 74,989, and `leduc:cap=1`'s last iterate to 6.9e-7
    at 100,000 against 8.8e-5; on `signal:seed=30` and 34 it changes nothing.
  - In the lab, `/mass:K` multiplies each infoset's regret sum by K at a restart. At every
    restart that compounds and freezes the run: under `/mass:3` the rule restarts 5 to 7
    times on the hard games, the first between iterations 4 and 49, and `/mass:3` ends
    10^7 times behind R/sparse on the 192 mixed games. With the mass only where the
    iterate is 100 times or more worse than the candidate, the cycle's sign, `/mass:3:100`
    adds it at 10 of 241 restarts on the hard games, about once a game, and solves 6 of
    the 14 by 100,000 iterations against R/sparse's 3: `signal:seed=19`, 34 and 63 newly,
    and `leduc+skew:2:883+drop:0.25:838` at 10,000 iterations instead of 100,000 (the
    checkpoints are a factor 1.78 apart). Its one loss there is `leduc:cap=1`, 10^-6.7
    against 10^-7.1. On the 192 mixed games at 5,000 iterations it is even with R/sparse
    (1.07 and 1.21 times its NashConv on the two halves, ahead on 4%, behind on 5 and 10%,
    66 and 61 games at the floor against 66 and 67). `/mass:3:30`, which adds the mass at
    more restarts, solves `signal:seed=9` too but loses more widely (0.88 and 2.0 times
    R/sparse, 55 at the floor in each half).
  - Half the prediction (`pdcfr+/guess:cur:1:0.5`, the last iteration's regrets times 0.5)
    under the restart rule solves 5 of the 14, `leduc:cap=1` and `signal:seed=63` newly
    (10^-15.9 against 10^-7.1, and 10^-15.7 against 10^-7.6); where neither solves a game
    it is at most 0.2 (log10) behind R/sparse. On the 192 mixed games at 5,000 iterations
    it has 0.56 and 0.45 times R/sparse's NashConv on the two halves, ahead on 27% and
    26%, behind on 6% and 9%, with 69 and 70 games at the floor against 66 and 67.
  - Under restarts, less still is better. Of the scales 1, 3/4, 1/2, 1/4, 1/8 and 0, half A
    picks 1/4 (1/8 is level with it), and on half B the restart rule with a quarter of the
    prediction has 0.27 times R/sparse's NashConv (0.018 times `pdcfr+`'s), ahead on 26%
    and behind on 7%, with 69 games at the floor against 67. On the 14 hard games it solves
    6 by 100,000 iterations against R/sparse's 3 (`leduc:cap=1`, `signal:seed=34` and 63
    newly) and is ahead of R/sparse on 7 of the other 8, by 0.1 to 2.1 (log10), behind on
    `signal:seed=9` by 0.3. With no prediction at all it
    is still 0.27 and 0.48 times R/sparse on the mean, but reaches the floor on only 41 and
    29 games: the games the prediction solves fast fall behind. Without restarts the best
    scale is 1/2 (0.64 times `pdcfr+` on half B); a quarter is 1.2 to 1.3 times behind
    `pdcfr+`, and none leaves PDCFR+'s discounting 10^7 times behind. Single games still
    swing: the scaled rules lose 6 to 11 orders of magnitude to R/sparse on a few Goofspiel
    games and `duel:seed=49`, where one rule happens to collapse by 5,000 iterations and
    another doesn't. These losses don't grow as the scale falls: on one of them, the rules
    with no prediction and with 3/4 reach the floor by 1,800 iterations, while those with
    1/8 to 1/2 stall.
  - It holds at 50,000 iterations. On E11's 69 stalled games the restart rule with a
    quarter of the prediction has 0.22 times R/sparse's NashConv (0.23 on the 38 of half
    B), with 38 games at the floor against 34 (and `pdcfr+`'s 22). It is ahead on 27
    games and behind on 11, 10 times or more on 8 and on 2. Its worst loss is 5.7 orders
    of magnitude on `signal:seed=280+mistake:30:0.5:335+noise:0.03:555`, and it reaches
    the floor on `liars-dice:sides=5:dice=1-1:wild=1`, where R/sparse's first restart
    cost 7.5. With half the prediction the restart rule is 0.40 times R/sparse at 50,000,
    with 41 games at the floor and no loss to it larger than 1.5 orders of magnitude, but
    it doesn't rescue the dice game. Without restarts half the prediction has 0.51 times
    `pdcfr+`'s NashConv (0.39 on half B) and 26 games at the floor against 22, but is 10
    times or more behind `pdcfr+` on 4 games as well as ahead on 4 (and at 5,000
    iterations behind on 9 of the 192, ahead on 14).
  - It doesn't carry over to the six big games (the table under Q2). At the end of each
    game's budget the quarter rule is 2.0 and 2.6 orders of magnitude ahead of R/sparse on
    8-sided liar's dice and 10-rank Leduc, even on 13-rank Leduc, and on two dice against
    one at the floor by 5,600 iterations, where R/sparse is frozen at 10^-7 (the restart
    under Q2) from 10,000 until after 31,600. But it loses the two games R/sparse solves, by
    9.1 on 6-card Goofspiel and 7.1 on 7-sided dice, after leading on the dice game until
    10,000 iterations. Over the six its NashConv is 85 times R/sparse's as a geometric mean,
    and 0.50 times `pdcfr+`'s. Half the prediction takes 8-sided dice to 10^-11.1 by 10,000
    iterations, against R/sparse's 10^-5.0, but also loses two dice against one; without
    restarts it is even with `pdcfr+` (1.06 times), 1.2 orders of magnitude ahead on 10-rank
    Leduc and 2.9 behind on Goofspiel.
  - On the big games, what ends a restart rule's run fast is a cascade of restarts. Each
    game's winner gets there through restarts every few hundred iterations or less, each
    one lowering the iterate's NashConv: R/sparse on Goofspiel from 1,633 iterations
    (10^-5.0 then, 10^-14.7 by 4,065) and on 7-sided dice from 7,643, half the prediction
    on 8-sided dice from 7,259, the quarter on 10-rank Leduc from 31,728 (half from
    45,452). The others get a restart every few thousand iterations or none: R/sparse has
    none on 10-rank Leduc from 5,938 to 50,000, and half the prediction stays at 10^-5.5
    on Goofspiel from 1,550 to 5,000 without one. When the cascade starts moves with the
    scale, earlier on some games and later on others, so at a fixed budget the results
    look erratic. The small games hinted at it: Goofspiel is the one family where the
    quarter rule is behind R/sparse on average at 5,000 iterations, and the small game
    nearest the big one (`goofspiel:5:order=fixed:info=bids:payoff=points`) loses 6.3
    orders of magnitude there. In liar's dice with a die each the winner changes with the
    number of sides: the quarter wins big with 5 sides and 8 and loses big with 7, and
    with 6 (the crate's `liars-dice`, 20,000 iterations) all three scales crawl, the
    scaled ones 2.5 times lower.
  - Both together solve 6 of the 14 hard games, but not `leduc:cap=1`, which the mass
    hurts under every rule tried; on the 192 mixed games they are 0.47 and 0.62 times
    R/sparse, with 67 and 63 at the floor, behind half the prediction alone on half B.
  - It fits, too, that `/rescale`, which makes the steps after a restart larger, is 16 to
    75 times worse than R/sparse.
- **Following the drift skips the duel's plateau but not the cycles.** A trend restart
  (`analysis/e12_trend.py`) extrapolates the iterate's drift until the first action reaches
  zero, and restarts there. On `duel:seed=53` it gets to the floor in 1,260 iterations
  (three restarts), against about 700,000 for PDCFR+, and smoothed over windows and tried
  only on plateaus, in 2,374. On the ten other hard games tried, none reaches the floor by
  50,000 iterations, and each ends within 0.3 (log10) of plain PDCFR+.
- **Given the support, the plateau goes, where that can be tested.** On `duel:seed=53`,
  PDCFR+ on the game cut down to the actions the LP's equilibrium plays reaches the floor
  in 207 iterations, against about 700,000. On the two Leduc games tried, the cut-down game
  has equilibria the full game doesn't (their equilibria aren't unique, and the actions
  taken out are what held the other player in place), so the test says nothing there.
- **Other things that didn't shorten the plateau,** on `duel:seed=53` and
  `leduc:cap=1`: guessing the support from how far each action falls short and solving the
  equilibrium conditions on it, an active-set search from there, restarting with a smaller
  regret sum (10^-2 or 10^-4 of the infoset's scale), forgetting old regrets (by 0.99 to
  0.9999 an iteration, which stops convergence altogether) and `/rescale`.

**What changes.** On the lab's small games the restart rule with a quarter of PDCFR+'s
prediction, `pdcfr+/guess:cur:1:0.25/restart-avg:0.5:1.5/extrapolate:10:10/sparse`, is the
best full-pass rule found: 0.27 times R/sparse's NashConv on half B of the 192 mixed games
at 5,000 iterations, 0.22 times on the 69 stalled games at 50,000, and 6 of the 14 hard
games solved by 100,000 against 3. On the six big games it is two orders of magnitude or
more ahead of R/sparse on two and at the floor sooner on a third, but seven to nine behind
on the two R/sparse solves: the scale moves when a run's cascade of restarts starts, in
either direction. So no one scale is best, and where two runs are affordable, R/sparse and
the quarter rule side by side are the safe choice. Without restarts, half the prediction
beats the whole on average on the small games but loses big more often, and is even with
it on the big ones. The crate's `FullWidth` has the scale: `--full-width --algorithm
pdcfr+ --restarts --predict-scale 0.25`, or `.predictive_scaled(0.25)` in code.

### An adaptive prediction scale (E13)

E12 left the scale of PDCFR+'s prediction as a gamble on big games: a quarter is best on the
small ones, but on the big ones it wins or loses by orders of magnitude, depending on when
a run's cascade of restarts starts. `experiments/e13.py` tries three rules that pick the
scale as the run goes, all on top of R/sparse, and `analysis/e13.py` writes
`results/e13-tables.md`:

- `/switch:0.25:3` and `/switch:0.25:1` switch the whole run between the full prediction
  and a quarter of it when restarts stop coming: three times (or once) as many iterations
  as the run had at its last restart, without another.
- `/adapt:10` scales each infoset's guess by how well the guess it played predicted the
  regrets that came next, over about 10 iterations, so the period-2 cycle of Q4 (a fit near
  −1) cuts the guess where it happens and nowhere else.
- A probe of `/flip:50`, which cuts the guess where the played actions flip with period two,
  moved little on 11 small games and wasn't run further.

The sets and budgets are E12's (a quarter is `/guess:cur:1:0.25`); NashConv ratios are
geometric means, below 1 in the rule's favour:

| Rule | 14 hard, solved by 100k | 192 mixed at 5k, vs R/sparse (A, B) | vs quarter (A, B) | 69 stalled at 50k, vs R/sparse | vs quarter | Six big, vs R/sparse | vs quarter |
|---|---|---|---|---|---|---|---|
| R/sparse | 3 | | | | | | |
| quarter | 6 | | | | | | |
| switch, 3 | 8 | 0.44, 0.54 | 2.75, 2.03 | 0.21 | 0.94 | 0.91 | 0.011 |
| switch, 1 | 9 | 0.48, 0.52 | 2.98, 1.96 | 0.13 | 0.59 | 17.8 | 0.21 |
| switch, 3, min 1,000 | 9 | 0.80, 0.83 | 4.97, 3.12 | 0.14 | 0.65 | 1.13 | 0.013 |
| adapt, 10 | 3 | 1.64, 5.87 | 10.2, 22.1 | 8.4 | 38 | | |

- **The per-infoset fit fails.** It helps on a few hard games but is 1.6 to 8 times worse
  than R/sparse on the broad sets, and 10 times or more behind on 14 of the 96 games of half
  B. It cuts the guess where the prediction was working between the two players, which is
  where Q4 put its benefit, not within an infoset.
- **The switch gets most of the quarter's gain on small games.** At 3 it solves 8 of the 14
  hard games, is about half R/sparse's NashConv on the 192 mixed games (10 times or more
  behind on 1 of 192), and even with the quarter on the 69 stalled games. The quarter stays
  about twice as good on the mixed games, where 5,000 iterations leave little time to wait
  for restarts before switching.
- **On the six big games the switch at 3 is even with R/sparse and two orders of magnitude
  ahead of the quarter.**

  | Game, budget | R/sparse | Quarter | Switch, 3 | Switch, 1 | Switch, 3, min 1,000 |
  |---|---|---|---|---|---|
  | `goofspiel:6:order=fixed`, 5k | −14.90 | −5.76 | −14.25 | −10.95 | −14.90 |
  | `liars-dice:sides=8`, 10k | −4.97 | −6.98 | −5.19 | −5.74 | −4.97 |
  | `leduc:ranks=13`, 20k | −5.97 | −6.03 | −6.06 | −5.94 | −5.77 |
  | `liars-dice:sides=7`, 20k | −14.46 | −7.39 | −6.37 | −6.01 | −14.46 |
  | `leduc:ranks=10`, 50k | −6.04 | −8.62 | −14.73 | −13.87 | −5.91 |
  | `liars-dice:dice=2-1:sides=4`, 50k | −15 | −15 | −15 | −11.34 | −15 |

  On Goofspiel its restarts keep coming, it seldom switches, and it ends near R/sparse. On
  `leduc:ranks=10`, where R/sparse makes no restart after 5,938, it switches to the quarter
  at about 950 iterations, stays there, and reaches −14.7 with a cascade of restarts from
  23,877: the best of any rule there, sooner than the quarter's own (from 31,728). It loses
  `liars-dice:sides=7`: an early lull (no restart from 331 to 1,930) switches it to the
  quarter at about 1,325, and R/sparse's cascade from 7,643 never comes. On dice 2-1:4 it
  sits through R/sparse's stall (no restart from 9,073 to 36,383), switches about 90
  iterations before R/sparse's own cascade begins, and ends with it at the floor by 50,000,
  not by 5,623 like the quarter. At 1 it switches too often: 17.8 times behind R/sparse.
- **A minimum before switching trades one big game for another.** `/switch:0.25:3:1000`
  counts the last restart as at least 1,000 iterations, so no switch comes before about
  3,000. It keeps `liars-dice:sides=7` on R/sparse's path to −14.46, and is the best switch
  on the 69 stalled games (0.14 times R/sparse, 0.65 times the quarter) and the hard games
  (9 solved). But on `leduc:ranks=10` it switches to the quarter only at about 3,240
  (against 950), gets three restarts there, and switches back at about 18,040 after none
  from 4,509; it ends at −5.91, and the cascade the earlier switch found from 23,877 never
  comes. On the six big games it is R/sparse to within a factor of 1.6 on every game, and
  on the 192 mixed games at 5,000 iterations it rarely switches at all (0.80 and 0.83 times
  R/sparse).
- **What changes.** `/switch:0.25:3` on R/sparse is the most even full-pass rule found
  across the lab's sets: on small games it sits between R/sparse and the quarter, nearer the
  quarter, and on big ones it is even with R/sparse while avoiding the quarter's losses. It
  doesn't remove the gamble: switching early can leave a cascade that would have come, and
  switching late can miss one the other scale would have found, and the six big games have
  one of each. With a minimum of 1,000 it is safer on big games (never more than a factor
  of 1.6 from R/sparse) but gives up most of the gain. It is in the lab only, not the
  crate's `FullWidth`.

### What's left after E13: portfolios, cascades, a warm-up, fresh games and pokesim (E14)

E13 left the scale a gamble on big games. E14 tries the cheap ways out first, then tests the
rules on games none of them was designed against. `analysis/e14.py` writes
`results/e14-tables.md`; the runs are `experiments/e14.py` and `experiments/e14_endgames.py`.

- **A portfolio fails.** Running R/sparse and the quarter for half the budget each and
  answering with the better (from the E9 to E13 curves, no new runs) is worse than either
  rule alone almost everywhere: 1.52 and 1.22 times R/sparse on the two halves of the 192,
  0.74 times R/sparse but 3.3 times the quarter on the 69 stalled games, and 194 times
  R/sparse on the six big games. Both rules' biggest wins come late, so neither half sees
  them; the switch at 3 with a minimum of 1,000 is never 10 times behind the better of the
  two on the hard games (0 of 14), the portfolio is on 3.
- **Nothing predicts a cascade from inside a lull.** `analysis/e14_cascade.py` trains on
  R/sparse's checks on the 192 and tests on the six big games. Over all checks the AUC is
  0.65 to 0.73, mostly from the length of the lull so far. In quiet stretches, where a
  switch would be decided, the candidate's gap to the anchor predicts whether some restart
  comes soon (AUC 0.70), but whether a cascade of three or more follows is at chance (AUC
  0.42 to 0.56, 26 positives).
- **A warm-up helps a little on small games and is another gamble on big ones.**
  `/warmup:N` makes no checks before iteration N. On the 192 at 5,000, half A chose 100 of
  20, 100 and 300 (0.76 times R/sparse) and half B confirms it (0.68). It is 0.44 times
  R/sparse on the hard games and 0.89 on the 69 stalled ones, behind the switch on all three
  sets. On the six big games it is 1.7 times R/sparse: it moves the cascades, losing three
  orders of magnitude on `goofspiel:6:order=fixed` (−11.91 against −14.90) and gaining on
  `liars-dice:sides=8` (−5.91 against −4.97) and `liars-dice:sides=7` (the floor).
- **On six fresh big games the quarter wins.** Other versions of the lab's families, 0.3 to
  2.7 million nodes, at the big-game budgets (log10 NashConv, floor −15):

  | Game, budget | R/sparse | Quarter | Switch, 3 | Warm-up 100 |
  |---|---|---|---|---|
  | `goofspiel:6:info=winners`, 5k | −4.61 | −4.98 | −4.61 | −4.62 |
  | `liars-dice:sides=7:wild=0`, 20k | −15 | −15 | −15 | −15 |
  | `leduc:ranks=12`, 20k | −5.35 | −5.93 | −5.53 | −5.65 |
  | `leduc:ranks=7:suits=3`, 50k | −5.46 | −6.72 | −5.46 | −5.46 |
  | `leduc:ranks=9:bets=3-3`, 50k | −14.58 | −15 | −14.98 | −14.95 |
  | `liars-dice:sides=6:wild=0`, 50k | −15 | −15 | −15 | −15 |

  Against R/sparse the quarter is 0.36, the switch 0.80 and the warm-up 0.77. The quarter is
  never behind on any of them; on `leduc:ranks=7:suits=3` it is 18 times ahead
  of the other three. None of these games has the late cascade that decided the
  first six, so the quarter's steadier progress wins. The switch fires only on
  `leduc:ranks=12` (at about 3,500) and `leduc:ranks=9:bets=3-3`: on Goofspiel and
  `leduc:ranks=7:suits=3`, where the quarter is best, R/sparse's restarts keep coming (the
  last at 4,367 and 40,341), so it never leaves the full scale. A lull is only one way the
  full scale goes wrong. Over the twelve big games together the switch is 0.85 times
  R/sparse, the warm-up 1.15 and the quarter 5.6, its losses all on the first six.
- **pokesim's endgames at equal work.** pokesim's full-width study gave the restart rules
  longer runs than plain PDCFR+. `experiments/e14_endgames.py` reruns e8, e9 and e10 (8 to
  19 million nodes) with pokesim-mccfr built against this crate, at 3,000 work each
  (iterations plus checks), and `analysis/e14_endgames.py` writes `results/e14-endgames.md`
  (NashConv at 3,000):

  | Endgame | PDCFR+ | R/sparse | Quarter | DCFR |
  |---|---|---|---|---|
  | e8 | 2.3e-6 | 2.5e-6 | 4.7e-6 | 1.3e-6 |
  | e9 | 1.0e-6 | 1.3e-5 | 2.0e-7 | 2.1e-5 |
  | e10 | 9.7e-6 | 1.0e-5 | 9.4e-6 | 1.0e-4 |

  R/sparse never beats plain PDCFR+ there: even on e8 and e10, 13 times behind on e9, and
  2 to 11 times behind at 60 and 120 work, where its checks take much of the budget. The
  quarter is the one restart rule that pays: 5 times ahead of PDCFR+ on e9 and ahead at
  every mark from 120 on e10, though twice behind on e8. DCFR wins e8 and is 10 times
  behind on e10. e10 stalls near 1e-5 for every PDCFR+ variant from about 500 work on,
  restarts or not.
- **What changes.** No cheap fix removes the gamble on big games: a portfolio, a cascade
  predictor and a warm-up all fail to. On games that weren't chosen for their cascades the
  quarter is the better default, as on the small sets; the switch at 3 remains the hedge
  for games where a late cascade is likely, and the evidence for that is the first six big
  games. `/warmup` is a small, optional gain on small games.

### After E14, cheapest first (E15)

E14 left five things to try, run in order of cost: why e10 stalls, more fresh big games, the
switch and warm-up on the pokesim endgames, a per-infoset scale from E12's cycle model, and
E12's trend restart. `analysis/e15.py` writes `results/e15-tables.md`; the endgame tables
are in `results/e15-endgames.md`.

- **e10's stall is a drift, not the cycle.** `experiments/e15_e10.py` runs pokesim's
  e10 with a check after the run (pokesim-mccfr's `POKESIM_CYCLE`): the iterates at T, T+1,
  T+2, T+3, T+10 and T+100, the midpoints, and each swinging action's gain. Plain PDCFR+ at
  1,000 iterations is in a cycle of period two: the iterate moves 1.60 (L1) in one step and
  0.10 in two, its NashConv is 4.7e-5 against 1.2e-5 at the midpoint, and 202 actions at 88
  infosets swing with gains in quartiles 0.40, 0.61 and 0.66 (up to 1.4), at and above
  E12's threshold of 2/3. At a quarter of the prediction 4 infosets swing at g ≈ 1.24
  against a threshold of 1.33, and with restarts too the cycle is gone (14 actions, 2% of
  the move) while NashConv stays at 1.2 to 1.4e-5 and the iterate drifts steadily (L1 0.57
  over 10 iterations, 3.9 over 100). Without prediction it is 1.2e-2.
- **Twelve more fresh big games.** `experiments/e15.py fresh2` runs R/sparse, the quarter
  and the switch at 3 on twelve more big games at budgets by size (5,000 to 50,000):

  | Set | Quarter vs R/sparse | Switch vs R/sparse | Switch vs quarter |
  |---|---|---|---|
  | These 12 | 0.030 (1 game 10x behind) | 0.047 (none) | 1.6 |
  | 18 fresh (E14's six and these) | 0.069 | 0.12 | 1.8 |
  | All 24 big games | 0.41 (3 games 10x behind) | 0.20 (1) | 0.49 |

  The quarter is best or level on 10 of the 12 and loses `liars-dice:dice=1-2:sides=4`
  (1e-7, where the others reach the floor). The switch never falls 10 times behind R/sparse
  but is level with it on the five shortest budgets, where it hasn't switched yet.
- **The switch and warm-up on the endgames.** `FullWidth` gets them (`--switch S:F[:M]`,
  `--warmup N`; the lab's `/switch` and `/warmup` match it check for check), and
  `experiments/e15_endgames.py` reruns e8 to e10 as in E14 (NashConv at 3,000 work):

  | Endgame | Best in E14 | Switch, 3 | Warm-up 100 | R + trend | Quarter + trend |
  |---|---|---|---|---|---|
  | e8 | 1.3e-6 (DCFR) | 3.8e-6 | 2.4e-6 | 1.1e-5 | 1.0e-6 |
  | e9 | 2.0e-7 (quarter) | 2.9e-8 | 4.2e-7 | 3.6e-7 | 1.7e-8 |
  | e10 | 9.4e-6 (quarter) | 2.3e-6 | 9.8e-6 | 1.05e-5 | 1.07e-5 |

  The switch is the only rule to get under e10's plateau (6.1e-6 at 2,000, still falling),
  is 7 times ahead of the quarter on e9, and on e8 leads at 1,000 and 2,000 (2.4e-6, 1.1e-6)
  before rising. The warm-up starts as plain PDCFR+ does and ends near R/sparse.
- **A per-infoset scale from the cycle model (`/gain`).** E12's model says an infoset
  cycles when its gain g = k/S passes 2/(1+2θ) at scale θ. `/gain:M:C` measures k from the
  last pass's change in instant regret against the change in strategy (a running mean over
  M passes), divides by the current S, and scales the prediction to C/g - 1/2 where that is
  below 1. The first version averaged g itself and froze on early gains in the thousands;
  averaging k and dividing by S now fixed it. On `leduc+skew:2:883+drop:0.25:838`, a cycle
  E12 took apart, `pdcfr+/gain:10:0.5` reaches the floor by 30,000 where PDCFR+ stays at
  5e-6; at C = 0.8 (the model's own margin) it does nothing, and `mass` is worse. C was
  screened at 0.3, 0.5 and 0.7 on half A of the 192 (0.13, 0.21 and 1.07 times R/sparse;
  the quarter 0.16) and 0.3 run on the other sets:

  | Set | Gain 0.3 vs R/sparse | vs quarter | vs switch | 10x behind R/sparse |
  |---|---|---|---|---|
  | 192 mixed at 5k, half B | 0.37 | 1.4 | 0.69 | 3 of 96 |
  | 14 hard at 100k | 0.00029 | 0.031 | 0.30 | 2 |
  | 69 stalled at 50k | 0.093 | 0.42 | 0.45 | 1 |
  | Six big | 0.43 | 0.0051 | 0.47 | 2 |

  It is ahead of the switch on every set and of the quarter on all but the mixed games, and
  on the big games it keeps none of the quarter's losses (`goofspiel:6:order=fixed` -14.95
  against -5.76, `leduc:ranks=10` -14.55) but loses `liars-dice:dice=2-1:sides=4` (-10.57,
  the others at the floor).
- **The trend restart (`/trend`).** E12's prototype followed the iterate's drift to where
  a sequence reaches zero and restarted there when that was no worse than the iterate.
  `/trend` adds that point as a third candidate, the mean of the last two iterates so a
  cycle cancels, from the mark at about half the iterations since the last restart, taken at
  the last restart's NashConv rather than half of it (at half, `duel:seed=53` never takes
  it). With R/sparse it takes `duel:seed=53` to the floor by 1,778 iterations (R/sparse
  stays at 6e-8) and `duel:seed=51` too. With the quarter it is 0.065 times the quarter on
  the hard games, 0.37 on the stalled (0.081 times R/sparse, the best there, with none 10
  times behind either) and level on the mixed; on the six big games it is 13 times ahead of
  the quarter but still 6.5 times behind R/sparse. With R/sparse on the mixed it is 1.08
  and 0.59 times R/sparse (A, B).
  `FullWidth` gets it too (`--trend`, check for check), but on the endgames it does not
  touch e10's plateau, 1.05e-5 with 121 restarts, so that drift is not one a straight line
  follows; with the quarter it ends lowest on e8 and e9 by 1.3 and 1.7 times, after being 3
  to 21 times behind the best at 60 and 120 work.
- **The gain on the fresh big games and the endgames.** These are the tests nothing in
  E12 to E15 was designed against. `experiments/e15.py gainfresh` runs `/gain:10:0.3` on the
  18 fresh big games at their budgets:

  | Big games | Gain vs R/sparse | vs quarter | vs switch | 10x behind R/sparse, quarter, switch |
  |---|---|---|---|---|
  | E14's six fresh | 0.23 | 0.63 | 0.29 | 0, 0, 0 |
  | E15's twelve fresh | 0.036 | 1.2 | 0.77 | 0, 2, 1 |
  | All 18 fresh | 0.067 | 0.98 | 0.56 | 0, 2, 1 |
  | All 24 | 0.11 | 0.26 | 0.53 | 2, 3, 2 |

  It is best on five of E14's six (`leduc:ranks=7:suits=3` -7.89 against the quarter's
  -6.72) and on `leduc:ranks=10:independent=1` (-14.42), and loses `leduc:ranks=9+mistake`
  to the quarter (-6.64 against -13.86) and `leduc:ranks=10:table=7` to the switch (-8.68
  against -13.95). Its two losses to R/sparse are the liar's dice games among the first six.
  In the crate (`--gain 10:0.3`, `FullWidth::with_gain`, matching the lab check for check)
  `experiments/e15_endgames.py` with `SET=gain` runs it on e8 to e10, with restarts (G)
  and without (PG):

  | Endgame | Best before | R + gain | PDCFR+ + gain |
  |---|---|---|---|
  | e8 | 1.0e-6 (quarter + trend) | 4.7e-7 | 1.1e-6 |
  | e9 | 1.7e-8 (quarter + trend) | 1.7e-8 | 7.0e-7 |
  | e10 | 2.3e-6 (switch) | 9.1e-6 | 9.4e-6 |

  Over the three (geometric means at 120, 480, 1,000 and 3,000 work), R + gain is at
  4.7e-4, 3.7e-5, 8.8e-6 and 4.2e-7, against 1.2e-3, 5.2e-5, 1.7e-5 and 6.4e-7 for the
  switch and 2.6e-4, 3.9e-5, 2.5e-5 and 2.8e-6 for plain PDCFR+; PDCFR+ with the gain and
  no restarts is the best rule at 120 (2.1e-4) and 1,000 (7.3e-6) and best at 60 work on all
  three. Neither touches e10's plateau, which is a drift rather than the cycle the gain is
  built for: only the switch gets under it.
- **What changes.** `/gain:10:0.3` on R/sparse (in the crate `--restarts --gain 10:0.3`)
  is the default now: ahead of the switch on every set of small games, on the 18 fresh big
  games (0.56 times) and on all 24 (0.53 times), level with the quarter on the fresh ones
  without the quarter's big losses, and the best rule on pokesim's endgames over the three.
  For short runs PDCFR+ with the gain alone is the better start. The switch stays the
  hedge for e10's kind of plateau. The trend helps the quarter where small runs stall but
  inherits its big-game losses and does nothing for e10.

### The open questions after E15 (E16)

E15 left three questions: where the gain still loses and why its margin had to be so tight,
what pokesim's e10 drift follows, and which notion of uniqueness matters for the support
oracle. `analysis/e16.py` writes `results/e16-tables.md`; the endgame table is
`results/e16-endgames.md`.

- **The gain's fit read half the gain.** `lab cycle` (new) runs each rule T iterations and
  records W more: every action's strategy, instant regret and regret sum, and every
  infoset's reach and fitted k. `analysis/e16_cycle.py` finds the infosets that swing with
  period two and puts each against the model. On E12's cycle game,
  `leduc+skew:2:883+drop:0.25:838`, plain PDCFR+ at 30,000 iterations has 8 such infosets,
  and with the gain's k all 8 are below the model's threshold: g(1+2θ)/2, which passes 1
  where an infoset cycles, is 0.52 to 0.95. The fit, k = −Δσ·Δr/|Δσ|², leaves out how the
  strategy follows the regrets. σ = R⁺/S has the Jacobian (I − σ1ᵀ)/S on its support, so the
  loop's gain is the response measured through that projection. When the action that swings
  is one the infoset rarely plays, its regret moves while the others' barely do (σ·r = 0),
  and at two actions the term the fit drops equals the one it keeps. Projected,
  k = −Δσ·(Δr − m(1·Δr))/|Δσ|² with m the mean of the two strategies, and 6 of the 8 sit at
  exactly 1.00: a cycle grows until clipping holds it at the threshold. A three-action
  infoset is at 0.95, and E12's infoset 34, whose rare action is clipped at zero, at 1.57
  (k 2.49 against the 2.50 E12 measured; the plain fit gives 1.25). Without a cycle the
  moving infosets' projected ratios have medians of 0.71 to 0.81.
- **`/gainp:M:C`** (new; `--gainp M:C` in the crate, `FullWidth::with_projected_gain`) is
  `/gain` with the projected k. On the cycle game, the last iterate at 30,000 iterations:

  | C | `/gain` (plain fit) | `/gainp` (projected) |
  |---|---|---|
  | 1.0 | | 1.8e-4, 5 infosets swinging, all at 1.00 |
  | 0.9 | | 1.3e-17 |
  | 0.8 | 3.0e-4, 8 swinging | 2.3e-5 |
  | 0.6 | | 1.1e-4 |
  | 0.5 | 2.6e-11 | |
  | 0.3 | 8.9e-5 | |

  Plain PDCFR+ is at 2.5e-4. The projected fit puts the threshold where the model does: at
  C = 1 cycles start, and just under it this game is solved.
- **Why there is a margin at all.** In the one-infoset model the best scale is zero at every
  gain: the linearised update shrinks the error by |1 − g| a step without prediction, and by
  less with any. So the model says where prediction starts to hurt and nothing about what it
  buys, which comes from the coupling between infosets and players that it leaves out. C
  trades the two and has to be chosen on games. C 0.6, 0.8 and 0.9 on the 192 mixed games at 5,000
  iterations: on half A, 0.6 has 0.113 times R/sparse's NashConv (0.8: 0.147, 0.9: 0.293)
  and 0.885 times `/gain:10:0.3`'s. The checks:

  | Set | `/gainp:10:0.6` vs R/sparse | vs quarter | vs `/gain:10:0.3` | 10x behind R/sparse, quarter, gain |
  |---|---|---|---|---|
  | Half B of the 192 (5,000) | 0.446 | 1.69 | 1.19 | 5, 7, 6 |
  | 14 hard games (100,000) | 0.00029 | 0.032 | 1.01 | 1, 0, 0 |
  | 69 stalled games (50,000) | 0.054 | 0.25 | 0.58 | 0, 0, 0 |
  | 18 fresh big games (budgets) | 0.063 | 0.91 | 0.93 | 0, 1, 0 |

  On half B the quarter is still best (0.264) and `/gain:10:0.3` ahead (0.374). On the hard
  games the projected gain is level with the plain one with fewer large losses (the plain
  one is 10 times behind R/sparse on 2 and the quarter on 1), on the stalled games it is
  ahead of everything, never 10 times behind any of the four, and on the 18 fresh big games
  it has the best geometric mean of the five rules (the switch: 0.52). In the crate
  (`experiments/e16_endgames.py`) on pokesim's endgames at 3,000 work:

  | Endgame | R + gain | R + gainp | PDCFR+ + gain | PDCFR+ + gainp |
  |---|---|---|---|---|
  | e8 | 4.7e-7 | 6.7e-6 | 1.1e-6 | 9.9e-7 |
  | e9 | 1.7e-8 | 1.8e-7 | 7.0e-7 | 3.8e-7 |
  | e10 | 9.1e-6 | 8.8e-6 | 9.4e-6 | 9.4e-6 |

  Over the three (geometric means at 120, 1,000 and 3,000 work), R + gainp is at 4.0e-4,
  2.1e-5 and 2.2e-6 against 4.7e-4, 8.8e-6 and 4.2e-7 for R + gain: level until the plain
  gain's late restarts took e8 and e9 further down. Without restarts the projected gain is
  the best rule early (9.2e-5 at 120 work against 2.1e-4 with the plain gain, and ahead at
  every mark but 1,000, where they are level).
- **Where the plain gain lost.** At the restart checks of its four losses on the big games:
  - `leduc:ranks=10:table=7`: after its last restart, at 27,073, the iterate pulls away from
    the average (57 times its NashConv over 15,000 to 30,000, 6,800 times after). At 40,000
    (`lab cycle`) the iterate is at 2.0e-6, and the six infosets moving most swing with
    period two (back over swing 0.16 to 0.17) with their scale already at zero. Their
    projected ratio is 1.00 (the plain fit reads 0.50 to 0.68), so these are cycles of
    regret matching itself: S is too small for their k, and no scale of the prediction
    stops them. Under `/gainp:10:0.6` the same game at 40,000 has its iterate at 4.1e-7 and
    nothing swinging with period two.
  - `liars-dice:sides=7`: an episode of the same between 5,000 and 15,000 (the iterate 32
    times the average), gone by 15,000.
  - `leduc:ranks=9+mistake:10:0.5`: no cycle. The last restart is at 2,350; then the
    iterate stays ahead of the average (0.2 to 0.3 times) and both stay above 2e-4, while
    the quarter's average reaches 8e-13. The switch fails the same way.
  - `liars-dice:dice=2-1:sides=4`: a freeze at 2.7e-11 (iterate, average and
    extrapolation equal) from 15,000. R/sparse froze at 1.0e-7 and escaped only through an
    extrapolation at 36,682.

  With the projected gain at their budgets, `table=7` scores -8.85 (the plain gain -8.68,
  the switch -13.95) and `ranks=9+mistake` -6.91 (-6.64; the quarter -13.86). The cycles on
  `table=7` are gone, but its iterate still converges slowly, and the average carries both.
- **e10's drift: crawlers and cyclers.** A drift check in pokesim-tabular's driver
  (`POKESIM_DRIFT=W`; `experiments/e16_e10.py` runs it and the shrink check below,
  `analysis/e16_drift.py` reads it) records the infosets whose plans move most
  over W iterations. On the quarter without restarts from 1,100, 227 infosets carry the move
  and hold 94% and 81% of the two players' immediate regret, in two kinds. Crawlers: 8
  straight, steady infosets on the path of play hold 48% of it. The first, reached 0.23 by
  chance and the opponent and 0.31 by its own player, moves 0.1 (L1) every 500 iterations,
  at the speed regret matching gives, |r|/S (2.1e-4 a step, 1.25e-4 predicted with
  S = 0.033): its regret sum is large for the distance it still has to go. Cyclers:
  infosets reached about 2e-3 (S about 3e-4) whose two-iteration means don't move though
  |r|/S is 0.005 to 0.015: cycles of period two that the quarter leaves, with S small.
  Extrapolating the drifting infosets helps at the right horizon (4,000 iterations: 4.1e-6
  from 1.0e-5) and overshoots past it (8,000: 3.6e-4); the trend restart's horizon, until a
  sequence reaches zero, is degenerate here because an action is already at zero.
- **The drift follows the step size.** The shrink check (`POKESIM_SHRINK=F`) multiplies a
  set of infosets' regrets (and their last instant regrets) by F at 1,400 iterations, which
  keeps their strategies and makes their next steps 1/F times as long:

  | Infosets shrunk | 1,500 | 2,000 | 2,500 | 2,900 | 3,100 |
  |---|---|---|---|---|---|
  | None | 1.5e-5 | 1.4e-5 | 1.2e-5 | 1.2e-5 | 1.0e-5 |
  | The 5 crawlers (56% of the immediate regret), times 0.1 | 1.5e-5 | 1.0e-5 | 8.2e-6 | 3.1e-6 | 3.0e-6 |
  | The 5 crawlers, times 0.3 | 1.4e-5 | 1.1e-5 | 1.2e-5 | 2.0e-5 | 1.3e-5 |
  | 5 settled infosets reached as well, times 0.1 | 1.7e-5 | 1.5e-5 | 1.1e-5 | 1.2e-5 | 1.2e-5 |
  | Every infoset, times 0.1 | 2.0e-3 | 7.2e-5 | 1.1e-5 | 2.4e-6 | 2.7e-7 |

  Longer steps for the crawlers alone take e10 to 3e-6 without a transient; for every
  infoset, the run first gets 100 times worse and then falls under 3e-7, 38 times under the
  plateau. Shrinking settled infosets does nothing, and a milder shrink of the crawlers
  helps for a while and then jumps. So the plateau is a step size: PDCFR+'s regret sums have
  grown large for the distance left at the well-reached infosets. Shrinking all of them
  pays for that with a transient, likely from the rarely reached ones, whose sums are
  already small; a step size per infoset could take the gain without it. Each row is one
  run.
- **The support oracle and uniqueness.** E12's oracle cuts each infoset to the actions an
  LP equilibrium plays or ties where its own player reaches, and solved 6 of the 34 stalled
  games. `analysis/e16_oracle.py compare` runs PDCFR+ for 20,000 iterations on each game and
  on its cut-down game, and scores the cut-down run in both (the least NashConv of the last
  iterate or the average, every 50 iterations). On 17 the cut-down run converges in its own
  game (to 7.4e-7 or below) at a point the full game's best responses beat (3e-5 to 5e-2):
  the cut gave the game equilibria it doesn't have. On 16 it is no faster, and only on
  `duel:seed=53` does it help (8.6e-8 to the floor); measured the same way, the uncut run
  reaches the floor on the other 5 games the oracle solved. Neither notion of uniqueness
  predicts any of it: E9's (the plans at the infosets both players reach) and E12's (every
  sequence's) both hold only on `matrix:seed=27`. What decides it is whether every action
  the cut removes is strictly worse than the kept ones against every equilibrium of the
  other player: removing a constraint that is slack over the whole (convex) equilibrium set
  can't enlarge the set, and a unique equilibrium is enough for that but not needed. A cheap
  test compares each kept sequence's range (least and greatest probability) over the
  cut-down game's equilibria with its range over the full game's: a wider range proves new
  equilibria and flags 16 of the 17. Equal ranges are only a bounding box: `duel:seed=38`
  passes, and its cut-down run ends at 8.1e-3 in the full game. Where the cut is safe it
  rarely speeds PDCFR+ up, so the stalls aren't weight on actions the equilibrium drops.
- **What changes.** The gain's margin is explained: its fit read up to half the gain, and
  measured right the model's threshold is where cycles start. As a rule the projected gain
  is a modest step: ahead on the 18 fresh big games (0.93 times the plain gain) and the
  stalled games (0.58), level on the hard games, behind on half B of the 192 (1.19), and on
  pokesim's endgames with restarts 5 times behind at 3,000 work, on two late restarts. So
  `/gain:10:0.3` (`--restarts --gain 10:0.3`) stays the default, and `--gainp 10:0.6`
  without restarts is the short-run choice. Neither touches the two plateaus left: cycles
  of regret matching itself, where S is too small with the prediction already off, and
  crawls, where it is too large. Both call for a step size per infoset, set from the
  projected gain, which is untested.

### A step size per infoset (E17)

E16 traced pokesim's e10 plateau to a step size: a few well-reached infosets crawl because
the regret sums they built up early are far too large for the regrets they get now, and
shrinking those sums by hand cut NashConv 3 times. `/pace` does that for every infoset, from
the projected gain. `experiments/e17.py` runs the lab's games and `experiments/e17_endgames.py`
pokesim's endgames; `analysis/e17.py` writes `results/e17-tables.md`, and the endgame table
is `results/e17-endgames.md`.

- **The rule.** Under regret matching+ an infoset's step is about 1/S, S its sum of positive
  regrets, and with the projected gain's running k (E16), g = k/S sets how fast the cycle
  model's error shrinks: by |1 − g| a pass, so g far below 1 means the infoset crawls and g
  above 2 that it cycles. `/pace:LO[:HI[:RATE]]` (with `/gain` or `/gainp`; `--pace` in the
  crate, `FullWidth::with_pace`) scales an infoset's regret sums after each pass: where
  0 < g < LO by max(g/LO, RATE, |r|₁/S) when that is below 1, so g rises to LO, its steps
  grow by at most 1/RATE (2) a pass, and S doesn't fall below what one pass adds; with HI,
  where g > HI, by g/HI. Only the sums are scaled, so the fit still reads the game's own
  regrets.
- **The screen**, on R/sparse with `/gainp:10:0.6`, the 192 mixed games at 5,000
  iterations, against `/gain:10:0.3` (a run counts if it ends within 5 iterations of
  5,000, as one at 5,001 did; E15 and E16's tables dropped such runs):

  | Pace | Half A | Half B |
  |---|---|---|
  | None (`/gainp:10:0.6`) | 0.885 | 1.16 |
  | LO 0.03 | 0.777 | 0.323 |
  | **LO 0.1** | **0.403** | **0.405** |
  | LO 0.2 | 0.408 | 0.381 |
  | LO 0.4 | 0.556 | 0.393 |
  | LO 0.1, RATE 0.9 | 0.477 | 0.493 |
  | LO 0.4, HI 2 | 511 | 270 |
  | LO 0.8, HI 1.2 | 763 | 5,370 |

  Half A chose LO 0.1, and half B confirms the gain (0.405), though on half B alone every LO
  from 0.03 to 0.4 does as well or better. Shrinking pays at every LO in that range;
  growing the sums where g is high is a disaster, because it feeds itself: an infoset that
  slows down moves less, noise takes over its fit, k grows, and the pace grows its sum
  again (90 million lifts in 3,000 iterations on e10). Game by game, LO 0.1 is more than an
  order of magnitude ahead of the gain on 18 of the 192 and behind on 6, two of them by 9
  orders: `duel:seed=24` (from the floor to 6e-6) and `leduc:bets=2-2` (6e-15 to 1.6e-5).
- **The hard and stalled games**, against `/gain:10:0.3` and `/gainp:10:0.6`:

  | Set | LO 0.1 against the gain | against gainp |
  |---|---|---|
  | The 14 hard games, 100,000 iterations | 0.354 | 0.352 |
  | E11's 69 stalled games, 50,000 | 1.03 | 1.76 |

  It takes `duel:seed=51` and `duel:seed=53` from 2e-7 and 2e-8 to 1e-15, and loses 9 orders on
  three stalled games gainp solves: `duel:seed=24`, `leduc:bets=2-2` and
  `signal:seed=554+mistake:30:1:257`.
- **Why it loses: restarts.** Without restarts the pace doesn't lose on these: at 5,000
  iterations `duel:seed=24` is at 2.1e-6 with gainp and 8.2e-7 with the pace,
  `leduc:bets=2-2` at 1.4e-5 and 1.1e-5. With restarts gainp's cascade on to 5e-10 and
  1e-13, while with the pace they stop at iterations 2,255 and 875 (at 1.3e-5 and 7.3e-5):
  after the last one the iterate spikes to 1.4e-2 and 3e-3, and on `duel:seed=24` its median
  is 20 times the restart point. `lab cycle` (`results/e17/`) finds no cycles of period two
  under the pace at 5,000 iterations: on `leduc:bets=2-2` it has shrunk the key infosets'
  sums about 20 times and they keep moving (5e-4 an iteration, against 1e-13 with gainp); on
  `duel:seed=24` the four infosets move 0.02 to 0.04 an iteration with g from 2 to 10,
  unstable in the model even without the guess. A restart puts the iterate at a better point
  but keeps each infoset's sum, and sums the pace made small don't hold it there.
- **Undoing the pace at restarts.** With `/pace:...:undo` (new; `--pace LO:undo` with
  `--restarts` in the crate, `FullWidth::with_pace_undone_at_restarts`, matching the lab
  check for check) each infoset keeps the product of the factors its pace applied since the
  last restart, and a restart divides its sum by it. It was chosen after seeing the stalled
  games, so on them it is a look more than a test; against `/gain:10:0.3`:

  | Set | LO 0.1 | LO 0.1, undone at restarts |
  |---|---|---|
  | Half A of the 192 | 0.403 | 0.517 |
  | Half B | 0.405 | 0.453 |
  | 14 hard | 0.354 | 0.235 |
  | 69 stalled | 1.03 | 0.649 (1.11 against gainp) |

  It wins back 5.6 orders on `duel:seed=24` and 3.3 on `signal:seed=554+...`, not
  `leduc:bets=2-2`. RATE moves these games by up to 5 orders, one run each: undone at
  restarts with RATE 0.98, `leduc:bets=2-2` reaches 5e-11 and `signal:seed=554+...` 5e-14,
  but `duel:seed=24` only 8e-9 (4e-13 at RATE 0.5); at RATE 0.9 `leduc:bets=2-2` and
  `duel:seed=24` are at 1e-5 and 3e-6.
- **The 18 fresh big games**, at their budgets, the clean test: neither variant was chosen
  on them.

  | Rule | Against `/gain:10:0.3` | 10x behind R/sparse, gain, gainp |
  |---|---|---|
  | `/gainp:10:0.6` | 0.931 | 0, 0, 0 |
  | LO 0.1 | 0.042 | 0, 1, 2 |
  | LO 0.1, undone at restarts | **0.0011** | 0, 0, 0 |

  Undone at restarts, the pace reaches 1e-13 or below on six games where the gain ends
  between 5e-5 and 2e-9: `leduc:ranks=6:suits=4`, `ranks=7:suits=3` and `ranks=8:suits=3`,
  `goofspiel:6:payoff=points` (where every earlier rule ended at 4e-5 or above), and E16's
  `leduc:ranks=10:table=7` and `leduc:ranks=9+mistake:10:0.5`, which only the switch and the
  quarter had solved. Its restarts keep cascading where the plain pace's stop: on
  `leduc:ranks=10:independent=1` 30 restarts take it to 5e-14, where the plain pace's 15
  stop at 3.6e-6 by iteration 2,293. The plain pace is more than an order ahead of it only on
  `goofspiel:6:info=winners:payoff=points` (5e-8 against 3e-6).
- **pokesim's endgames**, at 3,000 work (`experiments/e17_endgames.py`):

  | Rule | e8 | e9 | e10 | Geometric mean |
  |---|---|---|---|---|
  | R + gain 10:0.3 (the default) | **4.7e-7** | 1.7e-8 | 9.1e-6 | 4.2e-7 |
  | R, switch 0.25:3 (E15) | 3.8e-6 | 2.9e-8 | **2.3e-6** | 6.4e-7 |
  | R + gainp 10:0.6 | 6.7e-6 | 1.8e-7 | 8.8e-6 | 2.2e-6 |
  | R + gainp + pace 0.1 | 3.9e-6 | 3.1e-8 | 4.1e-6 | 7.9e-7 |
  | R + gainp + pace 0.1, undone at restarts | 2.1e-6 | **2.1e-14** | 3.5e-6 | **5.4e-9** |
  | `pdcfr+` + gainp | 9.9e-7 | 3.8e-7 | 9.4e-6 | 1.5e-6 |
  | `pdcfr+` + gainp + pace 0.1 | 1.0e-6 | 5.8e-7 | 4.6e-6 | 1.4e-6 |

  Undone at restarts, the pace solves e9: its restarts keep coming (24, against the gain's
  14) and NashConv falls steadily, to 1.4e-7 at 843 work, 8.4e-10 at 1,181, 3.2e-12 at 1,657
  and 2.1e-14 at 3,000, with P1's value at pokesim's exact game value (0.064609). On e8 and
  e10 it is 3 and 2.5 times ahead of gainp, and 4.5 and 1.5 times behind the best earlier
  rule (the gain's late restart cascade on e8, the switch on e10). Over the three it leads
  from 1,000 work on: 2.7e-6, 4.1e-8 and 5.4e-9 at 1,000, 2,000 and 3,000, against 8.8e-6,
  3.7e-6 and 4.2e-7 for the gain. The plain pace improves gainp on all three, 2 to 6 times,
  and is ahead of the gain at 1,000 and 2,000 work but not at 3,000. Without restarts the
  pace halves e10, leaves e8 level and is 1.5 times behind on e9. On e10 without restarts
  every pace in the pilot helped: LO 0.1 4.6e-6, 0.4 5.0e-6, 0.4 with HI 2 5.2e-6, 0.8 with
  HI 1.2 3.3e-6, against 9.4e-6.
- **What changes.** The pace undone at restarts is the new default for long runs:
  `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse`, in the
  crate `--restarts --gainp 10:0.6 --pace 0.1:undo`. On the two clean tests it has 0.0011
  times `/gain:10:0.3`'s NashConv on the 18 fresh big games and 0.013 times over pokesim's
  endgames; it is 0.235 times on the hard games, 0.45 and 0.52 on the two halves of the 192,
  and 0.65 on the stalled games it was chosen after. Its weak spots: on the stalled games it
  is 1.11 times gainp alone, 9 orders behind on `leduc:bets=2-2`; RATE moves single games by
  orders; and the pace only shrinks sums, since growing one where g is high feeds on the
  fit's noise. Without restarts `--gainp 10:0.6` stays the short-run choice, and the pace
  adds little there (1.4e-6 against 1.5e-6 over the endgames at 3,000 work).

### The open questions after E17 (E18)

E17 left five questions: why its pace loses by orders on three stalled games, how its
default does on E11's six big games, whether a partial undo beats none and all, whether
regret sums that are too small can be grown safely, and whether the pace helps without
restarts. `experiments/e18.py` runs the lab's games and `experiments/e18_endgames.py`
pokesim's endgames; `analysis/e18.py` writes `results/e18-tables.md`, and the endgame table
is `results/e18-endgames.md`. UNDO is E17's default,
`pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse`; ratios are
of geometric-mean NashConv against it unless a row says otherwise.

- **The six big games.** At E12's budgets UNDO has 0.0024 times R/sparse's NashConv and
  0.0057 times `/gain:10:0.3`'s, and is never 10 times behind either (log10 NashConv):

  | Game | Budget | R/sparse | gain | UNDO | UC (below) |
  |---|---|---|---|---|---|
  | `liars-dice:sides=8` | 10,000 | -4.97 | -8.18 | -10.16 | **-12.21** |
  | `goofspiel:6:order=fixed` | 5,000 | -14.90 | -14.95 | **-15.00** | -8.52 |
  | `leduc:ranks=10` | 50,000 | -6.04 | -14.55 | **-14.90** | -14.59 |
  | `liars-dice:dice=2-1:sides=4` | 50,000 | **-15.00** | -10.57 | **-15.00** | **-15.00** |
  | `leduc:ranks=13` | 20,000 | -5.97 | -6.06 | -7.18 | **-7.20** |
  | `liars-dice:sides=7` | 20,000 | -14.46 | -9.23 | -14.80 | **-14.95** |

  It gains two orders on `liars-dice:sides=8`, and one on `leduc:ranks=13`, where every rule
  run on it before ended between 8e-7 and 1.7e-6.
- **Why the pace loses by orders on `leduc:bets=2-2`: it keeps shrinking once restarts
  stop.** On `leduc:bets=2-2` UNDO's last restart is at iteration 886. After it nothing
  takes back what the pace does, and it keeps shrinking the infosets that drift: by 20,000
  iterations five infosets' products of pace factors are below 0.01, the least 1.1e-11
  (`results/e18/cycle-bets20k`). Their sums are 20 to 500 times smaller than under gainp,
  and the two shrunk most have g near 0.9, against 0.004 and 0.04 under gainp, so the gain's
  prediction scale (C/g − 1/2) is 0.2 where gainp's is 1: they have lost most of their
  guess. 57 of the 288 infosets still move at 20,000, against none under gainp. Of E17's
  other two losses, `duel:seed=24` is harmed by deep shrinking too (a cap fixes it, below),
  but on `signal:seed=554+mistake:30:1:257` the pace never shrinks an infoset 100 times
  between restarts: capped there, the run is UNDO's to the last digit. The two games every
  rule stalls on, `signal:seed=9` and `leduc+noise:0.1:953+skew:2:122`, are different again.
  There 84% of the infosets still moving at 20,000 have θ = 0, under gainp as under UNDO,
  and their median g is about 2, the cycle model's threshold for regret matching without
  prediction: their sums would have to grow. The pace has shrunk a few of them (18 of 176
  and 7 of 49, by at most 200 times), but gainp, which shrinks nothing, ends at the same
  level. These seven games move by orders with any change to the rule
  (`results/e18-tables.md` has them under 14 rules), so they show mechanisms, not which rule
  is better.
- **Capping the pace.** `/pacecap:CAP` (new; `--pace-cap CAP` in the crate,
  `FullWidth::with_pace_cap`, matching the lab check for check) holds each infoset's product
  of pace factors at 1/CAP or above, since the last restart with `:undo` or the start
  without: a shrink's factor is raised to at least 1/(CAP · product). UNDO with caps of 10,
  30 and 100:

  | Set | CAP 10 | CAP 30 | CAP 100 (UC) |
  |---|---|---|---|
  | Half A of the 192 | 1.26 | 1.06 | 0.959 |
  | Half B | 1.16 | 0.801 | 0.755 |
  | 14 hard, 100,000 iterations | 0.245 | 0.248 | 0.193 |
  | 69 stalled, 50,000 | 0.652 | 0.523 | 0.659 |
  | 18 fresh big games | | | 2.02 |
  | Six big games | | | 5.76 |
  | pokesim's endgames, 3,000 work | | | 0.77 |

  Half A chose 100, and half B agrees. On 50 of the 69 stalled games the cap never binds
  (UC's run is UNDO's to the last digit). On the lab's small sets UC is a clean improvement:
  no game of the 192, the hard or the stalled sets is 10 times behind UNDO, every cap fixes
  `leduc:bets=2-2` (from 1e-5 to 3e-15 or below) and caps of 100 or less fix `duel:seed=24`
  (4e-13 to 1e-15), and on the stalled set UC is ahead of gainp alone (0.733) where UNDO was
  behind (1.11). The big games are another matter. On `goofspiel:6:order=fixed` UC stops at
  3e-9 where UNDO reaches 1e-15. There the pace shrinks some infosets more than a million
  times between two restarts early in the run: a cap of 1,000,000 already changes the
  restart cascade by its sixth restart (UNDO's is at iteration 498, the capped run's at
  662), and caps of 1,000, 10,000 and 1,000,000 end at 1.6e-10, 2.5e-11 and 4.8e-13. On the
  fresh `leduc:ranks=9+mistake:10:0.5` UC ends at 1.2e-9, against 7e-15. Tight caps have
  wins of their own, one run each: CAP 10 takes `duel:seed=27` from 6e-9 to 7e-14, CAP 3
  `signal:seed=554+mistake:30:1:257` from 2.5e-9 to 6e-14, but CAP 3 loses `duel:seed=51`
  (1e-15 to 1.6e-7). How far an infoset's sums should shrink differs by more than six orders
  from game to game.
- **Holding the pace once restarts stop.** `/pacehold:F` (new) leaves the pace alone while
  restarts come, and when F times the run's age at its last restart passes without another,
  as `/switch` reads it, takes the pace back as a restart would and shrinks nothing until
  the next restart. Against `/gainp:10:0.6` and UNDO (log10, 50,000 iterations unless a
  budget is given):

  | Game | gainp | UNDO | UC | Held, F 1 | Held, F 0.25 |
  |---|---|---|---|---|---|
  | `leduc:bets=2-2` | -14.54 | -4.96 | -14.85 | -14.88 | **-14.95** |
  | `duel:seed=24` | **-15.00** | -12.38 | **-15.00** | **-15.00** | -14.81 |
  | `signal:seed=554+mistake:30:1:257` | **-14.06** | -8.60 | -8.60 | -6.90 | -13.32 |
  | `duel:seed=51` | -6.63 | **-14.93** | **-14.93** | -6.73 | -6.59 |
  | `leduc:ranks=9+mistake:10:0.5` | -6.91 | **-14.16** | -8.92 | -7.42 | -7.35 |
  | `goofspiel:6:order=fixed`, 5,000 | | **-15.00** | -8.52 | **-15.00** | -14.98 |

  It keeps `goofspiel:6:order=fixed` and fixes the games the pace lost: on `leduc:bets=2-2`
  its restarts go on to iteration 14,732, where UNDO's stop at 886 (`experiments/e18.py
  gap`; every restart is listed in `results/e18-tables.md`). But on some games the shrinking
  through a long gap is what brings restarts back. Under UNDO `duel:seed=51` goes 18,207
  iterations without one (1,792 to 19,999), falling from 2e-7 to 2e-11 meanwhile, then
  restarts to the floor; `leduc:ranks=9+mistake:10:0.5` goes 8,092 (260 to 8,352) before 19
  more restarts take it to 7e-15. Held, both stay near gainp's level. The same shrinking
  through a long gap stalls `leduc:bets=2-2` and revives `duel:seed=51`. Each limit loses a
  game the unlimited pace solves: the cap `goofspiel:6:order=fixed` and
  `leduc:ranks=9+mistake:10:0.5`, the hold `duel:seed=51` (where a cap of 100 never binds)
  and `leduc:ranks=9+mistake:10:0.5`. The hold was not run further.
- **A partial undo.** With `/pace:LO:HI:refund` (new), where g rises above HI the pace gives
  back what it took, by min(g/HI, 1/product), so it never lifts a sum above where it would
  stand without the pace:

  | Rule | Half A | Half B | 14 hard | 69 stalled |
  |---|---|---|---|---|
  | UNDO, refund above 0.4 | 1.17 | 2.11 | 41.6 | 4.48 |
  | UNDO, refund above 1 | 0.813 | 1.50 | 1.47 | 1.82 |
  | Pace with refund above 0.4, not undone | 1.61 | 2.55 | 3.98 | 3.04 |

  A refund above 0.4 solves `signal:seed=554+...` (5e-14) and `leduc:bets=2-2`, but loses
  `duel:seed=24`, `duel:seed=51` and `signal:seed=30` by up to 9 orders. No partial undo beat
  the whole.
- **Growing sums.** Two new flags on the gain: `pooled` fits k as one ratio of running means
  (a pass that barely moves counts for little), and `mass` (E15's) lifts an infoset's
  regrets where g > 2C. Neither helps alone: against gainp the pooled fit is 1.33 and 0.90
  times on the two halves of the 192, and with `mass` 4.5 and 2.7. Under UNDO, with both
  (PMU, `pdcfr+/gainp:10:0.6:mass:pooled/pace:0.1:undo/...`), g is held between the pace's
  0.1 and the lift's 1.2. PMU solves the two games every rule stalls on, `signal:seed=9` (to
  1e-15) and `leduc+noise:0.1:953+skew:2:122` (1e-12), and is 0.734 and 0.712 times UNDO on
  the two halves and 0.028 times on the hard games. But it is 9.5 times behind on the
  stalled games and 10 times behind on 18 of them; on 12 of those its NashConv moves less
  than an order between 5,623 and 50,000 iterations, ending between 4e-9 and 4e-5. On
  `duel:seed=56` (`results/e18/cycle-frozen`) its iterate still moves 2e-4 an iteration at
  10,000, against 5e-9 under UNDO, at a NashConv of 4e-5, with pace products down to 7e-12.
  Capping its pace at 100 brings 6 of the 12 to 1e-14 or below and loses `leduc+noise` again
  (3e-7). PMU was also more than an order behind on 6 of the first 10 fresh big games (by
  1.8 to 8.6 orders), and on the 4 big games it finished (`liars-dice:sides=7` from 1.6e-15
  to 4e-4), so those runs were stopped; on pokesim's e8 it lifted 82 million times and
  shrank 25 million in 3,000 work. Sums can be grown, but not safely: the lift and the pace
  pull against each other.
- **Without restarts**, on the 192 at 5,000 iterations, against PDCFR+ with gainp:

  | Rule | Half A | Half B | 10x behind gainp (A, B) |
  |---|---|---|---|
  | PDCFR+ | 1.59 | 1.56 | 14, 14 |
  | PDCFR+ + gainp + pace 0.1 | **0.725** | **0.539** | 5, 4 |
  | the same with a refund above 0.4 | 1.94 | 1.19 | 9, 9 |

  The pace helps without restarts too, though less than with them (with restarts UNDO is
  0.58 and 0.39 times gainp); over pokesim's endgames it added little (1.4e-6 against 1.5e-6
  at 3,000 work, E17).
- **pokesim's endgames**, at 3,000 work (`experiments/e18_endgames.py`, pokesim-mccfr
  rebuilt against this crate):

  | Rule | e8 | e9 | e10 | Geometric mean |
  |---|---|---|---|---|
  | R + gain 10:0.3 (E15) | **4.7e-7** | 1.7e-8 | 9.1e-6 | 4.2e-7 |
  | UNDO (E17) | 2.1e-6 | 2.1e-14 | 3.5e-6 | 5.4e-9 |
  | PMU | 2.0e-6 | 3.6e-10 | 3.6e-6 | 1.4e-7 |
  | UC | 2.4e-6 | **8.3e-15** | 3.5e-6 | **4.1e-9** |

  UC matches UNDO: on e10 the cap never binds (the two runs are the same to the last digit),
  and on e9 it ends 2.5 times lower. PMU leads at 1,000 work (1.1e-6 over the three, against
  2.7e-6) and falls behind after, to 3.6e-10 on e9.
- **What changes.** Nothing in the defaults: UNDO stays the rule for long runs, in the crate
  `--restarts --gainp 10:0.6 --pace 0.1:undo`. On the lab's small games UC
  (`.../pace:0.1:undo/pacecap:100/...`, `--pace-cap 100`) is better and never 10 times
  behind, and it matches UNDO on pokesim's endgames, but it is 2.0 and 5.8 times behind on
  the two sets of big games, where some games need the pace to shrink further than a
  hundredfold between restarts (`goofspiel:6:order=fixed`, `leduc:ranks=9+mistake:10:0.5`).
  The new options (`/pacecap`, `/pacehold`, `:refund`, `:pooled`) stay as tools. What is
  open is telling where shrinking through a long gap revives the restarts (`duel:seed=51`,
  `leduc:ranks=9+mistake:10:0.5`) from where it stalls them (`leduc:bets=2-2`) or slows the
  run (`duel:seed=24`): the bets=2-2 record suggests the harm runs through the prediction
  scale, which falls as g rises.

### Where the pace's late shrinking helps and where it harms (E19)

E18 left one question open: why shrinking through a long stretch without restarts brings
restarts back on some games (`duel:seed=51`, `leduc:ranks=9+mistake:10:0.5`) and stalls them
on others (`leduc:bets=2-2`) or slows the run (`duel:seed=24`). `experiments/e19.py` records
cycle windows inside those stretches and runs the two rules below; `analysis/e19.py` writes
`results/e19-tables.md`. UNDO is still
`pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse`, and UC is
UNDO with `/pacecap:100` (E18).

- **Three kinds of shrinking.** Recorded inside the stretches (13 windows of 50 or 100
  passes under gainp and UNDO, `results/e19-cycles`, git-ignored), the pace shrinks in three
  ways:
  - *A crawl at the floor, with k near 0* (`leduc:ranks=9+mistake`, 1,000 to 4,000
    iterations). 15 or 16 infosets shrink 8 to 19 orders in 50 passes, all told. Their
    median g is 1e-5 and 4e-9, below LO on every pass of the window, and their sums hold
    about one pass's regret: the floor stops each shrink there. They swing by 0.25 a pass
    (the change in σ summed over actions), in two-cycles with the other player. The gain
    sees no self-feedback in such a swing, since what changes an infoset's regrets is the
    other player: each pass's projected slope comes out above 0, its k is 0, and the
    running mean of k decays by a tenth a pass (to 6e-24 at 1,001 on one of them).
  - *A crawl just under LO* (`duel:seed=51`, 3,000 and 6,000). Two to six infosets at a
    time shrink, most by factors above 0.999, at the floor, in streaks of 10 to 54 passes.
    No product is below 0.073 in the four windows from 3,000 to 16,100.
  - *Dips* (`leduc:bets=2-2` at 1,500 and 10,000, `duel:seed=24` at 3,000,
    `leduc:ranks=9+mistake` at 7,000). One to seven infosets shrink by g/LO in streaks of
    one to four passes, each time by 0.5% to 10% (k's running mean falls by at most a tenth
    a pass, so g cannot fall far below LO before the pace acts). Their median g is 0.15 to
    0.4, below LO on 3% to 10% of passes; their k swings 8 to 24 times within the window,
    and their sums hold 25 to 99,000 passes' regret (`duel:seed=24`'s one, 8).
- **How dips stall `leduc:bets=2-2`.** At 10,000 iterations gainp has its infoset 254 at
  σ0 = 0.1346, unmoving, with k fixed and g 0.041. Under UNDO it swings between 0.271 and
  0.295 with a period of about 19 passes. Its k follows the swing over 1.4 orders, and g
  goes from 0.1 to 1.5: each trough puts g below LO for a few passes, and the pace shrinks
  the sum by g/LO. Only a restart takes a shrink back, and none comes after 886, so these
  shrinks add up: its product is 0.011 at 1,500, 1.3e-6 at 10,000 and 1.1e-11 at 20,000.
  Each one raises g, and with it the swing. The run stays at about 1e-5 from 3,000
  iterations to the end.
  - *Correction (2026-12-21; topic 10's follow-up 4, `results/f10-dip.md`):* over a 400-pass
    UNDO window at 10,000, 254's swing peaks at passes 20, 43, 95, 156 and 215, so its main
    period is about 55 passes (64 on the copy scaled by 1.0000000001). "About 19" was the
    spacing of the first two peaks in a 100-pass window. The swing damps over the 400 passes.
    254's regret change comes from three opponent infosets (16, 144 and 1); no one of them
    explains more than 41% of it.
- **Waiting before shrinking.** `/pacewait:N` (new, lab only) lets the pace shrink an
  infoset only once its g has been below LO for N passes in a row. The streak counts passes
  the floor stops too, so the floor crawl still shrinks. A wait of 30 fixes
  `leduc:bets=2-2` (-4.96 to -15.00 at 50,000; restarts go on to 3,246, and infoset 254
  ends at σ0 = 0.1346 with its product at 1) and keeps the games that need the shrinking:
  `duel:seed=51` (-15.00), `leduc:ranks=9+mistake` (-14.44) and `goofspiel:6:order=fixed`
  (-15.00). A wait of 10 still shrinks infoset 254 to 5.4e-6 by 10,000, after streaks of 10
  low passes, and loses the game. But the waits lose where short shrinks are needed or
  long ones harm. `duel:seed=53`, which UNDO and UC solve between 50,000 and 100,000
  iterations, stays at gainp's level (-7.24) under both. On `duel:seed=24` the wait of 30
  still shrinks all four infosets (two of them to 1.8e-7 and 1.3e-9) in crawls of more than
  30 passes; at 10,000 their g is 2.3 to 3.5 with θ = 0 and they still move, 5e-4 to
  2.6e-3 a pass, where gainp's have stopped. On the 14 hard games the waits of 10 and 30
  are 1.6 and 1.9 times behind UNDO (8 and 10 times behind UC), on the 69 stalled 1.2
  times, and on the 192 level with it (0.84 and 0.90 on half A, 1.14 and 1.00 on half B).
  How long g stays low does not tell help from harm.
- **A cap that spares where the gain sees no self-feedback.** The other split the records
  suggest is k itself: the floor crawl the big games show has k near 0, and the harmful
  shrinking in the sensitive games happens where k is measurable and later swings
  (`bets=2-2`) or rises past the cycling threshold (`duel:24`). `/pacecap:CAP:FREE` (new,
  lab only) holds the cap only for shrinks where g is FREE or more and lets the pace shrink
  without limit below it; those shrinks count in the product, so after them the cap still
  holds wherever g is FREE or more. FREE was set at 0.001 on two of the big games
  (`leduc:ranks=9+mistake`, one of the fresh 18, and `goofspiel:6`, one of the six); 0.01
  keeps less of them (-8.32 and -14.44). With FREE 0.001 (UCF,
  `pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001` + the restarts):

  | Set | UCF against UNDO | UC against UNDO | UCF against UC |
  |---|---|---|---|
  | Half A of the 192 | 0.964 | 0.959 | 1.01 |
  | Half B | 0.729 | 0.755 | 0.965 |
  | 14 hard, 100,000 iterations | 0.209 | 0.193 | 1.08 |
  | 69 stalled, 50,000 | 0.660 | 0.659 | 1.00 |
  | 18 fresh big games | 1.45 | 2.02 | 0.718 |
  | Six big games | 0.174 | 5.76 | 0.0302 |

  It is never 10 times behind UC, and 10 times behind UNDO only on
  `leduc:ranks=9+mistake`. On the seven sensitive games and `duel:seed=53` it is UC to two
  decimals: there the cap binds only where g is 0.01 or more. It keeps `goofspiel:6`
  (-14.90; UNDO -15.00, UC -8.52) and solves `liars-dice:sides=8` at 10,000 iterations
  (-15.00; UNDO -10.16, UC -12.21; not used to set FREE). `leduc:ranks=9+mistake` is half
  kept (-10.86; UNDO -14.16, UC -8.92), with a gap of 41,000 iterations without a restart
  (4,305 to 45,364): that game needs shrinking deeper than 100 times where g is above 0.001
  too, likely its dips (g near 0.15 at 7,000). Without it the fresh 18 are level with UNDO
  (0.95; UC 1.03); five Leduc variants lose 0.3 to 1 order, as under UC, and
  `goofspiel:6:info=winners:payoff=points` gains 1.35.
- **What changes.** (Since 2026-12-24 UC is the recommended rule instead, see `--pace-cap`
  above.) UCF is the best all-round rule in the lab: it has UC's gains on the
  small and stalled sets and more than UNDO's on the big six, and it loses only one game by
  orders (`leduc:ranks=9+mistake`). The crate has it as `--pace-cap 100:0.001`
  (`FullWidth::with_pace_cap_free`; the check-for-check test against the lab matches its
  counts). On pokesim's endgames at 3,000 work (`experiments/e19_endgames.py`,
  `results/e19-endgames.md`) it is UC on e9 and e10 to the last digit, so no shrink there
  has g below 0.001 where the cap would bind, and on e8 it ends at 3.3e-6 (UNDO 2.1e-6, UC
  2.4e-6). Over the three it is 0.85 times UNDO (4.6e-9 against 5.4e-9; UC 4.1e-9): level.
  The waits are rejected. Open: what `leduc:ranks=9+mistake` needs beyond the floor crawl,
  and whether FREE is better tied to k's history than to g at the moment of the shrink.

## Limitations

- Exact best response assumes perfect recall and every chance event in `chance_outcomes`.
  Skulls rolls its random card loss inside `take_turn`, and is far too big anyway.
- Memory limits the big games: with the default store each infoset costs a few hundred bytes
  across the two tables. Skulls touches thousands of infosets a traversal (about 1.3 GB after
  5,000 traversals). `--store compact` and `--strategy-dir` cut that to 50–80 bytes an
  infoset in RAM (about 220–320 before, on pokesim's L4 and L5); the regrets themselves still
  have to fit. The old RocksDB provider is still
  in `src/regret/rocksdb_regret_provider.rs`, commented out.
- MCTS maps rewards from [-1, 1] to [0, 1] for UCT; poker rewards in chips are wider than that.

Made with _ in _
