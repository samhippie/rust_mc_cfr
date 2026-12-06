An implementation of Monte Carlo Counterfactual Regret Minimization in rust

It trains strategies for two-player zero-sum games with external-sampling MCCFR,
and measures how close they are to a Nash equilibrium with an exact best response.

## Running

```
cargo run --release -- kuhn
cargo run --release -- leduc --iterations 20000000 --eval-every 2000000
cargo run --release -- liars-dice --iterations 20000000 --algorithm dcfr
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

## Games

| Game | | Infosets | P1 game value |
|---|---|---|---|
| `kuhn` | Kuhn poker: 3 cards, one bet | 12 | -1/18 ≈ -0.0556 |
| `leduc` | Leduc hold'em: 6 cards, 2 rounds, public card | 288 | ≈ -0.0856 |
| `liars-dice` | Liar's dice, one six-sided die each, sixes wild | 24,576 | ≈ -0.027 (from our runs) |
| `ocp` | Gordon's One Card Poker, 13 cards, random dealer | 104 | 0 (by symmetry) |
| `rps`, `matrix`, `double-matrix` | Matrix games | | |
| `tictactoe` | Perfect information | | 0 |
| `skulls` | Skull, 1 skull and 2 flowers each | millions | |

Kuhn, Leduc and Liar's dice follow OpenSpiel's `kuhn_poker`, `leduc_poker` and `liars_dice`.
The tests check the exact best response against OpenSpiel's reference values
(NashConv of the uniform random policy: 0.91667 in Kuhn, 4.74722 in Leduc)
and against Kuhn's known equilibrium.

Typical results on a 32-thread machine with the default settings:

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

Leduc, 20M traversals, exploitability averaged over two runs:

| Batch | `cfr` | `linear` | `dcfr` | `plus` |
|---|---|---|---|---|
| 1 | 0.0045 | 0.0073 | 0.0069 | 0.0068 |
| 100 | | 0.0063 | 0.0067 | 0.0069 |
| 1,000 | | 0.0048 | 0.0056 | 0.0069 |
| 10,000 | | 0.0046 | 0.0057 | 0.0067 |
| 100,000 | | 0.0046 | 0.0045 | 0.0069 |

- Discounting each traversal separately hurts: it weights single noisy samples heavily.
  Batching removes that penalty, but `linear` and `dcfr` only catch up with plain `cfr`; they
  don't beat it here. Batched `linear` was slightly ahead early in the run (0.013 vs 0.016 at 2M).
- `plus` doesn't improve with batching, because it floors regrets after every update, not every
  iteration. CFR+ is known not to combine well with sampling.
- Runs vary by about ±0.001. `profile_value_p1` landing near the game value isn't evidence of
  convergence: a profile can match the game value without being an equilibrium.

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
  them with one cheap mix (`KeyMap`) rather than SipHash. `HashRegretProvider` (`--store channel`) keeps the table
  on provider threads and talks to workers over channels; it's about 10x slower with many
  threads. `RegretConfig` does the discounting; discounts are applied once per iteration,
  catching up lazily on iterations an infoset missed.
- `src/best_response.rs`: exact best response by walking the full tree. For each infoset of
  the best responder, it picks the action with the highest value summed over the infoset's
  histories, weighted by how likely chance and the opponent are to reach them.
- `src/mcts_exploit.rs` (`--mcts N`): approximate best response with MCTS against the fixed
  strategy, for games too big to walk (Skulls). It can miss the best response, so it tends to
  underestimate exploitability.
- `src/lib.rs`: the command-line driver. Worker threads take iteration numbers from a shared
  counter and stop at a barrier for each evaluation.

Other crates can use it as a library: implement `game::Game` for their game, then call
`parse_args` and `train` (the same driver as the command line), or use `cfr` and
`best_response` directly. The Pokémon engine in `../pokesim` does this.

## Limitations

- Exact best response assumes perfect recall and every chance event in `chance_outcomes`.
  Skulls rolls its random card loss inside `take_turn`, and is far too big anyway.
- Skulls uses a lot of memory: each traversal touches thousands of infosets (about 1.3 GB
  after 5,000 traversals). The old RocksDB provider for this is still in
  `src/regret/rocksdb_regret_provider.rs`, commented out.
- MCTS maps rewards from [-1, 1] to [0, 1] for UCT; poker rewards in chips are wider than that.

Made with _ in _
