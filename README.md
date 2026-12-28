# rust_mc_cfr, the lab

Programs that work out how to play small two-player games of hidden information, such as simplified poker and liar's dice, so that no opponent can gain much. The method is counterfactual regret minimization (CFR): the program plays against itself many times and shifts toward the moves it regrets not having made. The lab compares versions of CFR and measures exactly how far each is from perfect play. Python scripts beside it study small neural networks on the same games.

## Build and run

You need Rust through rustup. `rust-toolchain.toml` picks the version, and there are no other dependencies.

**The trainer** runs one game, by default with sampling and on all processor threads:

```
cargo run --release -- kuhn
cargo run --release -- leduc --iterations 20000000 --eval-every 2000000
cargo run --release -- --help
```

**The lab** runs many small jobs side by side, one thread each, and is the one to use for comparisons:

```
cargo run --release --bin lab -- info kuhn leduc
cargo run --release --bin lab -- run --games leduc --algos cfr,dcfr --est full --steps 1000
cargo run --release --bin lab -- --help
```

- `run` does every combination of the games, rules and seeds it is given. With `--out FILE` it appends to a CSV file and skips runs the file already holds.
- The other commands are `info`, `export`, `features`, `trace`, `probe`, `punish` and `cycle`. `--help` explains all but `cycle`, which is described above `fn cycle` in `src/lab/cli.rs`.
- The lab reports *NashConv*, what both players together could gain by answering perfectly. The trainer also prints *exploitability*, which is half of it.
- `cargo test --release` runs the tests. After a change of folder or Rust version, `python experiments/after_move.py` (with `cfr-lab`, see below) checks that fixed calls still give the same numbers.

## Which rule to use

Below, `lab` stands for `cargo run --release --bin lab --`.

| You want | Call |
|---|---|
| A rough answer, tree fits in memory | `lab run --games GAME --algos pdcfr+/guess:cur:1:0.5 --est full --steps N` |
| An exact answer, tree fits in memory (the rule *UC*) | `lab run --games GAME --algos pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse --est full --steps N` |
| Time for only a few full passes: sample | `lab run --games GAME --algos dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10 --touches N` |
| The same, if a traversal that tries every move doesn't finish | as above, with `--est os:0.6+even:all/predict` |

`--steps` counts iterations (with `--est full`, one pass over the tree for each player), `--touches` counts visited nodes. The lab always holds the whole tree in memory. For larger games there is only the trainer's sampling, and none of this was tested there.

UC in the trainer:

```
cargo run --release -- leduc --full-width --algorithm pdcfr+ --restarts --gainp 10:0.6 --pace 0.1:undo --pace-cap 100 --iterations 5000
```

UC is recommended since 24 December 2026, the sampled rule since 26 December. Older scripts and result files may mean an earlier rule by "recommended". The sampled rule is for tables only, not for networks. Evidence and weak spots: in the log for [exact](docs/experiment-log.md#algorithms) and [sampled](docs/experiment-log.md#the-lab) runs, and in the wiki for [exact](../../wiki/rules/ucf.md) and [sampled](../../wiki/rules/sampled-rule.md) ones.

## Games

A name is a family, then settings after colons, then changes to the finished game after plus signs.

| Name | Game |
|---|---|
| `kuhn`, `leduc` | The two standard small poker games |
| `leduc:ranks=9` | Leduc with nine ranks. Other keys: `suits`, `rounds`, `bets`, `cap`, `ante` and more |
| `liars-dice:sides=4:dice=1-2` | Liar's dice, four-sided dice, one die against two |
| `goofspiel:4:order=random` | Goofspiel with four cards and a random prize order |
| `signal:seed=63`, `duel:seed=24`, `matrix:seed=1` | Random games, the same for the same seed |
| `leduc+noise:0.1` | Leduc with a little noise on every payoff |
| `file:PATH` | A tree written by `lab export` |

The full list of games and changes stands at the end of `lab --help`, and in the code in `src/lab/games/mod.rs` and `src/lab/transform.rs`. The wiki explains the [families](../../wiki/games/families.md).  The trainer has a shorter list of its own, without settings.

## What lies where

| Place | What |
|---|---|
| `src/` | The trainer (`lib.rs`, `cfr.rs`, `full_width.rs`), its games (`game/`), the exact best response, and the lab (`lab/`; the update rules are in `lab/solver.rs`) |
| `examples/` | Small Rust programs for single topics, named after them |
| `experiments/` | Scripts that start runs and, for later topics, read them |
| `analysis/` | Scripts that turn results into tables, for the experiments and the topics up to 35 |
| `results/` | Tables (`.md`), verdicts (`.json`), small `.csv` files and gzipped sweeps (`.csv.gz`) are in git. Raw sweeps, `*-parts/` folders and most logs are not |
| `F:/claude-hdd-scratch/rust_mc_cfr-lab/` | Large data, one folder a study: stored games, trained networks, pinned programs |
| `../../topics/batch-NN/` | Plans and results of the numbered topics and of the follow-ups |
| `../../wiki/` | The conclusions. Start at its [main page](../../wiki/README.md) or [how to run things](../../wiki/how-to-run.md) |

**Names in `experiments/`, `analysis/` and `results/`:**

| Prefix | Study | Kind |
|---|---|---|
| `e1` to `e19` | The early experiments, described in the log | Runs of the Rust lab |
| `t01` to `t108` | Topic of that number | Up to 44 nearly all Rust runs (29 has both). From 45 on mostly networks, with some Rust runs between |
| `f01` to `f16` | Follow-ups to topics 1 to 16 | Rust runs |
| `f1` to `f13` | Follow-ups F1 to F13 of batches 6 to 10 | Both |
| `b11` to `b16` | Batch of that number, often with its follow-up: `b12_f18` | Mostly networks |
| `n10`, `n16`, `audit`, `det`, `rep`, `stab` | Two trial rules, and checks of rounding and repeatability | Rust runs |

`f10` to `f13` mean two things. The first lines of a script say which study it belongs to, and often which Python it needs. Common endings: `_core` is shared code, `_learn` trains networks, `_run` and `_runs` start the work, `_tests` tests it, and `_recount` counts the result again.

## Two Python environments

| Environment | Has | For |
|---|---|---|
| `~/.venvs/cfr-lab` | numpy, scipy, pandas, matplotlib, no PyTorch | Starting lab runs, reading results |
| `~/.venvs/t29-torch` | PyTorch for the processor, no numpy | Training networks |

Call them directly, for example in Git Bash `~/.venvs/cfr-lab/Scripts/python.exe experiments/NAME.py`. Read the script's first lines before you start it, since many start long runs. Many scripts also hold absolute paths to this folder, to the topics and to F:. The old places still lead here through junctions.

## Rules worth knowing

- **Lab runs repeat exactly** for the same seed, whatever `--jobs` says. Full passes have nothing random in them. The trainer's sampled runs don't repeat: they take fresh random numbers each time.
- **Scoring is precise by default.** Result files from before that take only runs with `--nc plain`.
- **Take a new `--out` file after any change to the code.** A run is known by its settings, not by the program's version.
- **Some games are held back** for later tests. Look at [which games are used up](../../wiki/games/used-games.md) before you test an idea, and enter yours there first.
- **Never overwrite a pinned program.** Many studies keep the exact build they used in the `bin` folder of their data on F:, and later studies call it again.

## The long log

[docs/experiment-log.md](docs/experiment-log.md) is the former README, kept whole: the trainer's options, most update rules (`lab --help` has newer ones), and experiments E1 to E19 with their numbers. Paths in it start at this folder, not at `docs/`. Conclusions from the topics are in the wiki.
