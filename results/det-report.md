# Determinism: `--jobs` dependence and `lab punish` vs `lab run`

Both problems have one cause. On x86-64 Windows the **main thread runs with the x87 FPU's
precision control at 64 bits (control word 0x37F), and every thread the program starts runs at
53 bits (0x27F)**. The C runtime's `exp`, `powf`, `exp_m1` and `ln_1p` (which `f64::exp`,
`f64::powf` and the rest call) read that setting. For the same input they can return results
one unit in the last place apart, depending on which thread calls them. So any number the lab
computed with those functions depended on the thread that computed it:

- **`--jobs`**: the duel generator's chance probabilities (`Rules::moves`, a logistic with
  `exp`) are computed while the tree is walked. `--jobs 1` walks the whole tree on the main
  thread. `--jobs 2`–`5` walk the top levels on the main thread and the subtrees on workers.
  A large `--jobs` on a small game never reaches its 16 × jobs subtrees, so it falls back to a
  main-thread walk. The tree's chance probabilities therefore depended on `--jobs`.
- **`lab punish`**: it solved on the main thread. `lab run` always solves on job threads.
  PDCFR+'s discounts (and UCF's other parts) use `powf`, so the two runs part ways a few
  iterations in.

The lead (node order in `br::Tree::build_parallel` depends on the thread count) is true of
`br::Tree`, but it does not reach the lab: `GameTree::from_game` renumbers the nodes into
preorder, edges in action order, so the lab's tree has the same order for any thread count. A
tree built several times on one thread is byte-identical for 1, 2, 4 and 8 threads.

## Evidence

1. **The trees differ between processes, not within one.** `lab run` with UCF on
   duel:seed=56 at 300 iterations scores 2.3055e-5 with `--jobs 1, 6, 7, 8, 12, 16` and
   2.3006e-5 with `--jobs 2, 3, 4, 5`. The first checkpoint (iteration 3) already differs in
   the last digit: 4.8530442781388336e-2 against 4.853044278138835e-2. Inside one test
   process the same build-and-solve gives the `--jobs 4` answer for every thread count.
   (The test harness runs tests on spawned threads, never on the main thread.)
2. **The cause is the main thread against a spawned thread.** A scratch binary built
   duel:seed=56 with 1 thread on the main thread and again on a spawned thread. 13 chance
   probabilities differ, the first at edge 60: 2.6114921676455716e-1 against
   2.611492167645571e-1. The 4-thread build from the main thread matches the spawned one,
   because all of its `moves()` calls run on workers.
3. **`exp` itself.** One `#[inline(never)]` function, the same 2,000 inputs: 316 results
   differ between the main thread and a spawned thread. The order of the calls doesn't matter,
   nor does the spawned thread's stack size. The x87 control word reads 0x37F on the main
   thread and 0x27F on spawned threads. With `fldcw` setting the main thread to 0x27F, or a
   spawned thread to 0x37F, the differences drop to 0 for every function. Of the functions
   checked, `exp`, `powf`, `exp_m1` and `ln_1p` depend on the setting, on 7–50% of inputs.
   `ln`, `log10`, `log2`, `exp2`, `sin`, `cos`, `tan`, `tanh`, `atan`, `sinh`, `cbrt`,
   `sqrt`, `hypot` and `powi` don't. Where they differ, the 64-bit setting was the correctly
   rounded one in the case checked: exp(7.26614) = 1431.01605654479942…, and the main thread
   returned …79931 while the worker returned …79954.
4. **Where the runs first part:**
   - `--jobs`: the trees differ before iteration 1 (the chance probabilities, by one ulp). The
     NashConv then differs from the first checkpoint, in the 16th digit, and the gap grows:
     at 3,162 iterations 4.2e-6 against 4.1e-7. That is the −6.35/−7.26 split at 5,000 in
     results/t16-tables.md. duel:seed=56 is a game whose path UCF's restarts and pace
     amplify; most games absorb a one-ulp change.
   - `punish` against `run`: the same tree, solved at the two precisions. The current strategy
     first differs at **iteration 9** under PDCFR+ (leduc, kuhn:6+skew:2:422) and at
     **iteration 21** under UCF (duel:seed=56). Under CFR+, which calls no `powf`, punish and
     run agreed bit for bit before the fix. Before the fix, leduc PDCFR+ at 500 gave
     3.2697100902407683e-3 from run and 3.2697101402505285e-3 from punish.

The lab's other candidates are clean. `runner::punishability` splits infosets into fixed
chunks of 64, independent of `--jobs`. `run_all` and `parallel` collect results by index. The
only HashMaps hold lookups, and nothing iterates them into a sum.

## The fix

New module `src/fp_mode.rs` with two guards. Each sets only the precision-control bits of the
thread's x87 control word, runs a closure, and puts the old word back on drop (also on a
panic). On other platforms both are no-ops: every thread there has the same setting.

- `fp_mode::building`: 64 bits, the main thread's setting. Used by `games::build` (rule
  generation, transforms, the walk) and by `br::Tree::build_parallel` (the top part and every
  worker).
- `fp_mode::solving`: 53 bits, the setting of every thread a program starts. Used by
  `runner::run`, `run_all`'s and `parallel`'s job threads, `final_profile` and
  `punishability`. On job threads it changes nothing.

Why these two settings: they reproduce what the bulk of the recorded results already used.
`lab run` always solved on job threads (53 bits), at every `--jobs`. `lab run`, `info`,
`export` and `punish` always generated rules and applied transforms on the main thread (64
bits). `--jobs 1` walked the whole tree there too. So **`lab run --jobs 1` results are
unchanged, bit for bit**. Putting everything at 53 bits would also have changed rule
generation (duel's `spread` uses `powf`), and so about half of all duel trees at every
`--jobs`.

No other code changes. The tree order and the parallel build are untouched, so the build is
as fast as before (the guard is two instructions per call). The help text now says that
results don't depend on `--jobs`, and that `lab punish` follows `lab run`'s trajectory.

Files: `src/fp_mode.rs` (new), `src/lib.rs` (the module), `src/best_response.rs`
(`build_parallel_with`), `src/lab/games/mod.rs` (`build`), `src/lab/runner.rs` (`run`,
`run_all`, `parallel`, `final_profile`, `punishability`, tests), `src/lab/cli.rs` (help
text), `.gitignore` (the gzipped det CSVs).

## Tests (cargo test: 186 pass, 182 before plus 4)

- `fp_mode::tests::each_phase_gets_one_answer_on_any_thread`: each guard gives one `exp`
  answer on the calling thread, on a spawned thread and nested, and the control word comes back.
- `runner::tests::trees_dont_depend_on_the_threads_that_build_them`: 9 games, 5 duels (one
  with a transform), 2 skew transforms, signal and kuhn. Each is built with 1, 2, 4 and 8
  threads, called from a thread at 64 bits (as the main thread), at 53 bits and from a new
  thread. Every build is byte-identical to the 1-thread build.
- `runner::tests::runs_dont_depend_on_the_thread_count_or_thread`: UCF for 200 iterations on
  duel:seed=56, duel:seed=64 and kuhn:6+skew:2:422. Every checkpoint's NashConv (average and
  last iterate) is bit-identical across trees built with 1/2/4/8 threads, when run from a
  64-bit thread, and through `run_all` at 1 and 3 jobs.
- `runner::tests::punish_solves_as_run_does`: `final_profile` (punish's solve), called from a
  64-bit or a 53-bit thread, gives the same answer and last-iterate NashConv, bit for bit,
  as `run` (leduc PDCFR+, duel:seed=56 UCF).

All three runner tests fail when the two guards are switched off, as they would have on the
old code. The 64-bit/53-bit callers are test-only helpers that the switch doesn't touch.
`cargo clippy --all-targets` gives the same 37 warnings as HEAD, none in the new code.

## What changes in past results (`experiments/det_compare.py`, results/det-*)

UCF, full passes, 1,000 iterations, on the mixed set's 39 duels and 9 controls (kuhn, leduc,
4 skew/noise transforms, a liar's dice, signal, matrix). The old binary is HEAD 8e0a1c6's
(target-alt2/lab-head-8e0a1c6.exe); the new binary is this tree's. All runs at below-normal
priority; the whole comparison took under a minute.

- **New binary: `--jobs 1`, `4` and `8` give identical curves on all 48 games, and they are
  identical to the old `--jobs 1`** on all 48.
- **Old `--jobs 4` (the default): 14 of 39 duels change, and no control.** At 1,000 the
  change in log10 NashConv has median 0.088 and mean 0.93; 10 exceed 0.01 and 7 exceed 0.1.
  The largest is duel:seed=42: −4.47 at old `--jobs 4`, −15.0 at old `--jobs 1` and in the
  new binary. Others: duel:seed=51 −3.99 → −4.71, duel:seed=35 −5.43 → −6.27, duel:seed=4
  −11.97 → −11.53, duel:seed=10 −4.47 → −4.33, duel:seed=65 −4.84 → −4.71, duel:seed=38
  −4.85 → −4.98. The other 7 change by less than 0.05, some only in the last bits.
- **Old `--jobs 8`: 9 of 39 duels change**, median 0.13, max 0.73 (duel:seed=51). Those
  trees were big enough for an 8-thread split; the small ones fell back to a main-thread walk.
- **Which runs**: `lab run` on duel games (including duel+transforms) made with `--jobs`
  2–5, or with a larger `--jobs` on duels big enough to split. In the sample about a third of
  duels change. Non-duel games don't change at any `--jobs`; transforms already ran on the
  main thread in `lab run`. The topic drivers pick `--jobs` in different ways: t16's
  `jobs()` uses 1–8 by machine load, and others use 1, 2, 4 or `JOBS`. Past duel results
  therefore mix the two tree variants, which explains t16's note that half B repeats E19
  exactly on 94 of 96 games but not on duel:seed=56 and duel:seed=64. A duel result changes
  only if it was made at a `--jobs` that split the tree.
- **`lab export` / `lab info`** (built as `--jobs 4`): the exported trees of the same 14
  duels change (results/det-trees.csv). Any `file:` tree exported earlier from those duels is
  the old `--jobs 4` variant.
- **`lab punish` (all topic 11 punish results)**: these change, because the solve now
  follows `lab run`. On 8 games at 1,000 iterations, all 8 give a different NashConv from
  before, and every new one equals `lab run`'s bit for bit. Examples: duel:seed=35 answer
  2.99e-6 → 5.35e-7, leduc 2.80e-4 → 2.61e-4, signal:seed=5 1.39e-4 → 1.25e-4. The
  per-infoset punishability values move by a relative 3e-11 to 0.6 at most on 4 games
  (duel:seed=12, kuhn:6+skew, duel:seed=56, duel:seed=64), and by far more on some rows of
  duel:seed=35, leduc and signal:seed=5 (max relative change 22, 102, 33). On leduc+skew the
  set of rows above the reach cutoff changes.
- **`lab trace`, `lab cycle`, `lab features`**: these built their games on job threads, so
  rule generation, transforms and walk all ran at 53 bits. Duel and skew games now get the
  `lab run` tree. trace at 500 iterations changes on all 5 such games tried; leduc+skew's
  final log10 NashConv moves from −3.521 to −3.538, the duels only in late digits. Old trace
  disagreed with old `lab run` on these games; new trace equals new `lab run`. `lab features`
  output, at 7 significant digits, didn't change on the 6 games tried.
- **Unchanged**: every `lab run` result made with `--jobs 1`; every `lab run` result on a
  non-duel game; `lab probe`. Solving always ran on job threads, so no rule's arithmetic
  changed anywhere in `lab run`.

The table of all 48 games is printed by `python experiments/det_compare.py report`.

## Left open

- **`br::Tree`'s own node order** still depends on the thread count, as the lead said. The
  lab doesn't use it directly, but the crate's trainer does: `ExactEvaluator` and
  `FullWidth` use `build_parallel` with `available_parallelism()` threads, and
  `best_response` sums an infoset's histories in node order. The trainer's exact
  exploitability can therefore differ in the last bits between machines with different core
  counts. This is outside the lab and not fixed. The fix would be to graft subtrees in
  preorder, at some memory cost for big trees.
- **Platform and runtime**: results are reproducible on this Windows toolchain. On another
  OS, or with a different C runtime, `exp` and `powf` may round differently, and sensitive
  games (duel:seed=42, 56) would show it.
- The lab's arithmetic is now fixed to the precision each phase used before. Nothing makes
  that independent of the C runtime's implementation.
