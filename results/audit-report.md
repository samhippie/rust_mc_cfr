# Audit: other sources of nondeterminism, and numerical instability

Follows results/det-report.md (commit 5011637). Everything here was measured on this tree with
small runs (48 games of the det set, 1,000 to 20,000 iterations, two threads, below-normal
priority). The tool is a new example, `examples/audit_shift.rs`, which uses the lab as a
library and solves through `runner::parallel` (so with `fp_mode::solving`, as `lab run` does).

**The main tool: rounding replicas.** Adding a constant c to every terminal payoff gives a game
that is the same in exact arithmetic: every regret is a difference of values, and NashConv is
BR_1 + BR_2, where c cancels. So a run on a shifted tree follows the unshifted run's trajectory
up to rounding, and whatever its score does differently is rounding alone. Shifts used: 0,
1e-13, 0.0371, −0.2917 and 0.618 times the payoff range. (`+scale:K` with K = 1 ± 1e-10, which
the CLI already has, does the same for every rule whose thresholds are scale-free; on
duel:seed=42 under UCF, K = 1.0000000001 scores 5.6e-5 where K = 1 scores −2.8e-17.)

## Findings, most likely to move recorded results first

### 1. UCF-type rules turn rounding into differences of up to 10 orders of magnitude

`experiments/audit_shift.py chaos`, `experiments/audit_chaos_report.py`;
results/audit-chaos-1000.csv, audit-chaos-5000.csv. Spread = largest minus smallest score
(log10 NashConv, floored at −15) over the 5 replicas of one (game, rule).

| Rule (1,000 iterations, 48 games) | Games moved | > 0.01 | > 0.1 | > 1 | Mean spread | Max | Rule's 48-game mean across replicas |
|---|---|---|---|---|---|---|---|
| `plus` (CFR+) | 5 | 2 | 0 | 0 | 0.001 | 0.04 | −4.419 … −4.420 |
| `pdcfr+` | 9 | 5 | 4 | 0 | 0.013 | 0.20 | −8.904 … −8.907 |
| `pdcfr+/gainp:10:0.6` | 30 | 16 | 9 | 2 | 0.21 | 7.1 | −8.19 … −8.35 |
| `pdcfr+/gainp:10:0.6/pace:0.1` | 33 | 32 | 19 | 3 | 0.25 | 2.9 | −8.40 … −8.51 |
| `pdcfr+/restart-avg:0.5:1.5/extrapolate:10:10/sparse` | 15 | 13 | 9 | 1 | 0.14 | 4.5 | −10.30 … −10.39 |
| UCF (`…/pace:0.1:undo/pacecap:100:0.001/restart-avg…/sparse`) | 34 | 34 | 21 | 4 | 0.54 | 10.3 | −10.65 … −11.02 |

At 5,000 iterations: UCF 26 games moved, 15 by more than 0.1 and **8 by more than one order
of magnitude** (leduc 5.75, signal:seed=5 7.38, duel:seed=24 2.97, duel:seed=65 2.84, …); its
48-game mean ranges over −12.60 … −12.83. PDCFR+ at 5,000: largest spread 0.07, mean stable
to 0.002.

What that means for comparisons: two replicas of UCF, compared as two rules would be, differ
in the 48-game mean by up to **0.375 (1,000 iterations) and 0.229 (5,000)** (standard
deviation of the mean 0.15 and 0.11), and one is "ahead by more than 0.1" on up to 8 games and
"behind" on up to 10. Per-game standard deviation over replicas: median 0.04 (1,000) and 0.01
(5,000), mean 0.25 and 0.24 — a few games carry most of it. For PDCFR+ and CFR+ the same
numbers are 0.003 and 0.001. The det report's duel:seed=42 (−4.47 vs −15.0) is this: under
UCF its replicas score −15.0, −4.7, …; under PDCFR+ all score −4.32.

**Inherent or an unstable formula?** Both parts are visible in
`audit_shift diverge` (results/audit-diverge-1000.csv.gz, `experiments/audit_diverge_report.py`),
which runs the unshifted and the 1e-13-shifted game in lockstep and tracks the largest gap
between their current strategies:

- The gap grows exponentially in the early iterations under every rule, including the plain
  ones: under CFR+ on leduc it passes 1e-10 at iteration 57 and 1e-2 at 135, and the last
  iterates end 0.87 apart; under PDCFR+ on duel:seed=57 it reaches 1e-6 at 53. That is the
  dynamics (positive Lyapunov exponent while the iterates move), not a formula.
- PDCFR+ then contracts (gap 1e-8 at the end) and CFR+'s average washes the iterate out, so
  their scores barely move. The rules with discrete, history-dependent decisions don't: the
  pace's crawl test (g < LO), the cap and its FREE test (g < 0.001), the restart accept test
  (gap ≤ 0.5 × anchor, iterate < candidate), `/stable`'s support threshold (1e-6) and the
  extrapolation's choice. Once the grown gap flips one decision the runs part for good: on
  duel:seed=42 with the pace alone the gap is 1e-6 at 126 and jumps to 1e-2 at 230, the
  iteration at which the two runs' shrink counts first differ. `/gainp` alone (no discrete
  decision but its min/clamp kinks) keeps some games from contracting (liars-dice: 7.1).
- I looked for a single bad formula and didn't find one: no pace shrink in 131,142 (UCF,
  48 games, 1,000 iterations; results/audit-shrinks-1000.csv.gz) was triggered by a
  rounding-level gain (smallest g at a shrink 1e-9; the discontinuity at g = 0+, where a
  shrink jumps from none to RATE, is never reached by noise), and the gain's `square > 1e-18`
  cut-off sits where the fitted k still has relative noise below about 1e-6. The restart
  extrapolation is a large rounding amplifier (recorded `spread`, the sum of |weights|, has
  99th percentile 2e4–8e4 and maximum 1.1e5 in results/e12-*-events; the ridge allows a
  condition number near 1e10), but its candidates are checked exactly, so it only adds to
  the sensitivity.

**Size**: any single (game, rule) score of a rule with gain, pace or restarts carries a rounding
uncertainty of typically 0.01–0.1 and sometimes several orders of magnitude; differences in
mean log10 NashConv below about 0.3 on ~50 games, and per-game ahead/behind counts below about
10, are within what two copies of one rule produce. CFR+, PDCFR+ and the other rules without
those parts are not affected at that level.

**Proposed (not applied, would change no number but how they are read)**: score such rules
on R rounding replicas (`GAME+scale:1.0000000001`, `…0.9999999999`, …, already possible; or a
new `+shift:C` transform, which is exact for every rule including the absolute `/chop:K:abs`
and `/mi` levels) and report the median and spread; judge rule differences against the
replica spread. Making the decisions themselves smooth (hysteresis or tolerance on the crawl,
FREE and accept tests) would change every result and is a research question.

### 2. NashConv's rounding floor is above the 1e-15 score floor on most games

NashConv = BR_1 + BR_2 cancels two values of the game's size. `audit_shift noise`
(results/audit-noise-1000.csv, audit-noise-5000.csv) evaluates one profile on 9 shifted trees:
the standard deviation of the evaluated NashConv is **about 4e-17 × payoff range (median),
up to 1.4e-16 × range**; leduc (range 26) about 1.3–2.0e-15, signal:seed=5 (range 20) up to
2.8e-15, with spreads up to 9e-15. Evaluated values are negative on 5 of the 48 games for some
shift. In the recorded files (every results/*.csv.gz but t11-*, `experiments/audit_floor_scan.py`)
5,190 average and 19,270 last-iterate NashConvs are negative, down to −1.28e-15, and 385,321
rows (16%) have min(average, last) below 1e-15.

Scoring is log10(max(min(nc, nc_last), 1e-15)), with the floor in absolute terms. On 131 of
the 192 mixed-set games (range above about 2.4) three standard deviations of noise exceed
1e-15. `experiments/audit_floor.py` counts final scores that lie between the floor and 3σ
(σ = 1.4e-16 × range, the largest measured; with the median σ in brackets): t15-mixed 168 of
1,536 = 10.9% (2.9%), e19-mixed 11.5% (4.0%), t09-mixed 3.8% (1.5%), t16-mixed 1.8% (0.8%).
Those scores, between −15 and about −14.4 (range 26) or −13.4 (range 200), are noise, and
min(average, last) takes the lower of two noisy values, a small optimistic bias there. A
negative NashConv such as duel:seed=42's −2.78e-17 is floored to −15, which is right as a
category ("converged to rounding"), but it can't separate 1e-16 from 1e-15 on small-range games
or 1e-15 from 1e-14 on large-range ones.

**Proposed (not applied: it changes reported tables)**: floor relative to the payoff range,
for example score log10(max(best, 5e-16 × range)), or score best / range floored at 1e-15 as
analysis/e12.py's stalled-games section already does. The restart checks' own floor
(`Renewal::floor` = 1e-15 × range) is 7–25× above the measured noise, so restart decisions are
not made on noise: clean.

### 3. `lab punish`: punishability at low reach is rounding noise

`runner::punishability` (src/lab/runner.rs:612–656) takes the rate as
ΔBR / (eps × own reach × size) with eps = 1e-4. ΔBR's rounding is about eps_machine × |value|,
so the rate's relative noise is about 2e-12 / own reach. Measured on the 8 det punish games
(UCF, 1,000 iterations; `audit_shift punish`, results/audit-punish-1000.csv), relative spread of
a row's rate over 5 shifted trees:

| own reach | rows | median | max | rows > 1% |
|---|---|---|---|---|
| 1e-9 – 1e-8 | 33 | 15% | 43% | 7 |
| 1e-8 – 1e-7 | 39 | 1.3% | 5.3% | 7 |
| 1e-7 – 1e-6 | 10 | 5e-4 | 2.5e-3 | 0 |
| above 1e-6 | 769 | ≤ 4e-7 | (3 rows near 0: up to 1.2) | 6 |

The free count (rates below `FREE_RATE` = 1e-9) changes with the shift on 5 of 852 rows. The
default `--reach 1e-9` therefore admits rows whose values are mostly rounding. Topic 11 reads
these rows as `/pacepun` signals and as predictors.

**Proposed (not applied: it changes topic 11's rows)**: default `--reach 1e-6`; or move by a
fixed amount in sequence space (eps / own reach, capped at 1) so the change is never tiny; or
compute the directional derivative of the best-response value directly; and compare rates
with FREE only beyond their estimated noise.

### 4. Fixed: `lab features`' M constant was summed in a HashMap's order

src/lab/features.rs:211 (`m_constant`) added sqrt(part size) over a `HashMap`, whose order is
seeded randomly per map, so the sum's last bits changed from call to call (and process to
process). The new test `m_constant_is_the_same_every_time` failed on the old code at once
(leduc m_p2: …3021 vs …3020 in the last bits) and passes now: the map is a `BTreeMap`, so the
sum goes in level order. Effect on recorded output: none seen — features are printed with 7
significant digits, and `lab features` on 6 games prints the same before and after; a one-ulp
change could only flip a 7th digit at a rounding boundary.

### 5. Latent: more than 64 discount exponents in one process makes results order-dependent

src/regret/discount.rs:95–120: `product` uses one of 64 lazily built prefix tables per
exponent, and once all slots are taken falls back to summing the terms directly, which rounds
differently (the module's own test allows 1e-10 relative). Which exponents get a slot depends
on which runs reach `product` first: on thread scheduling and on what else runs in the
process. It affects only runs that call `product` across gaps (sampled estimators, `/local`)
with exponents other than 0, 1 and negative ones. No recorded sweep comes near (e2's grid has
4 such exponents; t06's 3). **Proposed**: an unbounded table cache (8 MB per exponent), or an
error when the slots run out. Not applied: a design choice about memory.

### 6. Latent: the pace's product of factors can underflow, and the undo divide by it

src/lab/solver.rs:2446–2448, 2740, 3274: with `/pacecap:CAP:FREE`, shrinks where g < FREE are
uncapped; the product `pace_factor` falls by up to RATE per pass, and the undo (and `/pacehold`,
`/refund`) compute 1 / product. After about 1,024 uncapped halvings at one infoset without a
restart, 1 / product overflows to inf and the restart sets that infoset's regrets to inf or
NaN. Over 48 games × 20,000 UCF iterations (results/audit-pacemin-20000.csv) the smallest
product reached was 2.5e-3 (duel:seed=42) and no recorded file has a NaN NashConv, so it has not
happened. **Proposed**: keep the product at 1e-300 or above. Not applied: it changes no current
result but it is a behaviour change in a rule's definition.

### 7. Minor: a cap that binds exactly can make a shrink of one ulp

src/lab/solver.rs:2419–2427: where the cap binds, factor = 1 / (CAP × product), which rounds to
1 − 2e-16 about as often as to 1 + 2e-16. Then `factor >= 1.0` fails, the regrets are scaled by
1 − 2e-16 and `paced_down` counts a shrink. 7 of the 131,142 shrinks above. Negligible, but it
feeds finding 1 and inflates `lab cycle`'s shrink counts slightly. **Proposed**: `factor >= 1.0 - 1e-12`
(changes results, so not applied).

## Checked and clean

- **x87 precision guards cover the lab.** Every `exp`, `powf`, `exp_m1` and `ln_1p` the lab
  reaches is inside `fp_mode::building` (duel's rules, the skew transform, the walk) or
  `fp_mode::solving` (discounts, weights, schedules, the guess decay, `checkpoints`' growth
  factor, MMD's softmax, the greedy grid). `Rule::parse`, `parse_estimator`, `parse_clock` and
  `--pace-signal` parsing call none (Rust's float parser doesn't use the FPU's precision).
  `lab info`'s uniform NashConv runs on the main thread unguarded but calls none. The only
  lazily built static is the discount table, first built by a solving caller (and built at
  53 bits in every lab path, so the same on any thread). `trace`, `cycle`, `features`, `probe`
  and `punish` all solve inside the guards.
- **Threads.** The lab starts threads only in `runner::parallel`, `runner::run_all` and
  `br::Tree::build_parallel`, all guarded. The other spawns (`best_response.rs:78`, 317,
  `lib.rs`, the regret stores) are the crate's trainer and call no x87-sensitive function in
  the lab's paths.
- **HashMap/HashSet.** Apart from finding 4, every map in the lab is a lookup (`ids` in tree
  and transform building, `trees`, `SIGNALS`, `finished_runs`, `refines`); nothing iterates one
  into a sum, an order or a tie-break. `best_response.rs`' histories map is iterated but the
  output is sorted by infoset and each element computed alone (trainer only).
- **RNG.** Each lab run seeds `FastRng::from_seed(spec.seed)` (full passes: 0); every draw comes
  from that stream in traversal order. `FastRng::new()` (OS-seeded) appears only in
  `CounterFactualRegret::new`, which the reference engine overrides with `set_seed(spec.seed)`.
  Nothing depends on thread id, time or addresses.
- **Sorts and NaN.** `ir_gamma` and `chop` sort with `total_cmp`; results are put back in order
  by unique index (`sort_by_key`); features' `partial_cmp().unwrap()` only ever sees finite
  values (its range is floored at 1e-12). The evaluator's best action is the first maximum, and
  a tie can't change the value.
- **Inputs and output order.** `--pace-signal` lines are read in file order, repeats last-wins.
  `run_all` appends whole runs in completion order, keyed by run id; every recorded
  results/*.csv.gz (t11-* not read) has exactly one run per (game, engine, rule, estimator,
  batch, seed), so the analyses' order-sensitive pandas steps (default `sort_values` then
  `tail(1)`, `drop_duplicates(keep=…)`) can't pick a row by thread scheduling.
- **Time and load.** Budgets are steps or touches; `--stop` tests NashConv; `seconds` is only
  reported. The drivers' load-dependent `--jobs` no longer matters after 5011637.
- **Accumulation.** Strategy sums with t^5 (PDCFR+) or t^30 (hs schedules) weights don't
  overflow below t ≈ 1e10. Averages that reached the floor in the 50,000-iteration files
  (t16-long, e19-long, e11-long) stay below 1e-15 to the end (largest 8.9e-16), so no drift
  from summing; discount products are checked to 1e-10 relative, table and tail.
- **Division and normalisation.** Every normalisation guards a total of 0 (`normalise_positive`,
  `average_strategy`, `strategy_from`, `restart_from`, `restart_sampled`, `gain`, `pace_update`,
  `apc_alpha`, `adapt`, `fit`, `shrink`, `ir_point`, `weights`' pivots and sum); softmax's
  total is at least 1.
- **f32.** The lab's solver, evaluator and trees are f64. `Game::get_reward` returns f32, so
  `Game`-based games have payoffs rounded to f32 (duel:seed=2's range is 1.3333333432674408,
  f32(4/3)); that is part of each game's definition and the same everywhere. The reference
  engine keeps exponents and epsilon in f32 (a check, not a result).

## Files

- Changed: src/lab/features.rs (`m_constant` sums in level order; new test
  `m_constant_is_the_same_every_time`); .gitignore (`/target-alt3`, the two large audit CSVs,
  kept gzipped).
- New: examples/audit_shift.rs (modes chaos, noise, diverge, pacemin, punish, ranges,
  shrinks); experiments/audit_common.py, audit_shift.py, audit_chaos_report.py,
  audit_diverge_report.py, audit_floor.py, audit_floor_scan.py, audit_compare.py;
  results/audit-*.
- Old against new (`experiments/audit_compare.py`; HEAD 5011637's binary copied to
  target-alt3/lab-old-5011637.exe): `lab run` on 12 mixed-set games × UCF, PDCFR+ and CFR+ at
  1,000 iterations, 468 rows, identical bit for bit (all columns but seconds); `lab features`
  on 6 games identical as printed.
- `cargo test --release -- --test-threads=2`: 187 pass (186 before, plus 1).
