# Numerical robustness: latent guards, a precise NashConv, and a margin trial

Follows results/audit-report.md (findings 1, 2, 5, 6 and 7) and results/det-report.md. Base
HEAD d1e4dd0 (now fd286a8, the rerun agent's commit, which changed no src file); nothing of
this committed. Every measurement ran at below-normal priority, one process
per (game, rule) with one job thread, at most 3 processes, started only while the machine's
load less ours was below 55%. The "old" binaries (target-alt3/lab-old-d1e4dd0.exe,
target-alt3/audit_shift-old-d1e4dd0.exe) were built from the unchanged tree before any edit.

**Summary.**
1. Latent guards (audit findings 5 and 6) are in. Default results are bit-identical, old
   binary against new.
2. A double-double NashConv evaluator (`--nc precise` for scoring, `/precise` for restart
   checks) removes the evaluation noise: about 1e-31 × range in place of about 1e-15 × range,
   and no negative values beyond 1e-32 × range. As a scoring-only default it changes no
   decision. See §2 for what it changes and the recommendation.
3. A margin around UCF's discrete decisions (`/margin:M`, opt-in) doesn't shrink the spread
   between rounding copies at any M from 1e-12 to 1e-3. It costs nothing at small M (GM
   ratio within ±3% of UCF, intervals straddling 1) and adds noise at 1e-3. It does find two
   concrete rounding triggers, and M = 1e-12 removes both, but the copies still part through
   UCF's other discrete decisions. Not recommended as a fix; details and a cheaper hygiene
   option in §3.

## 1. Latent-issue guards

**Pace product floor (finding 6).** src/lab/solver.rs `pace_update`: a shrink's factor is now
also at least `PACE_MIN / product`, with `PACE_MIN = 1e-200`. Under `/pacesym` the floor uses
the smaller of the product and the pending product. So the product of pace factors stays at
or above PACE_MIN, give or take an ulp. The undo, `/pacehold` and the refund multiply by its
inverse, which is now at most 1e200. That leaves 1e108 of headroom for the regret sums before
anything overflows. 1e-300 would leave only 1e8, which a large-range game's sums could exceed.
The floor binds only after about 660 uncapped halvings without a restart. The smallest
product ever recorded is 2.5e-3 (audit-pacemin-20000), so no recorded run reaches it.
- New test `pace_product_stays_above_its_floor`: 3,000 iterations of an always-crawling,
  uncapped pace on kuhn drive the product to the floor (below 1e-150). Every factor stays at
  or above PACE_MIN and every regret finite, and an undo afterwards leaves every regret
  finite. Before, the product fell to 0 and the undo produced inf or NaN.

**Unbounded discount tables (finding 5).** src/regret/discount.rs: the 64 fixed slots are
replaced by a map from the exponent's bits to its table (`RwLock<BTreeMap<u64, &'static
[f64]>>`), with no fallback. Each table is built on first use by the one builder
`build_prefix` and kept for the process (8 MB per exponent). The same exponent therefore
always gets the same table, built the same way, whatever ran before it. A product's bits no
longer depend on scheduling or on what else ran in the process. The cost is memory:
8 MB × (distinct exponents used in one process), which no current sweep makes large (e2: 4,
t06: 3).
- New tests: `every_exponent_keeps_its_own_table` (100 exponents in a test map, each keeping
  its table and its bits) and `products_come_from_the_table` (bit for bit).

**Evidence that default results don't move** (`experiments/stab_compare.py`,
results/stab-compare-*.csv):

| Check | Rows | Identical (all columns but seconds) |
|---|---|---|
| `lab run`, 12 mixed games × UCF, PDCFR+, CFR+, 1,000 full iterations, old vs new | 468 | yes |
| `lab run`, sampled (`--est external`, 20,000 traversals, seeds 1–2; reads the discount tables across gaps), dcfr and pdcfr+ on kuhn, leduc, duel:seed=56, signal:seed=5, old vs new | 112 | yes |
| new: UCF/margin:0 against UCF (the margin code with M = 0) | 156 | yes |
| new: `--nc precise` against plain scoring: steps, touches, value | 468 | yes (NashConv columns differ by rounding, §2) |

## 2. A lower noise floor for NashConv

**What was done.** `Evaluator::precise` (src/lab/tree.rs) computes both best responses
entirely in double-double arithmetic: reaches, the best responder's per-action totals (so
its argmax is decided to about 1e-32 too), and every value. It then forms
NashConv = BR_1 + BR_2 in double-double before rounding once. The products use Dekker's
split, not `mul_add`, so nothing depends on the C runtime or the x87 setting.

Each infoset's probabilities, and each chance node's, are divided by their total. A
strategy whose probabilities sum to 1 ± ulp in f64 then doesn't break the cancellation of a
constant payoff shift. Without that step, NC(shifted by c) − NC = c × (deviation of the
totals), about 1e-16 × c even in exact arithmetic.

I also considered the cheaper options in the brief. Neumaier summation and the per-node gain
recursion don't fix the main error: the best responder's argmax is decided on f64 totals.
At a mixed equilibrium the best responder is exactly indifferent, so rounded totals pick
the worse action by up to 1e-16 × reach × range at every mixed infoset. That alone puts the
error back at the old level. Double-double covers every source at once and costs about 3–4×
a plain evaluation (duel:seed=73, 92,620 nodes: `lab run` with 128 checkpoints, 1.2 s → 2.1 s;
at the usual 4 checkpoints a decade it is negligible).

**Selectable, default unchanged:**
- `lab run --nc plain|precise`: scoring only (`nash_conv`, `nash_conv_last`, and which of
  the average and the last restart point answers). The rule's decisions never see it.
- rule modifier `/precise`: the restart checks evaluate precisely, which changes decisions.
- Plain `Evaluator::nash_conv` is `best_response(0) + best_response(1)`, bit for bit as
  before.

**Noise before and after** (`stab_shift noise`: one profile, the rule's final answer as
`lab punish` takes it, evaluated on 9 rounding copies shifted by 0 … 7.389 × range, and on the
trees shifted by 0.5, 2, 8 and −4 where every payoff + c is exact;
results/stab-noise-{det-1000,det-5000,mixed-5000}.csv, `experiments/stab_report.py noise`):

| Per game, / payoff range | 48 det games, UCF 5,000: plain | precise | 192 mixed games, UCF 5,000: plain | precise |
|---|---|---|---|---|
| sd over the 9 rounding copies: median | 3.9e-16 | 8.5e-32 | 4.6e-16 | 1.8e-18 |
| … 90th percentile | 7.1e-16 | 4.3e-18 | 1.5e-15 | 3.2e-17 |
| … max | 1.3e-15 | 3.2e-17 | 7.1e-15 | 2.1e-16 |
| evaluation error on one tree (vs precise), median / max | 1.2e-15 / 3.7e-15 | — | 1.3e-15 / 1.8e-14 | — |
| spread over exactly shifted trees (exact NashConv identical), median / max | 6.7e-16 / 3.3e-15 | 2.5e-32 / 2.5e-31 | 2.4e-16 / 1.4e-14 | 1.1e-32 / 2.5e-31 |
| negative values | 12 of 612 (10 games), down to −1.8e-15 | 0 | 281 of 2,373 (91 games), down to −1.8e-14 | 7, all above −1e-32 |

How to read it:
- **The evaluation error itself** (bottom rows: trees whose exact NashConv is equal) falls
  from about 1e-15 × range to about 1e-31 × range, a factor of about 1e16. No precise value
  is negative beyond 1e-32 × range.
- **What remains in the rounding-copy spread** (precise column) is not evaluation error. It
  is the copies being different games: payoff + c is rounded, by up to 1.1e-16 × |payoff + c|,
  and the shifts reach 7.4 × range. Precise evaluation gives the exact NashConv of each copy,
  and those differ by Σ_z (ρ_z^BR1 − ρ_z^BR2) δ_z. That term is exactly 0 where both best
  responses play the profile (pure equilibria, most det games: median 1e-31), and at most
  2.1e-16 × range here. Per game the copy spread falls by a median factor of about 500
  (mixed games) and 3e15 (det games).
- **Correction to the audit report:** its "about 4e-17 × range (median)" doesn't match its
  own file. results/audit-noise-5000.csv gives median sd / range = 3.9e-16, identical to the
  plain column here. Finding 2's conclusion holds a fortiori: the 1e-15 score floor is below
  plain noise on most games.

**How much it changes scores and decisions.**
- Scoring only (`--nc precise`): no decision changes, by construction and measured (steps,
  touches and value identical over 468 checkpoints; and in the trial below every run's
  decision counts are the same, since they come from one solve). Reported NashConvs move by
  at most 4.4e-15 absolute on the 12-game sample, so a score moves only where
  min(nc, nc_last) < about 1e-14. On the trial's 960 UCF runs (192 mixed games × 5 copies,
  5,000 iterations; §3): 374 scores change, 179 by more than 0.01, 71 by more than 0.1, at
  most 0.97, mean change −0.002; runs at the −15 floor 612 → 610. Per-game spread across
  copies falls a little with precise scoring (median 0.045 → 0.011, mean 0.524 → 0.497, games
  that move 104 → 98): the part of the copy spread that was evaluation noise in the floor band.
- `/precise` in the restart checks (the `prec` variant below): the decision counts (shrinks, restarts, reanchors, checks) differ
  from UCF's same copy in 87 of 960 runs (9%), so some restart checks are decided within
  plain evaluation's rounding of a threshold (accept test, candidate choice, iterate kept,
  the 1e-15 × range floor gate). Score effect: GM ratio 1.001 [0.986, 1.016] against UCF (plain
  scoring), 7 games better and 7 worse by more than 0.1; per-game copy spread unchanged
  (+0.005 [−0.013, +0.025]). Not worth adopting as a decision rule on its own.

**Safe to make the scoring default?** Yes, as far as decisions go: restart checks use the
rule's own evaluator, so no rule's trajectory can change. Three things do change:
1. Reported NashConvs below about 1e-14 × range, and so scores between −15 and about −13.4.
   That is exactly the band the audit flagged as noise. Their new values are the profile's
   true NashConv, floored at 1e-15.
2. Which of the average and the restart point answers, when the two are within rounding of
   each other.
3. With `--stop`, where a run stops, if its NashConv crosses the threshold within rounding.

Old tables were scored plain, and the CSV has no column for the scoring mode. So switching
the default mid-programme would mix two scorings in the floor band. My recommendation: make
`precise` the scoring default at a clean break, add a scoring column or note to new result
files, and keep `--nc plain` for reproducing old tables. With precise scoring the absolute
1e-15 floor is above the evaluation noise for any range below about 1e14, so finding 2's
relative-floor proposal is no longer needed for noise. It may still be wanted for comparing
games of different ranges.

## 3. Trial: robust decisions (`/margin:M`)

**What it does.** `/margin:M` (src/lab/solver.rs, `Rule::margin`) makes each discrete
decision in the UNDO/UCF path go the conservative way when its quantity lies within M,
relative, of its threshold. With M = 0 every test is the plain one, bit for bit (stab-compare
check 3a, and the unit test `margin`). Defaults unchanged.

**The discrete decisions in the UNDO/UCF path** (all in src/lab/solver.rs). The conservative
way and the `/margin` form are given for each covered decision:

| Where | Test | Covered | Conservative way, with M |
|---|---|---|---|
| `pace_update` crawl test | `g > 0 && g_hi < LO` | yes | crawl only if `g > M·LO && g_hi < LO·(1−M)` |
| `pace_update` shrink | `factor >= 1.0` → no shrink (cap binding exactly gives 1 ± ulp, finding 7) | yes | no shrink if `factor >= 1 − M` |
| `pace_update` FREE test | `g < FREE` → cap off | yes | free only if `g < FREE·(1−M)` |
| `pace_update` lift (with HI; not in UCF) | `g > HI` | yes | `g > HI·(1+M)` |
| `pace_update` cap | `factor.max(1/(CAP·product))` | continuous (max) | — |
| `pace_update` PACE_MIN floor (new) | `factor.max(PACE_MIN/product)` | continuous | — |
| `renew_exact` check gate (and the trend's) | `gap > floor` (1e-15 × range) | yes | check only if `gap > floor·(1+M)` |
| `renew_exact` accept | `gap <= share·anchor` | yes | `gap <= share·anchor·(1−M)` |
| `renew_exact` candidate choice | later candidate if `gap < best` | yes | only if `gap < best·(1−M)` |
| `renew_exact` reanchor (iterate kept) | `now < gap` | yes | `now < gap·(1+M)` |
| `renew_sampled` exact checks | gate, accept, reanchor as above | yes | as above |
| `gain_update` fit | `square > 1e-18` (absolute, on strategy moves); `k = max(−cross/square, 0)` | no | — |
| `pace_update` | `total <= 0` (no positive regret), `gain_count < 2` | no (exact zeros/counts) | — |
| `/sparse` candidate | an action the iterate doesn't play (`now <= 0`, i.e. regret floored to exactly 0) gets 0 | no | — |
| `strategy_from`, `restart_from` | `total > 0 && mass > 0` | no | — |
| PDCFR+ base | regret floor `max(r, 0)`; prediction's discount by the sign of r; RM's `total > 0` else uniform | no (kinks, continuous except at an all-zero total) | — |
| extrapolation (`weights`) | `trace > 0`, pivot `> 0`, the point clipped at 0 | no | — |
| check schedule | `count >= next_check`, `next_check = max(count+1, count·growth)` | no (integers; the same on every copy) | — |

The cheap triggers (`/trigger:...`), `/stable`, `/pacefreeh`, `/paceexempt`, `/pacewait`
and `/mass` are outside UCF and have no margin.

**Trial.** `experiments/stab_shift.py copies 5000 mixed ucf,m9,m3,prec,m12@halfb,m6@halfb`.
Each run is UCF or a variant on 5 rounding copies (shifts 0, 1e-13, 0.0371, −0.2917 and
0.618 × range), at 5,000 iterations:
- M = 1e-9 (`m9`) and 1e-3 (`m3`), on all 192 mixed games;
- M = 1e-12 (`m12`) and 1e-6 (`m6`), on half B (96 games);
- `/precise` restart checks (`prec`), on all 192.

That is 4,800 runs, 3.30 solve-hours (results/stab-copies-mixed-5000.csv.gz; tables
results/stab-copies-mixed-5000-tables.md from `experiments/stab_report.py copies`). Scores
are log10(max(min(nc, nc_last), 1e-15)). "Precise" means the same runs scored with
`Evaluator::precise`. GM ratio is the geometric-mean NashConv of the variant over UCF's on
the same games, from per-game means over the copies, with a 5–95% bootstrap over games.
Below 1 is better.

(a) Spread between copies. Columns: per-game spread = max − min of the score over the 5
copies; "set GM by copy" = the set's mean score for each copy.

| Variant | Games | Scoring | Games moved / > 0.1 / > 1 | Mean / median per-game spread | Set GM by copy: range | Per-game spread vs UCF's (narrower/wider by > 0.01; mean diff [5–95%]) |
|---|---|---|---|---|---|---|
| UCF | 192 | plain | 104 / 86 / 24 | 0.524 / 0.045 | −13.880 … −13.721 (0.159) | — |
| UCF | 192 | precise | 98 / 78 / 23 | 0.497 / 0.011 | −13.894 … −13.716 (0.178) | — |
| m9 | 192 | plain | 103 / 85 / 27 | 0.544 / 0.045 | −13.873 … −13.720 (0.153) | 14/23; +0.020 [−0.004, +0.047] |
| m9 | 192 | precise | 98 / 79 / 23 | 0.511 / 0.011 | −13.893 … −13.713 (0.181) | 14/21; +0.014 [−0.010, +0.040] |
| m3 | 192 | plain | 103 / 85 / 22 | 0.598 / 0.045 | −13.872 … −13.751 (0.121) | 34/39; +0.074 [−0.021, +0.190] |
| m3 | 192 | precise | 100 / 81 / 20 | 0.585 / 0.015 | −13.890 … −13.751 (0.139) | 27/43; +0.088 [−0.005, +0.204] |
| prec | 192 | plain | 103 / 85 / 24 | 0.529 / 0.045 | −13.868 … −13.734 (0.134) | 17/16; +0.005 [−0.013, +0.025] |
| UCF | 96 (half B) | plain | 59 / 46 / 12 | 0.572 / 0.083 | −13.702 … −13.566 (0.136) | — |
| m12 | 96 | plain | 56 / 42 / 12 | 0.585 / 0.052 | −13.702 … −13.568 (0.134) | 11/9; +0.013 [−0.027, +0.055] |
| m12 | 96 | precise | 54 / 39 / 10 | 0.542 / 0.039 | −13.701 … −13.564 (0.137) | 8/10; +0.018 [−0.024, +0.060] |
| m6 | 96 | plain | 56 / 44 / 12 | 0.554 / 0.052 | −13.678 … −13.577 (0.101) | 12/13; −0.018 [−0.058, +0.018] |
| m6 | 96 | precise | 54 / 41 / 10 | 0.515 / 0.039 | −13.700 … −13.566 (0.134) | 9/14; −0.009 [−0.046, +0.023] |

No margin narrows the per-game spread: every interval straddles 0, and there are about as
many games narrower as wider. The spread of the set's geometric mean over copies stays at
0.10–0.18 for every variant. That band is itself noisy with 5 copies, and m3's and m6's
slightly smaller plain values aren't matched under precise scoring. The 23 games where
UCF's copies spread by more than one order of magnitude keep doing so under every margin
(leduc 5.75 → 5.54 (m9) / 3.95 (m3); signal:seed=5 7.34 → 7.34 / 8.44; signal:seed=34
7.68 under all; duel:seed=24 2.97 → 3.71 / 4.01).

(b) Against UCF (plain scoring; precise in brackets):

| Variant | Games | GM ratio [5–95%] | Games better / worse by > 0.1 | Runs bit-identical to UCF's copy | Decision counts equal to UCF's copy |
|---|---|---|---|---|---|
| m12 | 96 | 1.007 [0.971, 1.045] (1.007 [0.973, 1.043]) | 5 / 8 | 397/480 | 386/480 |
| m9 | 192 | 0.999 [0.977, 1.021] (0.999 [0.980, 1.018]) | 11 / 10 | 795/960 | 735/960 |
| m6 | 96 | 1.026 [0.989, 1.066] (1.033 [0.999, 1.072]) | 6 / 10 | 366/480 | 320/480 |
| m3 | 192 | 1.003 [0.939, 1.074] (1.013 [0.951, 1.083]) | 18 / 19 | 535/960 | 493/960 |
| prec | 192 | 1.001 [0.986, 1.016] (1.001 [0.993, 1.009]) | 7 / 7 | 832/960 | 873/960 |

No variant wins or loses clearly. m6 leans slightly worse (upper bound 1.07, precise lower
bound 1.0), and m3 changes about half the runs for a wider, centred band, i.e. extra noise.

**What the margin found.** Even M = 1e-12 changes UCF's decisions in 94 of 480 runs
(20%). On 13 of the games where it did, `stab_shift first` (results/stab-first-m12.csv; UCF
and m12 in lockstep on the unshifted tree) shows the first difference is always a single
shrink that UCF makes and m12 doesn't. `audit_shift shrinks` at that iteration shows two
kinds:
- **10 of 13: finding 7, much more common than the audit counted.** The shrink is at an
  infoset whose product sits exactly at 1/CAP = 0.01: the cap binds exactly and the factor
  rounds to 1 − ulp (duel:seed=32 at 95, duel:seed=49 at 174, signal:seed=29 at 64, duel:seed=27
  at 797, …). On the mixed set it happens in about a fifth of runs, not 7 in 131,142 shrinks.
  Its effect is a 1-ulp change, as small as the rounding that causes it.
- **3 of 13: a rounding-level gain fit makes a full shrink.** On ocp, signal:seed=44 and
  signal:seed=53, iteration 3–4: k = −cross/square comes out at 1e-19–7e-18, where its exact
  value is about 0 (cross is a cancelling sum). That gives g ≈ 1e-16 > 0, the crawl test
  passes, and the regrets are halved (factor RATE = 0.5). This is the g = 0+ discontinuity
  the audit thought rounding never reached; it didn't on the det sample, but it does on the
  mixed set. Whether such a k rounds to +1e-19 or to ≤ 0 (then clipped to 0) is exactly what
  differs between copies.

Removing both (m12 does) doesn't reduce the spread. The copies still part through the
continuous dynamics' early exponential growth (audit finding 1) and then through the restart
decisions (accept, candidate, reanchor), whose quantities don't cluster at their thresholds.
A margin around a threshold the values don't cluster at is only a moved threshold, and
rounding flips it just as often. The tests that are discontinuous by construction are FREE
when the cap binds, restart acceptance and the reanchor. The crawl test is continuous at LO
(the factor g/LO → 1) and discontinuous only at g = 0+.

**Recommendation.**
- Don't adopt `/margin` as a robustness fix: it doesn't reduce copy spread at any M tried.
  Keep judging UCF-type rules on several rounding copies (median and spread), as the audit
  proposed.
- If a rule revision re-baselines anyway, two hygiene changes are free (m12: GM ratio 1.007
  [0.971, 1.045]) and remove known rounding triggers:
  - treat a shrink factor within 1e-12 of 1 as none (finding 7);
  - treat a gain fit whose |cross| is within a few ulps of Σ|dr·dx| as k = 0, a noise-aware
    form of m12's `g > M·LO` (the g = 0+ trigger).
  Neither is worth a re-baseline on its own.
- Smoothing the genuinely discontinuous decisions would need a different rule (a soft cap,
  a probabilistic or blended restart). That is a research question, not a tolerance.

## Files

Changed:
- src/regret/discount.rs: unbounded table cache keyed by the exponent's bits, one builder
  `build_prefix`; 2 tests.
- src/lab/solver.rs:
  - `PACE_MIN` (1e-200) floor on the pace product;
  - `Rule::margin` (`/margin:M`) in `pace_update`, `renew_exact` and `renew_sampled`;
  - `Rule::precise` (`/precise`): the restart checks' evaluator;
  - parse, label, check and `is_basic` for both;
  - 3 tests (`pace_product_stays_above_its_floor`, `margin`, `precise_restart_checks`).
- src/lab/tree.rs: `Evaluator::precise`, `Evaluator::nash_conv`,
  `precise_best_response_parts`, and the double-double type `Dd`; 4 tests.
- src/lab/runner.rs: `PRECISE_SCORES`; `lab_curve` scores through `Evaluator::nash_conv`
  (bit-identical when plain).
- src/lab/cli.rs: `lab run --nc plain|precise`.
- .gitignore: I added `/results/stab-copies-*.csv`. The rerun agent's commit fd286a8
  (16:41) then committed it, together with the `/target-pinned-*` and `/results/rep2-*.csv`
  lines that were already there. So .gitignore no longer shows as changed; everything else
  here is uncommitted on top of fd286a8, which touched no src file.

New:
- examples/stab_shift.rs (modes copies, noise, first);
- experiments/stab_compare.py, stab_shift.py, stab_report.py;
- results/stab-compare-*.csv, stab-noise-{det-1000,det-5000,mixed-5000}.csv,
  stab-copies-mixed-5000.csv.gz (raw CSV ignored), stab-copies-mixed-5000-tables.md,
  stab-first-m12.csv, logs, and this report;
- target-alt3/lab-old-d1e4dd0.exe, audit_shift-old-d1e4dd0.exe and stab_shift-run.exe
  (binaries, ignored).

Tests: `cargo test --release -- --test-threads=2`, 196 pass (187 before, plus 9).

Compute: about 4.2 core-hours. That is 3.30 solve-hours for the trial, about 0.3 for the
noise runs, and about 0.15 lost when I restructured the trial mid-run (3 runs killed), plus
builds, tests and the small checks.

## Default switched (lab, 2026-12-20)

On top of af0b492. Following §2's recommendation, precise scoring is now the default.
af0b492 is the last commit whose default was plain; its binary, built before any edit, is
target-alt3/lab-af0b492.exe.

**What changed.** NashConv is scored with `Evaluator::precise` unless `--nc plain` is given,
everywhere the lab reports one as a score:
- `lab run`, both engines: `nash_conv`, `nash_conv_last`, which of the average and the
  restart point answers (and so `value`), and where `--stop` ends a run;
- `lab trace`: its NashConvs, and so which strategy is the distance reference;
- `lab punish` (`final_profile`): its three NashConvs, and so which profile is measured;
- `lab features`: every NashConv feature, and so which of the solve's average and last
  iterate the solved-game features come from;
- `lab cycle`: the printed NashConvs.

Each of these commands takes `--nc precise|plain`. Rule decisions are unchanged: restart
checks use the rule's evaluator (plain unless the rule has `/precise`), and so do the
`--events` values. Also unchanged: punishability rates (differences of plain best responses,
which `/pacepun` reads as its signal), `lab info`'s `uniform_nash_conv` (6 decimals), and
examples/audit_shift.rs and examples/stab_shift.rs, which keep plain scoring as recorded.
In code, `runner::PRECISE_SCORES` (a global flag) is replaced by `runner::Scoring`, carried
in `RunSpec::scoring` and passed to `trace`, `final_profile` and `features::Options`.

**The column.** The CSVs that carry scored NashConvs end in a new last column, `nc_mode`
(`plain` or `precise`): the run CSV (`runner::CSV_HEADER`), `lab punish`'s, `lab features`'
and `lab trace`'s. No reader in experiments/ or analysis/ breaks. They read these files by
column name, or by position only for the first columns (rep_shift.py reads field 1).
analysis/e16_oracle.py and t15_sensitive.py turn up in a search for `header=None` and
`names=`, but only through a crosstab's `rownames=` and a markdown table helper; they read
lab CSVs by column name. Old and new files concatenated with pandas get NaN for the old
rows' `nc_mode`.

**The file guard** (`runner::results_layout`). `--out` appends:
- to a new or empty file, or one with the new header, normally (marked rows of either
  scoring can share it);
- to a file with the old header (all plain scores), only with `--nc plain` given
  explicitly, and then in the old layout, without the column, so an old experiment resumes
  and reproduces exactly; without it, or with `--nc precise`, the command refuses before
  running anything and says to pass `--nc plain` or use a new file;
- to a file with any other header, never.

The same rule holds for `lab punish` and `lab features`. `lab features` now skips a game only
if the file holds it with the same scoring. `lab trace` overwrites its file, so it needs no
guard.

**run_id.** A plain run's id is unchanged: the hashed text is the same as before. A precise
run's id appends `|nc=precise` to it. So a file's plain rows never satisfy a precise request
or the other way round. The `--events` and `--support` logs use the same id as the run.

**Reproducing old tables.** Pass `--nc plain`, or run lab-af0b492.exe. Into an old file,
rows go in its old layout. Into a new file they're the same rows plus `nc_mode` = `plain`.
The old-vs-new checks of experiments/stab_compare.py, audit_compare.py and det_compare.py
would now report differences, from the column and the scoring, if rerun as they are.
experiments/stab_default.py is this change's version of them.

**Evidence** (`experiments/stab_default.py`, results/stab-default-*.csv). Same set as
stab_compare: 12 games × UCF, PDCFR+ and CFR+, 1,000 full iterations, `--points 4`.

| Check | Rows | Result |
|---|---|---|
| new `--nc plain` against af0b492 | 468 | identical in every column but `seconds` and `nc_mode`, `run_id` included |
| new default (precise) against new `--nc plain`: steps, touches, value | 468 | identical; every `run_id` differs |
| … `nash_conv` | 468 | 447 differ; largest difference 4.4e-15, 2.2e-16 × range; plain negative 1, precise 0 |
| … `nash_conv_last` | 468 | 438 differ; largest difference 2.2e-15, 1.1e-16 × range |
| … score log10(max(min(nc, nc_last), 1e-15)) | 468 | 2 move by more than 0.01 (largest 0.015), none by more than 0.1 |

`--stop` moved no run's stop at 1e-12 (topic 15's threshold) or at any of 41 thresholds from
1e-15 to 1e-11. It can move one: a threshold placed on purpose between a checkpoint's plain
and precise scores, 2.96e-12, ends kuhn's UCF run at 316 in place of 178, the next
checkpoint. That matches the prediction from the full curves.

Overhead, UCF with full passes at the default checkpoint density (`--points 4`), the two
scorings side by side, means of 2 runs each (results/stab-default-overhead.csv):

| Game | Iterations | Checkpoints | Wall, plain → precise | Precise scoring's cost (wall less solving, difference) |
|---|---|---|---|---|
| leduc | 100,000 | 21 | 16.0 → 15.9 s (−0.8%) | +0.01 s (+0.05%) |
| goofspiel:5:order=fixed | 10,000 | 17 | 55.2 → 55.6 s (+0.7%) | +0.07 s (+0.12%) |
| goofspiel:6:order=fixed (2.7M nodes) | 1,000 | 13 | 209.0 → 210.6 s (+0.8%) | +2.2 s (+1.0%) |

The cost is the evaluations' share of a run. At 4 checkpoints a decade that share shrinks
as runs get longer. On goofspiel:6 the evaluations (run time less solving time) take 4.1 s
plain and 6.2 s precise. The wall-time changes, within ±0.8%, are no larger than the spread
between repeats.

Tests: `cargo test --release -- --test-threads=2`, 204 pass (196 before, plus 8). Existing
tests keep plain scoring explicitly. New: the default is precise and changes only the
scores; plain ids are pinned to af0b492's and precise ids differ; rows carry `nc_mode`; the
old-header guard; skips don't cross scorings; `lab run`'s default end to end; `lab punish`
and `lab trace` marking; `lab features`' skip by scoring. Compute: about 0.6 core-hours,
half of it the overhead runs.
