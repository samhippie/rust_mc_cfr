//! The `lab` command line

use std::collections::HashMap;

use super::games;
use super::runner::{self, Budget, Engine, Layout, RunSpec, Scoring};
use super::solver::{Algo, Baseline, Draws, Estimator, Hold, Rule, Solver};
use super::tree::{Evaluator, GameTree, Kind};

const USAGE: &str = "\
Usage: lab <command> [options]

Commands:
  run      Run every combination of the games, algorithms, estimators, batches and seeds
           given, and report exact NashConv along each run
  info     Print the size of each game's tree
  export   Write a game's tree to a file (a game can then be given as file:PATH)
  features Measure each game's features, for predicting how algorithms do on it
  trace    Run full passes and report how far each checkpoint's strategies are from
           where the run ends

lab run options:
  --games A,B      Games (see below; default kuhn)
  --algos A,B      Update rules (default cfr):
                   cfr | linear | dcfr | plus (regret matching+, linear averaging)
                   dcfr:ALPHA:BETA:GAMMA, where - is an exponent that never discounts
                     and a trailing + floors regrets at 0
                   pcfr+ | dcfr+ | pdcfr+     predictive and discounted variants
                   hs-dcfr[:GAMMA[:HORIZON]] | hs-pcfr+[:GAMMA[:HORIZON]]
                     hyperparameter schedules: gamma starts at GAMMA (30) and the
                     schedules span HORIZON iterations (the run's, unless given)
                   mmd[:ETA:ALPHA]            magnetic mirror descent, annealed
                   mmd-fixed[:ETA:ALPHA]      fixed temperature and step
                   mmd-moving[:ETA:ALPHA:RATE]  fixed, the magnet following the iterates
                   Modifiers, after a rule: /predict, /delay:N (iterations left out of
                   the average), /sim (both players update from the same strategies),
                   /initial:F (multiply everything by F once iteration 1 ends),
                   /local (discount and weigh each infoset by its own count of
                   iterations visited). /sim needs --est full.
                   With full passes: /chop:K (floored rules) projects each infoset's
                   regrets, and the point it plays, onto sum >= K times its largest
                   regret per iteration; /restart:K resets them to that level when
                   all fall to it; /sim/greedy[:F] chooses each iteration's weight to
                   minimise the regret potential, at least F (1) times the mean.
                   /restart-avg:F[:G] (floored rules) restarts from the average since
                   the last restart when its NashConv is at most F times the NashConv
                   at that restart, keeping each infoset's regret sum; with
                   /extrapolate:M:S it also tries an extrapolation of the last M
                   snapshots of the iterates, taken every S iterations. Each check
                   is an exact NashConv and counts as an iteration in --steps;
                   checks come a factor G (1.2) apart. /observe leaves the regrets
                   alone: what would be restarted from is only kept as the answer.
                   /sparse never restarts onto an action the iterate has dropped;
                   /trend adds E12's trend restart: the iterate's drift extrapolated
                   until a sequence reaches zero, taken at the last restart's NashConv;
                   /rollback:R goes back to the regrets before a restart if the run
                   then goes R times the last stretch between restarts without one.
                   /cap:K allows at most K restarts; /warmup:N makes no checks before
                   iteration N. With full passes, /freecheck[:every] scores nothing:
                   the run's own regrets since the restart tell the average's exact
                   NashConv, the last passes' and an extrapolation's, by a walk over
                   the infosets. Checks no longer count in --steps; the average is
                   judged before /sparse cuts it, and an extrapolation that a cut or
                   a weight below 0 changes is passed over. With :every, a check
                   after every iteration. /trigger:bound restarts without
                   checks when the regret bound falls to F times its value at the last
                   restart, /trigger:double[:N] after N (10) iterations and then twice
                   the last stretch. /rescale scales each infoset's regret sum at a
                   restart by the restart point's NashConv over the iterate's;
                   /mass:K[:R] multiplies it by K, with R only where the iterate's
                   NashConv is at least R times the restart point's.
                   Topic 09: /stable:K[:once] holds exact checks back until the last
                   iterate's support (realisation probability above 1e-6) has gone K
                   iterations without changing (with once, only until the first
                   restart); /unit:K sets each infoset's regret sum at a restart to K
                   times the size of its last pass's regrets; /trigger:step restarts
                   without checks when the regrets' step per iteration (L1, the mean
                   of the last two) falls to F times its value at the last restart.
                   /guess:cur:1:SCALE scales the prediction (the last iteration's
                   regrets) by SCALE. /guessat (topic 19) scales it per infoset, by the
                   value --pace-signal gives the infoset and by 1 where it names none,
                   on top of SCALE; the file must name at least one infoset of each game.
                   /pull:C (theory topic 54; pdcfr+/pull:23) takes the guess's place: each
                   pass t pulls the regrets towards their own running average by the share
                   C / (t + 2C). It goes with no other modifier than /delay and /sim.
                   Topic 30: /sumat:N holds regret sums from iteration N on: after every
                   pass each infoset --pace-signal names has its regrets multiplied so
                   that they sum to its value (in payoff units); restarts keep that sum,
                   infosets not named are left alone, and it goes without /pace.
                   /pacefrom:N starts the pace at iteration N.
                   Topic 20 (with /pace:...:undo): /undopeak undoes the pace at a restart
                   only as far as the largest sum the infoset has had since the last one
                   (read each pass before the pace acts), /undoadd by adding back the
                   regret the pace took, discounted since as the regrets are; neither
                   lifts more than the plain undo, nor lowers. /undowin:A:B (B may be
                   inf) lifts only at restarts after iterations A <= t < B (the step in
                   --events); at the others the pace's product starts again at 1 but the
                   sums stay. With /gain or /gainp, not :pooled: /fitmin:X fits k on
                   passes that moved the strategy by more than X (L2; 1e-9 unless given,
                   and at most that); /fitskip leaves each infoset's first pass after a
                   restart out of the fit.
                   Topic 16 (published rules): /chop:K:abs and /restart:K:abs take the
                   level K itself, in payoff units (Smooth and Stable PCFR+ as
                   published, K = 1/eta); /apc:AMAX is APCFR+'s asymmetric step, the
                   guess times 1/(1 + alpha) per infoset, alpha from its movement sums
                   (at most AMAX); /ir is IR-PCFR+ (the norm-keeping shift of IREG-PRM+);
                   /mi[:ETA][:local] is MI-SPCFR+, Smooth PRM+ with a floor that starts
                   at 1/ETA and grows by 1/ETA when its stability test fails (one floor
                   for the game, or per infoset); base wpcfr+ is APDCFR+'s weights and
                   averaging (APDCFR+ is wpcfr+/apc:9); /unit:K:abs sets the regret sum
                   a restart leaves to K itself; /restart-cur (with a /trigger) restarts
                   from the current iterate, resetting only the sums (Cai et al.).
                   Under sampling: /guess:SOURCE[:SMOOTH[:SCALE]] picks prediction's
                   guess: cur (this or the last iteration's regrets, the default),
                   prev (the last finished iteration's, averaged over iterations with
                   weight SMOOTH on the newest) or base (the regrets the baseline
                   implies); /floor:K floors regrets at -K times their updates' RMS;
                   /fit scales each infoset's cur guess by how well its past guesses
                   predicted the next iteration (least squares, within [0, 1]);
                   /shrink[:K] scales it by signal^2 / (signal^2 + K noise^2), from
                   the mean and variance of its regrets per iteration (K 1).
                   With full passes and prediction: /adapt:M[:LOW] scales each
                   infoset's guess by how well the guess it played predicted the
                   regrets that came next (within [-1, 1], averaged over about M
                   iterations, kept within [LOW, 1]); /flip:M[:LOW] cuts it toward LOW
                   where the actions played flip back and forth with period two;
                   /gain:M[:C[:mass][:pooled]] holds each infoset's guess to at most
                   C/g - 1/2 (C 0.8 unless given), g = k/S its gain in E12's cycle model
                   (k fitted over about M iterations; with pooled, as one ratio of
                   running means), and with mass lifts its regrets where even no guess
                   would cycle; /gainp:M[:C[:mass][:pooled]] fits k through the
                   strategy's normalisation. With either,
                   /pace:LO[:HI[:RATE]][:refund][:undo] sets each infoset's step from its
                   g: where 0 < g < LO its regrets are multiplied by g/LO, but by at least
                   RATE (0.5) a pass and never below the regrets the pass added, and
                   where g > HI (0 for none) by g/HI, with refund only as far as gives
                   back what the pace took; with undo, each restart divides an infoset's
                   regrets by the product of the factors its pace applied since the last
                   one; /pacecap:CAP[:FREE] keeps that product at 1/CAP or above
                   (only where g is FREE or more, with FREE), and
                   /pacehold:F[:MIN] takes the pace back and holds it once restarts stop
                   (read as /switch reads it) until the next. /pacewait:N shrinks an
                   infoset only once its g has been below LO for N passes in a row.
                   Topic 14: /pacesym makes the shrinks the cap holds provisional, made
                   only on passes whose regret increment keeps its direction and taken
                   back at the next pass where it flips; /pacegrow:M:W:F[:MAX] grows an
                   infoset's regrets by F (at most MAX, 100, since the last restart) once
                   its increment flipped on M of its last W passes, where g >= LO;
                   /pacefreeh:T:N[:g] frees a shrink from the cap where k (or g) has been
                   below T for N passes; /paceexempt:STEP:GLO:GHI exempts from the cap
                   the infosets with g in [GLO, GHI] after STEP iterations. Topic 14's
                   follow-ups: /pacefreeflip:FRAC:W frees a shrink from the cap where the
                   increment flipped on more than FRAC x W of the infoset's last W passes
                   (a two-cycle); /pacegrowoff grows (with /pacegrow) only where the
                   infoset's guess is off (scale 0); /gainp:M:C:noguess leaves the guess
                   alone (only the pace reads g; with /apc, alpha then sets the guess,
                   and alpha's dR is taken before the pace rescales); /mi:...:rel puts
                   MI's floor in units of the infoset's last pass (count / ETA times the
                   L1 size of the regrets it added). Topic 16's follow-ups:
                   /chop:K:reach and /mi:...:reach put the floor in units of the
                   payoff range times the infoset's counterfactual reach (chance's and
                   the other player's) in its latest pass; /fresh (with /restart-avg,
                   undiscounted rules) restarts a fresh run from its own average: the
                   regrets keep a 1e-12 trace spread as the candidate plays, guesses
                   go, and the average's sums and clock start again; /wlit:LAMBDA (base
                   wpcfr+) is APDCFR+ as printed, the weight LAMBDA t^1.5/(500 + t^1.5)
                   on R in the prediction step as well as on each iteration's regrets.
                   Topic 10's follow-ups: /pacegrowtest:W:Q:B[:pooled][:double] (with
                   /pacegrow) tests each growth by F: k fitted afresh over the next W
                   moving passes, the growth kept only if g then over g before is at
                   most Q/F, else undone and the infoset's growth blocked for B x W
                   iterations (:double: twice as long after each undo); :pooled fits
                   both as pooled ratios rather than means of clipped per-pass fits.
                   /pacegrowcoin:P:SEED[:own] (with /pacegrowtest, next-rule experiment B's
                   control) keeps each growth with probability P in place of the test's
                   verdict, all else the same; the draw is a hash of SEED, the infoset and
                   its count of decided growths; :own takes P per infoset from
                   --pace-signal, the P given where it has none.
                   /pacegrowfrom:N (with /pacegrow, topic 21) starts no growth in the
                   first N iterations (restart checks not counted): iteration N + 1 is
                   the first that may. Flips are recorded from the start all the same.
                   Topic 10:
                   /pacesig:Z shrinks only where the fit's upper bound (k + Z SE) / S
                   is below LO (SE from each pass's fitted k), and to that bound.
                   Topic 11: /pacepun:C reads g = C v / S in place of k / S, v the
                   infoset's punishability times the payoff range (--pace-signal);
                   /pacegate (its follow-up 2) leaves alone, from the pace, the
                   infosets --pace-signal gives a value of 0 or below. Next-rule
                   experiment A: /gainp:M:C:times multiplies the guess's scale by the
                   hold, C/g - 1/2 within [0, 1], in place of capping it there (the
                   same with a full guess; with guess:cur:1:0.5, 0.5 times the hold
                   rather than the smaller of 0.5 and the hold). With restarts
                   too, /switch:SCALE:F[:MIN] switches the guess's
                   scale between the rule's and SCALE whenever F times the
                   iterations of the last restart (at least MIN, 100) pass without
                   another.
  --est A,B        full: a pass over the whole tree per player and iteration
                   es: external sampling          os[:EPSILON]: outcome sampling
                   cs: chance sampling (default es)
                   A sampling scheme can take a baseline after a slash: es/predict.
                   Baselines: zero, learned[:ALPHA] (decaying average, 0.5), mean,
                   predict (the predictive baseline; with a hold above 1, where the
                   strategies stand still, the same as learned:1)
                   +even after es, os or cs (before the baseline: es+even/predict)
                   spreads each chance node's outcomes evenly over its visits, in place
                   of independent draws; +even:each does so over each traverser's visits
                   on their own (for chance nodes below decisions). +even:opp also spreads
                   the opponent's sampled actions (es, os), +even:all outcome sampling's
                   own too (os). :depth after these three gives the sequences to the
                   first, second, ... such draw on a path in place of the nodes: each
                   moves on once a traversal, whose branches share the point. +common:
                   the same for chance, with independent points.
  --batch A,B      With sampling, the discount clock (default 1): traversals per player
                   in one iteration, the unit the discounts and average weights advance
                   by; or nodes:N, an iteration per N nodes visited. /stop:T after
                   either stops the clock at iteration T (no discounting after it).
                   A batch counts traversals, not nodes: where one visits many nodes (es
                   in a long game) the clock may tick only a few times in a run.
                   /hold:H after a batch, which it must divide: H traversals of a player
                   in a row, their regrets added together after the last, so that the
                   strategies stand still in between. /hold:sqrt:C instead grows with the
                   run: in each iteration H is the batch's largest divisor up to C times
                   the square root of the traversals each player has made before it.
  --seeds A-B      Seeds, as a range or a list; a sampled run repeats exactly from its
                   seed (default 1)
  --steps N        Budget in full-width iterations or sampled traversals
  --touches N      Budget in nodes visited (the default: 1000000)
  --first N        First checkpoint, in the budget's unit (default: 1 for full-width
                   iterations, 1000 for traversals, 10000 for nodes)
  --points N       Checkpoints per factor of 10 after the first (default 4)
  --at A,B         Topic 15: extra checkpoints, in the budget's unit
  --stop X[:AFTER] Topic 15: end a full-width run at the first checkpoint at or after
                   AFTER (default 0; added as a checkpoint) where the better of its two
                   NashConvs, as --nc scores them, is below X. A NashConv within rounding
                   of X can stop a run a checkpoint earlier or later under precise
                   scoring than under plain.
  --engine E       lab (default), or reference: the crate's Game-walking sampler on one
                   thread, for checking the lab against it (--steps only)
  --jobs N         Runs at a time, one thread each (default 4); also the threads that
                   build the trees. Results don't depend on it (see src/fp_mode.rs).
  --nc precise|plain
                   How checkpoints are scored: nash_conv, nash_conv_last, and which of
                   the average and the last restart point answers. precise (the default)
                   evaluates both best responses and their sum in double-double: error
                   about 1e-31 x the payoff range, never negative beyond that. plain sums
                   two f64 best responses (error about 1e-15 x range) and reproduces
                   results from before precise became the default; af0b492 is the last
                   commit whose default was plain. Scoring only: no rule's decisions
                   change, since restart checks use the rule's own evaluator (plain
                   unless the rule has the modifier /precise). A precise run's run_id
                   differs from the plain run's, which keeps the id it always had, and
                   the CSV's last column, nc_mode, says how each row was scored.
  --events FILE    Also log every restart check of runs with /restart-avg to this CSV
                   (see RestartEvent in src/lab/solver.rs)
  --support FILE   Also log, for runs with /restart-avg, the iterations after which the
                   last iterate's support (sequences with realisation probability above
                   1e-6) changed, as runs of consecutive iterations: first, last, and
                   how many sequences changed status
  --sums FILE      Also log, for runs with /restart-avg and exact checks, the sizes of
                   the regret sums at each restart, before it moves them (see SumsRow in
                   src/lab/solver.rs)
  --growth FILE    Next-rule experiment B: also log, for full-pass runs with
                   /pacegrowtest, each infoset's growths over the run: started, kept,
                   undone, decided without a moving pass, ended by a restart, its next
                   block, and the mean log10 of its product of growths; then one row
                   `all` with the run's sums. Appends; changes nothing in the run.
  --diag FILE      Topic 15: also log, for full-pass runs, every infoset's state every N
                   iterations (--diag-every N, default 100): the gain's k, the guess's
                   scale, the pace's product of factors, the sum of positive regrets, g,
                   and per action its regret and next strategy (see DIAG_HEADER in
                   src/lab/runner.rs). Reading the state changes no run.
  --out FILE       Append the curves to this CSV file and skip runs it already holds
                   (with the same scoring: see --nc); without it they are printed. A file
                   from before the nc_mode column holds plain scores: it takes only runs
                   with --nc plain given explicitly, appended in its old layout, and
                   anything else into it is refused (use a new file).
                   A run is known by its settings, not by the code's version or by what
                   a --pace-signal or tree file holds: use a new FILE after any change to
                   the code, a generator or such a file.
  --pace-signal FILE  Topic 11: the static signal /pacepun reads (or the gate /pacegate
                   reads, the guess scales /guessat reads or the regret sums /sumat
                   holds), as tab-separated lines GAME, INFOSET (the tree's number),
                   VALUE; lines that don't parse (a header) are skipped. lab cycle
                   takes it too.

lab probe [run's options] --warm N --samples M [--out FILE]
                   Runs N steps, then holds the strategy and measures M traversals'
                   regrets against the exact ones: their variance, the exact regrets'
                   squares (the signal), nodes per traversal, and the largest gap
                   between a mean and the exact value in standard errors; with a
                   baseline (zero for none), the variance of the game's value as one
                   traversal estimates it
lab trace --games A,B [--algos A,B] [--steps N] [--points N] [--nc S] [--jobs N] [--out FILE]
                   Full-pass runs (default pdcfr+, 1000 iterations) as CSV: each
                   checkpoint's NashConv and the largest gap between a sequence's
                   probability there and in the run's final strategy (the better of its
                   average and last iterate), for the average and the last iterate.
                   NashConv over that gap estimates the equilibrium's sharpness.
                   --out overwrites the file.
lab punish --games A,B --algos RULE --steps N [--eps E] [--reach R] [--profile P] [--nc S] [--jobs N] --out FILE
                   Topic 11: runs RULE (full passes) for N iterations, takes the better of
                   its answer and its last iterate (--profile last: the last iterate),
                   and writes per infoset (two actions
                   or more, own reach above R, default 1e-9) topic 02's one-pass
                   punishability there (eps E, default 1e-4), over the payoff range per
                   unit L-infinity sequence move; the run follows `lab run`'s
                   trajectory exactly, and the passes run on N threads. The NashConvs,
                   and so which profile is taken, are scored as --nc says; the
                   punishability rates are differences of plain best responses either
                   way. --out appends, under lab run's rule for older files.
lab info GAME...
lab export GAME FILE
lab features GAME... [--solve N] [--probe N] [--nc S] [--jobs N] [--out FILE]
                   The tree's features, a solved game's (N iterations of full-width
                   PDCFR+, default 2000) and a probe's (N of plain CFR, default 1000), as
                   CSV; --out appends and skips games the file holds with the same
                   scoring, under lab run's rule for older files. See src/lab/features.rs.

Every run reports NashConv (the sum of both best-response gains) of the average strategy
and of the last iterate. Exploitability, as the trainer prints it, is NashConv / 2.
run, trace, punish, features and cycle score NashConv precisely unless given --nc plain
(see lab run --nc); the CSVs of run, trace, punish and features carry the scoring in a
last column, nc_mode. lab info's uniform_nash_conv, to 6 decimals, is plain.
";

pub fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(message) = dispatch(&args) {
        eprintln!("{}\n\n{}", message, USAGE);
        eprintln!("Games:");
        for (name, about) in games::GAMES {
            eprintln!("  {:<16} {}", name, about);
        }
        for (name, about) in super::transform::TRANSFORMS {
            let plus = if name.is_empty() { " " } else { "+" };
            eprintln!("    {}{:<22} {}", plus, name, about);
        }
        std::process::exit(2);
    }
}

fn dispatch(args: &[String]) -> Result<(), String> {
    match args.first().map(|s| s.as_str()) {
        Some("run") => run(&args[1..], false),
        Some("probe") => run(&args[1..], true),
        Some("info") => info(&args[1..]),
        Some("export") => export(&args[1..]),
        Some("features") => features(&args[1..]),
        Some("trace") => trace(&args[1..]),
        Some("cycle") => cycle(&args[1..]),
        Some("punish") => punish(&args[1..]),
        Some("--help") | Some("-h") | None => Err(String::from("lab: experiments with CFR variants on small games")),
        Some(other) => Err(format!("Unknown command: {}", other)),
    }
}

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, String> {
    value.replace('_', "").parse().map_err(|_| format!("Bad value for {}: {}", flag, value))
}

/// `3`, `1-30` or `1,2,5-8`
fn seeds(text: &str) -> Result<Vec<u64>, String> {
    let mut seeds = vec![];
    for part in text.split(',') {
        match part.split_once('-') {
            Some((a, b)) => seeds.extend(number::<u64>("--seeds", a)?..=number::<u64>("--seeds", b)?),
            None => seeds.push(number("--seeds", part)?),
        }
    }
    Ok(seeds)
}

fn run(args: &[String], probing: bool) -> Result<(), String> {
    let mut game_names = vec![String::from("kuhn")];
    let mut rules = vec![Rule::vanilla()];
    let mut estimators = vec![(Estimator::External, Draws::Independent, Baseline::None)];
    let mut clocks = vec![(1u64, 0u64, 0u64, Hold::Fixed(1))];
    let mut warm = 0u64;
    let mut samples = 100_000u64;
    let mut seed_list = vec![1u64];
    let mut budget = Budget::Touches(1_000_000);
    let mut first = None;
    let mut points = 4.0;
    let mut extra: Vec<u64> = vec![];
    let mut stop_at: Option<(f64, u64)> = None;
    let mut engine = Engine::Lab;
    let mut jobs = 4usize;
    let mut out = None;
    let mut scoring: Option<Scoring> = None;
    let mut logs: Vec<(std::path::PathBuf, &str, &std::sync::Mutex<Option<std::fs::File>>)> = vec![];

    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{} needs a value", flag))?;
        match flag.as_str() {
            "--games" => game_names = value.split(',').map(String::from).collect(),
            "--algos" => rules = value.split(',').map(Rule::parse).collect::<Result<_, _>>()?,
            "--est" => estimators = value.split(',').map(Algo::parse_sampling).collect::<Result<_, _>>()?,
            "--batch" => clocks = value.split(',').map(Algo::parse_clock).collect::<Result<_, _>>()?,
            "--warm" if probing => warm = number(flag, value)?,
            "--samples" if probing => samples = number(flag, value)?,
            "--seeds" => seed_list = seeds(value)?,
            "--steps" => budget = Budget::Steps(number(flag, value)?),
            "--touches" => budget = Budget::Touches(number(flag, value)?),
            "--first" => first = Some(number(flag, value)?),
            "--points" => points = number(flag, value)?,
            "--at" => extra = value.split(',').map(|v| number::<u64>(flag, v)).collect::<Result<_, _>>()?,
            "--stop" => {
                let (below, after) = value.split_once(':').unwrap_or((value.as_str(), "0"));
                let below: f64 = number(flag, below)?;
                if !(below > 0.0) {
                    return Err(String::from("--stop takes X[:AFTER], X above 0"));
                }
                stop_at = Some((below, number(flag, after)?));
            }
            "--jobs" => jobs = number(flag, value)?,
            "--out" => out = Some(std::path::PathBuf::from(value)),
            "--nc" => scoring = Some(Scoring::parse(value)?),
            // opened once the options are checked
            "--events" => logs.push((std::path::PathBuf::from(value), runner::EVENTS_HEADER, &runner::EVENTS)),
            "--support" => logs.push((std::path::PathBuf::from(value), runner::SUPPORT_HEADER, &runner::SUPPORT)),
            "--sums" => logs.push((std::path::PathBuf::from(value), runner::SUMS_HEADER, &runner::SUMS)),
            "--diag" => logs.push((std::path::PathBuf::from(value), runner::DIAG_HEADER, &runner::DIAG)),
            "--growth" => logs.push((std::path::PathBuf::from(value), runner::GROWTH_HEADER, &runner::GROWTH)),
            "--diag-every" => {
                let n: u64 = number(flag, value)?;
                if n == 0 {
                    return Err(String::from("--diag-every takes a number above 0"));
                }
                runner::DIAG_EVERY.store(n, std::sync::atomic::Ordering::Relaxed);
            }
            "--pace-signal" => runner::load_signals(value)?,
            "--engine" => engine = match value.as_str() {
                "lab" => Engine::Lab,
                "reference" => Engine::Reference,
                _ => return Err(String::from("--engine must be lab or reference")),
            },
            _ => return Err(format!("Unknown option: {}", flag)),
        }
    }
    if engine == Engine::Reference && (!matches!(budget, Budget::Steps(_)) || estimators.iter().any(|e| e.0 == Estimator::Full)) {
        return Err(String::from("--engine reference needs --steps and a sampling estimator"));
    }
    let holding = clocks.iter().any(|c| c.3 != Hold::Fixed(1));
    if engine == Engine::Reference && (holding || estimators.iter().any(|e| e.1 != Draws::Independent)) {
        return Err(String::from("--engine reference draws independently and updates after every traversal: leave out +even, +common and /hold"));
    }
    if holding && estimators.iter().any(|e| e.0 == Estimator::Full) {
        return Err(String::from("/hold is for sampling: leave out --est full"));
    }
    // a file from before the scoring column takes only --nc plain, given explicitly: check
    // before building anything
    let plain_asked = scoring == Some(Scoring::Plain);
    let scoring = scoring.unwrap_or_default();
    if let (Some(path), false) = (&out, probing) {
        runner::results_layout(path, runner::CSV_HEADER, runner::OLD_CSV_HEADER, scoring, plain_asked)?;
    }
    for (path, header, slot) in logs {
        use std::io::Write;
        let new = !path.exists();
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path).map_err(|e| format!("Couldn't open {}: {}", path.display(), e))?;
        if new {
            writeln!(file, "{}", header).map_err(|e| format!("Couldn't write {}: {}", path.display(), e))?;
        }
        *slot.lock().unwrap() = Some(file);
    }

    lower_priority();
    let mut trees = HashMap::new();
    for name in &game_names {
        if !trees.contains_key(name) {
            trees.insert(name.clone(), games::build(name, jobs)?);
        }
    }
    let mut specs = vec![];
    for game in &game_names {
        for rule in &rules {
            for &(estimator, chance, baseline) in &estimators {
                // a full pass has no batch and nothing random
                let full = estimator == Estimator::Full;
                for &(batch, clock_nodes, stop, hold) in if full { &clocks[..1] } else { &clocks[..] } {
                    // a schedule without a horizon spans the run
                    let rule = if rule.needs_horizon() {
                        let passes = if rule.simultaneous { 1 } else { 2 };
                        let iterations = match (budget, full) {
                            (Budget::Steps(n), true) => n,
                            (Budget::Steps(_), false) if clock_nodes > 0 => return Err(format!("{} needs its horizon spelled out under a clock of nodes", rule.label())),
                            (Budget::Steps(n), false) => n.div_ceil(2 * batch),
                            (Budget::Touches(n), true) => n.div_ceil(passes * trees[game].nodes.len() as u64),
                            (Budget::Touches(_), false) => return Err(format!("{} needs --steps, or its horizon spelled out", rule.label())),
                        };
                        rule.clone().with_horizon(iterations)
                    } else {
                        rule.clone()
                    };
                    let algo = if full {
                        Algo { baseline, ..Algo::new(rule, estimator, 1) }
                    } else {
                        Algo { rule, estimator, batch, hold, baseline, clock_nodes, stop, chance }
                    };
                    algo.check()?;
                    for &seed in if full { &seed_list[..1] } else { &seed_list[..] } {
                        let default_first = match (budget, full) {
                            (Budget::Steps(_), true) => 1,
                            (Budget::Steps(_), false) => 1000,
                            (Budget::Touches(_), _) => 10_000,
                        };
                        specs.push(RunSpec {
                            game: game.clone(),
                            algo: algo.clone(),
                            engine,
                            seed: if full { 0 } else { seed },
                            budget,
                            first: first.unwrap_or(default_first),
                            points_per_decade: points,
                            extra: extra.clone(),
                            stop: stop_at,
                            scoring,
                        });
                    }
                }
            }
        }
    }
    if probing {
        if specs.iter().any(|s| s.algo.estimator == Estimator::Full) {
            return Err(String::from("lab probe measures sampling: leave out --est full"));
        }
        const HEADER: &str = "game,rule,estimator,batch,seed,warm,samples,nodes,variance,signal,root_variance,max_z";
        let results = runner::parallel(&specs, jobs, |spec| runner::probe(&trees[&spec.game], &spec.algo, spec.seed, warm, samples));
        let mut lines = vec![];
        for (spec, r) in specs.iter().zip(results) {
            lines.push(format!("{},{},{},{},{},{},{},{:.1},{:.4e},{:.4e},{:.4e},{:.2}", spec.game, spec.algo.rule.label(), spec.algo.estimator_label(),
                spec.algo.clock_label(), spec.seed, warm, samples, r.nodes, r.variance, r.signal, r.root_variance, r.max_z));
        }
        match &out {
            // appended, with the header if the file is new
            Some(path) => {
                use std::io::Write;
                let new = !path.exists();
                let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("Couldn't open {}: {}", path.display(), e))?;
                let text = if new { format!("{}\n", HEADER) } else { String::new() } + &lines.join("\n") + "\n";
                file.write_all(text.as_bytes()).map_err(|e| format!("Couldn't write {}: {}", path.display(), e))?;
            }
            None => println!("{}\n{}", HEADER, lines.join("\n")),
        }
        return Ok(());
    }
    runner::run_all(&specs, &trees, jobs, out.as_deref(), plain_asked)?;
    Ok(())
}

fn info(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(String::from("lab info needs a game"));
    }
    println!("game, nodes, terminals, chance_nodes, infosets_p1, infosets_p2, actions, max_actions, depth, payoff_min, payoff_max, uniform_nash_conv");
    for name in args {
        let tree = games::build(name, 4)?;
        let count = |kind: fn(&Kind) -> bool| tree.nodes.iter().filter(|n| kind(&n.kind)).count();
        let p1 = tree.info_player.iter().filter(|&&p| p == 0).count();
        let (low, high) = tree.payoff_range();
        let uniform = Evaluator::new(&tree).exploitability(&tree.uniform()).nash_conv();
        println!("{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {:.6}",
            name, tree.nodes.len(), count(|k| *k == Kind::Terminal), count(|k| *k == Kind::Chance),
            p1, tree.infosets() - p1, tree.num_actions(), tree.max_actions(), tree.depth(), low, high, uniform);
    }
    Ok(())
}

fn features(args: &[String]) -> Result<(), String> {
    use super::features::{self as f, Options};
    let mut names = vec![];
    let mut options = Options { solve: 2000, probe: 1000, scoring: Scoring::default() };
    let mut scoring: Option<Scoring> = None;
    let mut jobs = 4usize;
    let mut out: Option<std::path::PathBuf> = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            names.push(arg.clone());
            continue;
        }
        let value = args.next().ok_or(format!("{} needs a value", arg))?;
        match arg.as_str() {
            "--solve" => options.solve = number(arg, value)?,
            "--probe" => options.probe = number(arg, value)?,
            "--jobs" => jobs = number(arg, value)?,
            "--nc" => scoring = Some(Scoring::parse(value)?),
            "--out" => out = Some(std::path::PathBuf::from(value)),
            _ => return Err(format!("Unknown option: {}", arg)),
        }
    }
    if names.is_empty() {
        return Err(String::from("lab features needs a game"));
    }
    let plain_asked = scoring == Some(Scoring::Plain);
    options.scoring = scoring.unwrap_or_default();
    // the features, then the scoring (after af0b492; a file from before has no such column)
    let old = f::HEADER.join(",");
    let header = format!("{},nc_mode", old);
    let layout = match &out {
        Some(path) => runner::results_layout(path, &header, &old, options.scoring, plain_asked)?,
        None => Layout::Marked,
    };
    if let Some(path) = &out {
        // skip the games the file already holds, scored the same way
        if let Ok(text) = std::fs::read_to_string(path) {
            let done = features_done(&text, layout, options.scoring);
            names.retain(|n| !done.contains(n.as_str()));
        }
    }
    lower_priority();
    let mark = layout.mark(options.scoring);
    let mut file = match &out {
        Some(path) => Some(std::sync::Mutex::new(runner::open_results(path, &header)?)),
        None => {
            println!("{}", header);
            None
        }
    };
    let results = runner::parallel(&names, jobs, |name| -> Result<(), String> {
        let tree = games::build(name, 1)?;
        let line = f::features(name, &tree, &options).join(",") + &mark;
        match &file {
            Some(file) => {
                use std::io::Write;
                writeln!(file.lock().unwrap(), "{}", line).map_err(|e| e.to_string())
            }
            None => {
                println!("{}", line);
                Ok(())
            }
        }
    });
    file.take();
    for (name, r) in names.iter().zip(results) {
        if let Err(message) = r {
            eprintln!("{}: {}", name, message);
        }
    }
    Ok(())
}

/// The games a `lab features` file (`text`) already holds scored as `scoring`: every game in
/// a file without the scoring column (only ever extended with plain scores: see
/// `runner::results_layout`), else those whose row ends in that scoring
fn features_done(text: &str, layout: Layout, scoring: Scoring) -> std::collections::HashSet<String> {
    text.lines().skip(1)
        .map(|l| l.trim_end_matches('\r'))
        .filter(|l| layout == Layout::Unmarked || l.rsplit(',').next() == Some(scoring.label()))
        .filter_map(|l| l.split(',').next())
        .filter(|g| !g.is_empty())
        .map(String::from)
        .collect()
}

fn trace(args: &[String]) -> Result<(), String> {
    let mut game_names = vec![];
    let mut rules = vec![Rule::predictive_discounted_plus()];
    let (mut steps, mut points, mut jobs) = (1000u64, 4.0, 4usize);
    let mut scoring = Scoring::default();
    let mut out: Option<std::path::PathBuf> = None;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{} needs a value", flag))?;
        match flag.as_str() {
            "--games" => game_names = value.split(',').map(String::from).collect(),
            "--algos" => rules = value.split(',').map(Rule::parse).collect::<Result<_, _>>()?,
            "--steps" => steps = number(flag, value)?,
            "--points" => points = number(flag, value)?,
            "--jobs" => jobs = number(flag, value)?,
            "--nc" => scoring = Scoring::parse(value)?,
            "--out" => out = Some(std::path::PathBuf::from(value)),
            _ => return Err(format!("Unknown option: {}", flag)),
        }
    }
    if game_names.is_empty() {
        return Err(String::from("lab trace needs --games"));
    }
    let mut runs = vec![];
    for game in &game_names {
        for rule in &rules {
            let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
            let algo = Algo::new(rule, Estimator::Full, 1);
            algo.check()?;
            runs.push((game.clone(), algo));
        }
    }
    lower_priority();
    let results = runner::parallel(&runs, jobs, |(name, algo)| -> Result<String, String> {
        let tree = games::build(name, 1)?;
        let (low, high) = tree.payoff_range();
        let (curve, reference) = runner::trace(&tree, algo, steps, points, scoring);
        let mut rows = String::new();
        for p in curve {
            rows += &format!("{},{},{},{:e},{:e},{:e},{:e},{:e},{},{}\n", name, algo.rule.label(), p.steps,
                p.nash_conv, p.nash_conv_last, p.distance, p.distance_last, reference, high - low, scoring.label());
        }
        Ok(rows)
    });
    // the file is written whole, so it never mixes scorings; nc_mode came after af0b492
    let mut text = String::from("game,rule,steps,nash_conv,nash_conv_last,distance,distance_last,reference_nash_conv,payoff_range,nc_mode\n");
    for r in results {
        text += &r?;
    }
    match out {
        Some(path) => std::fs::write(&path, text).map_err(|e| format!("Couldn't write {}: {}", path.display(), e))?,
        None => print!("{}", text),
    }
    Ok(())
}

/// `lab punish`'s columns: the scoring last (after af0b492), as in `runner::CSV_HEADER`
const PUNISH_HEADER: &str = "game,rule,steps,profile,nash_conv,nash_conv_answer,nash_conv_last,range,player,infoset,actions,own_reach,punish,argmin,free,negative,seconds,nc_mode";
/// ... and up to af0b492, all scored plain
const OLD_PUNISH_HEADER: &str = "game,rule,steps,profile,nash_conv,nash_conv_answer,nash_conv_last,range,player,infoset,actions,own_reach,punish,argmin,free,negative,seconds";

/// `lab punish --games G --algos R --steps T [--eps E] [--reach R] [--nc S] [--jobs N] --out FILE`
/// (topic 11): see `runner::final_profile` and `runner::punishability`
fn punish(args: &[String]) -> Result<(), String> {
    use std::io::Write;
    let mut game_names = vec![];
    let mut rule = None;
    let (mut steps, mut jobs, mut eps, mut reach) = (1000u64, 4usize, 1e-4f64, 1e-9f64);
    let mut force_last = false;
    let mut scoring: Option<Scoring> = None;
    let mut out: Option<std::path::PathBuf> = None;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{} needs a value", flag))?;
        match flag.as_str() {
            "--games" => game_names = value.split(',').map(String::from).collect(),
            "--algos" => rule = Some(Rule::parse(value)?),
            "--steps" => steps = number(flag, value)?,
            "--eps" => eps = number(flag, value)?,
            "--reach" => reach = number(flag, value)?,
            "--profile" => force_last = match value.as_str() {
                "better" => false,
                "last" => true,
                _ => return Err(String::from("--profile must be better or last")),
            },
            "--jobs" => jobs = number(flag, value)?,
            "--nc" => scoring = Some(Scoring::parse(value)?),
            "--out" => out = Some(std::path::PathBuf::from(value)),
            _ => return Err(format!("Unknown option: {}", flag)),
        }
    }
    let Some(out) = out else { return Err(String::from("lab punish needs --out")) };
    let Some(rule) = rule else { return Err(String::from("lab punish needs --algos (one rule)")) };
    if game_names.is_empty() {
        return Err(String::from("lab punish needs --games"));
    }
    if !(eps > 0.0 && eps < 1.0) {
        return Err(String::from("--eps must be in (0, 1)"));
    }
    let plain_asked = scoring == Some(Scoring::Plain);
    let scoring = scoring.unwrap_or_default();
    let layout = runner::results_layout(&out, PUNISH_HEADER, OLD_PUNISH_HEADER, scoring, plain_asked)?;
    let mark = layout.mark(scoring);
    lower_priority();
    let mut file = runner::open_results(&out, PUNISH_HEADER)?;
    for name in &game_names {
        let tree = games::build(name, 1)?;
        let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
        let algo = Algo::new(rule, Estimator::Full, 1);
        algo.check()?;
        let start = std::time::Instant::now();
        let (sigma, which, answer, last) = runner::final_profile(&tree, &algo, steps, force_last, scoring);
        let rows = runner::punishability(&tree, &sigma, eps, reach, jobs);
        let seconds = start.elapsed().as_secs_f64();
        let (low, high) = tree.payoff_range();
        let mut text = String::new();
        for r in &rows {
            text += &format!("{},{},{},{},{:e},{:e},{:e},{},{},{},{},{:e},{:e},{},{},{:e},{:.1}{}\n",
                name, algo.rule.label(), steps, which, answer.min(last), answer, last, high - low, r.player + 1, r.infoset, r.actions,
                r.own_reach, r.punish, r.argmin.map_or(-1, |a| a as i64), r.free, r.negative, seconds, mark);
        }
        file.write_all(text.as_bytes()).and_then(|_| file.flush()).map_err(|e| format!("Couldn't write {}: {}", out.display(), e))?;
        println!("{}: {} infosets, NashConv {:e} ({}), {:.1}s", name, rows.len(), answer.min(last), which, seconds);
    }
    Ok(())
}

/// `lab cycle --games G --algos R --steps T --window W --out FILE`: runs each rule (full
/// passes) for T iterations, then W more, and after each of those writes per action the
/// strategy, instant regret and accumulated regret, and per infoset its reach, the gain's
/// running k, the guess's scale and the product of its pace's factors (`Solver::diagnostics`);
/// with each run's NashConv of the last iterate at T and T + W, and with `/pace` how many times
/// it shrank and lifted an infoset's regrets. For E16's look at which cycles `/gain` misses.
/// `--kick I:STEP[:F]` (topic 10's follow-up 5) multiplies infoset I's regrets by F (0.5
/// unless given) once iteration STEP ends, an intervention on its sum alone (its strategy,
/// the pace's product and everything else are left as they are). `--pace-signal FILE` (topic
/// 11's follow-up 4) gives `/pacepun` and `/pacegate` their values, as `lab run` does.
fn cycle(args: &[String]) -> Result<(), String> {
    let mut game_names = vec![];
    let mut rules = vec![Rule::predictive_discounted_plus()];
    let (mut steps, mut window, mut jobs) = (1000u64, 40u64, 4usize);
    let mut scoring = Scoring::default();
    let mut out: Option<std::path::PathBuf> = None;
    let mut kick: Option<(usize, u64, f64)> = None;
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(format!("{} needs a value", flag))?;
        match flag.as_str() {
            "--games" => game_names = value.split(',').map(String::from).collect(),
            "--algos" => rules = value.split(',').map(Rule::parse).collect::<Result<_, _>>()?,
            "--steps" => steps = number(flag, value)?,
            "--window" => window = number(flag, value)?,
            "--jobs" => jobs = number(flag, value)?,
            "--nc" => scoring = Scoring::parse(value)?,
            "--out" => out = Some(std::path::PathBuf::from(value)),
            "--pace-signal" => runner::load_signals(value)?,
            "--kick" => {
                let bad = || format!("--kick takes I:STEP[:F], F above 0 (not {})", value);
                let parts: Vec<&str> = value.split(':').collect();
                if parts.len() < 2 || parts.len() > 3 {
                    return Err(bad());
                }
                let infoset = parts[0].parse::<usize>().map_err(|_| bad())?;
                let step = parts[1].parse::<u64>().map_err(|_| bad())?;
                let factor = match parts.get(2) {
                    Some(f) => f.parse::<f64>().ok().filter(|&f| f > 0.0 && f.is_finite()).ok_or_else(bad)?,
                    None => 0.5,
                };
                kick = Some((infoset, step, factor));
            }
            _ => return Err(format!("Unknown option: {}", flag)),
        }
    }
    let Some(out) = out else { return Err(String::from("lab cycle needs --out")) };
    if game_names.is_empty() {
        return Err(String::from("lab cycle needs --games"));
    }
    let mut runs = vec![];
    for game in &game_names {
        for rule in &rules {
            let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps + window) } else { rule.clone() };
            let algo = Algo::new(rule, Estimator::Full, 1);
            algo.check()?;
            runs.push((game.clone(), algo));
        }
    }
    lower_priority();
    let results = runner::parallel(&runs, jobs, |(name, algo)| -> Result<(String, String), String> {
        let tree = games::build(name, 1)?;
        let (low, high) = tree.payoff_range();
        let mut solver = Solver::new(&tree, algo.clone(), 1);
        if runner::reads_signal(&algo.rule) {
            solver.pace_signal = runner::pace_signal(&tree)
                .ok_or_else(|| format!("{} needs values for {}: give them with --pace-signal", algo.rule.label(), name))?;
        }
        let mut eval = scoring.evaluator(&tree);
        let mut sigma = vec![];
        if let Some((infoset, _, _)) = kick
            && infoset >= tree.infosets()
        {
            return Err(format!("--kick: {} has {} infosets", name, tree.infosets()));
        }
        let kicked = |solver: &mut Solver| {
            if let Some((infoset, step, factor)) = kick
                && solver.steps == step
            {
                solver.scale_regrets(infoset, factor);
            }
        };
        for _ in 0..steps {
            solver.step();
            kicked(&mut solver);
        }
        solver.current_strategy(&mut sigma);
        let before = eval.nash_conv(&sigma) / (high - low);
        let label = algo.rule.label();
        let (mut actions, mut infosets) = (String::new(), String::new());
        for step in steps + 1..=steps + window {
            solver.step();
            kicked(&mut solver);
            let (played, instant, regrets, per) = solver.diagnostics();
            for i in 0..tree.infosets() {
                let [cf, own, k, scale, pace] = per[i];
                infosets += &format!("{},{},{},{},{},{:e},{:e},{:e},{:e},{:e}\n", name, label, step, i, tree.info_player[i], cf, own, k, scale, pace);
                for (j, a) in tree.actions(i).enumerate() {
                    let guess = if instant.is_empty() { 0.0 } else { instant[a] };
                    actions += &format!("{},{},{},{},{},{:e},{:e},{:e}\n", name, label, step, i, j, played[a], guess, regrets[a]);
                }
            }
        }
        solver.current_strategy(&mut sigma);
        let after = eval.nash_conv(&sigma) / (high - low);
        // with a pace, how many times it shrank and lifted an infoset's regrets over the run
        let mut pace = if algo.rule.pace.is_some() { format!("; pace: {} shrinks, {} lifts", solver.paced_down, solver.paced_up) } else { String::new() };
        if algo.rule.pace_grow_test.is_some() {
            pace += &format!("; growth: {} grown, {} kept, {} undone", solver.paced_grown, solver.grow_kept, solver.grow_undone);
        }
        if let Some((infoset, step, factor)) = kick {
            pace += &format!("; kick: infoset {} by {} after {}", infoset, factor, step);
        }
        println!("{} {}: last iterate's NashConv {:.3e} at {} and {:.3e} at {}{}", name, label, before, steps, after, steps + window, pace);
        Ok((actions, infosets))
    });
    let mut actions = String::from("game,rule,step,infoset,action,sigma,instant,regret\n");
    let mut infosets = String::from("game,rule,step,infoset,player,cf_reach,own_reach,k,scale,pace\n");
    for r in results {
        let (a, i) = r?;
        actions += &a;
        infosets += &i;
    }
    let mut second = out.clone();
    second.set_extension("infosets.csv");
    std::fs::write(&out, actions).map_err(|e| format!("Couldn't write {}: {}", out.display(), e))?;
    std::fs::write(&second, infosets).map_err(|e| format!("Couldn't write {}: {}", second.display(), e))?;
    Ok(())
}

fn export(args: &[String]) -> Result<(), String> {
    let [name, path] = args else { return Err(String::from("lab export needs a game and a file")) };
    let tree: GameTree = games::build(name, 4)?;
    let file = std::fs::File::create(path).map_err(|e| format!("Couldn't create {}: {}", path, e))?;
    let mut out = std::io::BufWriter::new(file);
    tree.save(&mut out).map_err(|e| format!("Couldn't write {}: {}", path, e))?;
    println!("{}: {} nodes, {} infosets -> {}", name, tree.nodes.len(), tree.infosets(), path);
    Ok(())
}

/// Runs at idle priority, so a sweep gives way to whatever else the machine is doing: its
/// threads get only the processor time that nothing of a higher class wants
#[cfg(windows)]
fn lower_priority() {
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
    }
    const IDLE_PRIORITY_CLASS: u32 = 0x40;
    // Safety: both take and return plain values, and the pseudo-handle is always valid
    unsafe {
        SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS);
    }
}

#[cfg(not(windows))]
fn lower_priority() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_lists() {
        assert_eq!(seeds("3").unwrap(), vec![3]);
        assert_eq!(seeds("1-4").unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(seeds("1,2,5-7").unwrap(), vec![1, 2, 5, 6, 7]);
        assert!(seeds("a").is_err());
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("rust_mc_cfr-lab-cli-{}-{}.csv", name, std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    fn strings(words: &[&str], path: &std::path::Path, extra: &[&str]) -> Vec<String> {
        words.iter().map(|w| w.to_string()).chain([path.display().to_string()]).chain(extra.iter().map(|w| w.to_string())).collect()
    }

    /// Each data row's fields
    fn rows(path: &std::path::Path) -> (String, Vec<Vec<String>>) {
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let header = lines.next().unwrap().to_string();
        (header, lines.map(|l| l.split(',').map(String::from).collect()).collect())
    }

    /// `lab run` without --nc scores precisely: the rows `--nc precise` writes, but for the
    /// solving time, marked precise; `--nc plain` writes the plain run, under its own id
    #[test]
    fn run_scores_precisely_by_default_and_marks_its_rows() {
        let words = ["--games", "duel:seed=56", "--algos", "pdcfr+", "--est", "full", "--steps", "300", "--jobs", "1", "--out"];
        let (default, precise, plain) = (temp("default"), temp("precise"), temp("plain"));
        run(&strings(&words, &default, &[]), false).unwrap();
        run(&strings(&words, &precise, &["--nc", "precise"]), false).unwrap();
        run(&strings(&words, &plain, &["--nc", "plain"]), false).unwrap();
        let (seconds, last) = (9, runner::CSV_HEADER.split(',').count() - 1);
        let without_seconds = |r: &Vec<String>| r.iter().enumerate().filter(|(i, _)| *i != seconds).map(|(_, f)| f.clone()).collect::<Vec<_>>();
        let (hd, d) = rows(&default);
        let (hp, p) = rows(&precise);
        let (hq, q) = rows(&plain);
        assert_eq!((hd.as_str(), hp.as_str(), hq.as_str()), (runner::CSV_HEADER, runner::CSV_HEADER, runner::CSV_HEADER));
        assert!(!d.is_empty() && d.len() == p.len() && d.len() == q.len());
        for ((d, p), q) in d.iter().zip(&p).zip(&q) {
            assert_eq!(without_seconds(d), without_seconds(p));
            assert_eq!((d[last].as_str(), q[last].as_str()), ("precise", "plain"));
            assert_ne!(d[0], q[0]);
            // the same checkpoints, nodes and value
            assert_eq!((&d[7], &d[8], &d[12]), (&q[7], &q[8], &q[12]));
        }
        for path in [default, precise, plain] {
            let _ = std::fs::remove_file(path);
        }
    }

    /// `lab punish` follows `lab run`'s rule for files from before the scoring column, and
    /// marks new ones; `lab trace` marks its file
    #[test]
    fn punish_and_trace_mark_their_scoring() {
        let path = temp("punish");
        let words = ["--games", "kuhn", "--algos", "pdcfr+", "--steps", "50", "--jobs", "1", "--out"];
        std::fs::write(&path, format!("{}\n", OLD_PUNISH_HEADER)).unwrap();
        assert!(punish(&strings(&words, &path, &[])).unwrap_err().contains("--nc plain"));
        assert!(punish(&strings(&words, &path, &["--nc", "precise"])).is_err());
        punish(&strings(&words, &path, &["--nc", "plain"])).unwrap();
        let (header, old) = rows(&path);
        assert_eq!(header, OLD_PUNISH_HEADER);
        assert!(!old.is_empty() && old.iter().all(|r| r.len() == OLD_PUNISH_HEADER.split(',').count()));
        std::fs::remove_file(&path).unwrap();
        punish(&strings(&words, &path, &[])).unwrap();
        let (header, new) = rows(&path);
        assert_eq!(header, PUNISH_HEADER);
        assert_eq!(new.len(), old.len());
        assert!(new.iter().all(|r| r.len() == PUNISH_HEADER.split(',').count() && r.last().unwrap() == "precise"));
        std::fs::remove_file(&path).unwrap();

        let words = ["--games", "kuhn", "--steps", "30", "--jobs", "1", "--out"];
        trace(&strings(&words, &path, &["--nc", "plain"])).unwrap();
        let (header, plain) = rows(&path);
        assert!(header.ends_with(",payoff_range,nc_mode"));
        trace(&strings(&words, &path, &[])).unwrap();
        let (_, precise) = rows(&path);
        assert!(plain.iter().all(|r| r.last().unwrap() == "plain") && precise.iter().all(|r| r.last().unwrap() == "precise"));
        assert_eq!(plain.len(), precise.len());
        std::fs::remove_file(&path).unwrap();
    }

    /// `lab features` skips a game only if the file holds it scored the same way
    #[test]
    fn features_skip_only_the_same_scoring() {
        let set = |games: &[&str]| games.iter().map(|g| g.to_string()).collect::<std::collections::HashSet<String>>();
        let marked = "game,nodes,nc_mode\nkuhn,55,plain\nleduc,10,precise\r\n";
        assert_eq!(features_done(marked, Layout::Marked, Scoring::Plain), set(&["kuhn"]));
        assert_eq!(features_done(marked, Layout::Marked, Scoring::Precise), set(&["leduc"]));
        let old = "game,nodes\nkuhn,55\nleduc,10\n";
        assert_eq!(features_done(old, Layout::Unmarked, Scoring::Plain), set(&["kuhn", "leduc"]));
    }
}
