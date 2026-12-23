//! Runs: one (game, algorithm, seed, budget) each, giving a curve of exact exploitability
//! against work done, and a pool that runs many side by side and keeps their results
//!
//! A run uses one thread and repeats exactly from its spec. Results are appended to a CSV
//! file a whole run at a time, keyed by a hash of the spec, so a sweep that is run again
//! (after a stop, or with more seeds) only does the runs the file doesn't have yet.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::games;
use super::solver::{Algo, Baseline, Estimator, EventKind, RestartEvent, Rule, Solver};
use super::tree::{Evaluator, GameTree};
use crate::cfr::{CounterFactualRegret, Sampling};
use crate::fp_mode;
use crate::game::{Game, Infoset, Player};
use crate::regret::{RegretProvider, SharedRegretProvider};

/// Where `lab run --events` logs every restart check of the runs with restarts, if set
pub static EVENTS: Mutex<Option<std::fs::File>> = Mutex::new(None);

pub const EVENTS_HEADER: &str = "run_id,game,rule,step,work,kind,count,anchor,average,extrapolated,iterate,distance,added,dropped,spread,flips,trend";

/// Where `lab run --support` logs when the last iterate's support changed, in runs with
/// restarts, if set (`Solver::support_log`)
pub static SUPPORT: Mutex<Option<std::fs::File>> = Mutex::new(None);

pub const SUPPORT_HEADER: &str = "run_id,game,rule,first,last,flips";

/// Where `lab run --sums` logs the sizes of the regret sums at each restart, in runs with
/// restarts and exact checks, if set (`Solver::sums_log`)
pub static SUMS: Mutex<Option<std::fs::File>> = Mutex::new(None);

pub const SUMS_HEADER: &str = "run_id,game,rule,step,kind,infosets,mass_mean,mass_cf_median,held_median,held_gmean,held_n";

/// Topic 15's follow-up 5: where `lab run --diag` logs each infoset's state every
/// `DIAG_EVERY` iterations of a full-pass run, if set. Reading the state changes nothing.
pub static DIAG: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// How many iterations apart `--diag` logs (`--diag-every`)
pub static DIAG_EVERY: AtomicU64 = AtomicU64::new(100);

/// `step` counts iterations, `work` iterations and restart checks (the checkpoints' unit);
/// per infoset: its counterfactual reach, the gain's running k, the guess's scale, the product
/// of its pace's factors (reset at each restart under `:undo`; `Solver::diagnostics`), the sum
/// of its positive regrets and g = k / sum (0 without a positive regret); then per action,
/// separated by `;`, its regret and the strategy the next iteration plays
pub const DIAG_HEADER: &str = "run_id,game,rule,step,work,restarts,infoset,player,reach_cf,k,scale,pace,sum,g,regrets,sigma";

/// Next-rule experiment B: where `lab run --growth` logs what became of the growths of a
/// full-pass run under `/pacegrowtest`, if set. Reading it changes nothing.
pub static GROWTH: Mutex<Option<std::fs::File>> = Mutex::new(None);

/// At the run's end, per infoset with a growth: growths started, kept and undone, those of the
/// kept and undone decided without a moving pass, those a restart ended first, its next block
/// (in multiples of W), and `held`, the mean over the run's iterations of the log10 of its
/// product of growths (0 when nothing it grew stands). Then one row for the game, infoset
/// `all`: the sums (block: the infosets with a growth; held: the mean over all its infosets).
pub const GROWTH_HEADER: &str = "run_id,game,rule,steps,infoset,grown,kept,undone,still,ended,block,held";

/// How the lab scores a NashConv it reports (`--nc`): a run's checkpoints (`nash_conv`,
/// `nash_conv_last`, and which of the average and the restart point answers), `lab trace`,
/// `lab punish`'s profile and NashConvs, `lab features` and `lab cycle`.
///
/// Scoring only: no rule's decisions see it (restart checks use the rule's own evaluator,
/// plain unless the rule has `/precise`). It moves reported values below about 1e-14 x the
/// payoff range, which of two answers within rounding of each other is taken, and with
/// `--stop` where a run stops if its NashConv is within rounding of the threshold
/// (results/stab-report.md).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scoring {
    /// Two f64 best responses summed (`Evaluator::new`): the default up to commit af0b492,
    /// for reproducing results from before the switch. Error about 1e-15 x range.
    Plain,
    /// Both best responses and their sum in double-double (`Evaluator::precise`): error about
    /// 1e-31 x range, never negative beyond that. The default after af0b492.
    #[default]
    Precise,
}

impl Scoring {
    /// The name `--nc` takes and the `nc_mode` column holds
    pub fn label(self) -> &'static str {
        match self {
            Scoring::Plain => "plain",
            Scoring::Precise => "precise",
        }
    }

    pub fn parse(text: &str) -> Result<Scoring, String> {
        match text {
            "plain" => Ok(Scoring::Plain),
            "precise" => Ok(Scoring::Precise),
            _ => Err(String::from("--nc takes precise or plain")),
        }
    }

    /// An evaluator whose `nash_conv` scores this way
    pub fn evaluator(self, game: &GameTree) -> Evaluator<'_> {
        match self {
            Scoring::Plain => Evaluator::new(game),
            Scoring::Precise => Evaluator::precise(game),
        }
    }
}

/// Topic 11: per game, the static pace signal of `/pacepun` (`lab run --pace-signal`), as
/// (infoset, value) pairs; infosets not given have none
pub static SIGNALS: Mutex<Option<HashMap<String, Vec<(usize, f64)>>>> = Mutex::new(None);

/// Reads a `--pace-signal` file into `SIGNALS`: tab-separated lines GAME, INFOSET (the
/// tree's number), VALUE; lines that don't parse (a header) are skipped
pub fn load_signals(path: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Couldn't read {}: {}", path, e))?;
    let mut map: HashMap<String, Vec<(usize, f64)>> = HashMap::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
        if let [game, infoset, v] = fields[..]
            && let (Ok(i), Ok(v)) = (infoset.parse::<usize>(), v.parse::<f64>())
        {
            map.entry(game.to_string()).or_default().push((i, v));
        }
    }
    *SIGNALS.lock().unwrap() = Some(map);
    Ok(())
}

/// Whether a rule reads `Solver::pace_signal`: `/pacepun` as its signal, `/pacegate` as its
/// gate (topic 11), `/pacegrowcoin:...:own` as its infosets' P (next-rule experiment B),
/// `/guessat` as its infosets' guess scales (topic 19), `/sumat` as the sums it holds (topic 30)
pub fn reads_signal(rule: &Rule) -> bool {
    rule.pace_pun.is_some() || rule.pace_gate || rule.guess_at || rule.sum_at.is_some() || rule.pace_grow_coin.is_some_and(|(_, _, own)| own)
}

/// The game's `/pacepun` signal (or `/pacegate` gate) as a per-infoset vector (NaN where
/// none is given), if `--pace-signal` gave any for it
pub fn pace_signal(game: &GameTree) -> Option<Vec<f64>> {
    let signals = SIGNALS.lock().unwrap();
    let pairs = signals.as_ref()?.get(&game.name)?;
    let mut out = vec![f64::NAN; game.infosets()];
    for &(i, v) in pairs {
        if i < out.len() {
            out[i] = v;
        }
    }
    Some(out)
}

/// What does the solving
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Engine {
    /// `lab::solver`, on the game's tree
    Lab,
    /// `cfr::CounterFactualRegret` with the shared store, on one thread: the solver the
    /// rest of the crate trains with, for checking the lab against it
    Reference,
}

/// How much work a run does. Checkpoints are in the same unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Budget {
    /// Full-width iterations, or sampled traversals
    Steps(u64),
    /// Nodes visited
    Touches(u64),
}

#[derive(Clone, Debug)]
pub struct RunSpec {
    pub game: String,
    pub algo: Algo,
    pub engine: Engine,
    pub seed: u64,
    pub budget: Budget,
    /// The first checkpoint; later ones are spaced geometrically up to the budget
    pub first: u64,
    pub points_per_decade: f64,
    /// Topic 15: extra checkpoints (`--at`), merged into the geometric ones
    pub extra: Vec<u64>,
    /// Topic 15 (`--stop X:AFTER`): end the run at the first checkpoint at or after AFTER
    /// whose NashConv (the better of the average and the last iterate) is below X
    pub stop: Option<(f64, u64)>,
    /// How its checkpoints are scored (`--nc`)
    pub scoring: Scoring,
}

impl RunSpec {
    /// Names the run in result files: a hash of everything that decides its curve
    pub fn id(&self) -> String {
        let text = format!("{}|{:?}|{}|{}|{}|{}|{:?}|{}|{}",
            self.game, self.engine, self.algo.rule.label(), self.algo.estimator_label(), self.algo.clock_label(),
            self.seed, self.budget, self.first, self.points_per_decade);
        // the topic 15 options join the hash only when given, so earlier ids stay as they were
        let mut text = text;
        if !self.extra.is_empty() {
            text += &format!("|at{:?}", self.extra);
        }
        if let Some((below, after)) = self.stop {
            text += &format!("|stop{}:{}", below, after);
        }
        // so does precise scoring: a plain run keeps the id it had up to af0b492, and a
        // file's plain rows never stand in for a precise run or the other way round
        if self.scoring != Scoring::Plain {
            text += &format!("|nc={}", self.scoring.label());
        }
        format!("{:016x}", Infoset::new(text.as_str()).hash)
    }

    fn describe(&self) -> String {
        let sampled = self.algo.estimator != Estimator::Full;
        format!("{} {} {}{}{}{}", self.game, self.algo.rule.label(), self.algo.estimator_label(),
            if sampled { format!(" batch {}", self.algo.clock_label()) } else { String::new() },
            if sampled { format!(" seed {}", self.seed) } else { String::new() },
            if self.engine == Engine::Reference { " (reference engine)" } else { "" })
    }
}

/// A checkpoint of a run
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub steps: u64,
    /// Nodes visited (0 from the reference engine, which doesn't count them)
    pub touches: u64,
    /// Solving time so far; evaluations aren't counted
    pub seconds: f64,
    /// Of the average strategy
    pub nash_conv: f64,
    /// Of the strategy the next iteration would play (NaN from the reference engine)
    pub nash_conv_last: f64,
    /// What P1 gets when both play the average strategy
    pub value: f64,
}

/// `first`, then `per_decade` points to each factor of 10, ending at `budget`
pub fn checkpoints(first: u64, budget: u64, per_decade: f64) -> Vec<u64> {
    let mut points = vec![];
    let growth = 10f64.powf(1.0 / per_decade.max(0.01));
    let mut x = first.max(1) as f64;
    loop {
        let point = x.round() as u64;
        if point >= budget {
            break;
        }
        if points.last() != Some(&point) {
            points.push(point);
        }
        x *= growth;
    }
    points.push(budget);
    points
}

pub fn run(game: &GameTree, spec: &RunSpec) -> Result<Vec<Point>, String> {
    // the job threads' precision, whichever thread calls
    fp_mode::solving(|| run_here(game, spec))
}

fn run_here(game: &GameTree, spec: &RunSpec) -> Result<Vec<Point>, String> {
    spec.algo.check()?;
    if reads_signal(&spec.algo.rule) && pace_signal(game).is_none() {
        return Err(format!("{} needs the infosets' punishability (or gate, guess scales or regret sums) for {}: give it with --pace-signal", spec.algo.rule.label(), spec.game));
    }
    match spec.engine {
        Engine::Lab => Ok(lab_curve(game, spec)),
        Engine::Reference if !spec.algo.rule.is_basic() => Err(format!("The reference engine doesn't have {}", spec.algo.rule.label())),
        Engine::Reference if spec.algo.baseline != Baseline::None || spec.algo.clock_nodes > 0 || spec.algo.stop > 0 || spec.algo.estimator == Estimator::Chance =>
            Err(String::from("The reference engine has external and outcome sampling only, without baselines, and clocks only by batch")),
        Engine::Reference => games::reference_run(game, spec),
    }
}

fn lab_curve(game: &GameTree, spec: &RunSpec) -> Vec<Point> {
    let mut solver = Solver::new(game, spec.algo.clone(), spec.seed);
    if reads_signal(&spec.algo.rule) {
        solver.pace_signal = pace_signal(game).unwrap_or_default();
    }
    let logging = (spec.algo.rule.average_restart.is_some() || spec.algo.rule.mi.is_some()) && EVENTS.lock().unwrap().is_some();
    if logging {
        solver.events = Some(vec![]);
    }
    let tracing = spec.algo.rule.average_restart.is_some() && SUPPORT.lock().unwrap().is_some();
    if tracing {
        solver.support_log = Some(vec![]);
    }
    let sizing = spec.algo.rule.average_restart.is_some() && SUMS.lock().unwrap().is_some();
    if sizing {
        solver.sums_log = Some(vec![]);
    }
    let diagnosing = spec.algo.estimator == Estimator::Full && DIAG.lock().unwrap().is_some();
    let every = DIAG_EVERY.load(Ordering::Relaxed).max(1);
    let diag_prefix = if diagnosing { format!("{},{},{}", spec.id(), spec.game, spec.algo.rule.label()) } else { String::new() };
    let mut diag_rows = String::new();
    let mut diag_sigma = vec![];
    let growing = spec.algo.estimator == Estimator::Full && spec.algo.rule.pace_grow_test.is_some() && GROWTH.lock().unwrap().is_some();
    let mut held = vec![0.0f64; if growing { game.infosets() } else { 0 }];
    let mut evaluator = spec.scoring.evaluator(game);
    let (budget, by_touches) = match spec.budget {
        Budget::Steps(n) => (n, false),
        Budget::Touches(n) => (n, true),
    };
    let mut curve = vec![];
    let mut solving = Duration::ZERO;
    let mut sigma = vec![];
    let mut targets = checkpoints(spec.first, budget, spec.points_per_decade);
    targets.extend(spec.extra.iter().copied().filter(|&x| x >= 1 && x < budget));
    if let Some((_, after)) = spec.stop {
        if after >= 1 && after < budget {
            targets.push(after);
        }
    }
    targets.sort_unstable();
    targets.dedup();
    for target in targets {
        let start = Instant::now();
        // a restart's checks count as iterations
        while (if by_touches { solver.touches } else { solver.steps + solver.checks }) < target {
            solver.step();
            if diagnosing && solver.steps % every == 0 {
                diag_record(game, &solver, &diag_prefix, &mut diag_sigma, &mut diag_rows);
            }
            if growing {
                for (sum, &x) in held.iter_mut().zip(solver.grown_now()) {
                    if x != 1.0 {
                        *sum += x.log10();
                    }
                }
            }
        }
        solving += start.elapsed();
        solver.average_strategy(&mut sigma);
        let mut nash_conv = evaluator.nash_conv(&sigma);
        let mut value = evaluator.profile_value(&sigma);
        // a restarted run answers with the better of its average and its last restart point
        if let Some(point) = solver.restart_point() {
            let restarted = evaluator.nash_conv(point);
            if restarted < nash_conv {
                nash_conv = restarted;
                value = evaluator.profile_value(point);
            }
        }
        solver.current_strategy(&mut sigma);
        let last = evaluator.nash_conv(&sigma);
        curve.push(Point {
            steps: solver.steps + solver.checks,
            touches: solver.touches,
            seconds: solving.as_secs_f64(),
            nash_conv,
            nash_conv_last: last,
            value,
        });
        if let Some((below, after)) = spec.stop {
            let p = curve.last().unwrap();
            if p.steps >= after && p.nash_conv.min(p.nash_conv_last) < below {
                break;
            }
        }
    }
    if logging {
        // with /mi, a closing row: the floor's last growth, its growths and highest level
        if let Some((last, growths, level)) = solver.floor_summary() {
            let work = last + solver.checks;
            solver.events.as_mut().unwrap().push(RestartEvent {
                step: last,
                work,
                kind: EventKind::FloorLast,
                count: growths,
                anchor: level,
                average: f64::NAN,
                extrapolated: f64::NAN,
                iterate: f64::NAN,
                distance: f64::NAN,
                added: f64::NAN,
                dropped: f64::NAN,
                spread: f64::NAN,
                flips: 0,
                trend: f64::NAN,
            });
        }
        let id = spec.id();
        let mut rows = String::new();
        for e in solver.events.as_deref().unwrap_or_default() {
            rows += &format!("{},{},{},{},{},{},{},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{:e},{},{:e}\n",
                id, spec.game, spec.algo.rule.label(), e.step, e.work, e.kind.label(), e.count, e.anchor, e.average, e.extrapolated,
                e.iterate, e.distance, e.added, e.dropped, e.spread, e.flips, e.trend);
        }
        if let Some(file) = EVENTS.lock().unwrap().as_mut() {
            file.write_all(rows.as_bytes()).and_then(|_| file.flush()).expect("Couldn't write the events file");
        }
    }
    if tracing {
        let id = spec.id();
        let mut rows = String::new();
        for (first, last, flips) in solver.support_log.as_deref().unwrap_or_default() {
            rows += &format!("{},{},{},{},{},{}\n", id, spec.game, spec.algo.rule.label(), first, last, flips);
        }
        if let Some(file) = SUPPORT.lock().unwrap().as_mut() {
            file.write_all(rows.as_bytes()).and_then(|_| file.flush()).expect("Couldn't write the support file");
        }
    }
    if sizing {
        let id = spec.id();
        let mut rows = String::new();
        for r in solver.sums_log.as_deref().unwrap_or_default() {
            rows += &format!("{},{},{},{},{},{},{:e},{:e},{:e},{:e},{}\n", id, spec.game, spec.algo.rule.label(), r.step, r.kind.label(), r.infosets,
                r.mass_mean, r.mass_cf_median, r.held_median, r.held_gmean, r.held_n);
        }
        if let Some(file) = SUMS.lock().unwrap().as_mut() {
            file.write_all(rows.as_bytes()).and_then(|_| file.flush()).expect("Couldn't write the sums file");
        }
    }
    if growing {
        let prefix = format!("{},{},{},{}", spec.id(), spec.game, spec.algo.rule.label(), solver.steps);
        let mut rows = String::new();
        let mut all = [0u64; 5];
        let mut grew = 0;
        for (i, sum) in held.iter().enumerate() {
            let (n, block) = solver.growth_counts(i);
            if n[0] > 0 {
                rows += &format!("{},{},{},{},{},{},{},{},{:e}\n", prefix, i, n[0], n[1], n[2], n[3], n[4], block, sum / solver.steps.max(1) as f64);
                grew += 1;
            }
            for (a, x) in all.iter_mut().zip(n) {
                *a += x as u64;
            }
        }
        let mean = held.iter().sum::<f64>() / (solver.steps.max(1) as f64 * held.len().max(1) as f64);
        rows += &format!("{},all,{},{},{},{},{},{},{:e}\n", prefix, all[0], all[1], all[2], all[3], all[4], grew, mean);
        if let Some(file) = GROWTH.lock().unwrap().as_mut() {
            file.write_all(rows.as_bytes()).and_then(|_| file.flush()).expect("Couldn't write the growth file");
        }
    }
    if diagnosing && let Some(file) = DIAG.lock().unwrap().as_mut() {
        file.write_all(diag_rows.as_bytes()).and_then(|_| file.flush()).expect("Couldn't write the diag file");
    }
    curve
}

/// `--diag`: one row per infoset of the solver's state after its latest iteration (and any
/// restart check that followed it), as `DIAG_HEADER` lays it out. Reads only.
fn diag_record(game: &GameTree, solver: &Solver, prefix: &str, sigma: &mut Vec<f64>, rows: &mut String) {
    use std::fmt::Write as _;
    let (_, _, regrets, per) = solver.diagnostics();
    solver.current_strategy(sigma);
    for i in 0..game.infosets() {
        let [cf, _own, k, scale, pace] = per[i];
        let range = game.actions(i);
        let sum: f64 = regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
        let g = if sum > 0.0 && k.is_finite() { k / sum } else { 0.0 };
        let join = |v: &[f64]| v.iter().map(|x| format!("{:e}", x)).collect::<Vec<_>>().join(";");
        let _ = writeln!(rows, "{},{},{},{},{},{},{:e},{:e},{:e},{:e},{:e},{:e},{},{}", prefix, solver.steps, solver.steps + solver.checks,
            solver.restarts, i, game.info_player[i], cf, k, scale, pace, sum, g, join(&regrets[range.clone()]), join(&sigma[range]));
    }
}

/// A checkpoint of a traced run
#[derive(Clone, Copy, Debug)]
pub struct TracePoint {
    pub steps: u64,
    pub nash_conv: f64,
    pub nash_conv_last: f64,
    /// The largest gap between a sequence's probability under the last iterate and under
    /// the run's reference strategy
    pub distance_last: f64,
    /// The same for the average strategy
    pub distance: f64,
}

/// A full-pass run's checkpoints with how far its strategies are from where it ends:
/// the reference is the better of the final average and last iterate, whose NashConv is
/// returned with the points. NashConv over distance along the way estimates how sharp
/// the equilibrium is (analysis/sharpness.py measures that exactly, by LP). NashConvs, and
/// so which strategy is the reference, are scored as `scoring` says.
pub fn trace(game: &GameTree, algo: &Algo, steps: u64, per_decade: f64, scoring: Scoring) -> (Vec<TracePoint>, f64) {
    let mut solver = Solver::new(game, algo.clone(), 0);
    let mut evaluator = scoring.evaluator(game);
    let mut sigma = vec![];
    let mut kept = vec![];
    let mut points = vec![];
    for target in checkpoints(1, steps, per_decade) {
        while solver.steps + solver.checks < target {
            solver.step();
        }
        solver.average_strategy(&mut sigma);
        let mut nash_conv = evaluator.nash_conv(&sigma);
        if let Some(point) = solver.restart_point() {
            let restarted = evaluator.nash_conv(point);
            if restarted < nash_conv {
                nash_conv = restarted;
                sigma.copy_from_slice(point);
            }
        }
        let average = game.plans(&sigma);
        solver.current_strategy(&mut sigma);
        let nash_conv_last = evaluator.nash_conv(&sigma);
        kept.push((average, game.plans(&sigma)));
        points.push(TracePoint { steps: solver.steps + solver.checks, nash_conv, nash_conv_last, distance_last: 0.0, distance: 0.0 });
    }
    let end = points.last().expect("a run has a checkpoint");
    let from_last = end.nash_conv_last < end.nash_conv;
    let reference_gap = end.nash_conv.min(end.nash_conv_last);
    let (average, last) = kept.last().unwrap().clone();
    let reference = if from_last { last } else { average };
    let gap = |a: &[f64]| a.iter().zip(&reference).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    for (point, (average, last)) in points.iter_mut().zip(&kept) {
        point.distance = gap(average);
        point.distance_last = gap(last);
    }
    (points, reference_gap)
}

/// A run of the `Game`-walking sampler, measured on `tree` (the same game's)
pub fn reference_curve<G: Game + Clone>(make: fn() -> G, tree: &GameTree, spec: &RunSpec) -> Vec<Point> {
    let Budget::Steps(budget) = spec.budget else { panic!("The reference engine counts traversals, not nodes: use --steps") };
    let sampling = match spec.algo.estimator {
        Estimator::External => Sampling::External,
        Estimator::Outcome { epsilon } => Sampling::Outcome { epsilon: epsilon as f32 },
        Estimator::Full | Estimator::Chance => panic!("The reference engine samples: use --est es or os"),
    };
    let mut config = spec.algo.rule.to_config();
    let mut regrets = SharedRegretProvider::new(&config);
    config.is_strategy = true;
    let mut strategy = SharedRegretProvider::new(&config);
    let mut cfr = CounterFactualRegret::new(regrets.get_handler(), strategy.get_handler());
    cfr.set_batch(spec.algo.batch.min(i32::MAX as u64) as i32);
    cfr.set_sampling(sampling);
    cfr.set_seed(spec.seed);

    let mut evaluator = spec.scoring.evaluator(tree);
    let mut curve = vec![];
    let mut solving = Duration::ZERO;
    let mut sigma = vec![0.0; tree.num_actions()];
    let mut probs = vec![];
    let mut done = 0u64;
    for target in checkpoints(spec.first, budget, spec.points_per_decade) {
        let start = Instant::now();
        while done < target {
            cfr.set_iteration(done);
            cfr.search(make(), 0);
            done += 1;
        }
        solving += start.elapsed();
        for infoset in 0..tree.infosets() {
            let range = tree.actions(infoset);
            let player = if tree.info_player[infoset] == 0 { Player::P1 } else { Player::P2 };
            cfr.get_avg_strategy_into(player, &Infoset { hash: tree.info_key[infoset] }, range.len(), &mut probs)
                .expect("Strategy provider closed");
            for (s, &p) in sigma[range].iter_mut().zip(&probs) {
                *s = p as f64;
            }
        }
        curve.push(Point {
            steps: done,
            touches: 0,
            seconds: solving.as_secs_f64(),
            nash_conv: evaluator.nash_conv(&sigma),
            nash_conv_last: f64::NAN,
            value: evaluator.profile_value(&sigma),
        });
    }
    curve
}

/// How noisy a sampling scheme's regrets are, at one strategy
#[derive(Clone, Copy, Debug)]
pub struct ProbeResult {
    /// The variance of one traversal's sampled regrets, summed over every infoset and
    /// action of both players
    pub variance: f64,
    /// The same for the exact regrets' squares: the signal the noise is set against
    pub signal: f64,
    /// Nodes visited per traversal
    pub nodes: f64,
    /// The variance of each traversal's estimate of the game's value (NaN without a
    /// baseline, which is a different code path: give the zero baseline)
    pub root_variance: f64,
    /// The largest gap between an action's mean sampled regret and its exact one, in
    /// standard errors of the mean (or in absolute terms, if it has no variance). A few is
    /// normal over hundreds of actions. More can mean bias, but also heavy tails: with
    /// a predictive baseline under outcome sampling nearly all the noise left is in paths
    /// too rare to have been sampled yet, and an action can sit tens of standard errors
    /// off until one is (on Leduc: 17 after 1M samples, 29 after 3M, 3 after 10M).
    pub max_z: f64,
}

/// Runs `warm` steps of `algo`, then holds the strategy there and measures `samples`
/// traversals' sampled regrets against the exact ones. The baseline goes on learning.
pub fn probe(game: &GameTree, algo: &Algo, seed: u64, warm: u64, samples: u64) -> ProbeResult {
    let mut solver = Solver::new(game, algo.clone(), seed);
    for _ in 0..warm {
        solver.step();
    }
    let mut sigma = vec![];
    solver.current_strategy(&mut sigma);
    let mut exact = Solver::new(game, Algo::new(Rule::vanilla(), Estimator::Full, 1), 0);
    exact.frozen = Some(sigma.clone());
    exact.step();
    solver.frozen = Some(sigma);
    solver.start_probe();
    let touches = solver.touches;
    for _ in 0..samples {
        solver.step();
    }
    let probe = solver.probe().unwrap();
    let [n, sum, squares] = probe.root;
    let root_variance = if n > 0.0 { (squares / n - (sum / n).powi(2)).max(0.0) } else { f64::NAN };
    let mut result = ProbeResult { variance: 0.0, signal: 0.0, nodes: (solver.touches - touches) as f64 / samples as f64, root_variance, max_z: 0.0 };
    for infoset in 0..game.infosets() {
        let n = probe.traversals[game.info_player[infoset] as usize].max(1) as f64;
        for slot in game.actions(infoset) {
            let mean = probe.sum[slot] / n;
            let variance = (probe.squares[slot] / n - mean * mean).max(0.0);
            result.variance += variance;
            result.signal += exact.regrets[slot] * exact.regrets[slot];
            let gap = (mean - exact.regrets[slot]).abs();
            let z = if variance > 1e-24 { gap / (variance / n).sqrt() } else { gap * 1e9 };
            result.max_z = result.max_z.max(z);
        }
    }
    result
}

/// `f` on each item, on `jobs` threads (with `fp_mode::solving`'s precision); results in
/// the items' order
pub fn parallel<T: Sync, R: Send>(items: &[T], jobs: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, R)>> = Mutex::new(vec![]);
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, items.len().max(1)) {
            std::thread::Builder::new().stack_size(STACK).spawn_scoped(scope, || fp_mode::solving(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(index) else { break };
                let result = f(item);
                results.lock().unwrap().push((index, result));
            })).expect("Couldn't start a job thread");
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.0);
    results.into_iter().map(|r| r.1).collect()
}

/// The run CSV's columns. The last, `nc_mode`, is the scoring (`Scoring::label`); it came
/// after af0b492 and goes last so readers by position still find the others.
pub const CSV_HEADER: &str = "run_id,game,engine,rule,estimator,batch,seed,steps,touches,seconds,nash_conv,nash_conv_last,value,nc_mode";

/// The run CSV's columns up to af0b492, all scored plain: `CSV_HEADER` without `nc_mode`
pub const OLD_CSV_HEADER: &str = "run_id,game,engine,rule,estimator,batch,seed,steps,touches,seconds,nash_conv,nash_conv_last,value";

/// How rows are laid out in a results file whose header ends in `nc_mode`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// With the scoring as the last column (every new file)
    Marked,
    /// Without it, as before the column, for extending a file from before it with plain
    /// scores (`results_layout`)
    Unmarked,
}

impl Layout {
    /// The scoring column's field, with its comma, or nothing
    pub fn mark(self, scoring: Scoring) -> String {
        match self {
            Layout::Marked => format!(",{}", scoring.label()),
            Layout::Unmarked => String::new(),
        }
    }
}

/// How rows scored by `scoring` may be appended to the results file at `path`, whose current
/// header is `header` (ending in `,nc_mode`) and whose header before that column was `old`:
///
/// - a file that doesn't exist yet or is empty, or has `header`: `Layout::Marked`;
/// - a file with `old` holds plain scores without the column, so it takes only plain ones,
///   in its own layout, and only when plain scoring was asked for explicitly (`explicit`,
///   i.e. `--nc plain` given), so no file mixes scorings without saying so and an old
///   experiment resumes and reproduces exactly; otherwise an error;
/// - any other header: an error.
pub fn results_layout(path: &std::path::Path, header: &str, old: &str, scoring: Scoring, explicit: bool) -> Result<Layout, String> {
    use std::io::BufRead;
    let Ok(file) = std::fs::File::open(path) else { return Ok(Layout::Marked) };
    let mut first = String::new();
    std::io::BufReader::new(file).read_line(&mut first).map_err(|e| format!("Couldn't read {}: {}", path.display(), e))?;
    let first = first.trim_end_matches(['\r', '\n']);
    if first.is_empty() || first == header {
        Ok(Layout::Marked)
    } else if first == old {
        if scoring == Scoring::Plain && explicit {
            Ok(Layout::Unmarked)
        } else {
            Err(format!("{} is from before the nc_mode column (af0b492 or earlier): its NashConvs are scored plain, and \
                NashConv is now scored precise unless --nc plain is given. To resume or extend it, pass --nc plain \
                (rows then keep its old layout); for {} scores, write to a new file.", path.display(), scoring.label()))
        }
    } else {
        Err(format!("{} has an unexpected header for this output (want {}): write to a new file", path.display(), header))
    }
}

/// Opens `path` to append rows, writing `header` first if the file is new or empty
pub fn open_results(path: &std::path::Path, header: &str) -> Result<std::fs::File, String> {
    let new = std::fs::metadata(path).map_or(true, |m| m.len() == 0);
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)
        .map_err(|e| format!("Couldn't open {}: {}", path.display(), e))?;
    if new {
        writeln!(file, "{}", header).map_err(|e| format!("Couldn't write {}: {}", path.display(), e))?;
    }
    Ok(file)
}

/// A run's curve as CSV lines (each ending in a newline), with or without the scoring column
pub fn csv_rows(spec: &RunSpec, curve: &[Point], layout: Layout) -> String {
    let id = spec.id();
    let engine = match spec.engine {
        Engine::Lab => "lab",
        Engine::Reference => "reference",
    };
    let mark = layout.mark(spec.scoring);
    let mut rows = String::new();
    for p in curve {
        rows += &format!("{},{},{},{},{},{},{},{},{},{:.4},{:e},{:e},{:.9}{}\n",
            id, spec.game, engine, spec.algo.rule.label(), spec.algo.estimator_label(), spec.algo.clock_label(), spec.seed,
            p.steps, p.touches, p.seconds, p.nash_conv, p.nash_conv_last, p.value, mark);
    }
    rows
}

/// The ids of the runs a results file already holds. A run's id includes its scoring
/// unless that is plain (`RunSpec::id`), so rows of one scoring never count for the other.
fn finished_runs(path: &std::path::Path) -> HashSet<String> {
    let Ok(text) = std::fs::read_to_string(path) else { return HashSet::new() };
    text.lines().skip(1).filter_map(|line| line.split(',').next()).map(String::from).collect()
}

/// Threads' stacks: sampled traversals recurse once per decision of the updating player
const STACK: usize = 64 << 20;

/// Runs every spec on `jobs` threads (with `fp_mode::solving`'s precision). With `out`, curves are appended to that CSV file and
/// specs it already holds are skipped; without, they're printed. Returns the runs done now,
/// in the order given.
///
/// A file from before the scoring column takes only plain runs, in its old layout, and only
/// with `plain_asked` (`--nc plain` given): see `results_layout`. Otherwise that is an error,
/// before anything runs.
pub fn run_all(specs: &[RunSpec], trees: &HashMap<String, GameTree>, jobs: usize, out: Option<&std::path::Path>, plain_asked: bool)
    -> Result<Vec<(RunSpec, Vec<Point>)>, String>
{
    let scoring = if specs.iter().all(|s| s.scoring == Scoring::Plain) { Scoring::Plain } else { Scoring::Precise };
    let layout = match out {
        Some(path) => results_layout(path, CSV_HEADER, OLD_CSV_HEADER, scoring, plain_asked)?,
        None => Layout::Marked,
    };
    let finished = out.map(finished_runs).unwrap_or_default();
    let todo: Vec<&RunSpec> = specs.iter().filter(|s| !finished.contains(&s.id())).collect();
    if todo.len() < specs.len() {
        println!("({} of {} runs are already in the results file)", specs.len() - todo.len(), specs.len());
    }
    let file = match out {
        Some(path) => Some(Mutex::new(open_results(path, CSV_HEADER)?)),
        None => None,
    };
    if file.is_none() {
        println!("{}", CSV_HEADER);
    }
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<(usize, Vec<Point>)>> = Mutex::new(vec![]);
    let started = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..jobs.clamp(1, todo.len().max(1)) {
            std::thread::Builder::new().stack_size(STACK).spawn_scoped(scope, || fp_mode::solving(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(spec) = todo.get(index) else { break };
                let curve = match run(&trees[&spec.game], spec) {
                    Ok(curve) => curve,
                    Err(message) => {
                        eprintln!("{}: {}", spec.describe(), message);
                        continue;
                    }
                };
                let rows = csv_rows(spec, &curve, layout);
                match &file {
                    Some(file) => {
                        let mut file = file.lock().unwrap();
                        file.write_all(rows.as_bytes()).and_then(|_| file.flush()).expect("Couldn't write the results file");
                        let last = curve.last().unwrap();
                        println!("{}: NashConv {:.3e} (last iterate {:.3e}) after {} steps, {} nodes, {:.1} s",
                            spec.describe(), last.nash_conv, last.nash_conv_last, last.steps, last.touches, last.seconds);
                    }
                    None => print!("{}", rows),
                }
                results.lock().unwrap().push((index, curve));
            })).expect("Couldn't start a job thread");
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.0);
    if file.is_some() {
        println!("{} runs in {:.1} s", results.len(), started.elapsed().as_secs_f64());
    }
    Ok(results.into_iter().map(|(index, curve)| (todo[index].clone(), curve)).collect())
}

/// Topic 11: an infoset's punishability at a profile (topic 02's one-pass version)
#[derive(Clone, Debug)]
pub struct Punish {
    pub player: u8,
    pub infoset: usize,
    pub actions: usize,
    /// The chance its own player's choices lead to it
    pub own_reach: f64,
    /// The least rate over the directions that cost anything (NaN if none does), over the
    /// payoff range per unit L-infinity sequence-space move, and the action it moves toward
    pub punish: f64,
    pub argmin: Option<usize>,
    /// Directions whose rate is below `FREE_RATE`, and the most negative rate among them
    pub free: usize,
    pub negative: f64,
}

/// Rates below this count as free (experiments/t02_sharpness.py's FREE)
pub const FREE_RATE: f64 = 1e-9;

/// The profile `punishability` measures at: the better (lower NashConv) of the run's
/// answer as `lab run` scores it (its average, or its last restart point if better) and its
/// last iterate (or the last iterate, with `force_last`), with both NashConvs
///
/// Solves with `fp_mode::solving`'s precision, as `lab run`'s job threads do, so on the
/// main thread too it follows the run's trajectory. The NashConvs, and so which profile is
/// taken, are scored as `scoring` says (as `lab run --nc` scores the same run).
pub fn final_profile(game: &GameTree, algo: &Algo, steps: u64, force_last: bool, scoring: Scoring) -> (Vec<f64>, &'static str, f64, f64) {
    fp_mode::solving(|| final_profile_here(game, algo, steps, force_last, scoring))
}

fn final_profile_here(game: &GameTree, algo: &Algo, steps: u64, force_last: bool, scoring: Scoring) -> (Vec<f64>, &'static str, f64, f64) {
    let mut solver = Solver::new(game, algo.clone(), 0);
    while solver.steps + solver.checks < steps {
        solver.step();
    }
    let mut evaluator = scoring.evaluator(game);
    let mut average = vec![];
    solver.average_strategy(&mut average);
    let mut answer = evaluator.nash_conv(&average);
    if let Some(point) = solver.restart_point() {
        let restarted = evaluator.nash_conv(point);
        if restarted < answer {
            answer = restarted;
            average = point.to_vec();
        }
    }
    let mut last = vec![];
    solver.current_strategy(&mut last);
    let last_nc = evaluator.nash_conv(&last);
    if force_last || last_nc < answer { (last, "last", answer, last_nc) } else { (average, "average", answer, last_nc) }
}

/// Topic 02's one-pass punishability at `sigma`, for every infoset with two actions or more
/// whose own player reaches it with probability above `reach`: for each action a it doesn't
/// already play with certainty, sigma_I moves to sigma_I + eps (e_a - sigma_I); the loss is
/// what the other player's best response gains (the player's guarantee before minus after),
/// over the payoff range, and the rate is the loss over the sequence-space move,
/// eps x own reach x max |e_a - sigma_I|. Infosets are shared among `jobs` threads, in
/// fixed chunks, so the rows don't depend on `jobs`; all of it with `fp_mode::solving`'s
/// precision. The losses are differences of plain best responses whatever `--nc` says: a
/// rate isn't a NashConv, the plain rounding (about 1e-16 x range, over eps) is far below
/// `FREE_RATE`, and `/pacepun` reads these rates as its signal, so they stay as recorded.
pub fn punishability(game: &GameTree, sigma: &[f64], eps: f64, reach: f64, jobs: usize) -> Vec<Punish> {
    fp_mode::solving(|| punishability_here(game, sigma, eps, reach, jobs))
}

fn punishability_here(game: &GameTree, sigma: &[f64], eps: f64, reach: f64, jobs: usize) -> Vec<Punish> {
    let (low, high) = game.payoff_range();
    let span = high - low;
    let plans = game.plans(sigma);
    let mut base = Evaluator::new(game);
    let br0 = [base.best_response(0, sigma), base.best_response(1, sigma)];
    let todo: Vec<usize> = (0..game.infosets())
        .filter(|&i| game.actions(i).len() >= 2 && game.actions(i).map(|s| plans[s]).sum::<f64>() > reach)
        .collect();
    let chunks: Vec<&[usize]> = todo.chunks(64).collect();
    let parts = parallel(&chunks, jobs, |chunk| {
        let mut evaluator = Evaluator::new(game);
        let mut moved = sigma.to_vec();
        let mut rows = vec![];
        for &i in chunk.iter() {
            let range = game.actions(i);
            let player = game.info_player[i];
            let other = 1 - player;
            let own: f64 = range.clone().map(|s| plans[s]).sum();
            let mut row = Punish { player, infoset: i, actions: range.len(), own_reach: own, punish: f64::NAN, argmin: None, free: 0, negative: 0.0 };
            for (a, _) in range.clone().enumerate() {
                let size = range.clone().enumerate()
                    .map(|(b, s)| ((if a == b { 1.0 } else { 0.0 }) - sigma[s]).abs())
                    .fold(0.0, f64::max);
                if size <= 1e-12 {
                    continue;
                }
                for (b, s) in range.clone().enumerate() {
                    moved[s] = sigma[s] + eps * ((if a == b { 1.0 } else { 0.0 }) - sigma[s]);
                }
                let loss = (evaluator.best_response(other, &moved) - br0[other as usize]) / span;
                moved[range.clone()].copy_from_slice(&sigma[range.clone()]);
                let rate = loss / (eps * own * size);
                if rate < FREE_RATE {
                    row.free += 1;
                    row.negative = row.negative.min(rate);
                    continue;
                }
                if !(rate >= row.punish) {
                    row.punish = rate;
                    row.argmin = Some(a);
                }
            }
            rows.push(row);
        }
        rows
    });
    parts.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::solver::Rule;

    #[test]
    fn checkpoints_are_geometric_and_end_at_the_budget() {
        assert_eq!(checkpoints(1, 100, 2.0), vec![1, 3, 10, 32, 100]);
        assert_eq!(checkpoints(1000, 1000, 4.0), vec![1000]);
        assert_eq!(checkpoints(5, 3, 4.0), vec![3]);
        // no repeats where the spacing is under 1
        let points = checkpoints(1, 20, 20.0);
        assert!(points.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(*points.last().unwrap(), 20);
    }

    fn spec(game: &str, engine: Engine, rule: Rule, batch: u64, seed: u64, steps: u64) -> RunSpec {
        RunSpec {
            game: game.to_string(),
            algo: Algo::new(rule, Estimator::External, batch),
            engine, seed,
            budget: Budget::Steps(steps),
            first: steps,
            points_per_decade: 1.0,
            extra: vec![],
            stop: None,
            // the tests written before precise scoring keep the scoring they were written with
            scoring: Scoring::Plain,
        }
    }

    /// The lab's external sampling and `cfr`'s are the same algorithm with different
    /// random draws: over a few seeds their exploitability should agree within the seeds'
    /// spread. (Here discounts tick once per 1000 traversals, where `cfr`'s cap on the
    /// discounts it catches up on doesn't bind.)
    #[test]
    fn lab_sampling_agrees_with_the_reference_engine() {
        let tree = games::build("leduc", 1).unwrap();
        for rule in [Rule::vanilla(), Rule::linear()] {
            let mean_log = |engine| {
                let logs: Vec<f64> = (1..=8).map(|seed| {
                    let curve = run(&tree, &spec("leduc", engine, rule.clone(), 1000, seed, 100_000)).unwrap();
                    curve.last().unwrap().nash_conv.ln()
                }).collect();
                logs.iter().sum::<f64>() / logs.len() as f64
            };
            let (lab, reference) = (mean_log(Engine::Lab), mean_log(Engine::Reference));
            assert!((lab - reference).abs() < 0.15, "{}: lab {} vs reference {}", rule.label(), lab.exp(), reference.exp());
        }
    }

    /// Topic 15: `--at` adds checkpoints without changing the run, and `--stop` ends it at
    /// the first checkpoint past AFTER below the threshold, the curve a prefix of the full one
    #[test]
    fn extra_checkpoints_and_stopping_leave_the_curve_alone() {
        let tree = games::build("kuhn", 1).unwrap();
        let rule = Rule::parse("pdcfr+/restart-avg:0.5:1.5").unwrap();
        let base = RunSpec { algo: Algo::new(rule, Estimator::Full, 1), first: 1, points_per_decade: 10.0, ..spec("kuhn", Engine::Lab, Rule::vanilla(), 1, 0, 3000) };
        let full = run(&tree, &base).unwrap();
        let more = run(&tree, &RunSpec { extra: vec![777, 5000], ..base.clone() }).unwrap();
        assert_eq!(more.len(), full.len() + 1);
        assert!(more.iter().any(|p| p.steps >= 777 && p.steps < 790));
        for p in &full {
            let q = more.iter().find(|q| q.steps == p.steps).unwrap();
            assert_eq!(p.nash_conv.to_bits(), q.nash_conv.to_bits());
        }
        let below = full[full.len() / 2].nash_conv.min(full[full.len() / 2].nash_conv_last) * 1.0001;
        let stopped = run(&tree, &RunSpec { stop: Some((below, 100)), ..base.clone() }).unwrap();
        assert!(stopped.len() < full.len() && stopped.last().unwrap().steps >= 100);
        assert!(stopped.last().unwrap().nash_conv.min(stopped.last().unwrap().nash_conv_last) < below);
        for (p, q) in stopped.iter().zip(&full) {
            assert_eq!((p.steps, p.nash_conv.to_bits()), (q.steps, q.nash_conv.to_bits()));
        }
        assert_ne!(base.id(), RunSpec { stop: Some((below, 100)), ..base.clone() }.id());
    }

    /// Topic 15's follow-up 5: `--diag` reads each infoset's state every N iterations and
    /// leaves the curve alone, bit for bit
    #[test]
    fn diag_logging_leaves_the_curve_alone() {
        let tree = games::build("kuhn", 1).unwrap();
        let rule = Rule::parse("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse").unwrap();
        let base = RunSpec { algo: Algo::new(rule, Estimator::Full, 1), first: 1, points_per_decade: 10.0, ..spec("kuhn", Engine::Lab, Rule::vanilla(), 1, 0, 2000) };
        let plain = run(&tree, &base).unwrap();
        let path = std::env::temp_dir().join(format!("rust_mc_cfr-lab-diag-{}.csv", std::process::id()));
        *DIAG.lock().unwrap() = Some(std::fs::File::create(&path).unwrap());
        DIAG_EVERY.store(7, Ordering::Relaxed);
        let logged = run(&tree, &base).unwrap();
        *DIAG.lock().unwrap() = None;
        DIAG_EVERY.store(100, Ordering::Relaxed);
        assert_eq!(plain.len(), logged.len());
        for (p, q) in plain.iter().zip(&logged) {
            assert_eq!((p.steps, p.nash_conv.to_bits(), p.nash_conv_last.to_bits()), (q.steps, q.nash_conv.to_bits(), q.nash_conv_last.to_bits()));
        }
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let id = base.id();
        let rows: Vec<Vec<&str>> = text.lines().filter(|l| l.starts_with(id.as_str())).map(|l| l.split(',').collect()).collect();
        assert!(rows.len() >= 200 && rows.len() % tree.infosets() == 0, "{} rows", rows.len());
        for (j, r) in rows.iter().enumerate() {
            assert_eq!(r.len(), DIAG_HEADER.split(',').count());
            let step: u64 = r[3].parse().unwrap();
            assert_eq!(step, 7 * (j / tree.infosets() + 1) as u64);
            assert!(r[4].parse::<u64>().unwrap() >= step);
            let pace: f64 = r[11].parse().unwrap();
            assert!(pace > 0.0 && pace <= 1.0 + 1e-12, "{}", pace);
            let total: f64 = r[15].split(';').map(|x| x.parse::<f64>().unwrap()).sum();
            assert!((total - 1.0).abs() < 1e-9, "{}", total);
        }
    }

    /// Next-rule experiment B: `--growth` leaves the curve alone, bit for bit, and its last row
    /// per run holds the sums of the infosets' rows
    #[test]
    fn growth_logging_leaves_the_curve_alone() {
        let tree = games::build("kuhn", 1).unwrap();
        let rule = Rule::parse("pdcfr+/gainp:10:0.6/pace:0.1:undo/pacegrow:1:2:2:8/pacegrowtest:3:1.5:2:pooled/restart-avg:0.5:1.5/extrapolate:10:10/sparse").unwrap();
        let base = RunSpec { algo: Algo::new(rule, Estimator::Full, 1), first: 1, points_per_decade: 10.0, ..spec("kuhn", Engine::Lab, Rule::vanilla(), 1, 0, 1999) };
        let plain = run(&tree, &base).unwrap();
        let path = std::env::temp_dir().join(format!("rust_mc_cfr-lab-growth-{}.csv", std::process::id()));
        *GROWTH.lock().unwrap() = Some(std::fs::File::create(&path).unwrap());
        let logged = run(&tree, &base).unwrap();
        *GROWTH.lock().unwrap() = None;
        assert_eq!(plain.len(), logged.len());
        for (p, q) in plain.iter().zip(&logged) {
            assert_eq!((p.steps, p.nash_conv.to_bits(), p.nash_conv_last.to_bits()), (q.steps, q.nash_conv.to_bits(), q.nash_conv_last.to_bits()));
        }
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let id = base.id();
        let rows: Vec<Vec<&str>> = text.lines().filter(|l| l.starts_with(id.as_str())).map(|l| l.split(',').collect()).collect();
        assert!(rows.len() >= 2 && rows.iter().all(|r| r.len() == GROWTH_HEADER.split(',').count()));
        let (all, each) = rows.split_last().unwrap();
        assert_eq!(all[4], "all");
        assert_eq!(all[10].parse::<usize>().unwrap(), each.len());
        for c in 5..10 {
            assert_eq!(all[c].parse::<u64>().unwrap(), each.iter().map(|r| r[c].parse::<u64>().unwrap()).sum::<u64>());
        }
        assert!(all[5].parse::<u64>().unwrap() > 0);
    }

    #[test]
    fn a_rerun_skips_what_the_file_holds() {
        let path = std::env::temp_dir().join(format!("rust_mc_cfr-lab-runner-{}.csv", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut trees = HashMap::new();
        trees.insert(String::from("kuhn"), games::build("kuhn", 1).unwrap());
        let specs: Vec<RunSpec> = (1..=3).map(|seed| spec("kuhn", Engine::Lab, Rule::vanilla(), 1, seed, 2000)).collect();
        assert_eq!(run_all(&specs[..2], &trees, 2, Some(&path), false).unwrap().len(), 2);
        let again = run_all(&specs, &trees, 2, Some(&path), false).unwrap();
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].0.seed, 3);
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 4);
        assert!(text.starts_with(CSV_HEADER));
        let _ = std::fs::remove_file(&path);
    }

    /// A tree's file bytes: every node, edge, probability and infoset, bit for bit
    fn tree_bytes(tree: &GameTree) -> Vec<u8> {
        let mut bytes = vec![];
        tree.save(&mut bytes).unwrap();
        bytes
    }

    /// Games whose trees call `exp` or `powf` (duel's moves and rules, the skew transform)
    /// or not, small enough for a debug build
    const DETERMINISM_GAMES: &[&str] = &[
        "duel:seed=56", "duel:seed=64", "duel:seed=35", "duel:seed=2", "duel:seed=183+noise:0.3:63",
        "kuhn:6+skew:2:422", "leduc+skew:2:883+drop:0.25:838", "signal:seed=5", "kuhn",
    ];

    /// The same tree for 1, 2, 4 or 8 threads, called from a thread at either x87 precision
    /// (the main thread's or a worker's: see `fp_mode`). Before the fix `lab run --jobs 1`
    /// and `--jobs 4` built duels whose chance probabilities differed in the last bit.
    #[test]
    fn trees_dont_depend_on_the_threads_that_build_them() {
        for &name in DETERMINISM_GAMES {
            let reference = tree_bytes(&games::build(name, 1).unwrap());
            for threads in [1, 2, 4, 8] {
                let as_main = fp_mode::as_main_thread(|| games::build(name, threads)).unwrap();
                let as_worker = fp_mode::as_worker_thread(|| games::build(name, threads)).unwrap();
                let elsewhere = std::thread::spawn(move || games::build(name, threads)).join().unwrap().unwrap();
                for (caller, tree) in [("main", as_main), ("worker", as_worker), ("new thread", elsewhere)] {
                    assert!(tree_bytes(&tree) == reference, "{}: {} threads from a {} thread built another tree", name, threads, caller);
                }
            }
        }
    }

    /// UCF's NashConv curve (its rule has every part that calls `powf` or `exp`), bit for bit
    fn ucf_curve(tree: &GameTree, game: &str, steps: u64) -> Vec<(u64, u64, u64)> {
        let rule = Rule::parse("pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse/pacecap:100:0.001").unwrap();
        let algo = Algo::new(rule.with_horizon(steps), Estimator::Full, 1);
        let spec = RunSpec { algo, first: 1, points_per_decade: 4.0, ..spec(game, Engine::Lab, Rule::vanilla(), 1, 0, steps) };
        run(tree, &spec).unwrap().iter().map(|p| (p.steps, p.nash_conv.to_bits(), p.nash_conv_last.to_bits())).collect()
    }

    /// A short run gives bit-identical NashConvs whatever built its tree and whichever thread
    /// runs it. duel:seed=56 is the game whose UCF score at 5,000 iterations was -6.35 with
    /// `--jobs 1` and -7.26 with `--jobs 4` (results/t16-tables.md).
    #[test]
    fn runs_dont_depend_on_the_thread_count_or_thread() {
        for game in ["duel:seed=56", "duel:seed=64", "kuhn:6+skew:2:422"] {
            let reference = ucf_curve(&games::build(game, 1).unwrap(), game, 200);
            for threads in [2, 4, 8] {
                let tree = games::build(game, threads).unwrap();
                assert_eq!(ucf_curve(&tree, game, 200), reference, "{} built on {} threads", game, threads);
                // run from a thread at the main thread's precision
                assert_eq!(fp_mode::as_main_thread(|| ucf_curve(&tree, game, 200)), reference, "{} run as on the main thread", game);
            }
            // and through `run_all`'s job threads, at any --jobs
            let mut trees = HashMap::new();
            trees.insert(game.to_string(), games::build(game, 4).unwrap());
            let rule = Rule::parse("pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse/pacecap:100:0.001").unwrap();
            let one = RunSpec { algo: Algo::new(rule.with_horizon(200), Estimator::Full, 1), first: 1, points_per_decade: 4.0, ..spec(game, Engine::Lab, Rule::vanilla(), 1, 0, 200) };
            for jobs in [1, 3] {
                let done = run_all(&[one.clone(), one.clone()], &trees, jobs, None, false).unwrap();
                for (_, curve) in done {
                    let bits: Vec<(u64, u64, u64)> = curve.iter().map(|p| (p.steps, p.nash_conv.to_bits(), p.nash_conv_last.to_bits())).collect();
                    assert_eq!(bits, reference, "{} through run_all with {} jobs", game, jobs);
                }
            }
        }
    }

    /// `lab punish`'s solve (`final_profile`) follows `lab run`'s trajectory: the same
    /// answer and last iterate, bit for bit, also when called from the main thread (as
    /// `lab punish` does). Before the fix it solved at the main thread's precision, where
    /// PDCFR+'s `powf` discounts differ. Under either scoring, scored as `lab run` scores.
    #[test]
    fn punish_solves_as_run_does() {
        for (game, rule) in [("leduc", "pdcfr+"), ("duel:seed=56", "pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse/pacecap:100:0.001")] {
            let steps = 150;
            let tree = games::build(game, 1).unwrap();
            let rule = Rule::parse(rule).unwrap();
            let rule = if rule.needs_horizon() { rule.with_horizon(steps) } else { rule };
            let algo = Algo::new(rule, Estimator::Full, 1);
            for scoring in [Scoring::Plain, Scoring::Precise] {
                let spec = RunSpec { algo: algo.clone(), first: steps, scoring, ..spec(game, Engine::Lab, Rule::vanilla(), 1, 0, steps) };
                let last = *run(&tree, &spec).unwrap().last().unwrap();
                assert_eq!(last.steps, steps);
                for caller in ["main", "worker"] {
                    let solve = || final_profile(&tree, &algo, steps, false, scoring);
                    let (_, _, answer, last_nc) = if caller == "main" { fp_mode::as_main_thread(solve) } else { fp_mode::as_worker_thread(solve) };
                    assert_eq!((answer.to_bits(), last_nc.to_bits()), (last.nash_conv.to_bits(), last.nash_conv_last.to_bits()),
                        "{}: punish from a {} thread vs run, {} scoring", game, caller, scoring.label());
                }
            }
        }
    }

    /// Scoring defaults to precise, and a run scored precisely changes only its NashConvs:
    /// the same checkpoints and values as the plain run, NashConvs within rounding of it
    #[test]
    fn scoring_defaults_to_precise_and_changes_only_the_scores() {
        assert_eq!(Scoring::default(), Scoring::Precise);
        assert_eq!((Scoring::parse("plain"), Scoring::parse("precise")), (Ok(Scoring::Plain), Ok(Scoring::Precise)));
        assert!(Scoring::parse("exact").is_err());
        assert!(Scoring::default().evaluator(&games::build("kuhn", 1).unwrap()).precise);
        let game = "duel:seed=56";
        let tree = games::build(game, 1).unwrap();
        let (low, high) = tree.payoff_range();
        let rule = Rule::parse("pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse/pacecap:100:0.001").unwrap();
        let base = RunSpec { algo: Algo::new(rule.with_horizon(300), Estimator::Full, 1), first: 1, points_per_decade: 4.0, ..spec(game, Engine::Lab, Rule::vanilla(), 1, 0, 300) };
        let plain = run(&tree, &base).unwrap();
        let precise = run(&tree, &RunSpec { scoring: Scoring::Precise, ..base.clone() }).unwrap();
        assert_eq!(plain.len(), precise.len());
        for (p, q) in plain.iter().zip(&precise) {
            assert_eq!((p.steps, p.touches, p.value.to_bits()), (q.steps, q.touches, q.value.to_bits()));
            assert!((p.nash_conv - q.nash_conv).abs() <= 1e-13 * (high - low) && (p.nash_conv_last - q.nash_conv_last).abs() <= 1e-13 * (high - low));
        }
    }

    /// A plain run keeps the id it had up to af0b492 (these three are af0b492's
    /// ids for `lab run --games kuhn --est full --steps 10`, `--games leduc --algos
    /// pdcfr+/restart-avg:0.5:1.5 --est full --steps 300 --at 7,50 --stop 1e-3:20` and
    /// `--games kuhn --algos dcfr --est es --steps 2000 --seeds 3`); a precise one gets its own
    #[test]
    fn plain_ids_stay_and_precise_ids_differ() {
        let full = |game: &str, rule: &str, steps| RunSpec {
            algo: Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1),
            first: 1, points_per_decade: 4.0,
            ..spec(game, Engine::Lab, Rule::vanilla(), 1, 0, steps)
        };
        let specs = [
            (full("kuhn", "cfr", 10), "2a95ad9b27e2ad5d"),
            (RunSpec { extra: vec![7, 50], stop: Some((1e-3, 20)), ..full("leduc", "pdcfr+/restart-avg:0.5:1.5", 300) }, "7f587eadead6b5bf"),
            (RunSpec { algo: Algo::new(Rule::parse("dcfr").unwrap(), Estimator::External, 1), first: 1000, points_per_decade: 4.0,
                ..spec("kuhn", Engine::Lab, Rule::vanilla(), 1, 3, 2000) }, "b9ea00b5c6305756"),
        ];
        let mut seen = HashSet::new();
        for (plain, id) in specs {
            assert_eq!(plain.scoring, Scoring::Plain);
            assert_eq!(plain.id(), id);
            let precise = RunSpec { scoring: Scoring::Precise, ..plain.clone() };
            assert_ne!(precise.id(), plain.id());
            assert!(seen.insert(plain.id()) && seen.insert(precise.id()));
        }
    }

    /// Rows carry the scoring as their last field; without it they're af0b492's rows
    #[test]
    fn rows_mark_their_scoring() {
        let tree = games::build("kuhn", 1).unwrap();
        assert_eq!(CSV_HEADER, format!("{},nc_mode", OLD_CSV_HEADER));
        for scoring in [Scoring::Plain, Scoring::Precise] {
            let spec = RunSpec { algo: Algo::new(Rule::vanilla(), Estimator::Full, 1), first: 1, scoring, ..spec("kuhn", Engine::Lab, Rule::vanilla(), 1, 0, 30) };
            let curve = run(&tree, &spec).unwrap();
            let (marked, unmarked) = (csv_rows(&spec, &curve, Layout::Marked), csv_rows(&spec, &curve, Layout::Unmarked));
            assert_eq!(marked.lines().count(), curve.len());
            for (m, u) in marked.lines().zip(unmarked.lines()) {
                assert_eq!(m.split(',').count(), CSV_HEADER.split(',').count());
                assert_eq!(u.split(',').count(), OLD_CSV_HEADER.split(',').count());
                assert_eq!(m, format!("{},{}", u, scoring.label()));
                assert!(m.starts_with(&spec.id()));
            }
        }
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("rust_mc_cfr-lab-{}-{}.csv", name, std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    /// A file from before the scoring column takes plain runs in its own layout, and only
    /// when plain scoring was asked for; anything else into it, or into a file with another
    /// header, is refused before anything runs. New and empty files get the new header.
    #[test]
    fn old_files_take_only_explicit_plain_runs() {
        let path = temp("old-header");
        let layout = |scoring, explicit| results_layout(&path, CSV_HEADER, OLD_CSV_HEADER, scoring, explicit);
        // new, empty, or with the current header: marked rows, whatever the scoring
        for (contents, made) in [(None, false), (Some(String::new()), true), (Some(format!("{}\n", CSV_HEADER)), true)] {
            if let Some(text) = contents {
                std::fs::write(&path, text).unwrap();
            }
            for scoring in [Scoring::Plain, Scoring::Precise] {
                for explicit in [false, true] {
                    assert_eq!(layout(scoring, explicit), Ok(Layout::Marked), "made {}", made);
                }
            }
        }
        // the old header: only explicit plain, in the old layout
        let mut trees = HashMap::new();
        trees.insert(String::from("kuhn"), games::build("kuhn", 1).unwrap());
        let plain: Vec<RunSpec> = (1..=2).map(|seed| spec("kuhn", Engine::Lab, Rule::vanilla(), 1, seed, 2000)).collect();
        let first = csv_rows(&plain[0], &run(&trees["kuhn"], &plain[0]).unwrap(), Layout::Unmarked);
        std::fs::write(&path, format!("{}\n{}", OLD_CSV_HEADER, first)).unwrap();
        assert_eq!(layout(Scoring::Plain, true), Ok(Layout::Unmarked));
        for (scoring, explicit) in [(Scoring::Plain, false), (Scoring::Precise, false), (Scoring::Precise, true)] {
            let message = layout(scoring, explicit).unwrap_err();
            assert!(message.contains("--nc plain") && message.contains("new file"), "{}", message);
        }
        let precise: Vec<RunSpec> = plain.iter().map(|s| RunSpec { scoring: Scoring::Precise, ..s.clone() }).collect();
        let before = std::fs::read_to_string(&path).unwrap();
        assert!(run_all(&plain, &trees, 2, Some(&path), false).is_err());
        assert!(run_all(&precise, &trees, 2, Some(&path), true).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
        // with --nc plain: the run the file holds is skipped, the other appended unmarked
        let done = run_all(&plain, &trees, 2, Some(&path), true).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!(done[0].0.seed, 2);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(&format!("{}\n", OLD_CSV_HEADER)));
        assert_eq!(text.lines().count(), 1 + 2 * first.lines().count());
        assert!(text.lines().skip(1).all(|l| l.split(',').count() == OLD_CSV_HEADER.split(',').count()));
        assert_eq!(run_all(&plain, &trees, 2, Some(&path), true).unwrap().len(), 0);
        // any other header is refused, whatever the scoring
        std::fs::write(&path, "game,rule,steps\n").unwrap();
        for scoring in [Scoring::Plain, Scoring::Precise] {
            assert!(layout(scoring, true).unwrap_err().contains("unexpected header"));
        }
        assert!(run_all(&plain, &trees, 2, Some(&path), true).is_err());
        let _ = std::fs::remove_file(&path);
    }

    /// In a marked file, a run of one scoring never counts as done for the other
    #[test]
    fn skipping_doesnt_cross_scorings() {
        let path = temp("modes");
        let mut trees = HashMap::new();
        trees.insert(String::from("kuhn"), games::build("kuhn", 1).unwrap());
        let plain: Vec<RunSpec> = (1..=2).map(|seed| spec("kuhn", Engine::Lab, Rule::vanilla(), 1, seed, 2000)).collect();
        let precise: Vec<RunSpec> = plain.iter().map(|s| RunSpec { scoring: Scoring::Precise, ..s.clone() }).collect();
        assert_eq!(run_all(&plain, &trees, 2, Some(&path), true).unwrap().len(), 2);
        assert_eq!(run_all(&precise, &trees, 2, Some(&path), false).unwrap().len(), 2);
        assert_eq!(run_all(&plain, &trees, 2, Some(&path), false).unwrap().len(), 0);
        assert_eq!(run_all(&precise, &trees, 2, Some(&path), false).unwrap().len(), 0);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(&format!("{}\n", CSV_HEADER)));
        let rows: Vec<Vec<&str>> = text.lines().skip(1).map(|l| l.split(',').collect()).collect();
        for (specs, scoring) in [(&plain, Scoring::Plain), (&precise, Scoring::Precise)] {
            for s in specs {
                let mine: Vec<&Vec<&str>> = rows.iter().filter(|r| r[0] == s.id()).collect();
                assert!(!mine.is_empty() && mine.iter().all(|r| *r.last().unwrap() == scoring.label()));
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
