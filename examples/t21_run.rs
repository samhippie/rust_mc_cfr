//! Topic 21: t19_state's run (a full-pass run's strategies and its last passes' state at given
//! budgets), with the pace's whole state, its counts, and two instruments: a kick (some
//! infosets' regrets multiplied once) and a track (every infoset's regret sum at chosen
//! iterations).
//!
//!     t21_run GAME RULE BUDGETS WINDOW OUT [--kick FILE AT F] [--track AT OFFSETS]
//!
//! GAME is what `lab run --games` takes (`file:PATH` too). BUDGETS are comma-separated, going
//! up, and counted as `lab run` counts them: iterations plus restart checks. WINDOW is at
//! least 1. Scoring is precise, in payoff units; the answer is the better of the average and
//! the last restart point.
//!
//! --kick FILE AT F: right after iteration AT (its restart check included) the regrets of
//! every infoset whose number is in FILE (separated by whitespace; none is fine, twice the
//! same is an error) are multiplied by F, once. --track AT OFFSETS: records after iteration
//! AT + o for every o of OFFSETS (comma-separated, going up). AT counts iterations only, no
//! checks. After an iteration the order is: the kick, the track, the recorded pass, the
//! budget's strategies; so all of these see a kick made after that iteration. The run ends at
//! the last budget: an AT or AT + o it does not reach is an error (exit code 1, and OUT.csv
//! stays empty or is not made).
//!
//! With N infosets and M action slots, numbered as in the tree, writes
//!
//! OUT.bin, little-endian f64s without a header, per budget:
//!     answer[M], average[M], last[M]
//!     then per recorded pass, oldest first:
//!     pace[N], k[N], scale[N], played[M], instant[M], regret[M]
//! The recorded passes are the last WINDOW iterations before the budget is reached (fewer if
//! the budget before, or the start, is nearer); OUT.csv has one row for each, in order. `last`
//! is the strategy the next iteration would play. All of a pass is `Solver::diagnostics` after
//! the iteration: pace, the product of the factors the pace applied since the last restart
//! (with undo; growths and their undos too, but not a kick); k, the gain's running fit; scale,
//! what the next guess is multiplied by; played, the strategies the iteration played; instant,
//! the regrets it added; regret, the regrets after it, not yet discounted. pace is NaN without
//! a pace in the rule, k without a gain.
//!
//! OUT.csv, one row per recorded pass:
//!     budget,steps,checks,restarts,nash_conv,nash_conv_last,answer,range,infosets,slots,
//!     pass,pass_checks,pass_restarts,paced_down,paced_up,paced_grown,grow_kept,grow_undone
//! pass* are the pass's own iteration and counts; everything else is the budget's (the last
//! five the solver's counts over the run so far), the same in all its rows. answer says which
//! won: average or restart.
//!
//! With --track also OUT.track.bin, little-endian f64s, per offset: sum[N], pace[N] (the sum of
//! the infoset's positive regrets, and pace as above), and OUT.track.csv, one row per offset:
//!     offset,iteration,checks,restarts
//!
//! Runs on one thread, at idle priority.

use rust_mc_cfr::fp_mode;
use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::runner;
use rust_mc_cfr::lab::solver::{Algo, Estimator, Rule, Solver};
use rust_mc_cfr::lab::tree::Evaluator;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write as _};

const USAGE: &str = "t21_run GAME RULE BUDGETS WINDOW OUT [--kick FILE AT F] [--track AT OFFSETS]";

/// An iteration's counts and its state, as OUT.bin has it
struct Pass {
    step: u64,
    checks: u64,
    restarts: u64,
    state: Vec<f64>,
}

struct Kick {
    infosets: Vec<usize>,
    at: u64,
    factor: f64,
}

/// Runs at idle priority: a training job on the machine comes first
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

fn fail(message: &str) -> ! {
    eprintln!("t21_run: {}", message);
    std::process::exit(1);
}

/// Comma-separated whole numbers, going up
fn rising(text: &str, what: &str) -> Vec<u64> {
    let list: Vec<u64> = text.split(',').map(|x| x.parse().unwrap_or_else(|_| fail(&format!("{}: not a whole number: {}", what, x)))).collect();
    if !list.windows(2).all(|x| x[0] < x[1]) {
        fail(&format!("{} must go up: {}", what, text));
    }
    list
}

fn whole(text: &str, what: &str) -> u64 {
    text.parse().unwrap_or_else(|_| fail(&format!("{}: not a whole number: {}", what, text)))
}

fn create(path: String) -> BufWriter<File> {
    BufWriter::new(File::create(&path).unwrap_or_else(|e| fail(&format!("couldn't create {}: {}", path, e))))
}

fn write_all<'a>(out: &mut impl std::io::Write, values: impl IntoIterator<Item = &'a f64>) {
    for v in values {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn state(solver: &Solver) -> Vec<f64> {
    let (played, instant, regrets, per) = solver.diagnostics();
    let mut out: Vec<f64> = per.iter().map(|x| x[4]).collect();
    out.extend(per.iter().map(|x| x[2]));
    out.extend(per.iter().map(|x| x[3]));
    out.extend_from_slice(played);
    out.extend_from_slice(instant);
    out.extend_from_slice(regrets);
    out
}

fn main() {
    lower_priority();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 5 {
        eprintln!("{}", USAGE);
        std::process::exit(2);
    }
    let (game, rule, out) = (&args[0], &args[1], &args[4]);
    let budgets = rising(&args[2], "BUDGETS");
    let window = whole(&args[3], "WINDOW") as usize;
    if window == 0 {
        fail("WINDOW must be at least 1");
    }
    let (mut kick, mut track) = (None, None);
    let mut rest = &args[5..];
    while !rest.is_empty() {
        match rest {
            [flag, file, at, factor, more @ ..] if flag == "--kick" && kick.is_none() => {
                let text = std::fs::read_to_string(file).unwrap_or_else(|e| fail(&format!("couldn't read {}: {}", file, e)));
                let infosets: Vec<usize> = text.split_whitespace()
                    .map(|x| x.parse().unwrap_or_else(|_| fail(&format!("{}: not an infoset's number: {}", file, x)))).collect();
                let factor = factor.parse::<f64>().ok().filter(|f| *f > 0.0 && f.is_finite())
                    .unwrap_or_else(|| fail(&format!("--kick: F must be a number above 0: {}", factor)));
                kick = Some(Kick { infosets, at: whole(at, "--kick AT"), factor });
                rest = more;
            }
            [flag, at, offsets, more @ ..] if flag == "--track" && track.is_none() => {
                let at = whole(at, "--track AT");
                track = Some(rising(offsets, "OFFSETS").into_iter().map(|o| (o, at + o)).collect::<Vec<(u64, u64)>>());
                rest = more;
            }
            _ => {
                eprintln!("t21_run: can't read {}\n{}", rest.join(" "), USAGE);
                std::process::exit(2);
            }
        }
    }
    let end = *budgets.last().unwrap();
    let tree = games::build(game, 1).unwrap_or_else(|e| fail(&e));
    let rule = Rule::parse(rule).unwrap_or_else(|e| fail(&e));
    if runner::reads_signal(&rule) {
        fail("this takes no --pace-signal file, which the rule needs");
    }
    let algo = Algo::new(rule, Estimator::Full, 1);
    algo.check().unwrap_or_else(|e| fail(&e));
    if let Some(kick) = &kick {
        let mut sorted = kick.infosets.clone();
        sorted.sort_unstable();
        if let Some(i) = sorted.last().filter(|&&i| i >= tree.infosets()) {
            fail(&format!("--kick: infoset {} is out of range: {} has {}", i, game, tree.infosets()));
        }
        if let Some(pair) = sorted.windows(2).find(|x| x[0] == x[1]) {
            fail(&format!("--kick: infoset {} is there twice", pair[0]));
        }
        if kick.at == 0 || kick.at > end {
            fail(&format!("--kick: iteration {} is never reached: the run goes from 1 to a budget of {}", kick.at, end));
        }
    }
    let track = track.unwrap_or_default();
    if let Some((o, at)) = track.iter().find(|(_, at)| *at == 0 || *at > end) {
        fail(&format!("--track: offset {}, iteration {}, is never reached: the run goes from 1 to a budget of {}", o, at, end));
    }

    let (low, high) = tree.payoff_range();
    let mut bin = create(format!("{}.bin", out));
    // written at the very end: an empty one means the run failed
    let mut csv_file = create(format!("{}.csv", out));
    let mut csv = String::from("budget,steps,checks,restarts,nash_conv,nash_conv_last,answer,range,infosets,slots,pass,pass_checks,pass_restarts,paced_down,paced_up,paced_grown,grow_kept,grow_undone\n");
    let mut track_bin = vec![];
    let mut track_csv = String::from("offset,iteration,checks,restarts\n");
    let (mut kicked, mut tracked) = (false, 0);
    let steps = fp_mode::solving(|| {
        let mut solver = Solver::new(&tree, algo.clone(), 0);
        let mut evaluator = Evaluator::precise(&tree);
        for &budget in &budgets {
            let mut kept: VecDeque<Pass> = VecDeque::new();
            while solver.steps + solver.checks < budget {
                solver.step();
                if let Some(kick) = kick.as_ref().filter(|kick| kick.at == solver.steps) {
                    for &infoset in &kick.infosets {
                        solver.scale_regrets(infoset, kick.factor);
                    }
                    kicked = true;
                }
                if let Some((o, _)) = track.get(tracked).filter(|(_, at)| *at == solver.steps) {
                    let (_, _, regrets, per) = solver.diagnostics();
                    let sums: Vec<f64> = (0..tree.infosets()).map(|i| regrets[tree.actions(i)].iter().map(|r| r.max(0.0)).sum()).collect();
                    write_all(&mut track_bin, &sums);
                    write_all(&mut track_bin, per.iter().map(|x| &x[4]));
                    writeln!(track_csv, "{},{},{},{}", o, solver.steps, solver.checks, solver.restarts).unwrap();
                    tracked += 1;
                }
                // an iteration takes at most 5 of the budget, its restart check's four NashConvs
                // with it, so start that early and keep the last ones
                if solver.steps + solver.checks + 5 * window as u64 >= budget {
                    kept.push_back(Pass { step: solver.steps, checks: solver.checks, restarts: solver.restarts, state: state(&solver) });
                    if kept.len() > window {
                        kept.pop_front();
                    }
                }
            }
            if kept.is_empty() {
                fail(&format!("budget {} was already used up when the one before it was reached", budget));
            }
            let (mut average, mut last) = (vec![], vec![]);
            solver.average_strategy(&mut average);
            solver.current_strategy(&mut last);
            let mut nash_conv = evaluator.nash_conv(&average);
            let nash_conv_last = evaluator.nash_conv(&last);
            let (mut answer, mut kind) = (average.clone(), "average");
            if let Some(point) = solver.restart_point() {
                let restarted = evaluator.nash_conv(point);
                if restarted < nash_conv {
                    nash_conv = restarted;
                    answer = point.to_vec();
                    kind = "restart";
                }
            }
            write_all(&mut bin, answer.iter().chain(&average).chain(&last).chain(kept.iter().flat_map(|p| &p.state)));
            for p in &kept {
                writeln!(csv, "{},{},{},{},{:e},{:e},{},{:e},{},{},{},{},{},{},{},{},{},{}", budget, solver.steps, solver.checks, solver.restarts, nash_conv, nash_conv_last, kind,
                    high - low, tree.infosets(), average.len(), p.step, p.checks, p.restarts,
                    solver.paced_down, solver.paced_up, solver.paced_grown, solver.grow_kept, solver.grow_undone).unwrap();
            }
        }
        solver.steps
    });
    // the checks used up the budget first
    if let Some(kick) = kick.filter(|_| !kicked) {
        fail(&format!("--kick: iteration {} was never reached: the run ended after {}", kick.at, steps));
    }
    if let Some((o, at)) = track.get(tracked) {
        fail(&format!("--track: offset {}, iteration {}, was never reached: the run ended after {}", o, at, steps));
    }
    bin.flush().unwrap();
    if !track.is_empty() {
        std::fs::write(format!("{}.track.bin", out), track_bin).unwrap();
        std::fs::write(format!("{}.track.csv", out), track_csv).unwrap();
    }
    csv_file.write_all(csv.as_bytes()).and_then(|_| csv_file.flush()).unwrap();
}
