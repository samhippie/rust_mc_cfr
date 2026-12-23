//! Topic 30: one full-pass run scored on a fine grid of iterations from a given one on, with
//! the solver's state after chosen iterations (`lab run` counts restart checks into its
//! budget and keeps no state; topic 19's t19_state scores only where it dumps).
//!
//!     t30_run GAME RULE FROM TO STOP MARKS WINDOW OUT [SIGNALS]
//!
//! Counts iterations only. Scores (NashConv of the answer, the better of the average and the
//! last restart point, and of the last iterate, both precise) after iterations FROM to FROM +
//! 40 and then about every 1% of the iterations since FROM, until the better one is at most
//! STOP times the payoff range, or TO. MARKS (`-` for none): iterations, comma-separated, after
//! each of which WINDOW consecutive states are kept; the run's last WINDOW states always are.
//! SIGNALS is a `--pace-signal` file. Writes
//!     OUT.csv      iteration,checks,restarts,nash_conv,nash_conv_last (payoff units)
//!     OUT.states   iteration,checks,restarts,mark (0: the run's end), one row per state
//!     OUT.bin      little-endian f64s: per state scale[N], pace[N], k[N], instant[M], regret[M]
//!                  (N infosets, M action slots, the tree's numbering; the state after the
//!                  iteration, regrets not yet discounted, pace the product of factors, k the
//!                  gain's), then the answer[M] and the last iterate[M] at the end
//!     OUT.info     infosets, slots, range, seconds
//! With no gain or pace in the rule k and pace are NaN.

use rust_mc_cfr::fp_mode;
use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::runner;
use rust_mc_cfr::lab::solver::{Algo, Estimator, Rule, Solver};
use rust_mc_cfr::lab::tree::Evaluator;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write as _;

fn state(solver: &Solver) -> Vec<f64> {
    let (_, instant, regrets, per) = solver.diagnostics();
    let mut out: Vec<f64> = per.iter().map(|x| x[3]).collect();
    out.extend(per.iter().map(|x| x[4]));
    out.extend(per.iter().map(|x| x[2]));
    out.extend_from_slice(instant);
    out.extend_from_slice(regrets);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 8 && args.len() != 9 {
        eprintln!("t30_run GAME RULE FROM TO STOP MARKS WINDOW OUT [SIGNALS]");
        std::process::exit(2);
    }
    let (game, rule, out) = (&args[0], &args[1], &args[7]);
    let (from, to): (u64, u64) = (args[2].parse().unwrap(), args[3].parse().unwrap());
    let stop: f64 = args[4].parse().unwrap();
    let marks: Vec<u64> = if args[5] == "-" { vec![] } else { args[5].split(',').map(|x| x.parse().unwrap()).collect() };
    let window: u64 = args[6].parse().unwrap();
    if let Some(signals) = args.get(8) {
        runner::load_signals(signals).unwrap();
    }
    let started = std::time::Instant::now();
    let tree = games::build(game, 1).unwrap();
    let algo = Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1);
    algo.check().unwrap();
    let (low, high) = tree.payoff_range();
    let mut curve = String::from("iteration,checks,restarts,nash_conv,nash_conv_last\n");
    let mut rows = String::from("iteration,checks,restarts,mark\n");
    let mut bin = std::io::BufWriter::new(std::fs::File::create(format!("{}.bin", out)).unwrap());
    let mut slots = 0;
    fp_mode::solving(|| {
        let mut solver = Solver::new(&tree, algo.clone(), 0);
        if runner::reads_signal(&algo.rule) {
            solver.pace_signal = runner::pace_signal(&tree).expect("no values for this game in the signal file");
        }
        let mut evaluator = Evaluator::precise(&tree);
        let (mut next, mut sigma, mut answer) = (from, vec![], vec![]);
        let mut ring: VecDeque<(u64, u64, u64, Vec<f64>)> = VecDeque::new();
        loop {
            let i = solver.steps;
            if i > 0 {
                let now = state(&solver);
                if let Some(mark) = marks.iter().find(|&&m| i >= m && i < m + window) {
                    writeln!(rows, "{},{},{},{}", i, solver.checks, solver.restarts, mark).unwrap();
                    for v in &now {
                        bin.write_all(&v.to_le_bytes()).unwrap();
                    }
                }
                ring.push_back((i, solver.checks, solver.restarts, now));
                if ring.len() as u64 > window {
                    ring.pop_front();
                }
            }
            if i >= next || i >= to {
                solver.average_strategy(&mut answer);
                let mut nash_conv = evaluator.nash_conv(&answer);
                if let Some(point) = solver.restart_point() {
                    let restarted = evaluator.nash_conv(point);
                    if restarted < nash_conv {
                        nash_conv = restarted;
                        answer = point.to_vec();
                    }
                }
                solver.current_strategy(&mut sigma);
                let last = evaluator.nash_conv(&sigma);
                writeln!(curve, "{},{},{},{:e},{:e}", i, solver.checks, solver.restarts, nash_conv, last).unwrap();
                next = i + ((i.saturating_sub(from)) / 100).max(1);
                if i.saturating_sub(from) < 40 {
                    next = i + 1;
                }
                if i >= to || nash_conv.min(last) <= stop * (high - low) {
                    break;
                }
            }
            solver.step();
        }
        for (i, checks, restarts, s) in &ring {
            writeln!(rows, "{},{},{},0", i, checks, restarts).unwrap();
            for v in s {
                bin.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        slots = sigma.len();
        for v in answer.iter().chain(&sigma) {
            bin.write_all(&v.to_le_bytes()).unwrap();
        }
    });
    bin.flush().unwrap();
    std::fs::write(format!("{}.states", out), rows).unwrap();
    std::fs::write(format!("{}.info", out), format!("{} {} {:e} {:.2}\n", tree.infosets(), slots, high - low, started.elapsed().as_secs_f64())).unwrap();
    std::fs::write(format!("{}.csv", out), curve).unwrap();
}
