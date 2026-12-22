//! Topic 19: a full-pass run's strategies and its last passes' state at given budgets, in one
//! run (`lab run` keeps only NashConv, and `lab cycle` only a window after one iteration and
//! no average).
//!
//!     t19_state GAME RULE BUDGETS(,-separated) WINDOW OUT [SIGNALS]
//!
//! The budget is `lab run`'s: iterations plus restart checks. SIGNALS is a `--pace-signal`
//! file, for `/guessat`. Writes OUT.bin, little-endian f64s, per budget:
//!     answer[M], average[M], last[M]          strategies over the tree's action slots
//!     then per recorded pass: scale[N], instant[M], regret[M]
//! (N infosets, M action slots, the tree's numbering; the state after the pass, regrets not yet
//! discounted, as `lab cycle` gives it), and OUT.csv, one row per recorded pass with the numbers
//! of its budget: the last WINDOW passes before the budget is reached, fewer at the start.

use rust_mc_cfr::fp_mode;
use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::runner;
use rust_mc_cfr::lab::solver::{Algo, Estimator, Rule, Solver};
use rust_mc_cfr::lab::tree::Evaluator;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Write as _;

struct Pass {
    step: u64,
    checks: u64,
    restarts: u64,
    state: Vec<f64>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (game, rule, budgets, window, out) = match &args[..] {
        [game, rule, budgets, window, out] => (game, rule, budgets, window, out),
        [game, rule, budgets, window, out, signals] => {
            runner::load_signals(signals).unwrap();
            (game, rule, budgets, window, out)
        }
        _ => {
            eprintln!("t19_state GAME RULE BUDGETS WINDOW OUT [SIGNALS]");
            std::process::exit(2);
        }
    };
    let budgets: Vec<u64> = budgets.split(',').map(|b| b.parse().unwrap()).collect();
    assert!(budgets.windows(2).all(|b| b[0] < b[1]), "budgets must go up");
    let window: usize = window.parse().unwrap();
    let tree = games::build(game, 1).unwrap();
    let algo = Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1);
    algo.check().unwrap();
    let (low, high) = tree.payoff_range();
    let mut bin = std::io::BufWriter::new(std::fs::File::create(format!("{}.bin", out)).unwrap());
    let mut csv = String::from("budget,steps,checks,restarts,nash_conv,nash_conv_last,answer,range,infosets,slots,pass,pass_checks,pass_restarts\n");
    fp_mode::solving(|| {
        let mut solver = Solver::new(&tree, algo.clone(), 0);
        if runner::reads_signal(&algo.rule) {
            solver.pace_signal = runner::pace_signal(&tree).expect("no values for this game in the signal file");
        }
        let mut evaluator = Evaluator::precise(&tree);
        for &budget in &budgets {
            let mut kept: VecDeque<Pass> = VecDeque::new();
            while solver.steps + solver.checks < budget {
                solver.step();
                // a check can use up budget between passes, so start early and keep the last ones
                if solver.steps + solver.checks + 2 * window as u64 >= budget {
                    let (_, instant, regrets, per) = solver.diagnostics();
                    let mut state: Vec<f64> = per.iter().map(|x| x[3]).collect();
                    state.extend_from_slice(instant);
                    state.extend_from_slice(regrets);
                    kept.push_back(Pass { step: solver.steps, checks: solver.checks, restarts: solver.restarts, state });
                    if kept.len() > window {
                        kept.pop_front();
                    }
                }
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
            for v in answer.iter().chain(&average).chain(&last).chain(kept.iter().flat_map(|p| &p.state)) {
                bin.write_all(&v.to_le_bytes()).unwrap();
            }
            for p in &kept {
                writeln!(csv, "{},{},{},{},{:e},{:e},{},{:e},{},{},{},{},{}", budget, solver.steps, solver.checks, solver.restarts, nash_conv, nash_conv_last, kind,
                    high - low, tree.infosets(), average.len(), p.step, p.checks, p.restarts).unwrap();
            }
        }
    });
    bin.flush().unwrap();
    std::fs::write(format!("{}.csv", out), csv).unwrap();
}
