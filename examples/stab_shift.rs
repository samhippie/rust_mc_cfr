//! Numerical robustness (results/stab-report.md): rounding copies with both NashConv
//! evaluations, and the precise evaluator's noise against the plain one's.
//!
//! A rounding copy is the game with every terminal payoff shifted by c (examples/
//! audit_shift.rs): the same game in exact arithmetic up to the rounding of each payoff + c.
//!
//!     stab_shift copies STEPS JOBS RULES(;-separated) GAMES(,-separated)
//!         per game, rule and copy (shifts 0, 1e-13, 0.0371, -0.2917, 0.618 x range): the
//!         final checkpoint as `lab run --steps STEPS --first STEPS` reports it, scored with
//!         the plain evaluator (as recorded) and with `Evaluator::precise`, and the run's
//!         decision counts
//!     stab_shift noise STEPS JOBS RULE GAMES
//!         per game: RULE's final profile (as `lab punish` takes it) evaluated with both
//!         evaluators on the 9 shifted trees of audit_shift noise, and on the trees shifted
//!         by 0.5, 2, 8 and -4 where every payoff + c is exact (`exact` 1), on which the
//!         exact NashConv is the same as the unshifted tree's
//!
//!     stab_shift first STEPS JOBS RULE_A;RULE_B GAMES
//!         per game: the first iteration at which the two rules' decision counts (shrinks,
//!         restarts, reanchors, checks) part, in lockstep on the unshifted tree
//!
//! Output is CSV on stdout. Runs on JOBS threads (`runner::parallel`, which solves with
//! `fp_mode::solving`), so the plain numbers equal `lab run`'s.

use std::time::Instant;

use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::runner;
use rust_mc_cfr::lab::solver::{Algo, Estimator, Rule, Solver};
use rust_mc_cfr::lab::tree::{Evaluator, GameTree, Kind, Node};

/// audit_shift's shifts, as fractions of the payoff range
const SHIFTS: [f64; 9] = [0.0, 1.0e-13, 0.0371, -0.2917, 0.6180, 1.4142, -3.1416, 0.0001234, 7.389];
/// Absolute shifts that are exact for payoffs with few significant bits (integers, halves)
const EXACT: [f64; 4] = [0.5, 2.0, 8.0, -4.0];

fn shifted(tree: &GameTree, c: f64) -> GameTree {
    let nodes: Vec<Node> = tree.nodes.iter().map(|n| {
        let mut n = *n;
        if n.kind == Kind::Terminal {
            n.value += c;
        }
        n
    }).collect();
    GameTree::from_parts(&tree.name, nodes, tree.children.clone(), tree.chance.clone(), tree.info_player.clone(), tree.info_key.clone())
}

/// Whether u + c is exact for every terminal payoff u
fn exact_shift(tree: &GameTree, c: f64) -> bool {
    tree.nodes.iter().filter(|n| n.kind == Kind::Terminal).all(|n| {
        let s = n.value + c;
        s - c == n.value && s - n.value == c
    })
}

/// The better of the average and the last restart point, and the last iterate, as
/// `lab run` scores a checkpoint: (NashConv, last iterate's NashConv)
fn checkpoint(solver: &Solver, evaluator: &mut Evaluator) -> (f64, f64) {
    let mut sigma = vec![];
    solver.average_strategy(&mut sigma);
    let mut nc = evaluator.nash_conv(&sigma);
    if let Some(point) = solver.restart_point() {
        nc = nc.min(evaluator.nash_conv(point));
    }
    solver.current_strategy(&mut sigma);
    (nc, evaluator.nash_conv(&sigma))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, steps, jobs, rules, games] = &args[..] else {
        eprintln!("stab_shift copies|noise STEPS JOBS RULES GAMES");
        std::process::exit(2);
    };
    let steps: u64 = steps.parse().unwrap();
    let jobs: usize = jobs.parse().unwrap();
    let games: Vec<String> = games.split(',').map(String::from).collect();
    let rules: Vec<Rule> = rules.split(';').map(|r| Rule::parse(r).unwrap()).collect();
    match mode.as_str() {
        "copies" => {
            println!("game,rule,copy,range,seconds,nash_conv,nash_conv_last,nash_conv_p,nash_conv_last_p,paced_down,restarts,resets,checks");
            let mut items = vec![];
            for g in &games {
                for r in &rules {
                    for k in 0..5 {
                        items.push((g.clone(), r.clone(), k));
                    }
                }
            }
            let rows = runner::parallel(&items, jobs, |(g, rule, k)| {
                let base = games::build(g, 1).unwrap();
                let (low, high) = base.payoff_range();
                let tree = if *k == 0 { base } else { shifted(&base, SHIFTS[*k] * (high - low)) };
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let algo = Algo::new(rule, Estimator::Full, 1);
                algo.check().unwrap();
                let start = Instant::now();
                let mut solver = Solver::new(&tree, algo.clone(), 0);
                while solver.steps + solver.checks < steps {
                    solver.step();
                }
                let seconds = start.elapsed().as_secs_f64();
                let (nc, last) = checkpoint(&solver, &mut Evaluator::new(&tree));
                let (ncp, lastp) = checkpoint(&solver, &mut Evaluator::precise(&tree));
                format!("{},{},{},{},{:.3},{:e},{:e},{:e},{:e},{},{},{},{}", g, algo.rule.label(), k, high - low, seconds, nc, last, ncp, lastp,
                    solver.paced_down, solver.restarts, solver.resets, solver.checks)
            });
            for r in rows {
                println!("{}", r);
            }
        }
        "noise" => {
            println!("game,range,which,shift,c,exact,plain,precise");
            let rule = rules[0].clone();
            let rows = runner::parallel(&games, jobs, |g| {
                let base = games::build(g, 1).unwrap();
                let (low, high) = base.payoff_range();
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let algo = Algo::new(rule, Estimator::Full, 1);
                let (sigma, which, _, _) = runner::final_profile(&base, &algo, steps, false, runner::Scoring::Plain);
                let mut out = String::new();
                let mut shifts: Vec<(String, f64, bool)> = SHIFTS.iter().enumerate().map(|(k, &s)| (k.to_string(), s * (high - low), k == 0)).collect();
                shifts.extend(EXACT.iter().filter(|&&c| exact_shift(&base, c)).map(|&c| (format!("x{}", c), c, true)));
                for (name, c, exact) in shifts {
                    let t = if c == 0.0 { shifted(&base, 0.0) } else { shifted(&base, c) };
                    let plain = Evaluator::new(&t).nash_conv(&sigma);
                    let precise = Evaluator::precise(&t).nash_conv(&sigma);
                    out += &format!("{},{},{},{},{:e},{},{:e},{:e}\n", g, high - low, which, name, c, exact as u8, plain, precise);
                }
                out
            });
            for r in rows {
                print!("{}", r);
            }
        }
        "first" => {
            // RULES' first two in lockstep on the unshifted game: the first iteration at which
            // their decision counts part, and which counts
            println!("game,rule_a,rule_b,step,paced_down_a,paced_down_b,restarts_a,restarts_b,resets_a,resets_b,checks_a,checks_b");
            let rows = runner::parallel(&games, jobs, |g| {
                let tree = games::build(g, 1).unwrap();
                let algo = |r: &Rule| Algo::new(if r.needs_horizon() { r.clone().with_horizon(steps) } else { r.clone() }, Estimator::Full, 1);
                let (aa, ab) = (algo(&rules[0]), algo(&rules[1]));
                let mut a = Solver::new(&tree, aa.clone(), 0);
                let mut b = Solver::new(&tree, ab.clone(), 0);
                for step in 1..=steps {
                    a.step();
                    b.step();
                    let (x, y) = ((a.paced_down, a.restarts, a.resets, a.checks), (b.paced_down, b.restarts, b.resets, b.checks));
                    if x != y {
                        return format!("{},{},{},{},{},{},{},{},{},{},{},{}", g, aa.rule.label(), ab.rule.label(), step, x.0, y.0, x.1, y.1, x.2, y.2, x.3, y.3);
                    }
                }
                format!("{},{},{},,,,,,,,,", g, aa.rule.label(), ab.rule.label())
            });
            for r in rows {
                println!("{}", r);
            }
        }
        _ => panic!("mode"),
    }
}
