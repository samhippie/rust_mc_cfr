//! Topic 75: solves games kept as tree files and writes the answers out; or scores strategies kept as files. The solver is as it is
//!
//!     t75_solve solve LIST      one run per line of the file LIST: TREE RULE TO STOP OUT, separated by tabs
//!     t75_solve score LIST      one score per line: TREE STRATEGY
//!
//! solve: full passes until the better of the run's answer (the average, or the last restart point) and its last strategy has an error of at most STOP times the payoff range, or for TO iterations. Looked at after
//! iterations 10, 11, ... and then about every 2%, by plain f64 evaluation (off by about 1e-16 of the range); the error printed is worked out anew in double-double arithmetic. OUT gets the better one: little-endian
//! f64s over the tree's action slots, place by place. Prints per line: out, iterations, checks (restart checks, which `lab run` counts as steps, too), nash_conv, which (answer or last), value (player 1's when both
//! play it), range, reached (0 or 1), seconds.
//!
//! score: prints tree, strategy, nash_conv, first, second (each player's best answer against the other, in its own payoffs, plain arithmetic), value.
//!
//! nash_conv is Evaluator::nash_conv, the sum of both best answers.

use rust_mc_cfr::fp_mode;
use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::solver::{Algo, Estimator, Rule, Solver};
use rust_mc_cfr::lab::tree::Evaluator;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 2 || !["solve", "score"].contains(&&args[0][..]) {
        eprintln!("t75_solve solve LIST | score LIST");
        std::process::exit(2);
    }
    let list = std::fs::read_to_string(&args[1]).unwrap();
    let solving = args[0] == "solve";
    println!("{}", if solving { "out,iterations,checks,nash_conv,which,value,range,reached,seconds" } else { "tree,strategy,nash_conv,first,second,value" });
    for line in list.lines().filter(|l| !l.is_empty()) {
        let x: Vec<&str> = line.split('\t').collect();
        if solving { solve(&x) } else { score(&x) }
    }
}

fn solve(x: &[&str]) {
    let [path, rule, to, stop, out] = x[..] else { panic!("TREE RULE TO STOP OUT") };
    let (to, stop): (u64, f64) = (to.parse().unwrap(), stop.parse().unwrap());
    let tree = games::build(&format!("file:{}", path), 1).unwrap();
    let algo = Algo::new(Rule::parse(rule).unwrap(), Estimator::Full, 1);
    algo.check().unwrap();
    let (low, high) = tree.payoff_range();
    let started = std::time::Instant::now();
    fp_mode::solving(|| {
        let mut solver = Solver::new(&tree, algo, 0);
        let mut quick = Evaluator::new(&tree);
        let (mut answer, mut last, mut next) = (vec![], vec![], 10.min(to));
        let (which, reached) = loop {
            solver.step();
            if solver.steps < next {
                continue;
            }
            solver.average_strategy(&mut answer);
            let mut a = quick.nash_conv(&answer);
            if let Some(point) = solver.restart_point() {
                let b = quick.nash_conv(point);
                if b < a {
                    a = b;
                    answer.copy_from_slice(point);
                }
            }
            solver.current_strategy(&mut last);
            let l = quick.nash_conv(&last);
            let reached = a.min(l) <= stop * (high - low);
            if reached || solver.steps >= to {
                break (if a <= l { "answer" } else { "last" }, reached);
            }
            next = (solver.steps + (solver.steps / 50).max(1)).min(to);
        };
        let best = if which == "answer" { &answer } else { &last };
        let error = Evaluator::precise(&tree).nash_conv(best);
        let bytes: Vec<u8> = best.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes).unwrap();
        println!("{},{},{},{:e},{},{:e},{:e},{},{:.3}", out, solver.steps, solver.checks, error, which, quick.profile_value(best), high - low, reached as u8, started.elapsed().as_secs_f64());
    });
}

fn score(x: &[&str]) {
    let [path, strategy] = x[..] else { panic!("TREE STRATEGY") };
    let tree = games::build(&format!("file:{}", path), 1).unwrap();
    let sigma: Vec<f64> = std::fs::read(strategy).unwrap().chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(sigma.len(), tree.num_actions(), "not a strategy of this tree");
    fp_mode::solving(|| {
        let error = Evaluator::precise(&tree).nash_conv(&sigma);
        let mut quick = Evaluator::new(&tree);
        println!("{},{},{:e},{:e},{:e},{:e}", path, strategy, error, quick.best_response(0, &sigma), quick.best_response(1, &sigma), quick.profile_value(&sigma));
    });
}
