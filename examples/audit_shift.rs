//! Audit (results/audit-report.md): how much rounding alone moves a lab result.
//!
//! Adding a constant to every terminal payoff gives a game that is the same in exact
//! arithmetic: every regret is a difference of values, and NashConv is BR_1 + BR_2, where
//! the constant cancels. So a run on a shifted tree follows the same trajectory as the
//! unshifted run up to rounding, and any spread in its score across shifts is produced by
//! rounding alone.
//!
//!     audit_shift chaos STEPS JOBS RULES(;-separated) GAMES(,-separated)
//!         per game, rule and shift: the last checkpoint's NashConvs and score
//!     audit_shift noise STEPS JOBS RULE GAMES
//!         per game: RULE's final profile (as `lab punish` takes it), evaluated on 9
//!         shifted trees: the spread of NashConv that is rounding alone
//!
//! Output is CSV on stdout. Runs on JOBS threads (`runner::parallel`, which solves with
//! `fp_mode::solving`), so the numbers equal `lab run`'s. An optional sixth argument is a
//! `--pace-signal` file (topic 11's follow-up 2), for rules with `/pacepun` or `/pacegate`;
//! a shifted tree keeps its game's name, so its infosets read the same values.

use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::runner::{self, Budget, Engine, RunSpec};
use rust_mc_cfr::lab::solver::{Algo, Estimator, Rule};
use rust_mc_cfr::lab::tree::{Evaluator, GameTree, Kind, Node};

/// Shifts as fractions of the payoff range; the first is none, the second a nudge of
/// about 1e-13 of the range (a few ulps of a payoff)
const SHIFTS: [f64; 9] = [0.0, 1.0e-13, 0.0371, -0.2917, 0.6180, 1.4142, -3.1416, 0.0001234, 7.389];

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

fn score(nc: f64, last: f64) -> f64 {
    nc.min(last).max(1e-15).log10()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mode, steps, jobs, rules, games) = match &args[..] {
        [mode, steps, jobs, rules, games] => (mode, steps, jobs, rules, games),
        [mode, steps, jobs, rules, games, signals] => {
            runner::load_signals(signals).unwrap();
            (mode, steps, jobs, rules, games)
        }
        _ => {
            eprintln!("audit_shift chaos|noise STEPS JOBS RULES GAMES [SIGNALS]");
            std::process::exit(2);
        }
    };
    let steps: u64 = steps.parse().unwrap();
    let jobs: usize = jobs.parse().unwrap();
    let games: Vec<String> = games.split(',').map(String::from).collect();
    let rules: Vec<Rule> = rules.split(';').map(|r| Rule::parse(r).unwrap()).collect();
    match mode.as_str() {
        "chaos" => {
            println!("game,rule,shift,range,nash_conv,nash_conv_last,score");
            let mut items = vec![];
            for g in &games {
                for r in &rules {
                    for (k, _) in SHIFTS.iter().enumerate().take(5) {
                        items.push((g.clone(), r.clone(), k));
                    }
                }
            }
            let rows = runner::parallel(&items, jobs, |(g, rule, k)| {
                let base = games::build(g, 1).unwrap();
                let (low, high) = base.payoff_range();
                let tree = if *k == 0 { base } else { shifted(&base, SHIFTS[*k] * (high - low)) };
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let spec = RunSpec {
                    game: g.clone(),
                    algo: Algo::new(rule, Estimator::Full, 1),
                    engine: Engine::Lab,
                    seed: 0,
                    budget: Budget::Steps(steps),
                    first: steps,
                    points_per_decade: 1.0,
                    extra: vec![],
                    stop: None,
                    // as recorded in results/audit-*.csv (af0b492 and before)
                    scoring: runner::Scoring::Plain,
                };
                let curve = runner::run(&tree, &spec).unwrap();
                let p = curve.last().unwrap();
                format!("{},{},{},{},{:e},{:e},{:.4}", g, spec.algo.rule.label(), k, high - low, p.nash_conv, p.nash_conv_last, score(p.nash_conv, p.nash_conv_last))
            });
            for r in rows {
                println!("{}", r);
            }
        }
        "noise" => {
            println!("game,range,which,nc_unshifted,nc_min,nc_max,nc_spread,nc_sd,negatives,s0,s1,s2,s3,s4,s5,s6,s7,s8");
            let rule = rules[0].clone();
            let rows = runner::parallel(&games, jobs, |g| {
                let base = games::build(g, 1).unwrap();
                let (low, high) = base.payoff_range();
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let algo = Algo::new(rule, Estimator::Full, 1);
                let (sigma, which, _, _) = runner::final_profile(&base, &algo, steps, false, runner::Scoring::Plain);
                let ncs: Vec<f64> = SHIFTS.iter().map(|&c| {
                    let t = shifted(&base, c * (high - low));
                    Evaluator::new(&t).exploitability(&sigma).nash_conv()
                }).collect();
                let mean = ncs.iter().sum::<f64>() / ncs.len() as f64;
                let sd = (ncs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (ncs.len() - 1) as f64).sqrt();
                let (lo, hi) = (ncs.iter().cloned().fold(f64::INFINITY, f64::min), ncs.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
                format!("{},{},{},{:e},{:e},{:e},{:e},{:e},{},{}", g, high - low, which, ncs[0], lo, hi, hi - lo, sd, ncs.iter().filter(|&&x| x < 0.0).count(), ncs.iter().map(|x| format!("{:e}", x)).collect::<Vec<_>>().join(","))
            });
            for r in rows {
                println!("{}", r);
            }
        }
        "diverge" => {
            // two runs in lockstep, unshifted and shifted by SHIFTS[1] (a nudge): per
            // iteration the largest gap between their current strategies, and the decisions
            // each has taken so far
            println!("game,rule,step,gap,paced_down_a,paced_down_b,restarts_a,restarts_b,checks_a,checks_b");
            let items: Vec<(String, Rule)> = games.iter().flat_map(|g| rules.iter().map(move |r| (g.clone(), r.clone()))).collect();
            let rows = runner::parallel(&items, jobs, |(g, rule)| {
                let base = games::build(g, 1).unwrap();
                let (low, high) = base.payoff_range();
                let other = shifted(&base, SHIFTS[1] * (high - low));
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let algo = Algo::new(rule, Estimator::Full, 1);
                let mut a = rust_mc_cfr::lab::solver::Solver::new(&base, algo.clone(), 0);
                let mut b = rust_mc_cfr::lab::solver::Solver::new(&other, algo.clone(), 0);
                let (mut sa, mut sb) = (vec![], vec![]);
                let mut out = String::new();
                for step in 1..=steps {
                    a.step();
                    b.step();
                    a.current_strategy(&mut sa);
                    b.current_strategy(&mut sb);
                    let gap = sa.iter().zip(&sb).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
                    out += &format!("{},{},{},{:e},{},{},{},{},{},{}\n", g, algo.rule.label(), step, gap, a.paced_down, b.paced_down, a.restarts, b.restarts, a.checks, b.checks);
                }
                out
            });
            for r in rows {
                print!("{}", r);
            }
        }
        "pacemin" => {
            // the smallest product of pace factors any infoset reaches (the pace's undo
            // divides by it at the next restart), the restarts, and the longest stretch
            // without one
            println!("game,rule,steps,min_pace_factor,at_step,restarts,longest_stretch,nash_conv,nash_conv_last");
            let items: Vec<(String, Rule)> = games.iter().flat_map(|g| rules.iter().map(move |r| (g.clone(), r.clone()))).collect();
            let rows = runner::parallel(&items, jobs, |(g, rule)| {
                let base = games::build(g, 1).unwrap();
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let algo = Algo::new(rule, Estimator::Full, 1);
                let mut s = rust_mc_cfr::lab::solver::Solver::new(&base, algo.clone(), 0);
                let (mut low, mut at, mut last_restart, mut longest, mut restarts) = (f64::INFINITY, 0, 0, 0, 0);
                while s.steps < steps {
                    s.step();
                    let (_, _, _, per) = s.diagnostics();
                    for x in &per {
                        if x[4] < low {
                            low = x[4];
                            at = s.steps;
                        }
                    }
                    if s.restarts != restarts {
                        restarts = s.restarts;
                        last_restart = s.steps;
                    }
                    longest = longest.max(s.steps - last_restart);
                }
                let mut sigma = vec![];
                let mut eval = Evaluator::new(&base);
                s.average_strategy(&mut sigma);
                let nc = eval.exploitability(&sigma).nash_conv();
                s.current_strategy(&mut sigma);
                let last = eval.best_response(0, &sigma) + eval.best_response(1, &sigma);
                format!("{},{},{},{:e},{},{},{},{:e},{:e}", g, algo.rule.label(), steps, low, at, restarts, longest, nc, last)
            });
            for r in rows {
                println!("{}", r);
            }
        }
        "punish" => {
            // `lab punish`'s rows (eps 1e-4, reach 1e-9) at RULE's final profile, on the
            // unshifted tree and on 4 shifted ones: per row the spread of the rate, and the
            // free count's range
            println!("game,infoset,own_reach,punish,punish_min,punish_max,rel_spread,free_min,free_max");
            let rule = rules[0].clone();
            let rows = runner::parallel(&games, jobs, |g| {
                let base = games::build(g, 1).unwrap();
                let (low, high) = base.payoff_range();
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let algo = Algo::new(rule, Estimator::Full, 1);
                let (sigma, _, _, _) = runner::final_profile(&base, &algo, steps, false, runner::Scoring::Plain);
                let all: Vec<Vec<runner::Punish>> = SHIFTS[..5].iter().map(|&c| {
                    let t = if c == 0.0 { shifted(&base, 0.0) } else { shifted(&base, c * (high - low)) };
                    runner::punishability(&t, &sigma, 1e-4, 1e-9, 1)
                }).collect();
                let mut out = String::new();
                for (k, row) in all[0].iter().enumerate() {
                    let ps: Vec<f64> = all.iter().map(|rows| rows[k].punish).collect();
                    let fs: Vec<usize> = all.iter().map(|rows| rows[k].free).collect();
                    let (lo, hi) = (ps.iter().cloned().fold(f64::INFINITY, f64::min), ps.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
                    out += &format!("{},{},{:e},{:e},{:e},{:e},{:e},{},{}\n", g, row.infoset, row.own_reach, row.punish, lo, hi, (hi - lo) / row.punish.abs(),
                        fs.iter().min().unwrap(), fs.iter().max().unwrap());
                }
                out
            });
            for r in rows {
                print!("{}", r);
            }
        }
        "ranges" => {
            // each game's payoff range and largest payoff (RULES and STEPS unused)
            println!("game,low,high,range,maxabs");
            let rows = runner::parallel(&games, jobs, |g| {
                let t = games::build(g, 1).unwrap();
                let (low, high) = t.payoff_range();
                format!("{},{},{},{},{}", g, low, high, high - low, low.abs().max(high.abs()))
            });
            for r in rows {
                println!("{}", r);
            }
        }
        "shrinks" => {
            // every pace shrink (an infoset's pace factor falling from one step to the next),
            // with the infoset's g just after it (k over its positive regret sum, at most
            // 1 / factor times g before), the cap product, and the number of restarts so far
            println!("game,rule,step,infoset,g_after,k,factor_product,restarts");
            let items: Vec<(String, Rule)> = games.iter().flat_map(|g| rules.iter().map(move |r| (g.clone(), r.clone()))).collect();
            let rows = runner::parallel(&items, jobs, |(g, rule)| {
                let base = games::build(g, 1).unwrap();
                let rule = if rule.needs_horizon() { rule.clone().with_horizon(steps) } else { rule.clone() };
                let algo = Algo::new(rule, Estimator::Full, 1);
                let mut s = rust_mc_cfr::lab::solver::Solver::new(&base, algo.clone(), 0);
                let mut before = vec![1.0; base.infosets()];
                let mut out = String::new();
                while s.steps < steps {
                    let restarts = s.restarts;
                    s.step();
                    let (_, _, regrets, per) = s.diagnostics();
                    for (i, x) in per.iter().enumerate() {
                        if x[4] < before[i] && s.restarts == restarts {
                            let total: f64 = regrets[base.actions(i)].iter().map(|r| r.max(0.0)).sum();
                            out += &format!("{},{},{},{},{:e},{:e},{:e},{}\n", g, algo.rule.label(), s.steps, i, x[2] / total, x[2], x[4], s.restarts);
                        }
                        before[i] = x[4];
                    }
                }
                out
            });
            for r in rows {
                print!("{}", r);
            }
        }
        _ => panic!("mode"),
    }
}
