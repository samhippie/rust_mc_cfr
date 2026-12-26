//! Topic 78, step 1: how much of the tree a full pass could leave out. Only counts, the solver is as it is
//!
//!     t78_share GAME RULE PASSES SCORING [DUMP]
//!
//! PASSES: comma-separated, by `lab run`'s clock (iterations and restart checks together), so that the
//! errors printed beside can be held against the lab's. What is counted is the last iteration before that
//! reading: two passes over the tree, player 1's and then player 2's. SCORING: precise or plain.
//!
//! In the pass that updates player p, a node's `cf` is chance times the other player's reach, its `own` is
//! p's reach, both as the solver has them (products along the path, so a product that is too small for a
//! number counts as 0). Both players' strategies are worked out anew before each pass, so player 2's pass
//! goes against what player 1 has just learnt (alternating updates). Prints, comma-separated:
//!     pass        the reading asked for
//!     iterations  done by then
//!     player      whose pass
//!     nodes, inner           of the tree; inner: without the endings
//!     skipped, skipped_inner nodes with cf exactly 0
//!     neither                nodes with cf and own exactly 0: neither the regrets nor the average need them
//!     places, unreached      p's places, and those of them with cf 0 at every node
//!     nash_conv, nash_conv_last   as `lab run` prints them at this reading
//! The places' summed cf, and the own reach at their first node, are compared with the solver's own (Solver::diagnostics), bit for bit.
//! Player 1's pass's strategies aren't Solver::current_strategy's: with a gain in the rule, that one works out the guess's scale before the
//! discounts that are owed, the pass after them. So they are rebuilt here, in the pass's own order.
//! With DUMP, the strategies behind each row go to DUMP: f64s, per reading the two played in player 1's pass
//! and then the two in player 2's, each as one array over the tree's action slots; and the tree to DUMP.tree.

use rust_mc_cfr::fp_mode;
use rust_mc_cfr::lab::games;
use rust_mc_cfr::lab::solver::{Algo, Estimator, Rule, Solver};
use rust_mc_cfr::lab::tree::{Evaluator, GameTree, Kind};
use rust_mc_cfr::regret::discount;
use std::io::Write as _;

/// One pass, counted
struct Count {
    skipped: usize,
    skipped_inner: usize,
    neither: usize,
    /// Per place of the player, cf summed over its nodes in the tree's order, and own at the first of them
    cf: Vec<f64>,
    own: Vec<f64>,
}

/// What both players play in player 1's pass of the next iteration (set_strategies in src/lab/solver.rs, for PDCFR+ with a guess and
/// perhaps a gain): the regrets discounted, the guess added
fn next_played(tree: &GameTree, solver: &Solver, rule: &Rule, out: &mut Vec<f64>) {
    let (_, instant, regrets, per) = solver.diagnostics();
    let t = solver.steps + 1;
    let owed = if t > 1 { discount::product(rule.alpha.unwrap(), t - 1, t) } else { 1.0 };
    assert!(rule.floor && rule.predict);
    out.clear();
    for i in 0..tree.infosets() {
        let range = tree.actions(i);
        let r: Vec<f64> = regrets[range.clone()].iter().map(|r| r * owed).collect();
        let total: f64 = r.iter().map(|r| r.max(0.0)).sum();
        let mut scale = rule.guess.scale;
        if let Some((_, c, _)) = rule.gain {
            let g = if total > 0.0 { per[i][2] / total } else { 0.0 };
            if g > 0.0 {
                scale = scale.min((c / g - 0.5).max(0.0));
            }
        }
        let play: Vec<f64> = r.iter().zip(&instant[range]).map(|(r, guess)| (r + scale * guess).max(0.0)).collect();
        let mut sum = 0.0;
        for x in &play {
            sum += x;
        }
        out.extend(play.iter().map(|x| if sum > 0.0 { x / sum } else { 1.0 / play.len() as f64 }));
    }
}

fn count(tree: &GameTree, player: u8, sigma: &[f64]) -> Count {
    let (mut cf, mut own) = (vec![0.0f64; tree.nodes.len()], vec![0.0f64; tree.nodes.len()]);
    (cf[0], own[0]) = (1.0, 1.0);
    let mut c = Count { skipped: 0, skipped_inner: 0, neither: 0, cf: vec![0.0; tree.infosets()], own: vec![0.0; tree.infosets()] };
    for (i, n) in tree.nodes.iter().enumerate() {
        if cf[i] == 0.0 {
            c.skipped += 1;
            c.skipped_inner += (n.kind != Kind::Terminal) as usize;
            c.neither += (own[i] == 0.0) as usize;
        }
        for (k, e) in tree.edges(i).enumerate() {
            let child = tree.children[e] as usize;
            (cf[child], own[child]) = match n.kind {
                Kind::Decision(p) => {
                    let s = sigma[tree.actions(n.infoset as usize).start + k];
                    if p == player { (cf[i], own[i] * s) } else { (cf[i] * s, own[i]) }
                }
                _ => (cf[i] * tree.chance[e], own[i]),
            };
        }
    }
    for i in (0..tree.infosets()).filter(|&i| tree.info_player[i] == player) {
        c.cf[i] = tree.histories(i).iter().map(|&h| cf[h as usize]).sum();
        c.own[i] = own[tree.histories(i)[0] as usize];
    }
    c
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 4 && args.len() != 5 {
        eprintln!("t78_share GAME RULE PASSES SCORING [DUMP]");
        std::process::exit(2);
    }
    let mut passes: Vec<u64> = args[2].split(',').map(|x| x.parse().unwrap()).collect();
    passes.sort_unstable();
    assert!(passes[0] >= 1);
    let tree = games::build(&args[0], 1).unwrap();
    let algo = Algo::new(Rule::parse(&args[1]).unwrap(), Estimator::Full, 1);
    algo.check().unwrap();
    assert!(!algo.rule.simultaneous, "players take turns here");
    let mut dump = args.get(4).map(|path| {
        tree.save(&mut std::fs::File::create(format!("{}.tree", path)).unwrap()).unwrap();
        std::io::BufWriter::new(std::fs::File::create(path).unwrap())
    });
    let inner = tree.nodes.iter().filter(|n| n.kind != Kind::Terminal).count();
    println!("pass,iterations,player,nodes,inner,skipped,skipped_inner,neither,places,unreached,nash_conv,nash_conv_last");
    fp_mode::solving(|| {
        let mut solver = Solver::new(&tree, algo.clone(), 0);
        let mut evaluator = match args[3].as_str() {
            "precise" => Evaluator::precise(&tree),
            "plain" => Evaluator::new(&tree),
            _ => panic!("SCORING: precise or plain"),
        };
        let (mut first, mut sigma) = (vec![], vec![]);
        for pass in passes {
            // as lab_curve in src/lab/runner.rs
            while solver.steps + solver.checks < pass {
                next_played(&tree, &solver, &algo.rule, &mut first);
                solver.step();
            }
            solver.average_strategy(&mut sigma);
            let mut nash_conv = evaluator.nash_conv(&sigma);
            if let Some(point) = solver.restart_point() {
                nash_conv = nash_conv.min(evaluator.nash_conv(point));
            }
            solver.current_strategy(&mut sigma);
            let last = evaluator.nash_conv(&sigma);
            let (played, _, _, per) = solver.diagnostics();
            for player in 0..2u8 {
                // player 1's pass took the strategies as the iteration before left them, `played` is player 2's pass's
                let s = if player == 0 { &first[..] } else { played };
                let c = count(&tree, player, s);
                let mine = || (0..tree.infosets()).filter(|&i| tree.info_player[i] == player);
                assert!(mine().all(|i| c.cf[i] == per[i][0] && c.own[i] == per[i][1]), "pass {}, player {}: not what the solver's own pass had", pass, player + 1);
                println!("{},{},{},{},{},{},{},{},{},{},{:e},{:e}", pass, solver.steps, player + 1, tree.nodes.len(), inner, c.skipped, c.skipped_inner, c.neither,
                    mine().count(), mine().filter(|&i| c.cf[i] == 0.0).count(), nash_conv, last);
                if let Some(out) = dump.as_mut() {
                    for x in s {
                        out.write_all(&x.to_le_bytes()).unwrap();
                    }
                }
            }
        }
    });
    if let Some(mut out) = dump {
        out.flush().unwrap();
    }
}
