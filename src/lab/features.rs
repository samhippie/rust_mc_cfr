//! Features of a game, for predicting how an algorithm will do on it (`lab features`)
//!
//! Three kinds, by what they cost:
//!
//! - From the tree alone: sizes, shape, how much is hidden, the payoffs under uniform play,
//!   the M constant of the MCCFR regret bound and what a sampled traversal costs.
//! - From a solved game (full-width PDCFR+, whichever of its average and last iterate is
//!   closer to equilibrium): the value, how much the equilibrium mixes, and the gaps
//!   between action values on its path (how near-indifferent the decisions are).
//! - From a short probe: plain CFR's first iterations with full passes, including whether
//!   its last iterate settles (it does only with a pure equilibrium).
//!
//! Payoffs, values and NashConv are divided by the payoff range, so games compare.

use super::runner::Scoring;
use super::solver::{Algo, Estimator, Rule, Solver};
use super::tree::{GameTree, Kind};

/// Below this reach a node counts as off the equilibrium's path
const ON_PATH: f64 = 1e-9;
/// An action value within this share of the range of the best counts as near-indifferent
const NEAR: f64 = 0.01;

pub struct Options {
    /// PDCFR+ iterations for the solve
    pub solve: u64,
    /// Plain CFR iterations for the probe
    pub probe: u64,
    /// How the NashConvs (and so which of the solve's average and last iterate is taken)
    /// are scored (`lab features --nc`)
    pub scoring: Scoring,
}

pub const HEADER: &[&str] = &[
    "game",
    // the tree
    "nodes", "terminals", "chance_nodes", "decision_nodes", "infosets_p1", "infosets_p2", "infosets",
    "actions", "mean_actions", "max_actions", "depth", "sequences_p1", "sequences_p2",
    "histories_per_infoset", "max_histories", "chance_share", "chance_branching",
    "payoff_min", "payoff_max", "range", "m_p1", "m_p2", "m_max",
    "uniform_mean", "uniform_std", "uniform_abs", "uniform_draw", "uniform_length",
    "es_nodes", "es_share", "uniform_nash_conv",
    // the solved game
    "solve_nash_conv", "value", "mix_share", "mix_share_all", "entropy", "support",
    "gap_near", "gap_median", "gap_mean", "gap_max", "reach_min",
    // the probe
    "cfr_nc_10", "cfr_nc_100", "cfr_nc_end", "cfr_last_end", "pdcfr_nc_100", "pdcfr_last_end",
];

pub fn features(name: &str, tree: &GameTree, options: &Options) -> Vec<String> {
    let mut row: Vec<String> = vec![name.to_string()];
    let mut put = |x: f64| row.push(if x == x.trunc() && x.abs() < 1e15 { format!("{}", x) } else { format!("{:.6e}", x) });

    // ------------------------------------------------------------------ the tree
    let n = tree.nodes.len();
    let count = |kind: fn(&Kind) -> bool| tree.nodes.iter().filter(|x| kind(&x.kind)).count() as f64;
    let terminals = count(|k| *k == Kind::Terminal);
    let chance_nodes = count(|k| *k == Kind::Chance);
    let decisions = n as f64 - terminals - chance_nodes;
    let infosets = tree.infosets();
    let per_player = |p: u8| (0..infosets).filter(|&i| tree.info_player[i] == p).count() as f64;
    let actions_of = |p: u8| (0..infosets).filter(|&i| tree.info_player[i] == p).map(|i| tree.actions(i).len()).sum::<usize>() as f64;
    let max_histories = (0..infosets).map(|i| tree.histories(i).len()).max().unwrap_or(0) as f64;
    let chance_edges: f64 = tree.nodes.iter().filter(|x| x.kind == Kind::Chance).map(|x| x.num_edges as f64).sum();
    let (low, high) = tree.payoff_range();
    let range = (high - low).max(1e-12);

    put(n as f64);
    put(terminals);
    put(chance_nodes);
    put(decisions);
    put(per_player(0));
    put(per_player(1));
    put(infosets as f64);
    put(tree.num_actions() as f64);
    put(tree.num_actions() as f64 / infosets.max(1) as f64);
    put(tree.max_actions() as f64);
    put(tree.depth() as f64);
    put(actions_of(0) + 1.0);
    put(actions_of(1) + 1.0);
    put(decisions / infosets.max(1) as f64);
    put(max_histories);
    put(chance_nodes / (chance_nodes + decisions).max(1.0));
    put(if chance_nodes > 0.0 { chance_edges / chance_nodes } else { 0.0 });
    put(low);
    put(high);
    put(range);
    let m = m_constant(tree);
    put(m[0]);
    put(m[1]);
    put(m[0].max(m[1]));

    // uniform play, with chance as it is
    let uniform = tree.uniform();
    let reach = reach(tree, &uniform);
    let (mut mean, mut square, mut abs, mut draw, mut length) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let depth = node_depths(tree);
    for (i, x) in tree.nodes.iter().enumerate() {
        if x.kind == Kind::Terminal {
            let r = reach[i];
            let v = x.value / range;
            mean += r * v;
            square += r * v * v;
            abs += r * v.abs();
            if x.value == 0.0 {
                draw += r;
            }
            length += r * depth[i] as f64;
        }
    }
    put(mean);
    put((square - mean * mean).max(0.0).sqrt());
    put(abs);
    put(draw);
    put(length);
    let es = (external_cost(tree, 0) + external_cost(tree, 1)) / 2.0;
    put(es);
    put(es / n as f64);
    let mut evaluator = options.scoring.evaluator(tree);
    put(evaluator.nash_conv(&uniform) / range);

    // ------------------------------------------------------------------ the solved game
    let mut solver = Solver::new(tree, Algo::new(Rule::predictive_discounted_plus(), Estimator::Full, 1), 0);
    let mut sigma = vec![];
    let mut pdcfr_100 = f64::NAN;
    for t in 1..=options.solve {
        solver.step();
        if t == 100 {
            solver.average_strategy(&mut sigma);
            pdcfr_100 = evaluator.nash_conv(&sigma) / range;
        }
    }
    let mut average = vec![];
    solver.average_strategy(&mut average);
    let average_nc = evaluator.nash_conv(&average) / range;
    solver.current_strategy(&mut sigma);
    let last_nc = evaluator.nash_conv(&sigma) / range;
    let (star, star_nc) = if last_nc < average_nc { (sigma.clone(), last_nc) } else { (average, average_nc) };
    put(star_nc);
    put(evaluator.profile_value(&star) / range);
    for x in solved(tree, &star, range) {
        put(x);
    }

    // ------------------------------------------------------------------ the probe
    let mut cfr = Solver::new(tree, Algo::new(Rule::vanilla(), Estimator::Full, 1), 0);
    let (mut at_10, mut at_100) = (f64::NAN, f64::NAN);
    for t in 1..=options.probe {
        cfr.step();
        if t == 10 || t == 100 {
            cfr.average_strategy(&mut sigma);
            let nc = evaluator.nash_conv(&sigma) / range;
            if t == 10 { at_10 = nc } else { at_100 = nc }
        }
    }
    cfr.average_strategy(&mut sigma);
    put(at_10);
    put(at_100);
    put(evaluator.nash_conv(&sigma) / range);
    cfr.current_strategy(&mut sigma);
    put(evaluator.nash_conv(&sigma) / range);
    put(pdcfr_100);
    put(last_nc);
    row
}

/// Each node's distance from the root, in edges
fn node_depths(tree: &GameTree) -> Vec<u32> {
    let mut depth = vec![0u32; tree.nodes.len()];
    for i in 0..tree.nodes.len() {
        for e in tree.edges(i) {
            depth[tree.children[e] as usize] = depth[i] + 1;
        }
    }
    depth
}

/// How likely each node is when both players play `sigma`, with chance as it is
fn reach(tree: &GameTree, sigma: &[f64]) -> Vec<f64> {
    let mut reach = vec![0.0; tree.nodes.len()];
    reach[0] = 1.0;
    for (i, x) in tree.nodes.iter().enumerate() {
        for (k, e) in tree.edges(i).enumerate() {
            let p = match x.kind {
                Kind::Chance => tree.chance[e],
                Kind::Decision(_) => sigma[tree.info_offset[x.infoset as usize] as usize + k],
                Kind::Terminal => unreachable!(),
            };
            reach[tree.children[e] as usize] = reach[i] * p;
        }
    }
    reach
}

/// Per player, the constant M of Lanctot et al. (2009)'s bound on sampled regret: the sum
/// over a partition of the player's infosets of the square root of each part's size, where
/// no two infosets in a part lie on one path. The parts here are by how many of the
/// player's own decisions come before the infoset.
fn m_constant(tree: &GameTree) -> [f64; 2] {
    // own decisions above each node, per player
    let mut own = vec![[0u32; 2]; tree.nodes.len()];
    let mut level = vec![u32::MAX; tree.infosets()];
    for (i, x) in tree.nodes.iter().enumerate() {
        let mut below = own[i];
        if let Kind::Decision(p) = x.kind {
            level[x.infoset as usize] = own[i][p as usize];
            below[p as usize] += 1;
        }
        for e in tree.edges(i) {
            own[tree.children[e] as usize] = below;
        }
    }
    let mut m = [0.0; 2];
    for p in 0..2u8 {
        // ordered by level, so the square roots are added in the same order every time (a
        // HashMap's order changes from map to map, and with it the sum's last bits)
        let mut sizes = std::collections::BTreeMap::<u32, usize>::new();
        for i in (0..tree.infosets()).filter(|&i| tree.info_player[i] == p) {
            *sizes.entry(level[i]).or_default() += 1;
        }
        m[p as usize] = sizes.values().map(|&s| (s as f64).sqrt()).sum();
    }
    m
}

/// Expected nodes an external-sampling traversal for `player` visits, the opponent playing
/// uniformly
fn external_cost(tree: &GameTree, player: u8) -> f64 {
    let mut cost = vec![0.0; tree.nodes.len()];
    for i in (0..tree.nodes.len()).rev() {
        let x = &tree.nodes[i];
        let edges = tree.edges(i);
        let below = |e: usize| cost[tree.children[e] as usize];
        let here = 1.0 + match x.kind {
            Kind::Terminal => 0.0,
            Kind::Chance => edges.map(|e| tree.chance[e] * below(e)).sum(),
            Kind::Decision(p) if p == player => edges.map(below).sum(),
            Kind::Decision(_) => edges.clone().map(below).sum::<f64>() / edges.len() as f64,
        };
        cost[i] = here;
    }
    cost[0]
}

/// What the equilibrium `sigma` looks like: [mix share on its path, mix share everywhere,
/// mean entropy on its path (as a share of the most), mean support (as a share of the
/// actions), share of losing actions within NEAR of the best, median, mean and largest
/// gap, the smallest reach of an infoset on its path]
fn solved(tree: &GameTree, sigma: &[f64], range: f64) -> [f64; 9] {
    let n = tree.nodes.len();
    // P1's value at every node
    let mut value = vec![0.0; n];
    for i in (0..n).rev() {
        let x = &tree.nodes[i];
        value[i] = match x.kind {
            Kind::Terminal => x.value,
            Kind::Chance => tree.edges(i).map(|e| tree.chance[e] * value[tree.children[e] as usize]).sum(),
            Kind::Decision(_) => {
                let start = tree.info_offset[x.infoset as usize] as usize;
                tree.edges(i).enumerate().map(|(k, e)| sigma[start + k] * value[tree.children[e] as usize]).sum()
            }
        };
    }
    // reach by chance and the opponent of whoever acts, and by everyone
    let full = reach(tree, sigma);
    let mut others = [vec![0.0; n], vec![0.0; n]];
    others[0][0] = 1.0;
    others[1][0] = 1.0;
    for (i, x) in tree.nodes.iter().enumerate() {
        for (k, e) in tree.edges(i).enumerate() {
            let c = tree.children[e] as usize;
            for p in 0..2u8 {
                let factor = match x.kind {
                    Kind::Chance => tree.chance[e],
                    Kind::Decision(q) if q == p => 1.0,
                    Kind::Decision(_) => sigma[tree.info_offset[x.infoset as usize] as usize + k],
                    Kind::Terminal => unreachable!(),
                };
                others[p as usize][c] = others[p as usize][i] * factor;
            }
        }
    }
    let mut mixed_on_path = 0.0;
    let mut on_path: f64 = 0.0;
    let mut mixed_all = 0.0;
    let (mut entropy, mut support, mut weight) = (0.0, 0.0, 0.0);
    let mut gaps = vec![];
    let mut reach_min = f64::INFINITY;
    let mut q = vec![];
    for infoset in 0..tree.infosets() {
        let slots = tree.actions(infoset);
        let probs = &sigma[slots.clone()];
        let count = probs.len();
        let mixes = probs.iter().all(|&p| p < 0.999);
        if mixes {
            mixed_all += 1.0;
        }
        let r: f64 = tree.histories(infoset).iter().map(|&h| full[h as usize]).sum();
        if r <= ON_PATH {
            continue;
        }
        on_path += 1.0;
        reach_min = reach_min.min(r);
        if mixes {
            mixed_on_path += 1.0;
        }
        if count > 1 {
            let h: f64 = probs.iter().filter(|&&p| p > 0.0).map(|&p| -p * p.ln()).sum();
            entropy += r * h / (count as f64).ln();
            support += r * probs.iter().filter(|&&p| p > 1e-3).count() as f64 / count as f64;
            weight += r;
        }
        // the acting player's action values, given the infoset
        let p = tree.info_player[infoset] as usize;
        let sign = if p == 0 { 1.0 } else { -1.0 };
        q.clear();
        q.resize(count, 0.0);
        let mut total = 0.0;
        for &h in tree.histories(infoset) {
            let w = others[p][h as usize];
            total += w;
            for (k, e) in tree.edges(h as usize).enumerate() {
                q[k] += w * sign * value[tree.children[e] as usize];
            }
        }
        if total <= 0.0 || count < 2 {
            continue;
        }
        let best = q.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut sorted: Vec<f64> = q.iter().map(|&v| (best - v) / total / range).collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // every action but one best one
        gaps.extend_from_slice(&sorted[1..]);
    }
    gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let near = if gaps.is_empty() { f64::NAN } else { gaps.iter().filter(|&&g| g < NEAR).count() as f64 / gaps.len() as f64 };
    let median = if gaps.is_empty() { f64::NAN } else { gaps[gaps.len() / 2] };
    let mean = if gaps.is_empty() { f64::NAN } else { gaps.iter().sum::<f64>() / gaps.len() as f64 };
    let max = gaps.last().cloned().unwrap_or(f64::NAN);
    [
        mixed_on_path / on_path.max(1.0),
        mixed_all / tree.infosets().max(1) as f64,
        if weight > 0.0 { entropy / weight } else { 0.0 },
        if weight > 0.0 { support / weight } else { 1.0 },
        near,
        median,
        mean,
        max,
        if reach_min.is_finite() { reach_min } else { f64::NAN },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::KuhnPoker;

    #[test]
    fn kuhn_features() {
        let tree = GameTree::from_game("kuhn", &KuhnPoker::new(), 1);
        let row = features("kuhn", &tree, &Options { solve: 2000, probe: 100, scoring: Scoring::Plain });
        assert_eq!(row.len(), HEADER.len());
        let get = |name: &str| -> f64 { row[HEADER.iter().position(|h| *h == name).unwrap()].parse().unwrap() };
        assert_eq!(get("nodes"), 55.0);
        assert_eq!(get("infosets"), 12.0);
        // each player has 6 infosets, at two own levels of 3 each... P1: 3 first moves and
        // 3 after check-bet; P2: 6 at one level
        assert!((get("m_p1") - 2.0 * 3f64.sqrt()).abs() < 1e-5);
        assert!((get("m_p2") - 6f64.sqrt()).abs() < 1e-5);
        // Kuhn's value is -1/18 for P1, over a range of 4
        assert!((get("value") + 1.0 / 18.0 / 4.0).abs() < 1e-4, "{}", get("value"));
        assert!(get("solve_nash_conv") < 1e-6);
        // the equilibrium mixes, and plain CFR's last iterate doesn't settle
        assert!(get("mix_share") > 0.0);
        assert!(get("cfr_last_end") > 1e-6);
        // external sampling for P1 visits fewer nodes than the tree
        assert!(get("es_nodes") < 55.0);
    }

    /// The M constant adds square roots over the levels of a player's infosets. In a
    /// HashMap's order (randomly seeded per map) the sum's last bits changed from call to
    /// call; in the levels' order they don't.
    #[test]
    fn m_constant_is_the_same_every_time() {
        for name in ["leduc", "goofspiel:4:info=winners", "liars-dice:sides=3:dice=1-2:wild=1"] {
            let tree = crate::lab::games::build(name, 1).unwrap();
            let first = m_constant(&tree);
            for _ in 0..200 {
                let again = m_constant(&tree);
                assert_eq!(again.map(f64::to_bits), first.map(f64::to_bits), "{}", name);
            }
        }
    }
}
