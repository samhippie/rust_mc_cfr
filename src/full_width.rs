//! Full-width CFR: every iteration updates every infoset, walking the whole game tree
//!
//! The tree is walked once into the same flat arrays exact best response uses
//! (`best_response::Tree`), so an iteration is two passes over arrays per player rather than
//! a recursion through the game. Updates alternate between the players. The discounts and
//! averaging come from `RegretConfig`, as in the sampled solver: vanilla CFR, Linear CFR,
//! DCFR and CFR+ (regrets floored at 0, linear averaging).
//!
//! This needs every chance event exposed through `Game::chance_outcomes`, perfect recall,
//! and memory for the whole tree (about 56 bytes per node and 16 per edge while training).

use std::collections::HashMap;

use crate::best_response::{Exploitability, Kind, Tree};
use crate::game::{Game, Player};
use crate::regret::RegretConfig;

pub struct FullWidth {
    tree: Tree,
    config: RegretConfig,
    /// Each node's infoset (dense index), at decisions
    infoset_of: Vec<u32>,
    /// Each infoset's player, and where its actions start in the per-action arrays
    players: Vec<Player>,
    offsets: Vec<u32>,
    regrets: Vec<f64>,
    strategy_sums: Vec<f64>,
    /// The current strategy, from regret matching
    sigma: Vec<f64>,
    /// Per node, reused each pass: chance's and the opponent's reach, the traverser's own
    /// reach, and the traverser's value
    reach_cf: Vec<f64>,
    reach_own: Vec<f64>,
    values: Vec<f64>,
    /// Completed iterations (each one pass per player)
    pub iterations: u64,
}

impl FullWidth {
    pub fn new<G: Game + Clone + Send>(root: &G, config: RegretConfig) -> FullWidth {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        FullWidth::with_threads(root, config, threads)
    }

    /// `new`, walking the tree on `threads` threads. The count decides the order of the
    /// nodes, and so the order sums are added up in: results differ in their last bits
    /// between counts, which discounted schemes can magnify over many iterations.
    pub fn with_threads<G: Game + Clone + Send>(root: &G, config: RegretConfig, threads: usize) -> FullWidth {
        let tree = Tree::build_parallel(root, threads);
        let mut ids: HashMap<(bool, u64), u32> = HashMap::new();
        let mut infoset_of = vec![u32::MAX; tree.nodes.len()];
        let mut players = vec![];
        let mut offsets = vec![];
        let mut actions = 0u32;
        for (i, n) in tree.nodes.iter().enumerate() {
            if let Kind::Decision(p) = n.kind {
                let id = *ids.entry((p == Player::P1, n.infoset)).or_insert_with(|| {
                    players.push(p);
                    offsets.push(actions);
                    actions += n.num_edges;
                    players.len() as u32 - 1
                });
                let first = offsets[id as usize];
                let next = offsets.get(id as usize + 1).copied().unwrap_or(actions);
                assert_eq!(next - first, n.num_edges, "Histories in an infoset have different actions");
                infoset_of[i] = id;
            }
        }
        offsets.push(actions);
        let nodes = tree.nodes.len();
        let actions = actions as usize;
        FullWidth {
            tree,
            config,
            infoset_of,
            players,
            offsets,
            regrets: vec![0.0; actions],
            strategy_sums: vec![0.0; actions],
            sigma: vec![0.0; actions],
            reach_cf: vec![0.0; nodes],
            reach_own: vec![0.0; nodes],
            values: vec![0.0; nodes],
            iterations: 0,
        }
    }

    pub fn nodes(&self) -> usize {
        self.tree.nodes.len()
    }

    pub fn infosets(&self) -> usize {
        self.players.len()
    }

    fn actions(&self, infoset: usize) -> std::ops::Range<usize> {
        self.offsets[infoset] as usize..self.offsets[infoset + 1] as usize
    }

    /// One iteration: a pass for P1, then one for P2 (against P1's updated strategy)
    pub fn iterate(&mut self) {
        self.iterations += 1;
        for p in [Player::P1, Player::P2] {
            self.update_sigma();
            self.discount(p);
            self.pass(p);
            if self.config.floor {
                for i in 0..self.players.len() {
                    if self.players[i] == p {
                        let range = self.actions(i);
                        for r in self.regrets[range].iter_mut() {
                            *r = r.max(0.0);
                        }
                    }
                }
            }
        }
    }

    /// Regret matching at every infoset
    fn update_sigma(&mut self) {
        for i in 0..self.players.len() {
            let range = self.actions(i);
            let positive: f64 = self.regrets[range.clone()].iter().map(|r| r.max(0.0)).sum();
            let n = range.len() as f64;
            for a in range {
                self.sigma[a] = if positive > 0.0 { self.regrets[a].max(0.0) / positive } else { 1.0 / n };
            }
        }
    }

    /// Before iteration t's update, `p`'s accumulated regrets and strategy sums are
    /// discounted as after iteration t - 1 (DCFR's scheme; Linear CFR is α = β = γ = 1)
    fn discount(&mut self, p: Player) {
        let t = self.iterations as f64;
        if t < 2.0 {
            return;
        }
        let last = t - 1.0;
        let factor = |exponent: Option<f32>| exponent.map(|e| {
            let w = last.powf(e as f64);
            w / (w + 1.0)
        });
        let positive = factor(self.config.alpha);
        let negative = factor(self.config.beta);
        let strategy = if self.config.gamma == 0.0 { None } else { Some((last / t).powf(self.config.gamma as f64)) };
        if positive.is_none() && negative.is_none() && strategy.is_none() {
            return;
        }
        for i in 0..self.players.len() {
            if self.players[i] != p {
                continue;
            }
            for a in self.actions(i) {
                let r = &mut self.regrets[a];
                if *r > 0.0 {
                    if let Some(f) = positive {
                        *r *= f;
                    }
                } else if let Some(f) = negative {
                    *r *= f;
                }
                if let Some(f) = strategy {
                    self.strategy_sums[a] *= f;
                }
            }
        }
    }

    /// Updates `p`'s regrets and strategy sums with the current strategy
    fn pass(&mut self, p: Player) {
        let tree = &self.tree;
        // Forward: reach, parents before children
        self.reach_cf[0] = 1.0;
        self.reach_own[0] = 1.0;
        for i in 0..tree.nodes.len() {
            let n = tree.nodes[i];
            let (cf, own) = (self.reach_cf[i], self.reach_own[i]);
            let first = n.first_edge as usize;
            let edges = &tree.edges[first..first + n.num_edges as usize];
            match n.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    for e in edges {
                        self.reach_cf[e.child as usize] = cf * e.prob;
                        self.reach_own[e.child as usize] = own;
                    }
                }
                Kind::Decision(q) => {
                    let start = self.offsets[self.infoset_of[i] as usize] as usize;
                    for (k, e) in edges.iter().enumerate() {
                        let s = self.sigma[start + k];
                        let c = e.child as usize;
                        if q == p {
                            self.reach_cf[c] = cf;
                            self.reach_own[c] = own * s;
                        } else {
                            self.reach_cf[c] = cf * s;
                            self.reach_own[c] = own;
                        }
                    }
                }
            }
        }
        // Backward: values, children before parents; regrets at p's decisions
        let sign = if p == Player::P1 { 1.0 } else { -1.0 };
        for i in (0..tree.nodes.len()).rev() {
            let n = tree.nodes[i];
            let first = n.first_edge as usize;
            let edges = &tree.edges[first..first + n.num_edges as usize];
            self.values[i] = match n.kind {
                Kind::Terminal => sign * n.value,
                Kind::Chance => edges.iter().map(|e| e.prob * self.values[e.child as usize]).sum(),
                Kind::Decision(q) => {
                    let start = self.offsets[self.infoset_of[i] as usize] as usize;
                    let mut v = 0.0;
                    for (k, e) in edges.iter().enumerate() {
                        v += self.sigma[start + k] * self.values[e.child as usize];
                    }
                    if q == p {
                        let (cf, own) = (self.reach_cf[i], self.reach_own[i]);
                        for (k, e) in edges.iter().enumerate() {
                            self.regrets[start + k] += cf * (self.values[e.child as usize] - v);
                            // Summed over the infoset's histories; with perfect recall every
                            // history has the same own reach, so this only scales the sum.
                            self.strategy_sums[start + k] += own * self.sigma[start + k];
                        }
                    }
                    v
                }
            };
        }
    }

    /// The average strategy's exact exploitability
    pub fn exploitability(&mut self) -> Exploitability {
        for i in 0..self.tree.nodes.len() {
            let n = self.tree.nodes[i];
            if let Kind::Decision(_) = n.kind {
                let range = self.actions(self.infoset_of[i] as usize);
                let sum: f64 = self.strategy_sums[range.clone()].iter().sum();
                let count = range.len() as f64;
                let first = n.first_edge as usize;
                for (e, a) in self.tree.edges[first..first + range.len()].iter_mut().zip(range) {
                    e.prob = if sum > 0.0 { self.strategy_sums[a] / sum } else { 1.0 / count };
                }
            }
        }
        self.tree.exploitability_with_edges()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{KuhnPoker, Leduc};

    fn converges(config: RegretConfig, iterations: usize, below: f64) {
        let mut solver = FullWidth::new(&Leduc::new(), config);
        for _ in 0..iterations {
            solver.iterate();
        }
        let e = solver.exploitability().exploitability();
        assert!(e < below, "Leduc exploitability {} after {} iterations", e, iterations);
    }

    #[test]
    fn kuhn_converges_to_the_game_value() {
        let mut solver = FullWidth::new(&KuhnPoker::new(), RegretConfig::plus());
        for _ in 0..1000 {
            solver.iterate();
        }
        let result = solver.exploitability();
        assert!(result.exploitability() < 1e-3, "{}", result.exploitability());
        assert!((result.profile_value + 1.0 / 18.0).abs() < 1e-3);
        assert_eq!(solver.infosets(), 12);
    }

    #[test]
    fn leduc_converges_with_each_scheme() {
        converges(RegretConfig::vanilla(), 1000, 0.02);
        converges(RegretConfig::linear(), 1000, 0.01);
        converges(RegretConfig::discounted(), 1000, 0.005);
        converges(RegretConfig::plus(), 1000, 0.005);
    }
}
