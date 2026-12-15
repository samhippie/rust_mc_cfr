//! A game as flat arrays, with dense infoset numbers, and exact evaluation of a strategy
//!
//! Every lab algorithm runs on this. A node index is a history, so a run is a walk over
//! arrays; an infoset is a small integer, so regrets live in plain vectors indexed by
//! `GameTree::actions`. Nodes are in preorder: a node's subtree is the nodes right after it.
//!
//! The games have perfect recall (checked when the tree is made).

use std::collections::HashMap;
use std::io::{self, Read, Write};

use crate::best_response::{self as br, Exploitability};
use crate::game::{Game, Player};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Terminal,
    Chance,
    /// The player to act, 0 or 1
    Decision(u8),
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub kind: Kind,
    pub num_edges: u32,
    /// The node's edges are `first_edge..first_edge + num_edges`
    pub first_edge: u32,
    /// The acting player's infoset at a decision, `NO_INFOSET` elsewhere
    pub infoset: u32,
    /// P1's payoff, at a terminal
    pub value: f64,
}

pub const NO_INFOSET: u32 = u32::MAX;

pub struct GameTree {
    pub name: String,
    pub nodes: Vec<Node>,
    /// Each edge's child
    pub children: Vec<u32>,
    /// Each edge's probability at a chance node (0 at decisions)
    pub chance: Vec<f64>,
    /// Each infoset's player, 0 or 1
    pub info_player: Vec<u8>,
    /// Where each infoset's actions start in per-action arrays, with the total at the end
    pub info_offset: Vec<u32>,
    /// Where each infoset came from: `Infoset::hash` for a `Game`, anything unique otherwise
    pub info_key: Vec<u64>,
    /// Each infoset's histories: `hist_nodes[hist_start[i]..hist_start[i + 1]]`
    hist_start: Vec<u32>,
    hist_nodes: Vec<u32>,
    /// For each player as best responder, the nodes ordered so that a node comes after
    /// everything its value needs: its children, and at the best responder's decisions the
    /// children of every history in the infoset
    order: [Vec<u32>; 2],
}

impl GameTree {
    /// Walks `root`'s whole tree (on `threads` threads)
    pub fn from_game<G: Game + Clone + Send>(name: &str, root: &G, threads: usize) -> GameTree {
        let source = br::Tree::build_parallel(root, threads.max(1));
        // Renumber in preorder (the parallel walk appends its subtrees at the end)
        let mut nodes = Vec::with_capacity(source.nodes.len());
        let mut children = Vec::with_capacity(source.edges.len());
        let mut chance = Vec::with_capacity(source.edges.len());
        let mut ids: HashMap<(u8, u64), u32> = HashMap::new();
        let mut info_player = vec![];
        let mut info_key = vec![];
        // (old node, the edge slot that points at it)
        let mut stack: Vec<(u32, usize)> = vec![(0, usize::MAX)];
        while let Some((old, slot)) = stack.pop() {
            let n = source.nodes[old as usize];
            let index = nodes.len() as u32;
            if slot != usize::MAX {
                children[slot] = index;
            }
            let first = children.len();
            let (kind, infoset) = match n.kind {
                br::Kind::Terminal => (Kind::Terminal, NO_INFOSET),
                br::Kind::Chance => (Kind::Chance, NO_INFOSET),
                br::Kind::Decision(p) => {
                    let p = if p == Player::P1 { 0u8 } else { 1 };
                    let id = *ids.entry((p, n.infoset)).or_insert_with(|| {
                        info_player.push(p);
                        info_key.push(n.infoset);
                        info_player.len() as u32 - 1
                    });
                    (Kind::Decision(p), id)
                }
            };
            nodes.push(Node { kind, num_edges: n.num_edges, first_edge: first as u32, infoset, value: n.value });
            let edges = &source.edges[n.first_edge as usize..(n.first_edge + n.num_edges) as usize];
            for e in edges {
                children.push(0);
                chance.push(if kind == Kind::Chance { e.prob } else { 0.0 });
            }
            // pushed last to first, so the first child is numbered next
            for (k, e) in edges.iter().enumerate().rev() {
                stack.push((e.child, first + k));
            }
        }
        GameTree::from_parts(name, nodes, children, chance, info_player, info_key)
    }

    /// Checks the arrays and fills in the derived ones
    ///
    /// # Panics
    /// If the nodes aren't in preorder with their edges in the same order, an infoset's histories disagree on the player or
    /// the number of actions, a chance node's probabilities don't sum to 1, or the game
    /// doesn't have perfect recall in the way evaluation needs
    pub fn from_parts(name: &str, nodes: Vec<Node>, children: Vec<u32>, chance: Vec<f64>, info_player: Vec<u8>, info_key: Vec<u64>) -> GameTree {
        let infosets = info_player.len();
        assert!(!nodes.is_empty(), "empty tree");
        assert_eq!(children.len(), chance.len());
        let mut count = vec![u32::MAX; infosets];
        let mut histories = vec![0u32; infosets + 1];
        let mut next_edge = 0usize;
        for (i, n) in nodes.iter().enumerate() {
            // edges are stored in node order (the file format relies on it)
            assert_eq!(n.first_edge as usize, next_edge, "node {}'s edges aren't in node order", i);
            let edges = n.first_edge as usize..(n.first_edge + n.num_edges) as usize;
            assert!(edges.end <= children.len(), "node {} has edges out of range", i);
            next_edge = edges.end;
            for &c in &children[edges.clone()] {
                assert!(c as usize > i && (c as usize) < nodes.len(), "node {}'s child {} isn't after it", i, c);
            }
            // preorder: the first child is the next node
            if n.num_edges > 0 {
                assert_eq!(children[edges.start], i as u32 + 1, "nodes aren't in preorder at {}", i);
            }
            match n.kind {
                Kind::Terminal => assert_eq!(n.num_edges, 0, "terminal {} has edges", i),
                Kind::Chance => {
                    let total: f64 = chance[edges].iter().sum();
                    assert!((total - 1.0).abs() < 1e-9, "chance node {} sums to {}", i, total);
                }
                Kind::Decision(p) => {
                    assert!(n.num_edges > 0, "decision {} has no actions", i);
                    let id = n.infoset as usize;
                    assert!(id < infosets, "node {} has an unknown infoset", i);
                    assert_eq!(info_player[id], p, "infoset {} has both players", id);
                    if count[id] == u32::MAX {
                        count[id] = n.num_edges;
                    }
                    assert_eq!(count[id], n.num_edges, "Histories in an infoset have different actions");
                    histories[id + 1] += 1;
                }
            }
        }
        let mut info_offset = Vec::with_capacity(infosets + 1);
        let mut total = 0u32;
        for &c in &count {
            assert!(c != u32::MAX, "an infoset has no histories");
            info_offset.push(total);
            total += c;
        }
        info_offset.push(total);
        for i in 0..infosets {
            histories[i + 1] += histories[i];
        }
        let hist_start = histories;
        let mut next = hist_start.clone();
        let mut hist_nodes = vec![0u32; *hist_start.last().unwrap() as usize];
        for (i, n) in nodes.iter().enumerate() {
            if let Kind::Decision(_) = n.kind {
                hist_nodes[next[n.infoset as usize] as usize] = i as u32;
                next[n.infoset as usize] += 1;
            }
        }
        let mut tree = GameTree {
            name: name.to_string(),
            nodes, children, chance, info_player, info_offset, info_key, hist_start, hist_nodes,
            order: [vec![], vec![]],
        };
        tree.order = [tree.evaluation_order(0), tree.evaluation_order(1)];
        tree
    }

    pub fn infosets(&self) -> usize {
        self.info_player.len()
    }

    /// The length of a per-action array: every infoset's actions, one after another
    pub fn num_actions(&self) -> usize {
        *self.info_offset.last().unwrap() as usize
    }

    /// An infoset's slots in a per-action array
    pub fn actions(&self, infoset: usize) -> std::ops::Range<usize> {
        self.info_offset[infoset] as usize..self.info_offset[infoset + 1] as usize
    }

    pub fn histories(&self, infoset: usize) -> &[u32] {
        &self.hist_nodes[self.hist_start[infoset] as usize..self.hist_start[infoset + 1] as usize]
    }

    pub fn edges(&self, node: usize) -> std::ops::Range<usize> {
        let n = &self.nodes[node];
        n.first_edge as usize..(n.first_edge + n.num_edges) as usize
    }

    /// The most actions at any infoset
    pub fn max_actions(&self) -> usize {
        (0..self.infosets()).map(|i| self.actions(i).len()).max().unwrap_or(0)
    }

    /// The longest path from the root, in edges
    pub fn depth(&self) -> usize {
        let mut depth = vec![0u32; self.nodes.len()];
        let mut deepest = 0;
        for i in 0..self.nodes.len() {
            for e in self.edges(i) {
                depth[self.children[e] as usize] = depth[i] + 1;
            }
            deepest = deepest.max(depth[i]);
        }
        deepest as usize
    }

    /// The smallest and largest terminal payoff
    pub fn payoff_range(&self) -> (f64, f64) {
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for n in self.nodes.iter().filter(|n| n.kind == Kind::Terminal) {
            range = (range.0.min(n.value), range.1.max(n.value));
        }
        range
    }

    /// The uniform random strategy, as a per-action array
    pub fn uniform(&self) -> Vec<f64> {
        let mut sigma = vec![0.0; self.num_actions()];
        for i in 0..self.infosets() {
            let range = self.actions(i);
            let p = 1.0 / range.len() as f64;
            sigma[range].fill(p);
        }
        sigma
    }

    /// See `order`. A node's rank is one more than the largest rank among what its value
    /// needs; sorting by rank gives the order. With perfect recall the best responder's
    /// infosets form a forest, so the ranks are well defined; a cycle means imperfect recall.
    fn evaluation_order(&self, player: u8) -> Vec<u32> {
        const UNSET: u32 = u32::MAX;
        const BUSY: u32 = u32::MAX - 1;
        let mut node_rank = vec![UNSET; self.nodes.len()];
        let mut info_rank = vec![UNSET; self.infosets()];
        // An explicit stack, so deep games don't overflow the thread's
        enum Step { Node(u32), FinishNode(u32), FinishInfoset(u32) }
        let mut stack = vec![Step::Node(0)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Node(i) => {
                    if node_rank[i as usize] != UNSET {
                        continue;
                    }
                    let n = &self.nodes[i as usize];
                    if n.kind == Kind::Decision(player) {
                        let id = n.infoset;
                        match info_rank[id as usize] {
                            UNSET => {
                                info_rank[id as usize] = BUSY;
                                stack.push(Step::FinishInfoset(id));
                                for &h in self.histories(id as usize) {
                                    for e in self.edges(h as usize) {
                                        stack.push(Step::Node(self.children[e]));
                                    }
                                }
                            }
                            // its rank arrives at FinishInfoset, which sets every history
                            BUSY => {}
                            _ => unreachable!("an infoset is ranked with all its histories"),
                        }
                    } else {
                        stack.push(Step::FinishNode(i));
                        for e in self.edges(i as usize) {
                            stack.push(Step::Node(self.children[e]));
                        }
                    }
                }
                Step::FinishNode(i) => {
                    let mut rank = 0;
                    for e in self.edges(i as usize) {
                        let r = node_rank[self.children[e] as usize];
                        assert!(r < BUSY, "The game doesn't have perfect recall: an infoset lies below itself");
                        rank = rank.max(r + 1);
                    }
                    node_rank[i as usize] = rank;
                }
                Step::FinishInfoset(id) => {
                    let mut rank = 0;
                    for &h in self.histories(id as usize) {
                        for e in self.edges(h as usize) {
                            let r = node_rank[self.children[e] as usize];
                            assert!(r < BUSY, "The game doesn't have perfect recall: an infoset lies below itself");
                            rank = rank.max(r + 1);
                        }
                    }
                    info_rank[id as usize] = rank;
                    for &h in self.histories(id as usize) {
                        node_rank[h as usize] = rank;
                    }
                }
            }
        }
        // counting sort
        let top = node_rank.iter().copied().max().unwrap_or(0) as usize;
        let mut start = vec![0u32; top + 2];
        for &r in &node_rank {
            start[r as usize + 1] += 1;
        }
        for r in 0..=top {
            start[r + 1] += start[r];
        }
        let mut order = vec![0u32; self.nodes.len()];
        for (i, &r) in node_rank.iter().enumerate() {
            order[start[r as usize] as usize] = i as u32;
            start[r as usize] += 1;
        }
        order
    }

    /// Writes the tree to a file `load` reads
    pub fn save(&self, out: &mut dyn Write) -> io::Result<()> {
        out.write_all(MAGIC)?;
        let name = self.name.as_bytes();
        for n in [name.len() as u64, self.nodes.len() as u64, self.children.len() as u64, self.infosets() as u64] {
            out.write_all(&n.to_le_bytes())?;
        }
        out.write_all(name)?;
        for n in &self.nodes {
            let kind = match n.kind {
                Kind::Terminal => 0u8,
                Kind::Chance => 1,
                Kind::Decision(p) => 2 + p,
            };
            out.write_all(&[kind])?;
            out.write_all(&n.num_edges.to_le_bytes())?;
            out.write_all(&n.infoset.to_le_bytes())?;
            out.write_all(&n.value.to_le_bytes())?;
        }
        for &c in &self.children {
            out.write_all(&c.to_le_bytes())?;
        }
        for &p in &self.chance {
            out.write_all(&p.to_le_bytes())?;
        }
        out.write_all(&self.info_player)?;
        for &k in &self.info_key {
            out.write_all(&k.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn load(input: &mut dyn Read) -> io::Result<GameTree> {
        fn bytes<const N: usize>(input: &mut dyn Read) -> io::Result<[u8; N]> {
            let mut b = [0u8; N];
            input.read_exact(&mut b)?;
            Ok(b)
        }
        let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, what.to_string());
        if &bytes::<8>(input)? != MAGIC {
            return Err(bad("not a tree file"));
        }
        let mut sizes = [0usize; 4];
        for s in sizes.iter_mut() {
            *s = u64::from_le_bytes(bytes(input)?) as usize;
        }
        let [name_len, num_nodes, num_edges, infosets] = sizes;
        let mut name = vec![0u8; name_len];
        input.read_exact(&mut name)?;
        let name = String::from_utf8(name).map_err(|_| bad("bad name"))?;
        let mut nodes = Vec::with_capacity(num_nodes);
        let mut first_edge = 0u32;
        for _ in 0..num_nodes {
            let kind = match bytes::<1>(input)?[0] {
                0 => Kind::Terminal,
                1 => Kind::Chance,
                k @ 2..=3 => Kind::Decision(k - 2),
                _ => return Err(bad("bad node kind")),
            };
            let num_edges = u32::from_le_bytes(bytes(input)?);
            let infoset = u32::from_le_bytes(bytes(input)?);
            let value = f64::from_le_bytes(bytes(input)?);
            nodes.push(Node { kind, num_edges, first_edge, infoset, value });
            first_edge += num_edges;
        }
        if first_edge as usize != num_edges {
            return Err(bad("edge count doesn't match the nodes"));
        }
        let mut children = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            children.push(u32::from_le_bytes(bytes(input)?));
        }
        let mut chance = Vec::with_capacity(num_edges);
        for _ in 0..num_edges {
            chance.push(f64::from_le_bytes(bytes(input)?));
        }
        let mut info_player = vec![0u8; infosets];
        input.read_exact(&mut info_player)?;
        let mut info_key = Vec::with_capacity(infosets);
        for _ in 0..infosets {
            info_key.push(u64::from_le_bytes(bytes(input)?));
        }
        Ok(GameTree::from_parts(&name, nodes, children, chance, info_player, info_key))
    }
}

const MAGIC: &[u8; 8] = b"CFRTREE1";

/// Exact values of strategies on one tree, keeping its buffers between calls
///
/// A strategy is a per-action array (`GameTree::actions`): each infoset's action
/// probabilities.
pub struct Evaluator<'g> {
    game: &'g GameTree,
    reach: Vec<f64>,
    values: Vec<f64>,
    best: Vec<u32>,
    totals: Vec<f64>,
}

impl<'g> Evaluator<'g> {
    pub fn new(game: &'g GameTree) -> Evaluator<'g> {
        Evaluator {
            game,
            reach: vec![0.0; game.nodes.len()],
            values: vec![0.0; game.nodes.len()],
            best: vec![0; game.infosets()],
            totals: vec![0.0; game.max_actions()],
        }
    }

    /// What `player` gets by best responding to the other player's part of `sigma`
    pub fn best_response(&mut self, player: u8, sigma: &[f64]) -> f64 {
        let g = self.game;
        // how likely chance and the opponent are to reach each node
        self.reach[0] = 1.0;
        for (i, n) in g.nodes.iter().enumerate() {
            let reach = self.reach[i];
            let edges = g.edges(i);
            match n.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    for e in edges {
                        self.reach[g.children[e] as usize] = reach * g.chance[e];
                    }
                }
                Kind::Decision(p) if p == player => {
                    for e in edges {
                        self.reach[g.children[e] as usize] = reach;
                    }
                }
                Kind::Decision(_) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    for (k, e) in edges.enumerate() {
                        self.reach[g.children[e] as usize] = reach * sigma[start + k];
                    }
                }
            }
        }
        const UNDECIDED: u32 = u32::MAX;
        self.best.fill(UNDECIDED);
        let sign = if player == 0 { 1.0 } else { -1.0 };
        for &i in &g.order[player as usize] {
            let i = i as usize;
            let n = &g.nodes[i];
            self.values[i] = match n.kind {
                Kind::Terminal => sign * n.value,
                Kind::Chance => g.edges(i).map(|e| g.chance[e] * self.values[g.children[e] as usize]).sum(),
                Kind::Decision(p) if p == player => {
                    let id = n.infoset as usize;
                    if self.best[id] == UNDECIDED {
                        // the action that does best over the infoset's histories, weighted by reach
                        let count = n.num_edges as usize;
                        self.totals[..count].fill(0.0);
                        for &h in g.histories(id) {
                            let reach = self.reach[h as usize];
                            for (k, e) in g.edges(h as usize).enumerate() {
                                self.totals[k] += reach * self.values[g.children[e] as usize];
                            }
                        }
                        let mut best = 0;
                        for k in 1..count {
                            if self.totals[k] > self.totals[best] {
                                best = k;
                            }
                        }
                        self.best[id] = best as u32;
                    }
                    self.values[g.children[n.first_edge as usize + self.best[id] as usize] as usize]
                }
                Kind::Decision(_) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    g.edges(i).enumerate().map(|(k, e)| sigma[start + k] * self.values[g.children[e] as usize]).sum()
                }
            };
        }
        self.values[0]
    }

    /// What P1 gets when both play `sigma`
    pub fn profile_value(&mut self, sigma: &[f64]) -> f64 {
        let g = self.game;
        for i in (0..g.nodes.len()).rev() {
            let n = &g.nodes[i];
            self.values[i] = match n.kind {
                Kind::Terminal => n.value,
                Kind::Chance => g.edges(i).map(|e| g.chance[e] * self.values[g.children[e] as usize]).sum(),
                Kind::Decision(_) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    g.edges(i).enumerate().map(|(k, e)| sigma[start + k] * self.values[g.children[e] as usize]).sum()
                }
            };
        }
        self.values[0]
    }

    pub fn exploitability(&mut self, sigma: &[f64]) -> Exploitability {
        Exploitability {
            best_response_values: (self.best_response(0, sigma), self.best_response(1, sigma)),
            profile_value: self.profile_value(sigma),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Infoset, KuhnPoker, Leduc, LiarsDice};

    #[test]
    fn standard_games_have_their_known_sizes() {
        let kuhn = GameTree::from_game("kuhn", &KuhnPoker::new(), 1);
        assert_eq!((kuhn.nodes.len(), kuhn.infosets()), (55, 12));
        let leduc = GameTree::from_game("leduc", &Leduc::new(), 2);
        assert_eq!((leduc.nodes.len(), leduc.infosets()), (9451, 288));
        assert_eq!(leduc.payoff_range(), (-13.0, 13.0));
    }

    /// OpenSpiel's NashConv of the uniform random policy
    #[test]
    fn uniform_policy_matches_the_reference_values() {
        let kuhn = GameTree::from_game("kuhn", &KuhnPoker::new(), 1);
        let e = Evaluator::new(&kuhn).exploitability(&kuhn.uniform());
        assert!((e.nash_conv() - 0.916666666).abs() < 1e-6, "{}", e.nash_conv());
        assert!((e.profile_value - 0.125).abs() < 1e-9);
        let leduc = GameTree::from_game("leduc", &Leduc::new(), 1);
        let e = Evaluator::new(&leduc).exploitability(&leduc.uniform());
        assert!((e.nash_conv() - 4.747222222).abs() < 1e-6, "{}", e.nash_conv());
    }

    /// Against the crate's own exact best response, for a strategy that isn't uniform
    #[test]
    fn evaluation_matches_the_game_walking_best_response() {
        fn check<G: Game + Clone + Send>(name: &str, root: &G) {
            let tree = GameTree::from_game(name, root, 2);
            // probabilities from the infoset's key, so both sides see the same strategy
            let weights = |key: u64, n: usize| -> Vec<f64> {
                let w: Vec<f64> = (0..n).map(|k| 1.0 + (crate::regret::mix64(key ^ k as u64) % 7) as f64).collect();
                let total: f64 = w.iter().sum();
                w.iter().map(|x| x / total).collect()
            };
            let mut sigma = vec![0.0; tree.num_actions()];
            for i in 0..tree.infosets() {
                let range = tree.actions(i);
                sigma[range.clone()].copy_from_slice(&weights(tree.info_key[i], range.len()));
            }
            let got = Evaluator::new(&tree).exploitability(&sigma);
            let mut strategy = |_: Player, infoset: &Infoset, n: usize| weights(infoset.hash, n).iter().map(|&p| p as f32).collect();
            let want = br::exploitability(root, &mut strategy);
            // the other side sees the probabilities as f32
            assert!((got.best_response_values.0 - want.best_response_values.0).abs() < 1e-5, "{}", name);
            assert!((got.best_response_values.1 - want.best_response_values.1).abs() < 1e-5, "{}", name);
            assert!((got.profile_value - want.profile_value).abs() < 1e-5, "{}", name);
        }
        check("kuhn", &KuhnPoker::new());
        check("leduc", &Leduc::new());
        check("liars-dice", &LiarsDice::new());
    }

    #[test]
    fn a_saved_tree_loads_back_the_same() {
        let leduc = GameTree::from_game("leduc", &Leduc::new(), 1);
        let mut file = vec![];
        leduc.save(&mut file).unwrap();
        let back = GameTree::load(&mut file.as_slice()).unwrap();
        assert_eq!(back.name, "leduc");
        assert_eq!(back.nodes.len(), leduc.nodes.len());
        assert_eq!(back.children, leduc.children);
        assert_eq!(back.info_key, leduc.info_key);
        let sigma = leduc.uniform();
        let a = Evaluator::new(&leduc).exploitability(&sigma).nash_conv();
        let b = Evaluator::new(&back).exploitability(&sigma).nash_conv();
        assert_eq!(a, b);
    }
}
