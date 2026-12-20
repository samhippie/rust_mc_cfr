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
        if let Err(message) = tree.check_perfect_recall() {
            panic!("{}", message);
        }
        tree.order = [tree.evaluation_order(0), tree.evaluation_order(1)];
        tree
    }

    /// Checks that every history of an infoset has the same last own action, at the
    /// same infoset, which by induction from the root is perfect recall
    pub fn check_perfect_recall(&self) -> Result<(), String> {
        // per node, each player's last (infoset + 1, action) on the way down, 0 for none
        let mut last = vec![[0u64; 2]; self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate() {
            let here = last[i];
            for (k, e) in self.edges(i).enumerate() {
                let mut below = here;
                if let Kind::Decision(p) = n.kind {
                    below[p as usize] = ((n.infoset as u64 + 1) << 32) | k as u64;
                }
                last[self.children[e] as usize] = below;
            }
        }
        for infoset in 0..self.infosets() {
            let p = self.info_player[infoset] as usize;
            let histories = self.histories(infoset);
            let first = last[histories[0] as usize][p];
            if let Some(&h) = histories.iter().find(|&&h| last[h as usize][p] != first) {
                return Err(format!("The game doesn't have perfect recall: infoset {} is reached by node {} and by node {} after different own moves",
                    infoset, histories[0], h));
            }
        }
        Ok(())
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

    /// A strategy's realisation plans, as a per-action array: the chance that the acting
    /// player's own choices lead to the infoset and then take the action
    pub fn plans(&self, sigma: &[f64]) -> Vec<f64> {
        let mut plans = vec![0.0; self.num_actions()];
        let mut own = vec![[1.0f64; 2]; self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate() {
            let here = own[i];
            for (k, e) in self.edges(i).enumerate() {
                let mut next = here;
                if let Kind::Decision(p) = n.kind {
                    let slot = self.info_offset[n.infoset as usize] as usize + k;
                    next[p as usize] *= sigma[slot];
                    // the same at each of the infoset's histories, with perfect recall
                    plans[slot] = next[p as usize];
                }
                own[self.children[e] as usize] = next;
            }
        }
        plans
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

/// Makes a tree node by node, in preorder: add a node, then each of its children in
/// order, linking each to its edge. Infosets are numbered as their keys first appear.
pub struct Builder {
    nodes: Vec<Node>,
    children: Vec<u32>,
    chance: Vec<f64>,
    info_player: Vec<u8>,
    info_key: Vec<u64>,
    ids: HashMap<(u8, u64), u32>,
    /// The most nodes allowed; adding more is an error
    limit: usize,
}

impl Builder {
    pub fn new(limit: usize) -> Builder {
        Builder { nodes: vec![], children: vec![], chance: vec![], info_player: vec![], info_key: vec![], ids: HashMap::new(), limit }
    }

    fn add(&mut self, kind: Kind, infoset: u32, edges: usize, value: f64) -> Result<u32, String> {
        if self.nodes.len() >= self.limit {
            return Err(format!("The game has more than {} nodes", self.limit));
        }
        let first_edge = self.children.len() as u32;
        self.nodes.push(Node { kind, num_edges: edges as u32, first_edge, infoset, value });
        self.children.resize(self.children.len() + edges, 0);
        Ok(self.nodes.len() as u32 - 1)
    }

    /// A terminal with P1's payoff
    pub fn terminal(&mut self, value: f64) -> Result<u32, String> {
        self.add(Kind::Terminal, NO_INFOSET, 0, value)
    }

    /// A chance node with these outcome probabilities
    pub fn chance(&mut self, probs: &[f64]) -> Result<u32, String> {
        let node = self.add(Kind::Chance, NO_INFOSET, probs.len(), 0.0)?;
        self.chance.extend_from_slice(probs);
        Ok(node)
    }

    /// A decision of `player` (0 or 1) in the infoset `key` names
    pub fn decision(&mut self, player: u8, key: u64, actions: usize) -> Result<u32, String> {
        let next = self.info_player.len() as u32;
        let id = *self.ids.entry((player, key)).or_insert(next);
        if id == next {
            self.info_player.push(player);
            self.info_key.push(key);
        }
        let node = self.add(Kind::Decision(player), id, actions, 0.0)?;
        self.chance.resize(self.children.len(), 0.0);
        Ok(node)
    }

    /// Makes `child` the `k`th edge's child of `node`
    pub fn link(&mut self, node: u32, k: usize, child: u32) {
        let n = &self.nodes[node as usize];
        assert!(k < n.num_edges as usize);
        self.children[n.first_edge as usize + k] = child;
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The finished tree (see `GameTree::from_parts` for what it checks)
    pub fn finish(self, name: &str) -> GameTree {
        GameTree::from_parts(name, self.nodes, self.children, self.chance, self.info_player, self.info_key)
    }
}

/// Mixes words into a well-spread 64-bit hash (for seeded choices and infoset keys)
pub fn mix(words: &[u64]) -> u64 {
    let mut h = 0x243f_6a88_85a3_08d3u64;
    for &w in words {
        h = (h ^ w).wrapping_add(0x9e37_79b9_7f4a_7c15);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
    }
    h
}

/// Uniform in [0, 1), fixed by the words
pub fn uniform(words: &[u64]) -> f64 {
    (mix(words) >> 11) as f64 / (1u64 << 53) as f64
}

/// Standard normal, fixed by the words (Box-Muller)
pub fn gaussian(words: &[u64]) -> f64 {
    let h = mix(words);
    let u = ((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let v = uniform(&[h]);
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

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
    /// Whether `nash_conv` uses the double-double passes (`precise_best_response`) in place
    /// of the f64 ones. Off unless set.
    pub precise: bool,
    /// Their buffers, made on first use
    dd: Option<Box<DdBuffers>>,
}

/// The double-double passes' buffers
struct DdBuffers {
    reach: Vec<Dd>,
    values: Vec<Dd>,
    totals: Vec<Dd>,
    /// Per edge: the chance probability over its node's total (1 at decisions)
    chance: Vec<Dd>,
    /// Per action: the strategy's probability over its infoset's total
    sigma: Vec<Dd>,
}

impl<'g> Evaluator<'g> {
    pub fn new(game: &'g GameTree) -> Evaluator<'g> {
        Evaluator {
            game,
            reach: vec![0.0; game.nodes.len()],
            values: vec![0.0; game.nodes.len()],
            best: vec![0; game.infosets()],
            totals: vec![0.0; game.max_actions()],
            precise: false,
            dd: None,
        }
    }

    /// One evaluating with the double-double passes
    pub fn precise(game: &'g GameTree) -> Evaluator<'g> {
        Evaluator { precise: true, ..Evaluator::new(game) }
    }

    /// NashConv of `sigma`: BR_1 + BR_2. With `precise`, both best responses and their sum
    /// in double-double arithmetic, with each infoset's probabilities (and each chance
    /// node's) taken over their total, so the large, nearly equal values never cancel in
    /// f64: the error is about 1e-30 x the payoff range, where the f64 passes' is about
    /// 4e-17 x range and can make the sum negative (results/stab-report.md). Without it,
    /// `best_response(0) + best_response(1)`, bit for bit as before.
    pub fn nash_conv(&mut self, sigma: &[f64]) -> f64 {
        if self.precise {
            let a = self.precise_best_response(0, sigma);
            let b = self.precise_best_response(1, sigma);
            a.add(b).hi
        } else {
            self.best_response(0, sigma) + self.best_response(1, sigma)
        }
    }

    /// `best_response` in double-double arithmetic (hi, lo): reaches, the best responder's
    /// totals and every value, with the probabilities normalised per infoset and chance node
    pub fn precise_best_response_parts(&mut self, player: u8, sigma: &[f64]) -> (f64, f64) {
        let v = self.precise_best_response(player, sigma);
        (v.hi, v.lo)
    }

    fn precise_best_response(&mut self, player: u8, sigma: &[f64]) -> Dd {
        let g = self.game;
        let dd = self.dd.get_or_insert_with(|| {
            let mut chance = vec![Dd::ONE; g.children.len()];
            for (i, n) in g.nodes.iter().enumerate() {
                if n.kind == Kind::Chance {
                    let total = g.edges(i).fold(Dd::ZERO, |t, e| t.add(Dd::from(g.chance[e])));
                    for e in g.edges(i) {
                        chance[e] = Dd::from(g.chance[e]).div(total);
                    }
                }
            }
            Box::new(DdBuffers {
                reach: vec![Dd::ZERO; g.nodes.len()],
                values: vec![Dd::ZERO; g.nodes.len()],
                totals: vec![Dd::ZERO; g.max_actions()],
                chance,
                sigma: vec![Dd::ZERO; g.num_actions()],
            })
        });
        // the other player's probabilities over each infoset's total
        let other = 1 - player;
        for i in 0..g.infosets() {
            if g.info_player[i] != other {
                continue;
            }
            let range = g.actions(i);
            let total = range.clone().fold(Dd::ZERO, |t, a| t.add(Dd::from(sigma[a])));
            let exact = total.hi == 1.0 && total.lo == 0.0;
            for a in range {
                dd.sigma[a] = if exact || !(total.hi > 0.0) { Dd::from(sigma[a]) } else { Dd::from(sigma[a]).div(total) };
            }
        }
        dd.reach[0] = Dd::ONE;
        for (i, n) in g.nodes.iter().enumerate() {
            let reach = dd.reach[i];
            match n.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    for e in g.edges(i) {
                        dd.reach[g.children[e] as usize] = reach.mul(dd.chance[e]);
                    }
                }
                Kind::Decision(p) if p == player => {
                    for e in g.edges(i) {
                        dd.reach[g.children[e] as usize] = reach;
                    }
                }
                Kind::Decision(_) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    for (k, e) in g.edges(i).enumerate() {
                        dd.reach[g.children[e] as usize] = reach.mul(dd.sigma[start + k]);
                    }
                }
            }
        }
        const UNDECIDED: u32 = u32::MAX;
        self.best.fill(UNDECIDED);
        for &i in &g.order[player as usize] {
            let i = i as usize;
            let n = &g.nodes[i];
            dd.values[i] = match n.kind {
                Kind::Terminal => Dd::from(if player == 0 { n.value } else { -n.value }),
                Kind::Chance => g.edges(i).fold(Dd::ZERO, |t, e| t.add(dd.chance[e].mul(dd.values[g.children[e] as usize]))),
                Kind::Decision(p) if p == player => {
                    let id = n.infoset as usize;
                    if self.best[id] == UNDECIDED {
                        let count = n.num_edges as usize;
                        dd.totals[..count].fill(Dd::ZERO);
                        for &h in g.histories(id) {
                            let reach = dd.reach[h as usize];
                            for (k, e) in g.edges(h as usize).enumerate() {
                                dd.totals[k] = dd.totals[k].add(reach.mul(dd.values[g.children[e] as usize]));
                            }
                        }
                        let mut best = 0;
                        for k in 1..count {
                            if dd.totals[k].greater(dd.totals[best]) {
                                best = k;
                            }
                        }
                        self.best[id] = best as u32;
                    }
                    dd.values[g.children[n.first_edge as usize + self.best[id] as usize] as usize]
                }
                Kind::Decision(_) => {
                    let start = g.info_offset[n.infoset as usize] as usize;
                    g.edges(i).enumerate().fold(Dd::ZERO, |t, (k, e)| t.add(dd.sigma[start + k].mul(dd.values[g.children[e] as usize])))
                }
            };
        }
        dd.values[0]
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

/// A double-double number, hi + lo with |lo| at most half an ulp of hi (Dekker 1971; the
/// QD library's algorithms). Products use Dekker's split rather than a fused multiply-add,
/// so they don't depend on the C runtime or the x87 precision (src/fp_mode.rs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dd {
    pub hi: f64,
    pub lo: f64,
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

#[inline]
fn split(a: f64) -> (f64, f64) {
    let c = 134_217_729.0 * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

impl Dd {
    pub const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };
    pub const ONE: Dd = Dd { hi: 1.0, lo: 0.0 };

    #[inline]
    pub fn from(x: f64) -> Dd {
        Dd { hi: x, lo: 0.0 }
    }

    #[inline]
    pub fn add(self, o: Dd) -> Dd {
        let (s1, s2) = two_sum(self.hi, o.hi);
        let (t1, t2) = two_sum(self.lo, o.lo);
        let (s1, s2) = quick_two_sum(s1, s2 + t1);
        let (hi, lo) = quick_two_sum(s1, s2 + t2);
        Dd { hi, lo }
    }

    #[inline]
    pub fn mul(self, o: Dd) -> Dd {
        let (p, e) = two_prod(self.hi, o.hi);
        let (hi, lo) = quick_two_sum(p, e + (self.hi * o.lo + self.lo * o.hi));
        Dd { hi, lo }
    }

    #[inline]
    fn mul_f(self, b: f64) -> Dd {
        let (p, e) = two_prod(self.hi, b);
        let (hi, lo) = quick_two_sum(p, e + self.lo * b);
        Dd { hi, lo }
    }

    pub fn div(self, o: Dd) -> Dd {
        let q1 = self.hi / o.hi;
        let r = self.add(o.mul_f(-q1));
        let q2 = r.hi / o.hi;
        let r = r.add(o.mul_f(-q2));
        let q3 = r.hi / o.hi;
        let (hi, lo) = quick_two_sum(q1, q2);
        Dd { hi, lo }.add(Dd::from(q3))
    }

    #[inline]
    pub fn greater(self, o: Dd) -> bool {
        self.hi > o.hi || (self.hi == o.hi && self.lo > o.lo)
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

    fn keyed_strategy(tree: &GameTree, salt: u64) -> Vec<f64> {
        let mut sigma = vec![0.0; tree.num_actions()];
        for i in 0..tree.infosets() {
            let range = tree.actions(i);
            let w: Vec<f64> = (0..range.len()).map(|k| 1.0 + (crate::regret::mix64(tree.info_key[i] ^ salt ^ k as u64) % 1000) as f64 / 7.0).collect();
            let total: f64 = w.iter().sum();
            for (a, x) in range.zip(&w) {
                sigma[a] = x / total;
            }
        }
        sigma
    }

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

    /// Double-double arithmetic: exact products and sums where f64 rounds
    #[test]
    fn double_double_keeps_what_f64_rounds() {
        let x = 1.0 + 2f64.powi(-30);
        let p = Dd::from(x).mul(Dd::from(x));
        // (1 + 2^-30)^2 = 1 + 2^-29 + 2^-60: f64 drops the last term
        assert_eq!((p.hi, p.lo), (1.0 + 2f64.powi(-29), 2f64.powi(-60)));
        let s = Dd::from(1e16).add(Dd::from(1.0)).add(Dd::from(-1e16));
        assert_eq!((s.hi, s.lo), (1.0, 0.0));
        let third = Dd::ONE.div(Dd::from(3.0));
        let back = third.mul(Dd::from(3.0)).add(Dd::from(-1.0));
        assert!(back.hi.abs() < 1e-31, "{:?}", back);
        assert!(Dd { hi: 1.0, lo: 1e-20 }.greater(Dd::ONE) && !Dd::ONE.greater(Dd::ONE));
    }

    /// The precise evaluation agrees with the plain one to rounding, and plain `nash_conv`
    /// is the plain best responses' sum bit for bit
    #[test]
    fn precise_evaluation_matches_the_plain_one() {
        for (name, tree) in [("kuhn", GameTree::from_game("kuhn", &KuhnPoker::new(), 1)), ("leduc", GameTree::from_game("leduc", &Leduc::new(), 1)),
                             ("liars-dice", GameTree::from_game("liars-dice", &LiarsDice::new(), 2))] {
            let (low, high) = tree.payoff_range();
            for salt in 0..3 {
                let sigma = keyed_strategy(&tree, salt);
                let mut plain = Evaluator::new(&tree);
                let want = plain.best_response(0, &sigma) + plain.best_response(1, &sigma);
                assert_eq!(plain.nash_conv(&sigma).to_bits(), want.to_bits());
                let mut precise = Evaluator::precise(&tree);
                let got = precise.nash_conv(&sigma);
                assert!((got - want).abs() < 1e-13 * (high - low), "{}: {} vs {}", name, got, want);
                for player in 0..2 {
                    let (hi, _) = precise.precise_best_response_parts(player, &sigma);
                    assert!((hi - plain.best_response(player, &sigma)).abs() < 1e-13 * (high - low), "{} {}", name, player);
                }
                // it is the same evaluator for any number of calls
                assert_eq!(precise.nash_conv(&sigma).to_bits(), got.to_bits());
            }
        }
    }

    /// Shifting every payoff by c changes no NashConv in exact arithmetic. With c exact on
    /// leduc's integer payoffs, the precise evaluation gives the same value to about 1e-30
    /// of the range, and it stays so when the strategy's probabilities don't sum to 1 in f64
    /// (they're taken over their total); the plain one moves by rounding
    #[test]
    fn precise_evaluation_is_shift_invariant() {
        let leduc = GameTree::from_game("leduc", &Leduc::new(), 1);
        let mut sigma = keyed_strategy(&leduc, 7);
        // the uniform strategy over three actions: thirds don't sum to 1 in f64 at every infoset
        for i in 0..leduc.infosets() {
            let range = leduc.actions(i);
            if i % 3 == 0 {
                let p = 1.0 / range.len() as f64;
                sigma[range].fill(p);
            }
        }
        let base = Evaluator::precise(&leduc).nash_conv(&sigma);
        let mut plain_spread: f64 = 0.0;
        let plain_base = Evaluator::new(&leduc).nash_conv(&sigma);
        for c in [0.5, 8.0, -4.0, 1024.0] {
            let t = shifted(&leduc, c);
            let got = Evaluator::precise(&t).nash_conv(&sigma);
            assert!((got - base).abs() <= 1e-28 * 26.0, "shift {}: {} vs {}", c, got, base);
            plain_spread = plain_spread.max((Evaluator::new(&t).nash_conv(&sigma) - plain_base).abs());
        }
        assert!(plain_spread > 0.0, "the plain evaluation was expected to move");
        // the same strategy scaled by 1 + 1e-12: the same precise value
        let scaled: Vec<f64> = sigma.iter().map(|p| p * (1.0 + 1e-12)).collect();
        assert!((Evaluator::precise(&leduc).nash_conv(&scaled) - base).abs() <= 1e-26);
    }

    /// At an exact equilibrium (uniform play in rock-paper-scissors, payoffs shifted by
    /// constants that round) the exact NashConv is 0 up to the payoffs' rounding, and never
    /// negative: the precise value stays above minus its own error
    #[test]
    fn precise_nash_conv_is_not_negative() {
        let m = [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]];
        let mut plain_worst: f64 = 0.0;
        for k in 0..40 {
            let c = 0.1 + 0.7317 * k as f64;
            let mut b = Builder::new(100);
            let root = b.decision(0, 1, 3).unwrap();
            for (i, row) in m.iter().enumerate() {
                let n = b.decision(1, 2, 3).unwrap();
                b.link(root, i, n);
                for (j, &x) in row.iter().enumerate() {
                    let t = b.terminal(c + x).unwrap();
                    b.link(n, j, t);
                }
            }
            let rps = b.finish("rps");
            let sigma = rps.uniform();
            let nc = Evaluator::precise(&rps).nash_conv(&sigma);
            assert!(nc >= -1e-30 && nc < 1e-15, "shift {}: {}", c, nc);
            // the plain sum's error is of the same order as the payoffs' rounding here
            plain_worst = plain_worst.max((Evaluator::new(&rps).nash_conv(&sigma) - nc).abs());
        }
        assert!(plain_worst < 1e-14, "{}", plain_worst);
    }
}
