//! Exact best response and exploitability, by walking the whole game tree
//!
//! This needs every chance event exposed through `Game::chance_outcomes` (dice rolled inside
//! `take_turn` are invisible here) and perfect recall, so it's for the small benchmark games:
//! Kuhn, Leduc, Liar's dice, One Card Poker, matrix games. It panics on a game whose chance
//! doesn't sum to 1 or that lacks perfect recall, and on a strategy that isn't one.
//!
//! Values are in the game's own units (chips for the poker games).
//! NashConv is the sum of both players' best response values; for a two-player zero-sum game
//! it is 0 exactly at a Nash equilibrium. Exploitability here is NashConv / 2, which is
//! OpenSpiel's convention.

use std::collections::{BTreeMap, HashMap};

use crate::game::{Game, Infoset, Player};

/// A strategy profile: (player, infoset, number of actions) -> action probabilities
pub type Strategy<'a> = dyn FnMut(Player, &Infoset, usize) -> Vec<f32> + 'a;

/// How far from 1 an infoset's probabilities may sum: rounded to `f32`, and worked out in
/// `f64`. Rounded ones are off by up to 1e-7 or so, and regret matching sums as `f32`, too.
pub(crate) const F32_SUM: f64 = 1e-5;
pub(crate) const F64_SUM: f64 = 1e-9;

/// What keeps `probs` from being probabilities that sum to 1 within `tolerance`, if anything
pub(crate) fn fault(probs: impl Iterator<Item = f64>, tolerance: f64) -> Option<String> {
    let mut sum = 0.0;
    for (i, p) in probs.enumerate() {
        if !(p.is_finite() && p >= 0.0) {
            return Some(format!("probability {} is {}", i, p));
        }
        sum += p;
    }
    ((sum - 1.0).abs() > tolerance).then(|| format!("the probabilities sum to {}", sum))
}

pub struct Exploitability {
    /// What each player gets by best responding to the other's strategy
    pub best_response_values: (f64, f64),
    /// Expected value of the profile itself, for P1
    pub profile_value: f64,
}

impl Exploitability {
    pub fn nash_conv(&self) -> f64 {
        self.best_response_values.0 + self.best_response_values.1
    }

    pub fn exploitability(&self) -> f64 {
        self.nash_conv() / 2.0
    }
}

/// Computes both best responses to `strategy`
///
/// This walks the whole tree each call; `ExactEvaluator` walks it once for many strategies.
pub fn exploitability<G: Game + Clone + Send>(root: &G, strategy: &mut Strategy) -> Exploitability {
    ExactEvaluator::new(root).exploitability(strategy)
}

/// A game's whole tree, walked once into flat arrays, for the exact exploitability of any
/// number of strategies. The walk uses every core; each evaluation then only looks the
/// strategy up at each infoset and makes three passes over the arrays (the two best
/// responses in parallel). Memory: about 32 bytes per node and 16 per edge.
pub struct ExactEvaluator {
    tree: Tree,
}

impl ExactEvaluator {
    pub fn new<G: Game + Clone + Send>(root: &G) -> Self {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        Self::with_threads(root, threads)
    }

    pub fn with_threads<G: Game + Clone + Send>(root: &G, threads: usize) -> Self {
        ExactEvaluator { tree: Tree::build_parallel(root, threads) }
    }

    /// Nodes (decisions, chance and terminals) in the tree
    pub fn nodes(&self) -> usize {
        self.tree.nodes.len()
    }

    pub fn exploitability(&mut self, strategy: &mut Strategy) -> Exploitability {
        self.set_strategy(strategy);
        self.tree.exploitability_with_edges()
    }

    /// [`ExactEvaluator::exploitability`], and for every infoset (with a history the
    /// opponent and chance reach or not) what the best response makes of it: see
    /// [`InfosetDetail`]. Sorted by player, then infoset hash.
    pub fn exploitability_details(&mut self, strategy: &mut Strategy) -> (Exploitability, Vec<InfosetDetail>) {
        self.set_strategy(strategy);
        let tree = &self.tree;
        let profile = tree.profile_values();
        let ((v1, d1), (v2, d2)) = std::thread::scope(|s| {
            let p1 = s.spawn(|| tree.best_response_details(Player::P1, Some(&profile)));
            let p2 = tree.best_response_details(Player::P2, Some(&profile));
            (p1.join().expect("best response panicked"), p2)
        });
        let e = Exploitability { best_response_values: (v1, v2), profile_value: profile[0] };
        let mut details = d1.unwrap();
        details.extend(d2.unwrap());
        (e, details)
    }

    /// Puts the strategy's probabilities on the decision edges
    fn set_strategy(&mut self, strategy: &mut Strategy) {
        let mut cache = StrategyCache::new(strategy);
        let tree = &mut self.tree;
        for i in 0..tree.nodes.len() {
            let n = tree.nodes[i];
            if let Kind::Decision(player) = n.kind {
                let probs = cache.get(player, &Infoset { hash: n.infoset }, n.num_edges as usize);
                let first = n.first_edge as usize;
                for (e, &p) in tree.edges[first..first + probs.len()].iter_mut().zip(probs) {
                    e.prob = p;
                }
            }
        }
    }
}

/// One infoset under a strategy profile, for the player acting there. Summed over a
/// player's infosets, `own_reach * regret` is what best responding gains them: their best
/// response value minus their value of the profile.
pub struct InfosetDetail {
    pub player: Player,
    pub infoset: u64,
    /// The player's own probability of reaching the infoset (the same at each of its
    /// histories, with perfect recall)
    pub own_reach: f64,
    /// The opponent's and chance's probability of reaching it, summed over its histories
    pub opp_reach: f64,
    /// With the player best responding below the infoset: the counterfactual value
    /// (weighted by the opponent's and chance's reach) of the best action, minus that of
    /// the profile's mix of actions. At least 0, up to rounding (the strategy's f32
    /// probabilities sum to 1 only roughly); 0 where `opp_reach` is 0.
    pub regret: f64,
    /// The best response's action (an index into the actions), unless `opp_reach` is 0
    pub best_action: Option<usize>,
    /// The best response, against the profile, gets here
    pub best_response_reaches: bool,
    /// Each action's value for the player, best responding below, given the infoset is
    /// reached: its counterfactual value / `opp_reach`. Empty where `opp_reach` is 0.
    pub action_values: Vec<f64>,
    /// Each action's value for the player given the infoset is reached, with both players
    /// then following the profile (Q under the profile): weighted as `action_values` are.
    /// At most `action_values`, up to rounding. Empty where `opp_reach` is 0.
    pub policy_action_values: Vec<f64>,
}

/// Looks each infoset's strategy up once
struct StrategyCache<'s, 'a> {
    strategy: &'s mut Strategy<'a>,
    cache: HashMap<(bool, u64), Vec<f64>>,
}

impl<'s, 'a> StrategyCache<'s, 'a> {
    fn new(strategy: &'s mut Strategy<'a>) -> Self {
        StrategyCache { strategy, cache: HashMap::new() }
    }

    fn get(&mut self, player: Player, infoset: &Infoset, num_actions: usize) -> &[f64] {
        let strategy = &mut self.strategy;
        self.cache.entry((player == Player::P1, infoset.hash))
            .or_insert_with(|| {
                let probs = strategy(player, infoset, num_actions);
                assert_eq!(probs.len(), num_actions, "Strategy has the wrong number of actions");
                let probs: Vec<f64> = probs.into_iter().map(|p| p as f64).collect();
                if let Some(fault) = fault(probs.iter().copied(), F32_SUM) {
                    panic!("Not a strategy at {}'s infoset {:#018x}: {}", player, infoset.hash, fault);
                }
                probs
            })
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Terminal,
    Chance,
    Decision(Player),
}

/// A node of the flattened tree. Children come after their parent (preorder), and a
/// node's edges are `edges[first_edge..first_edge + num_edges]`.
#[derive(Clone, Copy)]
pub(crate) struct Node {
    pub(crate) kind: Kind,
    pub(crate) num_edges: u32,
    pub(crate) first_edge: u32,
    /// P1's reward, at a terminal
    pub(crate) value: f64,
    /// The acting player's infoset hash, at a decision
    pub(crate) infoset: u64,
}

/// To a child, with chance's probability or the acting player's
#[derive(Clone, Copy)]
pub(crate) struct Edge {
    pub(crate) child: u32,
    pub(crate) prob: f64,
}

#[derive(Default)]
pub(crate) struct Tree {
    pub(crate) nodes: Vec<Node>,
    pub(crate) edges: Vec<Edge>,
    /// With `build_parallel_labelled`, per edge: at a decision a hash of the action's
    /// `Debug` text (the same action has the same label wherever it is played), at a chance
    /// node the outcome's index. Empty otherwise.
    pub(crate) labels: Vec<u64>,
    labelled: bool,
}

/// A label for an action: a hash of its `Debug` text
fn action_label<A: std::fmt::Debug>(action: &A) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    h.write(format!("{:?}", action).as_bytes());
    h.finish()
}

impl Tree {
    /// Walks the tree below `game`, appending it here; nodes `depth` levels down are left
    /// as placeholders and returned in `pending` with their games. Decision edges get their
    /// probabilities later, from the strategy.
    fn build<G: Game + Clone>(&mut self, game: &G, depth: usize, pending: &mut Vec<(u32, G)>) -> u32 {
        let index = self.nodes.len();
        assert!(index < u32::MAX as usize, "tree too big for exact best response");
        let node = Node { kind: Kind::Terminal, num_edges: 0, first_edge: self.edges.len() as u32, value: 0.0, infoset: 0 };
        self.nodes.push(node);
        if depth == 0 {
            pending.push((index as u32, game.clone()));
        } else if let Some(outcomes) = game.chance_outcomes() {
            let first = self.edges.len();
            self.edges.extend(outcomes.iter().map(|&(_, prob)| Edge { child: 0, prob }));
            if self.labelled {
                self.labels.extend(0..outcomes.len() as u64);
            }
            self.nodes[index].kind = Kind::Chance;
            self.nodes[index].num_edges = outcomes.len() as u32;
            for (i, (child, _)) in outcomes.iter().enumerate() {
                self.edges[first + i].child = self.build(child, depth - 1, pending);
            }
        } else if let Some(reward) = game.get_reward() {
            self.nodes[index].value = reward as f64;
        } else {
            let (player, actions) = game.get_turn();
            let first = self.edges.len();
            self.edges.extend(actions.iter().map(|_| Edge { child: 0, prob: 0.0 }));
            if self.labelled {
                self.labels.extend(actions.iter().map(action_label));
            }
            self.nodes[index].kind = Kind::Decision(player);
            self.nodes[index].num_edges = actions.len() as u32;
            self.nodes[index].infoset = game.get_infoset(player).hash;
            for (i, action) in actions.iter().enumerate() {
                let mut child = game.clone();
                child.take_turn(player, action);
                self.edges[first + i].child = self.build(&child, depth - 1, pending);
            }
        }
        index as u32
    }

    /// The whole tree below `root`: the top few levels here, then the subtrees below them
    /// on `threads` threads, grafted on
    pub(crate) fn build_parallel<G: Game + Clone + Send>(root: &G, threads: usize) -> Tree {
        Tree::build_parallel_with(root, threads, false)
    }

    /// `build_parallel`, with each edge's label (`Tree::labels`)
    pub(crate) fn build_parallel_labelled<G: Game + Clone + Send>(root: &G, threads: usize) -> Tree {
        Tree::build_parallel_with(root, threads, true)
    }

    /// The walk runs with `fp_mode::building`'s precision on every thread: games that call
    /// `f64::exp` or `powf` (the lab's duel) would otherwise get different numbers on the
    /// calling thread and the workers, so a different tree for each thread count
    ///
    /// # Panics
    /// If a chance node's probabilities don't sum to 1, or the game lacks perfect recall
    fn build_parallel_with<G: Game + Clone + Send>(root: &G, threads: usize, labelled: bool) -> Tree {
        let tree = crate::fp_mode::building(|| Tree::build_parallel_inner(root, threads, labelled));
        if let Err(message) = tree.check() {
            panic!("{}", message);
        }
        tree
    }

    /// Checks what evaluation relies on: that chance's probabilities sum to 1, and perfect
    /// recall, as the lab's `GameTree::check_perfect_recall` does: every history of an infoset
    /// has the same last own action, at the same infoset
    fn check(&self) -> Result<(), String> {
        struct Seen {
            node: usize,
            last: u32,
            actions: u32,
            first: u32,
        }
        // Each action of each infoset has a number, from 1. Per node, each player's last one on
        // the way down, 0 for none; parents come before children
        let mut last = vec![[0u32; 2]; self.nodes.len()];
        let mut seen: HashMap<(bool, u64), Seen> = HashMap::new();
        let mut next = 1;
        for (i, n) in self.nodes.iter().enumerate() {
            let here = last[i];
            match n.kind {
                Kind::Terminal => {}
                Kind::Chance => {
                    if let Some(fault) = fault(self.edges(i).iter().map(|e| e.prob), F64_SUM) {
                        return Err(format!("Not a chance node at node {}: {}", i, fault));
                    }
                    for e in self.edges(i) {
                        last[e.child as usize] = here;
                    }
                }
                Kind::Decision(p) => {
                    let side = (p == Player::P2) as usize;
                    let s = seen.entry((p == Player::P1, n.infoset)).or_insert_with(|| {
                        let first = next;
                        next += n.num_edges;
                        Seen { node: i, last: here[side], actions: n.num_edges, first }
                    });
                    if s.last != here[side] {
                        return Err(format!("The game doesn't have perfect recall: {}'s infoset {:#018x} is reached by node {} and by node {} after different own moves",
                            p, n.infoset, s.node, i));
                    }
                    if s.actions != n.num_edges {
                        return Err(format!("Histories in an infoset have different actions: {} at node {} and {} at node {}", s.actions, s.node, n.num_edges, i));
                    }
                    for (k, e) in self.edges(i).iter().enumerate() {
                        let mut below = here;
                        below[side] = s.first + k as u32;
                        last[e.child as usize] = below;
                    }
                }
            }
        }
        Ok(())
    }

    fn build_parallel_inner<G: Game + Clone + Send>(root: &G, threads: usize, labelled: bool) -> Tree {
        let mut depth = if threads > 1 { 1 } else { usize::MAX };
        loop {
            let mut tree = Tree { labelled, ..Tree::default() };
            let mut pending = vec![];
            tree.build(root, depth, &mut pending);
            // enough subtrees for the threads to share out evenly
            if pending.is_empty() || (pending.len() < threads * 16 && depth < 64) {
                if pending.is_empty() {
                    return tree;
                }
                depth += 1;
                continue;
            }
            let work = std::sync::Mutex::new(pending);
            let done = std::sync::Mutex::new(vec![]);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| crate::fp_mode::building(|| loop {
                        let Some((index, game)) = work.lock().unwrap().pop() else { break };
                        let mut sub = Tree { labelled, ..Tree::default() };
                        sub.build(&game, usize::MAX, &mut vec![]);
                        done.lock().unwrap().push((index, sub));
                    }));
                }
            });
            // in the placeholders' order, not the order the threads finished in: the nodes'
            // order decides the order sums are added up in, which must not vary run to run
            let mut done = done.into_inner().unwrap();
            done.sort_by_key(|&(index, _)| index);
            for (index, sub) in done {
                tree.graft(index, sub);
            }
            return tree;
        }
    }

    /// Puts `sub` in place of the placeholder node `at`
    fn graft(&mut self, at: u32, sub: Tree) {
        assert!(self.nodes.len() + sub.nodes.len() < u32::MAX as usize, "tree too big for exact best response");
        assert!(self.edges.len() + sub.edges.len() < u32::MAX as usize, "tree too big for exact best response");
        let node_base = self.nodes.len() as u32;
        let edge_base = self.edges.len() as u32;
        let place = |i: u32| if i == 0 { at } else { node_base + i - 1 };
        self.edges.extend(sub.edges.iter().map(|e| Edge { child: place(e.child), prob: e.prob }));
        self.labels.extend_from_slice(&sub.labels);
        let mut nodes = sub.nodes.iter().map(|n| Node { first_edge: n.first_edge + edge_base, ..*n });
        self.nodes[at as usize] = nodes.next().expect("empty subtree");
        self.nodes.extend(nodes);
    }

    /// Both best responses and the profile's value, for the strategy now on the decision edges
    pub(crate) fn exploitability_with_edges(&self) -> Exploitability {
        let (p1, p2) = std::thread::scope(|s| {
            let p1 = s.spawn(|| self.best_response(Player::P1));
            let p2 = self.best_response(Player::P2);
            (p1.join().expect("best response panicked"), p2)
        });
        Exploitability { best_response_values: (p1, p2), profile_value: self.profile_value() }
    }

    pub(crate) fn edges(&self, node: usize) -> &[Edge] {
        let n = &self.nodes[node];
        &self.edges[n.first_edge as usize..(n.first_edge + n.num_edges) as usize]
    }

    /// What P1 gets when both play the strategy
    fn profile_value(&self) -> f64 {
        self.profile_values()[0]
    }

    /// What P1 gets below each node when both play the strategy
    pub(crate) fn profile_values(&self) -> Vec<f64> {
        let mut values = vec![0.0; self.nodes.len()];
        for i in (0..self.nodes.len()).rev() {
            values[i] = match self.nodes[i].kind {
                Kind::Terminal => self.nodes[i].value,
                _ => self.edges(i).iter().filter(|e| e.prob > 0.0).map(|e| e.prob * values[e.child as usize]).sum(),
            };
        }
        values
    }

    /// What `br_player` gets by best responding to the other player's strategy
    fn best_response(&self, br_player: Player) -> f64 {
        self.best_response_details(br_player, None).0
    }

    /// [`Tree::best_response`], and given the profile's values ([`Tree::profile_values`])
    /// each of `br_player`'s infosets' [`InfosetDetail`], sorted by infoset hash
    fn best_response_details(&self, br_player: Player, profile: Option<&[f64]>) -> (f64, Option<Vec<InfosetDetail>>) {
        let details = profile.is_some();
        let n = self.nodes.len();
        // How likely chance and the opponent are to reach each node (parents come first),
        // and with details how likely the best responder's own strategy is to
        let mut reach = vec![0.0; n];
        reach[0] = 1.0;
        let mut own = if details { vec![0.0; n] } else { vec![] };
        if details {
            own[0] = 1.0;
        }
        // The best responder's histories, by infoset
        let mut histories: HashMap<u64, Vec<u32>> = HashMap::new();
        for i in 0..n {
            let mine = self.nodes[i].kind == Kind::Decision(br_player);
            if mine {
                histories.entry(self.nodes[i].infoset).or_default().push(i as u32);
            }
            for e in self.edges(i) {
                reach[e.child as usize] = if mine { reach[i] } else { reach[i] * e.prob };
                if details {
                    own[e.child as usize] = if mine { own[i] * e.prob } else { own[i] };
                }
            }
        }
        let mut solver = BestResponse {
            tree: self,
            br_player,
            reach,
            histories,
            values: vec![f64::NAN; n],
            best_actions: HashMap::new(),
            details: details.then(HashMap::new),
        };
        let value = solver.value(0);
        let (Some(mut found), Some(profile)) = (solver.details.take(), profile) else { return (value, None) };
        let sign = if br_player == Player::P1 { 1.0 } else { -1.0 };
        // Where the best response goes: down its actions, and every other edge with mass
        let mut on = vec![false; n];
        on[0] = true;
        let mut reached = std::collections::HashSet::new();
        for i in 0..n {
            if !on[i] {
                continue;
            }
            let node = self.nodes[i];
            if node.kind == Kind::Decision(br_player) {
                reached.insert(node.infoset);
                let best = solver.best_actions[&node.infoset];
                on[self.edges(i)[best].child as usize] = true;
            } else {
                for e in self.edges(i) {
                    if e.prob > 0.0 {
                        on[e.child as usize] = true;
                    }
                }
            }
        }
        let mut out: Vec<InfosetDetail> = solver.histories.iter().map(|(&infoset, hs)| {
            let (regret, action_values) = found.remove(&infoset).unwrap_or_default();
            let opp_reach: f64 = hs.iter().map(|&h| solver.reach[h as usize]).sum();
            let policy_action_values = if opp_reach > 0.0 {
                let mut totals = vec![0.0; self.nodes[hs[0] as usize].num_edges as usize];
                for &h in hs {
                    let reach = solver.reach[h as usize];
                    for (t, e) in totals.iter_mut().zip(self.edges(h as usize)) {
                        *t += reach * profile[e.child as usize];
                    }
                }
                totals.iter().map(|t| sign * t / opp_reach).collect()
            } else {
                vec![]
            };
            InfosetDetail {
                player: br_player,
                infoset,
                own_reach: own[hs[0] as usize],
                opp_reach,
                regret,
                // (the recursion also decides some infosets nothing reaches)
                best_action: if opp_reach > 0.0 { solver.best_actions.get(&infoset).copied() } else { None },
                best_response_reaches: reached.contains(&infoset),
                action_values,
                policy_action_values,
            }
        }).collect();
        out.sort_unstable_by_key(|d| d.infoset);
        (value, Some(out))
    }
}

struct BestResponse<'t> {
    tree: &'t Tree,
    br_player: Player,
    reach: Vec<f64>,
    histories: HashMap<u64, Vec<u32>>,
    /// Each node's value for the best responder, once known (NaN before)
    values: Vec<f64>,
    best_actions: HashMap<u64, usize>,
    /// With details: each decided infoset's regret and action values (see [`InfosetDetail`])
    details: Option<HashMap<u64, (f64, Vec<f64>)>>,
}

impl BestResponse<'_> {
    /// Value of a node for the best responder, playing its best response
    fn value(&mut self, node: usize) -> f64 {
        let known = self.values[node];
        if !known.is_nan() {
            return known;
        }
        let tree = self.tree;
        let n = tree.nodes[node];
        let value = match n.kind {
            Kind::Terminal => if self.br_player == Player::P1 { n.value } else { -n.value },
            Kind::Decision(p) if p == self.br_player => {
                let best = self.best_action(n.infoset);
                self.value(tree.edges(node)[best].child as usize)
            }
            _ => {
                let mut value = 0.0;
                for e in tree.edges(node) {
                    if e.prob > 0.0 {
                        value += e.prob * self.value(e.child as usize);
                    }
                }
                value
            }
        };
        self.values[node] = value;
        value
    }

    /// The action that does best summed over every history in the infoset, weighted by reach
    ///
    /// Deeper infosets get decided first through the recursion, which is fine with perfect recall.
    fn best_action(&mut self, infoset: u64) -> usize {
        if let Some(&best) = self.best_actions.get(&infoset) {
            return best;
        }
        let tree = self.tree;
        // out of the map while the recursion runs, and back after
        let histories = self.histories.remove(&infoset)
            .expect("Reached a best-response infoset that wasn't collected");
        let num_actions = tree.nodes[histories[0] as usize].num_edges as usize;
        let mut totals = vec![0.0; num_actions];
        for &h in histories.iter() {
            let edges = tree.edges(h as usize);
            assert_eq!(edges.len(), num_actions, "Histories in an infoset have different actions");
            let reach = self.reach[h as usize];
            for (total, e) in totals.iter_mut().zip(edges) {
                *total += reach * self.value(e.child as usize);
            }
        }
        let mut best = 0;
        for i in 1..totals.len() {
            if totals[i] > totals[best] {
                best = i;
            }
        }
        self.best_actions.insert(infoset, best);
        if let Some(details) = &mut self.details {
            let edges = tree.edges(histories[0] as usize);
            let mix: f64 = totals.iter().zip(edges).map(|(t, e)| e.prob * t).sum();
            let opp: f64 = histories.iter().map(|&h| self.reach[h as usize]).sum();
            let values = if opp > 0.0 { totals.iter().map(|t| t / opp).collect() } else { vec![] };
            details.insert(infoset, (totals[best] - mix, values));
        }
        self.histories.insert(infoset, histories);
        best
    }
}

/// One infoset, for printing strategies
pub struct InfosetInfo {
    pub player: Player,
    pub infoset: Infoset,
    pub label: String,
    pub actions: Vec<String>,
}

/// Lists every infoset in the game (with chance fully expanded), sorted by label
pub fn list_infosets<G: Game + Clone>(root: &G) -> Vec<InfosetInfo> {
    fn walk<G: Game + Clone>(game: &G, seen: &mut BTreeMap<(String, u64), InfosetInfo>) {
        if let Some(outcomes) = game.chance_outcomes() {
            for (g, _) in outcomes.iter() {
                walk(g, seen);
            }
            return;
        }
        if game.get_reward().is_some() {
            return;
        }
        let (player, actions) = game.get_turn();
        let infoset = game.get_infoset(player);
        let label = game.get_summary_string(player);
        seen.entry((label.clone(), infoset.hash)).or_insert_with(|| InfosetInfo {
            player,
            infoset: Infoset { hash: infoset.hash },
            label,
            actions: actions.iter().map(|a| format!("{}", a)).collect(),
        });
        for action in actions.iter() {
            let mut child = game.clone();
            child.take_turn(player, action);
            walk(&child, seen);
        }
    }

    let mut seen = BTreeMap::new();
    walk(root, &mut seen);
    seen.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{KuhnPoker, Leduc, MatrixGame};
    use crate::game::KuhnAction::{Bet, Pass};

    fn uniform(_: Player, _: &Infoset, n: usize) -> Vec<f32> {
        vec![1.0 / n as f32; n]
    }

    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-5, "{} != {}", a, b);
    }

    // Reference values are from OpenSpiel's python/algorithms/exploitability_test.py

    #[test]
    fn kuhn_uniform() {
        let result = exploitability(&KuhnPoker::new(), &mut uniform);
        assert_close(result.nash_conv(), 0.9166666666666666);
    }

    #[test]
    fn leduc_uniform() {
        let result = exploitability(&Leduc::new(), &mut uniform);
        assert_close(result.nash_conv(), 4.7472222222222);
    }

    /// OpenSpiel publishes no value for this one. It is from experiments/review_liars_dice.py,
    /// a separate evaluator written from OpenSpiel's rules, which has OpenSpiel's number of
    /// histories and its game value. Here both dice are rolled at once, which saves the six
    /// histories after the first roll.
    #[test]
    fn liars_dice_uniform() {
        let mut evaluator = ExactEvaluator::new(&crate::game::LiarsDice::new());
        assert_eq!(evaluator.nodes(), 294_883 - 6);
        let result = evaluator.exploitability(&mut uniform);
        assert_close(result.best_response_values.0, 0.795491622575);
        assert_close(result.best_response_values.1, 0.765997023810);
    }

    #[test]
    fn kuhn_nash_equilibrium() {
        // The alpha = 0 member of Kuhn's equilibrium family: (card, history) -> P(bet)
        let mut table = HashMap::new();
        let p_bet = [
            (0, vec![], 0.0), (1, vec![], 0.0), (2, vec![], 0.0),
            (0, vec![Pass, Bet], 0.0), (1, vec![Pass, Bet], 1.0 / 3.0), (2, vec![Pass, Bet], 1.0),
            (0, vec![Pass], 1.0 / 3.0), (1, vec![Pass], 0.0), (2, vec![Pass], 1.0),
            (0, vec![Bet], 0.0), (1, vec![Bet], 1.0 / 3.0), (2, vec![Bet], 1.0),
        ];
        for (card, history, p) in p_bet.iter() {
            let card: u8 = *card;
            table.insert(Infoset::new((card, history)).hash, *p as f32);
        }
        let mut strategy = |_: Player, infoset: &Infoset, _: usize| {
            let p = table[&infoset.hash];
            vec![1.0 - p, p]
        };
        let result = exploitability(&KuhnPoker::new(), &mut strategy);
        assert_close(result.nash_conv(), 0.0);
        assert_close(result.profile_value, -1.0 / 18.0);
    }

    #[test]
    fn rock_paper_scissors() {
        let game = MatrixGame::new_rock_paper_scissors();
        assert_close(exploitability(&game, &mut uniform).nash_conv(), 0.0);
        // always rock loses 1 to always paper, for each player
        let mut rock = |_: Player, _: &Infoset, _: usize| vec![1.0, 0.0, 0.0];
        assert_close(exploitability(&game, &mut rock).nash_conv(), 2.0);
    }

    /// The previous implementation (simple, but exponential in the best responder's depth),
    /// to check the flat-tree one against
    mod reference {
        use std::collections::HashMap;
        use crate::game::{Game, Player};
        use super::super::Strategy;

    /// Looks each infoset's strategy up once
    pub struct StrategyCache<'s, 'a> {
        strategy: &'s mut Strategy<'a>,
        cache: HashMap<(bool, u64), Vec<f64>>,
    }

    impl<'s, 'a> StrategyCache<'s, 'a> {
        pub fn new(strategy: &'s mut Strategy<'a>) -> Self {
            StrategyCache { strategy, cache: HashMap::new() }
        }

        fn get<G: Game>(&mut self, game: &G, player: Player, num_actions: usize) -> Vec<f64> {
            let infoset = game.get_infoset(player);
            let strategy = &mut self.strategy;
            self.cache.entry((player == Player::P1, infoset.hash))
                .or_insert_with(|| {
                    let probs = strategy(player, &infoset, num_actions);
                    assert_eq!(probs.len(), num_actions, "Strategy has the wrong number of actions");
                    probs.into_iter().map(|p| p as f64).collect()
                })
                .clone()
        }
    }

    pub fn profile_value<G: Game + Clone>(game: &G, cache: &mut StrategyCache) -> f64 {
        if let Some(outcomes) = game.chance_outcomes() {
            return outcomes.iter().map(|(g, p)| p * profile_value(g, cache)).sum();
        }
        if let Some(reward) = game.get_reward() {
            return reward as f64;
        }
        let (player, actions) = game.get_turn();
        let probs = cache.get(game, player, actions.len());
        let mut value = 0.0;
        for (action, p) in actions.iter().zip(probs) {
            if p > 0.0 {
                let mut child = game.clone();
                child.take_turn(player, action);
                value += p * profile_value(&child, cache);
            }
        }
        value
    }

    /// For every infoset reached: (player is P1, hash) -> the opponent's and chance's reach,
    /// and each action's counterfactual value for the player under the profile
    pub fn policy_action_values<G: Game + Clone>(game: &G, cache: &mut StrategyCache, reach: [f64; 2], out: &mut HashMap<(bool, u64), (f64, Vec<f64>)>) {
        if let Some(outcomes) = game.chance_outcomes() {
            for (g, p) in outcomes.iter() {
                policy_action_values(g, cache, [reach[0] * p, reach[1] * p], out);
            }
            return;
        }
        if game.get_reward().is_some() {
            return;
        }
        let (player, actions) = game.get_turn();
        let side = (player == Player::P2) as usize;
        let sign = if player == Player::P1 { 1.0 } else { -1.0 };
        let probs = cache.get(game, player, actions.len());
        let hash = game.get_infoset(player).hash;
        for (i, (action, p)) in actions.iter().zip(probs).enumerate() {
            let mut child = game.clone();
            child.take_turn(player, action);
            let v = sign * profile_value(&child, cache);
            let entry = out.entry((player == Player::P1, hash)).or_insert_with(|| (0.0, vec![0.0; actions.len()]));
            if i == 0 {
                entry.0 += reach[side];
            }
            entry.1[i] += reach[side] * v;
            let mut r = reach;
            r[1 - side] *= p;
            policy_action_values(&child, cache, r, out);
        }
    }

    pub struct BestResponse<'c, 's, 'a, G> {
        br_player: Player,
        cache: &'c mut StrategyCache<'s, 'a>,
        /// For each of the best responder's infosets, its histories and how likely chance and
        /// the opponent are to reach them
        histories: HashMap<u64, Vec<(G, f64)>>,
        best_actions: HashMap<u64, usize>,
    }

    impl<'c, 's, 'a, G: Game + Clone> BestResponse<'c, 's, 'a, G> {
        pub fn new(br_player: Player, cache: &'c mut StrategyCache<'s, 'a>) -> Self {
            BestResponse { br_player, cache, histories: HashMap::new(), best_actions: HashMap::new() }
        }

        pub fn value_from(mut self, root: &G) -> f64 {
            self.collect(root, 1.0);
            self.value(root)
        }

        /// Records every history of the best responder's infosets, with its opponent and chance reach
        fn collect(&mut self, game: &G, reach: f64) {
            if let Some(outcomes) = game.chance_outcomes() {
                for (g, p) in outcomes.iter() {
                    self.collect(g, reach * p);
                }
                return;
            }
            if game.get_reward().is_some() {
                return;
            }
            let (player, actions) = game.get_turn();
            let probs = if player == self.br_player {
                let infoset = game.get_infoset(player);
                self.histories.entry(infoset.hash).or_default().push((game.clone(), reach));
                vec![1.0; actions.len()]
            } else {
                self.cache.get(game, player, actions.len())
            };
            for (action, p) in actions.iter().zip(probs) {
                if p > 0.0 {
                    let mut child = game.clone();
                    child.take_turn(player, action);
                    self.collect(&child, reach * p);
                }
            }
        }

        /// Value of the state for the best responder, playing its best response
        fn value(&mut self, game: &G) -> f64 {
            if let Some(outcomes) = game.chance_outcomes() {
                return outcomes.iter().map(|(g, p)| p * self.value(g)).sum();
            }
            if let Some(reward) = game.get_reward() {
                let reward = reward as f64;
                return if self.br_player == Player::P1 { reward } else { -reward };
            }
            let (player, actions) = game.get_turn();
            if player == self.br_player {
                let best = self.best_action(game.get_infoset(player).hash);
                let mut child = game.clone();
                child.take_turn(player, &actions[best]);
                self.value(&child)
            } else {
                let probs = self.cache.get(game, player, actions.len());
                let mut value = 0.0;
                for (action, p) in actions.iter().zip(probs) {
                    if p > 0.0 {
                        let mut child = game.clone();
                        child.take_turn(player, action);
                        value += p * self.value(&child);
                    }
                }
                value
            }
        }

        /// The action that does best summed over every history in the infoset
        ///
        /// Deeper infosets get decided first through the recursion, which is fine with perfect recall.
        fn best_action(&mut self, infoset_hash: u64) -> usize {
            if let Some(&best) = self.best_actions.get(&infoset_hash) {
                return best;
            }
            let histories = self.histories.get(&infoset_hash)
                .expect("Reached a best-response infoset that wasn't collected")
                .clone();
            let (_, actions) = histories[0].0.get_turn();
            let mut totals = vec![0.0; actions.len()];
            for (game, reach) in histories.iter() {
                let (_, game_actions) = game.get_turn();
                assert_eq!(game_actions.len(), actions.len(), "Histories in an infoset have different actions");
                for (i, action) in game_actions.iter().enumerate() {
                    let mut child = game.clone();
                    child.take_turn(self.br_player, action);
                    totals[i] += reach * self.value(&child);
                }
            }
            let mut best = 0;
            for i in 1..totals.len() {
                if totals[i] > totals[best] {
                    best = i;
                }
            }
            self.best_actions.insert(infoset_hash, best);
            best
        }
    }

    }

    /// Chance with these probabilities, then P1 picks twice; it may forget the first pick
    #[derive(Clone)]
    struct Toy {
        chance: Vec<f64>,
        forgets: bool,
        rolled: bool,
        picks: Vec<u8>,
    }

    impl std::fmt::Display for Toy {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{:?}", self.picks)
        }
    }

    impl Game for Toy {
        type Action = u8;

        fn get_turn(&self) -> (Player, Vec<u8>) {
            (Player::P1, vec![0, 1])
        }

        fn take_turn(&mut self, _: Player, action: &u8) {
            self.picks.push(*action);
        }

        fn get_reward(&self) -> Option<f32> {
            (self.picks.len() == 2).then(|| self.picks[0] as f32 - self.picks[1] as f32)
        }

        fn get_infoset(&self, _: Player) -> Infoset {
            Infoset::new((self.picks.len(), if self.forgets { None } else { self.picks.first() }))
        }

        fn chance_outcomes(&self) -> Option<Vec<(Toy, f64)>> {
            (!self.rolled).then(|| self.chance.iter().map(|&p| (Toy { rolled: true, ..self.clone() }, p)).collect())
        }
    }

    /// The message evaluating `Toy` panics with, if it does
    fn refusal(chance: Vec<f64>, forgets: bool, threads: usize) -> Option<String> {
        let toy = Toy { chance, forgets, rolled: false, picks: vec![] };
        std::panic::catch_unwind(|| ExactEvaluator::with_threads(&toy, threads).exploitability(&mut uniform))
            .err().map(|e| e.downcast_ref::<String>().expect("a message").clone())
    }

    #[test]
    fn refuses_chance_that_is_none() {
        assert_eq!(refusal(vec![0.5, 0.5], false, 1), None);
        for (chance, says) in [(vec![0.5, 0.49], "the probabilities sum to 0.99"), (vec![1.5, -0.5], "probability 1 is -0.5"),
            (vec![f64::NAN, 1.0], "probability 0 is NaN"), (vec![], "the probabilities sum to 0")] {
            assert_eq!(refusal(chance, false, 1).unwrap(), format!("Not a chance node at node 0: {}", says));
        }
    }

    /// Forty outcomes are enough for two threads to walk the subtrees and graft them
    #[test]
    fn refuses_imperfect_recall() {
        let chance = vec![1.0 / 40.0; 40];
        for threads in [1, 2] {
            assert_eq!(refusal(chance.clone(), false, threads), None);
            let message = refusal(chance.clone(), true, threads).unwrap();
            let infoset = format!("P1's infoset {:#018x} is reached by node ", Infoset::new((1usize, None::<&u8>)).hash);
            assert!(message.starts_with("The game doesn't have perfect recall") && message.contains(&infoset), "{}", message);
        }
    }

    #[test]
    fn refuses_what_is_no_strategy() {
        for (row, says) in [([f32::NAN, 1.0], "probability 0 is NaN"), ([1.5, -0.5], "probability 1 is -0.5"), ([0.5, 0.4], "the probabilities sum to 0.9")] {
            let infoset = Infoset::new((2u8, vec![Pass, Bet])).hash;
            let mut strategy = |_: Player, at: &Infoset, _: usize| if at.hash == infoset { row.to_vec() } else { vec![0.5; 2] };
            let e = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exploitability(&KuhnPoker::new(), &mut strategy))).err().expect("refused");
            let message = e.downcast_ref::<String>().expect("a message");
            assert!(message.starts_with(&format!("Not a strategy at P1's infoset {:#018x}: {}", infoset, says)), "{}", message);
        }
    }

    /// Some fixed, uneven strategy
    fn lopsided(player: Player, infoset: &Infoset, n: usize) -> Vec<f32> {
        let mut x = infoset.hash ^ if player == Player::P1 { 0 } else { 0x9e37_79b9_7f4a_7c15 };
        let mut probs: Vec<f32> = (0..n).map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) % 7) as f32
        }).collect();
        if probs.iter().sum::<f32>() == 0.0 {
            probs[0] = 1.0;
        }
        let sum: f32 = probs.iter().sum();
        probs.iter().map(|p| p / sum).collect()
    }

    fn check_against_reference<G: Game + Clone + Send>(game: &G) {
        let new = exploitability(game, &mut lopsided);
        // the tree walked on one thread is the same
        let serial = ExactEvaluator::with_threads(game, 1).exploitability(&mut lopsided);
        assert_close(serial.best_response_values.0, new.best_response_values.0);
        assert_close(serial.best_response_values.1, new.best_response_values.1);
        let mut strategy = lopsided;
        let mut cache = reference::StrategyCache::new(&mut strategy);
        let p1 = reference::BestResponse::new(Player::P1, &mut cache).value_from(game);
        let p2 = reference::BestResponse::new(Player::P2, &mut cache).value_from(game);
        let profile = reference::profile_value(game, &mut cache);
        assert_close(new.best_response_values.0, p1);
        assert_close(new.best_response_values.1, p2);
        assert_close(new.profile_value, profile);
    }

    #[test]
    fn matches_reference_implementation() {
        check_against_reference(&KuhnPoker::new());
        check_against_reference(&Leduc::new());
        check_against_reference(&crate::game::OneCardPoker::new());
        check_against_reference(&MatrixGame::new_rock_paper_scissors());
    }

    fn check_details<G: Game + Clone + Send>(game: &G) {
        let mut evaluator = ExactEvaluator::new(game);
        let plain = evaluator.exploitability(&mut lopsided);
        let (e, details) = evaluator.exploitability_details(&mut lopsided);
        assert_eq!((e.best_response_values, e.profile_value), (plain.best_response_values, plain.profile_value));
        let mut gains = [0.0; 2];
        for d in &details {
            gains[(d.player == Player::P2) as usize] += d.own_reach * d.regret;
            assert!(d.regret >= -1e-6, "regret {}", d.regret); // f32 probabilities sum to 1 only roughly
            assert_eq!(d.best_action.is_some(), d.opp_reach > 0.0);
            if let Some(best) = d.best_action {
                assert!(d.action_values.iter().all(|&v| v <= d.action_values[best]));
            }
            if d.best_response_reaches {
                assert!(d.opp_reach > 0.0);
            }
        }
        assert!(details.iter().any(|d| d.best_response_reaches));
        // On-policy action values: as the reference finds them, and at most the best
        // response's.
        let mut strategy = lopsided;
        let mut cache = reference::StrategyCache::new(&mut strategy);
        let mut want = HashMap::new();
        reference::policy_action_values(game, &mut cache, [1.0, 1.0], &mut want);
        let mut checked = 0;
        for d in &details {
            assert_eq!(d.policy_action_values.is_empty(), d.opp_reach == 0.0);
            if d.opp_reach == 0.0 {
                continue;
            }
            let (opp, totals) = &want[&(d.player == Player::P1, d.infoset)];
            assert_close(*opp, d.opp_reach);
            assert_eq!(totals.len(), d.policy_action_values.len());
            for ((t, q), a) in totals.iter().zip(&d.policy_action_values).zip(&d.action_values) {
                assert_close(t / opp, *q);
                assert!(*q <= a + 1e-9, "{} > {}", q, a);
            }
            checked += 1;
        }
        assert!(checked > 0);
        assert_close(gains[0], e.best_response_values.0 - e.profile_value);
        assert_close(gains[1], e.best_response_values.1 + e.profile_value);
        assert!(details.windows(2).all(|w| (w[0].player == Player::P2, w[0].infoset) < (w[1].player == Player::P2, w[1].infoset)));
    }

    /// Each player's regrets, weighted by their own reach, add up to what best responding
    /// gains them
    #[test]
    fn details_add_up_to_the_best_response_gains() {
        check_details(&KuhnPoker::new());
        check_details(&Leduc::new());
        check_details(&crate::game::OneCardPoker::new());
        check_details(&MatrixGame::new_rock_paper_scissors());
        assert_eq!(ExactEvaluator::new(&KuhnPoker::new()).exploitability_details(&mut uniform).1.len(), 12);
    }

    #[test]
    fn lists_kuhn_infosets() {
        assert_eq!(list_infosets(&KuhnPoker::new()).len(), 12);
        assert_eq!(list_infosets(&Leduc::new()).len(), 288);
        assert_eq!(list_infosets(&crate::game::OneCardPoker::new()).len(), 104);
        assert_eq!(list_infosets(&crate::game::LiarsDice::new()).len(), 24_576);
    }
}
