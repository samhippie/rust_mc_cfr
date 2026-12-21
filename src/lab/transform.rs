//! Changes to any game's tree, each with a parameter, so they compose and apply to every
//! game the lab can build
//!
//! A game name can carry transforms after it, each after a `+`: `leduc+noise:0.1+draw:0.5`
//! applies `noise:0.1` and then `draw:0.5`. Every transform keeps perfect recall.
//!
//! | Transform | Effect |
//! |---|---|
//! | `scale:K` | Multiplies every payoff by K |
//! | `clip:A` | Clips payoffs to [-A, A] |
//! | `noise:S[:SEED]` | Adds normal noise of deviation S to each terminal's payoff |
//! | `draw:D` | Payoffs within D of 0 become 0 |
//! | `depth:K` | Ends the game K edges from the root; a cut node pays its value under uniform play |
//! | `skew:S[:SEED]` | Reweights chance: outcome i's probability times exp(S g_i), g_i normal |
//! | `reveal:P` | With probability P (drawn first, seen by both) the game is played with perfect information |
//! | `mistake:M[:Q[:SEED]]` | At a share Q (default 1) of infosets, adds an action that ends the game with the actor losing M |
//! | `dup:K[:Q[:SEED]]` | At a share Q of infosets, adds K copies of the first action |
//! | `drop[:Q[:SEED]]` | At a share Q of infosets with two or more actions, removes the last one |
//! | `mix:P:SCALE:GAME` | A first chance node plays this game with probability P, else GAME (no transforms) with payoffs times SCALE |
//! | `refine:PLAYER:WHEN[:WHAT]` | Player PLAYER (1 or 2) also sees the hidden state WHAT at its decisions WHEN and after |
//! | `blind:K` | A first chance node with K equally likely outcomes that no one sees: the same game |
//!
//! ## `blind`
//!
//! `blind:K` puts a chance node with K equally likely outcomes above the root, each leading
//! to the same copy of the game, with every infoset shared between the copies: no one sees
//! the outcome, so it is the same game (full passes differ only in rounding). Followed by
//! `refine:PLAYER:WHEN:c1`, it is a payoff-irrelevant split: PLAYER's infosets at WHEN and
//! after are split K ways by an outcome that changes nothing, as a control for refinements
//! that split infosets by information that matters. A second `blind` goes above the first,
//! which becomes chance node 2 (`c2`).
//!
//! ## `refine`
//!
//! `refine:PLAYER:WHEN[:WHAT]` splits PLAYER's infosets by hidden state and changes nothing
//! else: the tree, its node order, the actions, chance and payoffs stay as they are, and
//! the other player's infosets are the same sets of histories (renumbered), so a strategy
//! of the other player carries over unchanged. Node k of the refined tree is node k of the
//! original, so an infoset of the refined tree maps to the original's through any history.
//!
//! WHEN picks PLAYER's decisions where the state is shown. Depth counts PLAYER's own
//! decisions, not tree depth, so every history of an infoset is at the same depth. A
//! decision with one action (a forced move, such as Goofspiel's last round) doesn't count, and
//! is shown only below a shown decision (as recall needs), so forced moves alone change nothing.
//! - `D` (a whole number): at PLAYER's decisions after it has made D decisions already,
//!   i.e. from its (D+1)th decision on; `0` shows the state from its first decision (the
//!   root, in effect), and a D past PLAYER's longest path changes nothing.
//! - `eH`: at the infosets from which PLAYER makes at most H decisions, this one included,
//!   on any path (`e1`: only its last decisions).
//!
//! Either way a shown infoset's later infosets are shown too, so recall stays perfect.
//!
//! WHAT is what is shown, from the root up to the decision, at a shown decision:
//! - `all` (the default): every chance outcome and every action of the other player. A
//!   shown infoset is one history (perfect information for PLAYER from there on), which
//!   also removes simultaneity: a second mover sees the first mover's action.
//! - `chance`: the outcome of every chance node, but not the other player's actions. In
//!   games where chance happens at fixed places it shows the other player's cards or dice
//!   and any unseen chance; hidden actions stay hidden.
//! - `past`: every chance outcome, and the other player's actions taken before PLAYER's
//!   previous decision; the other player's moves since PLAYER last moved stay hidden.
//!   In a sequentialised simultaneous-move game this shows the private state (earlier
//!   rounds' moves) but not the current round's move. With P1 moving first in each round,
//!   at round t P2 sees P1's moves of rounds 1..t-1 but P1 sees P2's of rounds 1..t-2.
//! - `cJ` or `cJ.K..`: only the outcomes of the Jth (Kth, ...) chance node on the path,
//!   counted from 1 at the root. The lab's poker and dice games deal both players' private
//!   cards or dice at one chance node, so there a single card or die can't be singled out:
//!   `c1` shows the whole deal (the other player's card, with the suits).
//!
//! Chance outcomes are shown as their index at the node, in order along the path; where
//! the other player's hidden actions decide which chance node comes next, `chance` shows
//! the indices without saying which node they came from. An index can say more than the
//! infosets do: Leduc's public card is an index into the cards left after the deal, so
//! showing it (`c2`) tells something of the deal, and `all` there also shows suits, which
//! never matter to payoffs (more infosets, the same values).

use std::collections::HashMap;

use super::tree::{gaussian, mix, uniform, Builder, GameTree, Kind, Node};

/// The transforms `apply` knows, with a line about each
pub const TRANSFORMS: &[(&str, &str)] = &[
    ("scale:K", "Multiply payoffs by K"),
    ("clip:A", "Clip payoffs to [-A, A]"),
    ("noise:S[:SEED]", "Add normal noise of deviation S to each payoff"),
    ("draw:D", "Payoffs within D of 0 become 0"),
    ("depth:K", "End the game K edges down; cut nodes pay their uniform-play value"),
    ("skew:S[:SEED]", "Chance outcome i's probability times exp(S g_i), renormalised"),
    ("reveal:P", "With probability P the game is played with perfect information"),
    ("mistake:M[:Q[:SEED]]", "At a share Q of infosets add an action that loses M at once"),
    ("dup:K[:Q[:SEED]]", "At a share Q of infosets add K copies of the first action"),
    ("drop[:Q[:SEED]]", "At a share Q of infosets remove the last action"),
    ("mix:P:SCALE:GAME", "Play this game with probability P, else GAME scaled by SCALE"),
    ("refine:PL:WHEN[:WHAT]", "Player PL (1|2) sees hidden state WHAT (all|chance|past|cJ.K) at its decisions WHEN"),
    ("", "  and after: WHEN is D (after D own decisions; 0 = from the start) or eH (its last H)"),
    ("blind:K", "A first chance node of K equal outcomes no one sees (the same game; refine:P:W:c1 shows it)"),
];

/// What `refine` shows
#[derive(Clone, PartialEq, Debug)]
enum Shown {
    All,
    Chance,
    Past,
    /// The outcomes of these chance nodes on the path, counted from 1
    Nodes(Vec<u32>),
}

/// Where `refine` shows it
#[derive(Clone, Copy, PartialEq, Debug)]
enum When {
    /// After this many own decisions
    After(u32),
    /// At infosets with at most this many own decisions left, this one included
    End(u32),
}

fn parse_refine(spec: &str, args: &[&str]) -> Result<(u8, When, Shown), String> {
    let bad = |why: &str| format!("{}: {} (refine:PLAYER:WHEN[:WHAT])", spec, why);
    if args.len() < 2 || args.len() > 3 {
        return Err(bad("needs a player and a depth"));
    }
    let player = match args[0] {
        "1" => 0u8,
        "2" => 1,
        _ => return Err(bad("the player is 1 or 2")),
    };
    let when = match args[1].strip_prefix('e') {
        Some(h) => When::End(h.parse().ok().filter(|&h| h >= 1).ok_or_else(|| bad("eH needs a whole number H of at least 1"))?),
        None => When::After(args[1].parse().map_err(|_| bad("WHEN is a whole number D or eH"))?),
    };
    let shown = match args.get(2).copied().unwrap_or("all") {
        "all" => Shown::All,
        "chance" => Shown::Chance,
        "past" => Shown::Past,
        other => match other.strip_prefix('c') {
            Some(list) => {
                let nodes: Vec<u32> = list.split('.').map(|j| j.parse().ok().filter(|&j| j >= 1)).collect::<Option<_>>()
                    .ok_or_else(|| bad("cJ.K.. needs chance node numbers from 1"))?;
                Shown::Nodes(nodes)
            }
            None => return Err(bad("WHAT is all, chance, past or cJ.K..")),
        },
    };
    Ok((player, when, shown))
}

/// `refine`: the same tree with `player`'s infosets split by the hidden state (see the
/// module's notes)
fn refine(tree: &GameTree, player: u8, when: When, shown: &Shown, label: &str) -> GameTree {
    let n = tree.nodes.len();
    // the most own decisions on a path from each node, the node included (children first)
    let mut ahead = vec![0u32; n];
    if let When::End(_) = when {
        for i in (0..n).rev() {
            let below = tree.edges(i).map(|e| ahead[tree.children[e] as usize]).max().unwrap_or(0);
            ahead[i] = below + (tree.nodes[i].kind == Kind::Decision(player) && tree.nodes[i].num_edges > 1) as u32;
        }
    }
    // per infoset of the player's, whether it is shown
    let shown_at: Vec<bool> = match when {
        When::After(_) => vec![false; tree.infosets()],
        When::End(h) => (0..tree.infosets())
            .map(|id| tree.info_player[id] == player && tree.histories(id).iter().map(|&x| ahead[x as usize]).max().unwrap_or(0) <= h)
            .collect(),
    };
    // per node, on the path from the root: what is shown so far (a hash), the other
    // player's actions not yet shown (for `past`), own decisions made, chance nodes passed
    let mut seen = vec![0u64; n];
    let mut pending = vec![0u64; n];
    let mut own = vec![0u32; n];
    let mut chances = vec![0u32; n];
    let mut keys = vec![0u64; n];
    // whether one of the player's decisions above was shown: a forced move (one action) is
    // shown only then, as recall needs, so that forced moves alone change nothing
    let mut opened = vec![false; n];
    for i in 0..n {
        let node = &tree.nodes[i];
        let (s, q, o, c) = (seen[i], pending[i], own[i], chances[i]);
        let mut open = opened[i];
        let key = match node.kind {
            Kind::Decision(p) => {
                let old = tree.info_key[node.infoset as usize];
                let show = p == player
                    && match when {
                        When::After(d) => o >= d,
                        When::End(_) => shown_at[node.infoset as usize],
                    }
                    && (node.num_edges > 1 || open);
                open |= show;
                if show { mix(&[old, s, 0x5ef1_7e]) } else { old }
            }
            _ => 0,
        };
        keys[i] = key;
        for (k, e) in tree.edges(i).enumerate() {
            let child = tree.children[e] as usize;
            let (mut s2, mut q2, mut o2, mut c2) = (s, q, o, c);
            match node.kind {
                Kind::Chance => {
                    c2 += 1;
                    let show = match shown {
                        Shown::Nodes(list) => list.contains(&c2),
                        _ => true,
                    };
                    if show {
                        s2 = mix(&[s, 1, c2 as u64, k as u64]);
                    }
                }
                Kind::Decision(p) if p == player => {
                    // the own sequence goes in, so equal hashes mean equal own histories
                    s2 = mix(&[s, q, 3, key, k as u64]);
                    q2 = 0;
                    o2 += (node.num_edges > 1) as u32;
                }
                Kind::Decision(_) => {
                    let action = mix(&[2, key, k as u64]);
                    match shown {
                        Shown::All => s2 = mix(&[s, action]),
                        Shown::Past => q2 = mix(&[q, action]),
                        _ => {}
                    }
                }
                Kind::Terminal => unreachable!(),
            }
            seen[child] = s2;
            pending[child] = q2;
            own[child] = o2;
            chances[child] = c2;
            opened[child] = open;
        }
    }
    let mut ids: HashMap<(u8, u64), u32> = HashMap::new();
    let (mut info_player, mut info_key) = (vec![], vec![]);
    let nodes: Vec<Node> = tree.nodes.iter().enumerate().map(|(i, node)| {
        let mut node = *node;
        if let Kind::Decision(p) = node.kind {
            node.infoset = *ids.entry((p, keys[i])).or_insert_with(|| {
                info_player.push(p);
                info_key.push(keys[i]);
                info_player.len() as u32 - 1
            });
        }
        node
    }).collect();
    GameTree::from_parts(label, nodes, tree.children.clone(), tree.chance.clone(), info_player, info_key)
}

/// The most nodes a transformed tree may have
pub const LIMIT: usize = 20_000_000;

/// What a copied infoset's actions are
#[derive(Clone, Copy)]
enum Edge {
    /// The original's action
    Old(usize),
    /// A new action ending the game with this payoff to P1
    End(f64),
}

/// A copy of a tree, changed by hooks
struct Copier<'a> {
    tree: &'a GameTree,
    /// Mixed into every infoset key
    tag: u64,
    /// A terminal's new payoff, from its node and payoff
    leaf: &'a dyn Fn(usize, f64) -> f64,
    /// Cut nodes at this depth, paying these values
    cut: Option<(usize, Vec<f64>)>,
    /// A chance node's new probabilities
    probs: &'a dyn Fn(usize, &[f64]) -> Vec<f64>,
    /// An infoset's new actions
    actions: &'a dyn Fn(usize) -> Vec<Edge>,
    /// Gives every history its own infoset
    perfect: bool,
    /// Splits the actor's later infosets by which edge it took at an infoset with
    /// repeated actions, so it remembers which copy it played (the other player can't tell)
    split: bool,
}

fn same_leaf(_: usize, v: f64) -> f64 {
    v
}

fn same_probs(_: usize, p: &[f64]) -> Vec<f64> {
    p.to_vec()
}

impl<'a> Copier<'a> {
    fn plain(tree: &'a GameTree, actions: &'a dyn Fn(usize) -> Vec<Edge>) -> Copier<'a> {
        Copier { tree, tag: 0, leaf: &same_leaf, cut: None, probs: &same_probs, actions, perfect: false, split: false }
    }

    fn copy(&self, b: &mut Builder, node: usize, depth: usize) -> Result<u32, String> {
        self.copy_below(b, node, depth, [0, 0])
    }

    /// `own`: per player, a hash of the copies it took (0 for none)
    fn copy_below(&self, b: &mut Builder, node: usize, depth: usize, own: [u64; 2]) -> Result<u32, String> {
        let n = &self.tree.nodes[node];
        if let Some((limit, values)) = &self.cut
            && depth >= *limit
            && n.kind != Kind::Terminal
        {
            return b.terminal(values[node]);
        }
        let edges = self.tree.edges(node);
        match n.kind {
            Kind::Terminal => b.terminal((self.leaf)(node, n.value)),
            Kind::Chance => {
                let probs = (self.probs)(node, &self.tree.chance[edges.clone()]);
                let here = b.chance(&probs)?;
                for (k, e) in edges.enumerate() {
                    let child = self.copy_below(b, self.tree.children[e] as usize, depth + 1, own)?;
                    b.link(here, k, child);
                }
                Ok(here)
            }
            Kind::Decision(p) => {
                let infoset = n.infoset as usize;
                let actions = (self.actions)(infoset);
                let key = if self.perfect {
                    mix(&[self.tag, node as u64, 1])
                } else if own[p as usize] != 0 {
                    mix(&[self.tag, self.tree.info_key[infoset], own[p as usize]])
                } else {
                    mix(&[self.tag, self.tree.info_key[infoset]])
                };
                let repeats = self.split && actions.iter().filter(|a| matches!(a, Edge::Old(0))).count() > 1;
                let here = b.decision(p, key, actions.len())?;
                for (k, action) in actions.into_iter().enumerate() {
                    let mut below = own;
                    if repeats {
                        below[p as usize] = mix(&[own[p as usize], infoset as u64, k as u64, 0xd0b]);
                    }
                    let child = match action {
                        Edge::Old(a) => self.copy_below(b, self.tree.children[edges.start + a] as usize, depth + 1, below)?,
                        Edge::End(value) => b.terminal(value)?,
                    };
                    b.link(here, k, child);
                }
                Ok(here)
            }
        }
    }
}

/// Every node's value when both players play uniformly at random
pub fn uniform_values(tree: &GameTree) -> Vec<f64> {
    let mut values = vec![0.0; tree.nodes.len()];
    // preorder backwards: children before parents
    for i in (0..tree.nodes.len()).rev() {
        let n = &tree.nodes[i];
        let edges = tree.edges(i);
        values[i] = match n.kind {
            Kind::Terminal => n.value,
            Kind::Chance => edges.map(|e| tree.chance[e] * values[tree.children[e] as usize]).sum(),
            Kind::Decision(_) => edges.clone().map(|e| values[tree.children[e] as usize]).sum::<f64>() / edges.len() as f64,
        };
    }
    values
}

fn number(text: Option<&str>, what: &str, default: Option<f64>) -> Result<f64, String> {
    match text {
        Some(t) => t.parse().map_err(|_| format!("{}: not a number: {}", what, t)),
        None => default.ok_or(format!("{} needs a number", what)),
    }
}

/// Whether an infoset is one of the share `q` picked by `seed`
fn picked(tree: &GameTree, infoset: usize, q: f64, seed: u64) -> bool {
    q >= 1.0 || uniform(&[seed, tree.info_key[infoset], 0x51c4]) < q
}

/// Applies one transform, given as `name[:args]`; `base` builds an untransformed game by name (for `mix`)
pub fn apply(tree: &GameTree, spec: &str, base: &dyn Fn(&str) -> Result<GameTree, String>) -> Result<GameTree, String> {
    let (name, rest) = spec.split_once(':').unwrap_or((spec, ""));
    let args: Vec<&str> = if rest.is_empty() { vec![] } else { rest.split(':').collect() };
    let arg = |i: usize, default: Option<f64>| number(args.get(i).copied(), spec, default);
    let seed = |i: usize| -> Result<u64, String> { Ok(arg(i, Some(1.0))? as u64) };
    let label = format!("{}+{}", tree.name, spec);
    let old = |infoset: usize| (0..tree.actions(infoset).len()).map(Edge::Old).collect::<Vec<_>>();
    let mut b = Builder::new(LIMIT);
    let finish = |copier: &Copier, mut b: Builder| -> Result<GameTree, String> {
        copier.copy(&mut b, 0, 0)?;
        Ok(b.finish(&label))
    };
    match name {
        "scale" | "clip" | "noise" | "draw" => {
            let x = arg(0, None)?;
            let s = seed(1)?;
            let leaf: Box<dyn Fn(usize, f64) -> f64> = match name {
                "scale" => Box::new(move |_, v| v * x),
                "clip" => Box::new(move |_, v| v.clamp(-x, x)),
                "noise" => Box::new(move |node, v| v + x * gaussian(&[s, node as u64])),
                _ => Box::new(move |_, v| if v.abs() <= x { 0.0 } else { v }),
            };
            finish(&Copier { leaf: &*leaf, ..Copier::plain(tree, &old) }, b)
        }
        "depth" => {
            let depth = arg(0, None)? as usize;
            finish(&Copier { cut: Some((depth, uniform_values(tree))), ..Copier::plain(tree, &old) }, b)
        }
        "skew" => {
            let (strength, s) = (arg(0, None)?, seed(1)?);
            let probs = move |_: usize, p: &[f64]| {
                let w: Vec<f64> = p.iter().enumerate().map(|(i, &p)| p * (strength * gaussian(&[s, i as u64, p.to_bits()])).exp()).collect();
                let total: f64 = w.iter().sum();
                w.iter().map(|w| w / total).collect::<Vec<f64>>()
            };
            finish(&Copier { probs: &probs, ..Copier::plain(tree, &old) }, b)
        }
        "reveal" => {
            let p = arg(0, None)?;
            if !(0.0..=1.0).contains(&p) {
                return Err(format!("{}: the probability must be in [0, 1]", spec));
            }
            let hidden = Copier { tag: 1, ..Copier::plain(tree, &old) };
            let open = Copier { tag: 2, perfect: true, ..Copier::plain(tree, &old) };
            let root = b.chance(&[1.0 - p, p])?;
            let first = hidden.copy(&mut b, 0, 0)?;
            b.link(root, 0, first);
            let second = open.copy(&mut b, 0, 0)?;
            b.link(root, 1, second);
            Ok(b.finish(&label))
        }
        "mistake" | "dup" | "drop" => {
            let (x, q, s) = if name == "drop" { (0.0, arg(0, Some(1.0))?, seed(1)?) } else { (arg(0, None)?, arg(1, Some(1.0))?, seed(2)?) };
            let actions = move |infoset: usize| {
                let mut list = old(infoset);
                if picked(tree, infoset, q, s) {
                    match name {
                        // the actor loses x
                        "mistake" => list.push(Edge::End(if tree.info_player[infoset] == 0 { -x } else { x })),
                        "dup" => list.extend(std::iter::repeat_n(Edge::Old(0), x as usize)),
                        _ => {
                            if list.len() > 1 {
                                list.pop();
                            }
                        }
                    }
                }
                list
            };
            finish(&Copier { split: name == "dup", ..Copier::plain(tree, &actions) }, b)
        }
        "mix" => {
            let (p, scale) = (arg(0, None)?, arg(1, None)?);
            let other_name = rest.splitn(3, ':').nth(2).ok_or(format!("{}: mix needs a game", spec))?;
            let other = base(other_name)?;
            let other_old = |infoset: usize| (0..other.actions(infoset).len()).map(Edge::Old).collect::<Vec<_>>();
            let scaled = move |_: usize, v: f64| v * scale;
            let first = Copier { tag: 1, ..Copier::plain(tree, &old) };
            let second = Copier { tag: 2, leaf: &scaled, ..Copier::plain(&other, &other_old) };
            let root = b.chance(&[p, 1.0 - p])?;
            let a = first.copy(&mut b, 0, 0)?;
            b.link(root, 0, a);
            let c = second.copy(&mut b, 0, 0)?;
            b.link(root, 1, c);
            Ok(b.finish(&label))
        }
        "refine" => {
            let (player, when, shown) = parse_refine(spec, &args)?;
            Ok(refine(tree, player, when, &shown, &label))
        }
        "blind" => {
            let k = arg(0, None)?;
            if !(1.0..=64.0).contains(&k) || k.fract() != 0.0 {
                return Err(format!("{}: K is a whole number from 1 to 64", spec));
            }
            let k = k as usize;
            // one copier, so every copy's infosets get the same keys: the copies share them
            let copier = Copier::plain(tree, &old);
            let root = b.chance(&vec![1.0 / k as f64; k])?;
            for i in 0..k {
                let child = copier.copy(&mut b, 0, 0)?;
                b.link(root, i, child);
            }
            Ok(b.finish(&label))
        }
        _ => Err(format!("Unknown transform: {}", spec)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::games::build;
    use crate::lab::tree::Evaluator;

    fn value(tree: &GameTree, sigma: &[f64]) -> f64 {
        Evaluator::new(tree).profile_value(sigma)
    }

    fn nash_conv(tree: &GameTree) -> f64 {
        Evaluator::new(tree).exploitability(&tree.uniform()).nash_conv()
    }

    #[test]
    fn payoff_transforms_do_what_they_say() {
        let leduc = build("leduc", 1).unwrap();
        let u = value(&leduc, &leduc.uniform());
        let scaled = build("leduc+scale:3", 1).unwrap();
        assert!((value(&scaled, &scaled.uniform()) - 3.0 * u).abs() < 1e-9);
        assert!((nash_conv(&scaled) - 3.0 * nash_conv(&leduc)).abs() < 1e-9);
        let clipped = build("leduc+clip:2", 1).unwrap();
        assert_eq!(clipped.payoff_range(), (-2.0, 2.0));
        let drawn = build("leduc+draw:1", 1).unwrap();
        assert!(drawn.nodes.iter().all(|n| n.kind != Kind::Terminal || n.value == 0.0 || n.value.abs() > 1.0));
        // noise is fixed by its seed and differs between seeds
        let (a, b, c) = (build("kuhn+noise:0.1:5", 1).unwrap(), build("kuhn+noise:0.1:5", 1).unwrap(), build("kuhn+noise:0.1:6", 1).unwrap());
        let values = |t: &GameTree| t.nodes.iter().map(|n| n.value).collect::<Vec<_>>();
        assert_eq!(values(&a), values(&b));
        assert_ne!(values(&a), values(&c));
        // the same shape as the original
        assert_eq!((a.nodes.len(), a.infosets()), (build("kuhn", 1).unwrap().nodes.len(), 12));
    }

    #[test]
    fn structural_transforms_keep_the_game_sound() {
        let leduc = build("leduc", 1).unwrap();
        // the depth cut keeps the uniform value
        let cut = build("leduc+depth:4", 1).unwrap();
        assert!(cut.depth() <= 4 && cut.nodes.len() < leduc.nodes.len());
        assert!((value(&cut, &cut.uniform()) - value(&leduc, &leduc.uniform())).abs() < 1e-9);
        // a mistake action is never played by a best response and adds one action per infoset
        let mistakes = build("leduc+mistake:10", 1).unwrap();
        assert_eq!(mistakes.num_actions(), leduc.num_actions() + leduc.infosets());
        assert_eq!(mistakes.infosets(), leduc.infosets());
        // duplicating actions keeps the equilibrium value but changes uniform play
        let dup = build("kuhn+dup:2", 1).unwrap();
        // P1's check now comes in three copies, and P1 (not P2) remembers which it took:
        // 3 + 6 + 3 x 3 infosets, each with 4 actions
        assert_eq!(dup.num_actions(), (3 + 6 + 9) * 4);
        let dropped = build("leduc+drop:0.5:3", 1).unwrap();
        assert!(dropped.nodes.len() < leduc.nodes.len());
        // skewed chance still sums to one (checked when built) and moves the uniform value
        let skew = build("leduc+skew:1:2", 1).unwrap();
        assert_eq!(skew.nodes.len(), leduc.nodes.len());
        assert!((value(&skew, &skew.uniform()) - value(&leduc, &leduc.uniform())).abs() > 1e-6);
        // reveal: probability 0 is the game, probability 1 has one infoset per decision
        let none = build("kuhn+reveal:0", 1).unwrap();
        assert!((nash_conv(&none) - nash_conv(&build("kuhn", 1).unwrap())).abs() < 1e-12);
        let all = build("kuhn+reveal:1", 1).unwrap();
        let decisions = |t: &GameTree| t.nodes.iter().filter(|n| matches!(n.kind, Kind::Decision(_))).count();
        assert_eq!(all.infosets(), 12 + decisions(&build("kuhn", 1).unwrap()));
        // mix: the value is the mixture of the values
        let mixed = build("kuhn+mix:0.25:10:leduc", 1).unwrap();
        let kuhn = build("kuhn", 1).unwrap();
        let expected = 0.25 * value(&kuhn, &kuhn.uniform()) + 0.75 * 10.0 * value(&leduc, &leduc.uniform());
        assert!((value(&mixed, &mixed.uniform()) - expected).abs() < 1e-9);
        assert_eq!(mixed.infosets(), 12 + 288);
        // transforms compose
        let both = build("leduc+mistake:5:0.5+noise:0.01:2+depth:6", 1).unwrap();
        assert!(both.depth() <= 6);
    }

    /// Each node's infoset, for comparing partitions of the same tree
    fn partition(tree: &GameTree, player: u8) -> Vec<Option<u32>> {
        tree.nodes.iter().map(|n| match n.kind {
            Kind::Decision(p) if p == player => Some(n.infoset),
            _ => None,
        }).collect()
    }

    /// Whether `fine`'s partition (of the same nodes) splits `coarse`'s, and whether they're equal
    fn refines(fine: &[Option<u32>], coarse: &[Option<u32>]) -> (bool, bool) {
        let mut up: HashMap<u32, u32> = HashMap::new();
        let mut down: HashMap<u32, u32> = HashMap::new();
        let (mut splits, mut same) = (true, true);
        for (f, c) in fine.iter().zip(coarse) {
            match (f, c) {
                (Some(f), Some(c)) => {
                    splits &= *up.entry(*f).or_insert(*c) == *c;
                    same &= *down.entry(*c).or_insert(*f) == *f;
                }
                (None, None) => {}
                _ => return (false, false),
            }
        }
        (splits, splits && same)
    }

    /// A strategy of the original tree's, carried to a refinement of it through the nodes
    fn carry(original: &GameTree, refined: &GameTree, sigma: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; refined.num_actions()];
        for id in 0..refined.infosets() {
            let old = original.nodes[refined.histories(id)[0] as usize].infoset as usize;
            out[refined.actions(id)].copy_from_slice(&sigma[original.actions(old)]);
        }
        out
    }

    /// A strategy that isn't uniform, fixed by each infoset's key
    fn lopsided(tree: &GameTree) -> Vec<f64> {
        let mut sigma = vec![0.0; tree.num_actions()];
        for id in 0..tree.infosets() {
            let range = tree.actions(id);
            let w: Vec<f64> = (0..range.len()).map(|k| 1.0 + (mix(&[tree.info_key[id], k as u64]) % 7) as f64).collect();
            let total: f64 = w.iter().sum();
            for (slot, w) in range.zip(w) {
                sigma[slot] = w / total;
            }
        }
        sigma
    }

    #[test]
    fn refine_splits_only_the_players_infosets() {
        for game in ["kuhn", "leduc", "goofspiel:3:info=winners", "duel:seed=3", "liars-dice:sides=2:dice=1-2:wild=0", "kuhn+dup:2:0.5:3", "signal:seed=12"] {
            let original = build(game, 1).unwrap();
            let sigma = lopsided(&original);
            let mut ev = Evaluator::new(&original);
            let br = [ev.best_response(0, &sigma), ev.best_response(1, &sigma)];
            for player in [1u8, 2] {
                let p = player - 1;
                let mut last = f64::INFINITY;
                for when in ["0", "1", "2", "3", "e1", "e2", "99"] {
                    for what in ["all", "chance", "past", "c1", "c2.3"] {
                        let name = format!("{}+refine:{}:{}:{}", game, player, when, what);
                        // the tree checks perfect recall when it is made
                        let refined = build(&name, 1).unwrap();
                        assert_eq!(refined.nodes.len(), original.nodes.len(), "{}", name);
                        // the other player's infosets are the same sets of histories
                        assert_eq!(refines(&partition(&refined, 1 - p), &partition(&original, 1 - p)), (true, true), "{}", name);
                        // the player's are split
                        let (splits, same) = refines(&partition(&refined, p), &partition(&original, p));
                        assert!(splits, "{}", name);
                        if when == "99" {
                            assert!(same, "{}", name);
                        }
                        // the best responses: the player's can only gain, the other's is the same
                        let carried = carry(&original, &refined, &sigma);
                        let mut ev = Evaluator::new(&refined);
                        let mine = ev.best_response(p, &carried);
                        let theirs = ev.best_response(1 - p, &carried);
                        assert!(mine >= br[p as usize] - 1e-9, "{}", name);
                        assert!((theirs - br[1 - p as usize]).abs() < 1e-9, "{}", name);
                        assert!((ev.profile_value(&carried) - Evaluator::new(&original).profile_value(&sigma)).abs() < 1e-9);
                        if when == "99" {
                            assert!((mine - br[p as usize]).abs() < 1e-9, "{}", name);
                        }
                        // showing everything later is worth no more than showing it earlier
                        if what == "all" && !when.starts_with('e') {
                            assert!(mine <= last + 1e-9, "{}", name);
                            last = mine;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn refine_for_both_players_at_the_root_matches_reveal() {
        // in Kuhn and Leduc only chance is hidden (bets are public): perfect information
        for game in ["kuhn", "leduc"] {
            let decisions = |t: &GameTree| t.nodes.iter().filter(|n| matches!(n.kind, Kind::Decision(_))).count();
            let original = build(game, 1).unwrap();
            let open = build(&format!("{}+reveal:1", game), 1).unwrap();
            for what in ["all", "chance", "past"] {
                let both = build(&format!("{}+refine:1:0:{}+refine:2:0:{}", game, what, what), 1).unwrap();
                assert_eq!(both.infosets(), decisions(&original));
                // the open half of reveal:1 is the same perfect-information game
                for p in [0, 1] {
                    let a = Evaluator::new(&both).best_response(p, &both.uniform());
                    let b = Evaluator::new(&open).best_response(p, &open.uniform());
                    assert!((a - b).abs() < 1e-9, "{} {}: {} {}", game, what, a, b);
                }
            }
        }
        // Leduc's deal is chance node 1: showing it alone shows the other player's card (and
        // both suits); all also shows the public card's suit, which its index gives away
        let deal = build("leduc+refine:1:0:c1", 1).unwrap();
        let all = build("leduc+refine:1:0", 1).unwrap();
        assert!(refines(&partition(&all, 0), &partition(&deal, 0)).0);
        assert_eq!(refines(&partition(&deal, 0), &partition(&build("leduc", 1).unwrap(), 0)), (true, false));
    }

    #[test]
    fn refine_modes_differ_where_actions_are_hidden() {
        // Goofspiel with fixed prizes has no chance; P2 moves second each round
        let game = "goofspiel:4:info=winners";
        let original = build(game, 1).unwrap();
        let count = |what: &str, p: u8| {
            let t = build(&format!("{}+refine:{}:0:{}", game, p, what), 1).unwrap();
            t.info_player.iter().filter(|&&q| q == p - 1).count()
        };
        let base = |p: u8| original.info_player.iter().filter(|&&q| q == p - 1).count();
        for p in [1, 2] {
            assert_eq!(count("chance", p), base(p));
            assert!(count("past", p) > base(p) && count("all", p) > count("past", p), "P{}", p);
        }
        // all at the root gives P2 one infoset per decision: it sees P1's bid
        let t = build(&format!("{}+refine:2:0", game), 1).unwrap();
        let p2_decisions = t.nodes.iter().filter(|n| n.kind == Kind::Decision(1)).count();
        assert_eq!(t.info_player.iter().filter(|&&q| q == 1).count(), p2_decisions);
        // Kuhn: P1's first decisions can be followed by another, so e1 shows only the
        // second (3 infosets of 2 histories become 6); e2 shows both, as 0 does
        assert_eq!(build("kuhn+refine:1:e1", 1).unwrap().infosets(), 3 + 6 + 6);
        let (e2, zero) = (build("kuhn+refine:1:e2", 1).unwrap(), build("kuhn+refine:1:0", 1).unwrap());
        assert_eq!(refines(&partition(&e2, 0), &partition(&zero, 0)), (true, true));
        // Goofspiel's last round is forced: P1 makes 3 decisions on a path, 2 of them real,
        // so showing from its third on changes nothing, and e1 is the same as showing from its second
        let g = build("goofspiel:3:info=winners", 1).unwrap();
        let third = build("goofspiel:3:info=winners+refine:1:2", 1).unwrap();
        assert_eq!(refines(&partition(&third, 0), &partition(&g, 0)), (true, true));
        let (e1, second) = (build("goofspiel:3:info=winners+refine:1:e1", 1).unwrap(), build("goofspiel:3:info=winners+refine:1:1", 1).unwrap());
        assert_eq!(refines(&partition(&e1, 0), &partition(&second, 0)), (true, true));
        assert_eq!(refines(&partition(&second, 0), &partition(&g, 0)), (true, false));
        for bad in ["refine:3:0", "refine:1", "refine:1:x", "refine:1:e0", "refine:1:0:bogus", "refine:1:0:c0"] {
            assert!(build(&format!("kuhn+{}", bad), 1).is_err(), "{}", bad);
        }
    }

    /// `blind:K` is the same game (same infosets and actions, values and best responses
    /// against any strategy); `refine:P:W:c1` after it splits only P's infosets, K ways
    /// where shown, and leaves every best response and the value as they were
    #[test]
    fn blind_is_the_same_game_and_its_split_is_irrelevant() {
        for game in ["kuhn", "leduc", "goofspiel:3:info=winners", "duel:seed=3", "signal:seed=12"] {
            let original = build(game, 1).unwrap();
            let sigma = lopsided(&original);
            let mut ev = Evaluator::new(&original);
            let br = [ev.best_response(0, &sigma), ev.best_response(1, &sigma)];
            let v = ev.profile_value(&sigma);
            let blind = build(&format!("{}+blind:3", game), 1).unwrap();
            assert_eq!((blind.infosets(), blind.num_actions()), (original.infosets(), original.num_actions()), "{}", game);
            assert_eq!(blind.nodes.len(), 1 + 3 * original.nodes.len());
            // the same keys in the same order, so a strategy carries over slot for slot
            let mut ev = Evaluator::new(&blind);
            assert!((ev.best_response(0, &sigma) - br[0]).abs() < 1e-9 && (ev.best_response(1, &sigma) - br[1]).abs() < 1e-9, "{}", game);
            assert!((ev.profile_value(&sigma) - v).abs() < 1e-9, "{}", game);
            let count = |t: &GameTree, p: u8| t.info_player.iter().filter(|&&q| q == p).count();
            for player in [1u8, 2] {
                let p = player - 1;
                for when in ["0", "1", "e1"] {
                    let name = format!("{}+blind:3+refine:{}:{}:c1", game, player, when);
                    let split = build(&name, 1).unwrap();
                    assert_eq!(count(&split, 1 - p), count(&original, 1 - p), "{}", name);
                    if when == "0" {
                        assert_eq!(count(&split, p), 3 * count(&original, p), "{}", name);
                    } else {
                        assert!(count(&split, p) >= count(&original, p), "{}", name);
                    }
                    // the split player gains nothing from the outcome: carry sigma through the nodes
                    let carried = carry(&blind, &split, &sigma);
                    let mut ev = Evaluator::new(&split);
                    assert!((ev.best_response(p, &carried) - br[p as usize]).abs() < 1e-9, "{}", name);
                    assert!((ev.best_response(1 - p, &carried) - br[1 - p as usize]).abs() < 1e-9, "{}", name);
                    assert!((ev.profile_value(&carried) - v).abs() < 1e-9, "{}", name);
                }
            }
        }
        // two blind nodes, one shown to each player: P1's split is c2 (it was c1 before the second)
        let both = build("kuhn+blind:2+refine:1:0:c1+blind:3+refine:2:0:c1", 1).unwrap();
        let p1 = both.info_player.iter().filter(|&&q| q == 0).count();
        assert_eq!((p1, both.infosets() - p1), (2 * 6, 3 * 6));
        for bad in ["blind", "blind:0", "blind:2.5", "blind:65"] {
            assert!(build(&format!("kuhn+{}", bad), 1).is_err(), "{}", bad);
        }
    }

    #[test]
    fn a_file_takes_transforms() {
        let leduc = build("leduc", 1).unwrap();
        let path = std::env::temp_dir().join(format!("lab-refine-test-{}.bin", std::process::id()));
        leduc.save(&mut std::fs::File::create(&path).unwrap()).unwrap();
        let name = format!("file:{}+refine:2:1+scale:2", path.display());
        let from_file = build(&name, 1).unwrap();
        let direct = build("leduc+refine:2:1+scale:2", 1).unwrap();
        assert_eq!((from_file.infosets(), from_file.payoff_range()), (direct.infosets(), direct.payoff_range()));
        assert_eq!(build(&format!("file:{}", path.display()), 1).unwrap().infosets(), 288);
        std::fs::remove_file(&path).unwrap();
    }
}
