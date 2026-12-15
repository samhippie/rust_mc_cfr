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

use super::tree::{gaussian, mix, uniform, Builder, GameTree, Kind};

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
];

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
}
