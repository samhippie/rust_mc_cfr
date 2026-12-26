//! Topic 29, stage 2: what each decision of a poker or duel game looks like, for the network's features
//! (topic 72: of dice with a die each and of Goofspiel in its fixed order, too)
//!
//!     t29_views GAME
//!
//! Walks the game next to its tree (so transforms that keep the tree's shape are allowed) and
//! prints per decision node, tab-separated: node, infoset, player, the actions' names, and the
//! state's debug form without the rules. The first line is `#` and the rules. `skew` changes the
//! chances, so with it only the number of outcomes is compared.

use rust_mc_cfr::game::{Game, Player};
use rust_mc_cfr::lab::games::{self, duel, goofspiel, liars_dice, poker, Params};
use rust_mc_cfr::lab::tree::{GameTree, Kind};
use std::collections::HashMap;
use std::fmt::Debug;
use std::io::Write;

/// The tree's infoset to the game's (player and hash), and back: they have to match one to one,
/// though a transform may have changed the tree's own keys
type Seen = (HashMap<u32, (u8, u64)>, HashMap<(u8, u64), u32>);

fn main() {
    let name = std::env::args().nth(1).expect("t29_views GAME");
    let tree = games::build(&name, 1).unwrap();
    let base = name.split('+').next().unwrap();
    let (family, rest) = base.split_once(':').expect("a generated game, FAMILY:RULES");
    let first = |default: u8| rest.split(':').next().and_then(|x| x.parse().ok()).unwrap_or(default);
    let named = rest.split(':').filter(|x| x.contains('=')).collect::<Vec<_>>().join(":");
    let params = Params::parse(&named).unwrap();
    let same_odds = !name.contains("+skew:");
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    match family {
        "duel" => {
            let rules = duel::Rules::generate(&params).unwrap();
            writeln!(out, "# {:?}", rules).unwrap();
            walk(&tree, 0, &duel::Duel::new(rules), same_odds, &mut Seen::default(), &mut out);
        }
        "kuhn" | "leduc" | "signal" => {
            let rules = match family {
                "kuhn" => poker::Rules::kuhn(first(3)).with(&params).unwrap(),
                "leduc" => poker::Rules::leduc().with(&params).unwrap(),
                _ => poker::generate(&params).unwrap(),
            };
            writeln!(out, "# {:?}", rules).unwrap();
            walk(&tree, 0, &poker::Poker::new(rules), same_odds, &mut Seen::default(), &mut out);
        }
        "liars-dice" => {
            let game = liars_dice::LiarsDice::new(rest.parse().expect("liars-dice:SIDES"));
            writeln!(out, "# {:?}", game).unwrap();
            walk(&tree, 0, &game, same_odds, &mut Seen::default(), &mut out);
        }
        "goofspiel" => {
            let winners_only = match rest.split_once(':') {
                None => false,
                Some((_, "info=winners")) => true,
                _ => panic!("goofspiel:CARDS or goofspiel:CARDS:info=winners"),
            };
            let rules = goofspiel::Rules { cards: first(0), random_order: false, winners_only, points: false };
            writeln!(out, "# {:?}", rules).unwrap();
            walk(&tree, 0, &goofspiel::Goofspiel::new(rules), same_odds, &mut Seen::default(), &mut out);
        }
        _ => panic!("no features for {}", family),
    }
}

fn walk<G: Game + Clone + Debug>(tree: &GameTree, node: usize, game: &G, same_odds: bool, seen: &mut Seen, out: &mut dyn Write) {
    let n = tree.nodes[node];
    let child = |k: usize| tree.children[tree.edges(node).start + k] as usize;
    if let Some(outcomes) = game.chance_outcomes() {
        assert!(n.kind == Kind::Chance && n.num_edges as usize == outcomes.len());
        for (k, (next, p)) in outcomes.iter().enumerate() {
            assert!(!same_odds || (tree.chance[tree.edges(node).start + k] - p).abs() < 1e-12);
            walk(tree, child(k), next, same_odds, seen, out);
        }
    } else if game.get_reward().is_some() {
        assert!(n.kind == Kind::Terminal);
    } else {
        let (player, actions) = game.get_turn();
        let who = if player == Player::P1 { 0 } else { 1 };
        assert!(n.kind == Kind::Decision(who) && n.num_edges as usize == actions.len());
        let hash = (who, game.get_infoset(player).hash);
        assert_eq!(*seen.0.entry(n.infoset).or_insert(hash), hash, "the tree joins infosets");
        assert_eq!(*seen.1.entry(hash).or_insert(n.infoset), n.infoset, "the tree splits an infoset");
        let state = format!("{:?}", game);
        let (from, to) = state.find("rules:").map_or((0, 0), |from| (from, state.find("}, ").unwrap() + 3)); // the dice's rules are no field of their own
        let names: Vec<String> = actions.iter().map(|a| a.to_string()).collect();
        writeln!(out, "{}\t{}\t{}\t{}\t{}{}", node, n.infoset, who, names.join(","), &state[..from], &state[to..]).unwrap();
        for (k, action) in actions.iter().enumerate() {
            let mut next = game.clone();
            next.take_turn(player, action);
            walk(tree, child(k), &next, same_odds, seen, out);
        }
    }
}
