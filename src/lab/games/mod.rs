//! The games the lab knows by name, with their rules as parameters, the generators, and
//! transforms after a `+` (see `super::transform`)
//!
//! Parameters follow the family's name as `key=value` items joined by `:`, as in
//! `leduc:ranks=4:cap=3`; a few families take a bare number first (`kuhn:13`). Every
//! tree is checked when it is made: perfect recall, the same actions at every history of
//! an infoset, and chance probabilities that sum to 1.

pub mod duel;
pub mod goofspiel;
pub mod liars_dice;
pub mod matrix;
pub mod poker;

use super::runner::{self, Point, RunSpec};
use super::transform;
use super::tree::GameTree;
use crate::game::{KuhnPoker, Leduc, LiarsDice, MatrixGame, OneCardPoker, TicTacToe};

/// Names `build` takes, with a line about each
pub const GAMES: &[(&str, &str)] = &[
    ("kuhn", "Kuhn poker (3 cards)"),
    ("leduc", "Leduc hold'em (6 cards, 2 rounds)"),
    ("liars-dice", "Liar's dice, one six-sided die each, sixes wild"),
    ("ocp", "Gordon's One Card Poker (13 cards)"),
    ("rps", "Rock paper scissors"),
    ("tictactoe", "Tic-tac-toe (perfect information)"),
    ("kuhn:N", "Kuhn poker with N cards"),
    ("leduc:KEY=V:..", "The poker family, from Leduc's rules: ranks, suits, rounds (1-3), bets (sizes as 2-4),"),
    ("", "  cap (raises a round), ante, independent=1 (cards dealt with replacement), table=SEED"),
    ("", "  (a seeded showdown table), hint1=A / hint2=A (P1 / P2 gets a signal of the other's rank,"),
    ("", "  right with probability A), turn=0 (a match with a public card doesn't count: the higher"),
    ("", "  private card wins; not with a table). kuhn:KEY=V starts from Kuhn's rules."),
    ("liars-dice:N", "Liar's dice with N-sided dice; or liars-dice:sides=N:dice=A-B:wild=0|1:deal=joint|separate (separate: a die per chance node, P1's first)"),
    ("goofspiel:N", "Goofspiel with N cards; keys order=fixed|random, info=bids|winners,"),
    ("", "  payoff=winloss|points (defaults: fixed, bids, winloss)"),
    ("signal:seed=S", "A generated signal-and-betting game (the poker family, rules drawn from the seed;"),
    ("", "  the poker keys override them)"),
    ("duel:seed=S", "A generated simultaneous-move duel: keys stages, actions, types, levels, see,"),
    ("", "  draw, stay, spread, edge override the drawn rules (see games/duel.rs)"),
    ("matrix:seed=S", "A random matrix game: keys rows, cols, dist=normal|uniform|sign, rank"),
    ("file:PATH", "A tree `lab export` wrote (transforms may follow the path)"),
    ("GAME+T+T..", "A game changed by transforms, in order:"),
];

/// `key=value` parameters after a game family's name, and bare values
pub struct Params {
    pairs: Vec<(String, String)>,
    bare: Vec<String>,
}

impl Params {
    /// Items joined by `:`
    pub fn parse(text: &str) -> Result<Params, String> {
        let mut params = Params { pairs: vec![], bare: vec![] };
        for item in text.split(':').filter(|i| !i.is_empty()) {
            match item.split_once('=') {
                Some((k, v)) => {
                    if params.pairs.iter().any(|(key, _)| key == k) {
                        return Err(format!("{} is given twice", k));
                    }
                    params.pairs.push((k.to_string(), v.to_string()))
                }
                None if params.pairs.is_empty() => params.bare.push(item.to_string()),
                None => return Err(format!("{}: a bare value must come before the key=value items", item)),
            }
        }
        Ok(params)
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn number<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.text(key) {
            Some(v) => v.parse().map_err(|_| format!("{}: bad value {}", key, v)),
            None => Ok(default),
        }
    }

    /// Errors on keys not in `known`, or more bare values than `bare`
    fn only(&self, known: &[&str], bare: usize) -> Result<(), String> {
        if let Some((k, _)) = self.pairs.iter().find(|(k, _)| !known.contains(&k.as_str())) {
            return Err(format!("Unknown parameter {} (known: {})", k, known.join(", ")));
        }
        if self.bare.len() > bare {
            return Err(format!("Too many bare values: {}", self.bare.join(":")));
        }
        Ok(())
    }

    /// A bare value, else the key's, else the default
    fn first<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.bare.first() {
            Some(v) => v.parse().map_err(|_| format!("{}: bad value {}", key, v)),
            None => self.number(key, default),
        }
    }
}

const POKER_KEYS: &[&str] = &["ranks", "suits", "rounds", "bets", "cap", "ante", "independent", "table", "hint1", "hint2", "turn"];

/// The tree of a game: a name in `GAMES`, parameters and all, then any transforms. The same
/// tree for any `threads` and on any thread: it is built with `fp_mode::building`'s
/// precision (generated rules and transforms call `powf` and `exp`).
pub fn build(name: &str, threads: usize) -> Result<GameTree, String> {
    crate::fp_mode::building(|| build_with_threads(name, threads))
}

fn build_with_threads(name: &str, threads: usize) -> Result<GameTree, String> {
    // a file's path may hold a +: transforms start after the first + that ends a path to
    // an existing file
    let (base, transforms) = match name.strip_prefix("file:") {
        Some(path) => match path.match_indices('+').map(|(k, _)| k).find(|&k| std::path::Path::new(&path[..k]).is_file()) {
            Some(k) => (&name[..5 + k], &name[5 + k + 1..]),
            None => (name, ""),
        },
        None => name.split_once('+').unwrap_or((name, "")),
    };
    let mut tree = build_base(base, threads)?;
    for t in transforms.split('+').filter(|t| !t.is_empty()) {
        tree = transform::apply(&tree, t, &|other| build_base(other, threads))?;
    }
    tree.name = name.to_string();
    Ok(tree)
}

fn build_base(name: &str, threads: usize) -> Result<GameTree, String> {
    if let Some(path) = name.strip_prefix("file:") {
        let file = std::fs::File::open(path).map_err(|e| format!("Couldn't open {}: {}", path, e))?;
        let mut tree = GameTree::load(&mut std::io::BufReader::new(file)).map_err(|e| format!("Couldn't read {}: {}", path, e))?;
        tree.name = name.to_string();
        return Ok(tree);
    }
    let fixed = match name {
        "kuhn" => Some(GameTree::from_game(name, &KuhnPoker::new(), threads)),
        "leduc" => Some(GameTree::from_game(name, &Leduc::new(), threads)),
        "liars-dice" => Some(GameTree::from_game(name, &LiarsDice::new(), threads)),
        "ocp" => Some(GameTree::from_game(name, &OneCardPoker::new(), threads)),
        "rps" => Some(GameTree::from_game(name, &MatrixGame::new_rock_paper_scissors(), threads)),
        "tictactoe" => Some(GameTree::from_game(name, &TicTacToe::new(), threads)),
        _ => None,
    };
    if let Some(tree) = fixed {
        return Ok(tree);
    }
    let (family, rest) = name.split_once(':').ok_or(format!("Unknown game: {}", name))?;
    let params = Params::parse(rest).map_err(|e| format!("{}: {}", name, e))?;
    let named = |e: String| format!("{}: {}", name, e);
    match family {
        "kuhn" | "leduc" => {
            params.only(POKER_KEYS, if family == "kuhn" { 1 } else { 0 }).map_err(named)?;
            let rules = if family == "kuhn" { poker::Rules::kuhn(params.first("ranks", 3).map_err(named)?) } else { poker::Rules::leduc() };
            let rules = rules.with(&params).map_err(named)?;
            Ok(GameTree::from_game(name, &poker::Poker::new(rules), threads))
        }
        "signal" => {
            let mut keys = POKER_KEYS.to_vec();
            keys.push("seed");
            params.only(&keys, 0).map_err(named)?;
            Ok(GameTree::from_game(name, &poker::Poker::new(poker::generate(&params).map_err(named)?), threads))
        }
        "liars-dice" => {
            params.only(&["sides", "dice", "wild", "deal"], 1).map_err(named)?;
            let sides: u8 = params.first("sides", 6).map_err(named)?;
            let dice = params.text("dice").unwrap_or("1");
            let dice: Vec<u8> = dice.split('-').map(|d| d.parse().map_err(|_| named(format!("bad dice {}", d)))).collect::<Result<_, _>>()?;
            let dice = match dice[..] {
                [n] => (n, n),
                [a, b] => (a, b),
                _ => return Err(named(String::from("dice is N or A-B"))),
            };
            if !(2..=20).contains(&sides) || dice.0 < 1 || dice.1 < 1 {
                return Err(named(String::from("2 to 20 sides, at least a die each")));
            }
            // a tree has a node for each subset of the bids, per roll
            let bids = (dice.0 + dice.1) as u32 * sides as u32;
            if bids > 20 {
                return Err(named(format!("{} bids make about 2^{} histories per roll: too many", bids, bids)));
            }
            let wild = params.number("wild", 1u8).map_err(named)? == 1;
            let game = liars_dice::LiarsDice::with(sides, dice, wild);
            let game = match params.text("deal") {
                None | Some("joint") => game,
                Some("separate") => game.separate(),
                Some(other) => return Err(named(format!("deal is joint or separate, not {}", other))),
            };
            Ok(GameTree::from_game(name, &game, threads))
        }
        "goofspiel" => {
            params.only(&["cards", "order", "info", "payoff"], 1).map_err(named)?;
            let cards: u8 = params.first("cards", 4).map_err(named)?;
            let pick = |key: &str, options: [&str; 2]| match params.text(key) {
                None => Ok(false),
                Some(v) if v == options[0] => Ok(false),
                Some(v) if v == options[1] => Ok(true),
                Some(v) => Err(named(format!("{} is {} or {}, not {}", key, options[0], options[1], v))),
            };
            let rules = goofspiel::Rules {
                cards,
                random_order: pick("order", ["fixed", "random"])?,
                winners_only: pick("info", ["bids", "winners"])?,
                points: pick("payoff", ["winloss", "points"])?,
            };
            let most = if rules.random_order { 5 } else { 6 };
            if !(1..=most).contains(&cards) {
                return Err(named(format!("1 to {} cards with this order", most)));
            }
            Ok(GameTree::from_game(name, &goofspiel::Goofspiel::new(rules), threads))
        }
        "duel" => {
            params.only(&["seed", "stages", "actions", "types", "levels", "see", "draw", "stay", "spread", "edge"], 0).map_err(named)?;
            Ok(GameTree::from_game(name, &duel::Duel::new(duel::Rules::generate(&params).map_err(named)?), threads))
        }
        "matrix" => {
            params.only(&["seed", "rows", "cols", "dist", "rank"], 0).map_err(named)?;
            matrix::generate(name, &params).map_err(named)
        }
        _ => Err(format!("Unknown game: {}", name)),
    }
}

/// A run with the crate's `Game`-walking sampler instead of the lab's (`Engine::Reference`)
pub fn reference_run(tree: &GameTree, spec: &RunSpec) -> Result<Vec<Point>, String> {
    Ok(match spec.game.as_str() {
        "kuhn" => runner::reference_curve(KuhnPoker::new, tree, spec),
        "leduc" => runner::reference_curve(Leduc::new, tree, spec),
        "liars-dice" => runner::reference_curve(LiarsDice::new, tree, spec),
        "ocp" => runner::reference_curve(OneCardPoker::new, tree, spec),
        other => return Err(format!("No reference engine for {}", other)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The generators make sound games (`GameTree::from_parts` checks each), of a size
    /// the lab can run, from every seed
    #[test]
    fn a_hundred_games_from_each_generator() {
        for family in ["signal", "duel", "matrix"] {
            let mut largest = 0;
            for seed in 1..=100 {
                let tree = build(&format!("{}:seed={}", family, seed), 1).unwrap();
                largest = largest.max(tree.nodes.len());
            }
            assert!(largest < 3_000_000, "{}: {} nodes", family, largest);
        }
    }

    #[test]
    fn names_parse() {
        assert_eq!(build("kuhn:3", 1).unwrap().infosets(), 12);
        assert_eq!(build("kuhn:ranks=4", 1).unwrap().infosets(), 16);
        assert_eq!(build("liars-dice:4", 1).unwrap().infosets(), 1024);
        assert_eq!(build("liars-dice:sides=4:dice=1", 1).unwrap().infosets(), 1024);
        assert!(build("leduc:bogus=1", 1).is_err());
        assert!(build("leduc:cap=2:cap=3", 1).is_err());
        assert!(build("goofspiel:4:order=sideways", 1).is_err());
        assert!(build("liars-dice:sides=6:dice=2", 1).is_err());
        assert!(build("kuhn+nonsense:1", 1).is_err());
        assert_eq!(build("kuhn+scale:2", 1).unwrap().name, "kuhn+scale:2");
        assert!(build("liars-dice:3:deal=sometimes", 1).is_err());
    }

    /// With `deal=separate` each die has its own chance node, so `refine`'s `cJ` shows one
    /// die: P1 seeing one of P2's two dice splits each P1 infoset in two, both dice in four
    /// (they are shown in roll order); P2's infosets stay as they are
    #[test]
    fn separate_dice_can_be_shown_one_at_a_time() {
        let count = |name: &str| {
            let t = build(name, 1).unwrap();
            let p1 = t.info_player.iter().filter(|&&p| p == 0).count();
            (p1, t.infosets() - p1)
        };
        let base = "liars-dice:sides=2:dice=1-2:wild=0:deal=separate";
        let (p1, p2) = count(base);
        assert_eq!(count("liars-dice:sides=2:dice=1-2:wild=0"), (p1, p2));
        assert_eq!(count(&format!("{}+refine:1:0:c2", base)), (2 * p1, p2));
        assert_eq!(count(&format!("{}+refine:1:0:c3", base)), (2 * p1, p2));
        assert_eq!(count(&format!("{}+refine:1:0:c2.3", base)), (4 * p1, p2));
    }
}
