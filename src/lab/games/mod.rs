//! The games the lab knows by name

pub mod liars_dice;

use super::runner::{self, Point, RunSpec};
use super::tree::GameTree;
use crate::game::{KuhnPoker, Leduc, LiarsDice, MatrixGame, OneCardPoker, TicTacToe};

/// Names `build` takes, with a line about each
pub const GAMES: &[(&str, &str)] = &[
    ("kuhn", "Kuhn poker (3 cards)"),
    ("leduc", "Leduc hold'em (6 cards, 2 rounds)"),
    ("liars-dice", "Liar's dice, one six-sided die each, sixes wild"),
    ("liars-dice:N", "The same with N-sided dice, the highest face wild"),
    ("ocp", "Gordon's One Card Poker (13 cards)"),
    ("rps", "Rock paper scissors"),
    ("tictactoe", "Tic-tac-toe (perfect information)"),
];

/// The tree of a game in `GAMES`, or of a file `GameTree::save` wrote, given as `file:PATH`
pub fn build(name: &str, threads: usize) -> Result<GameTree, String> {
    if let Some(path) = name.strip_prefix("file:") {
        let file = std::fs::File::open(path).map_err(|e| format!("Couldn't open {}: {}", path, e))?;
        let mut tree = GameTree::load(&mut std::io::BufReader::new(file)).map_err(|e| format!("Couldn't read {}: {}", path, e))?;
        tree.name = name.to_string();
        return Ok(tree);
    }
    if let Some(sides) = name.strip_prefix("liars-dice:") {
        let sides: u8 = sides.parse().ok().filter(|s| (2..=8).contains(s)).ok_or(format!("{}: the sides must be 2 to 8", name))?;
        return Ok(GameTree::from_game(name, &liars_dice::LiarsDice::new(sides), threads));
    }
    Ok(match name {
        "kuhn" => GameTree::from_game(name, &KuhnPoker::new(), threads),
        "leduc" => GameTree::from_game(name, &Leduc::new(), threads),
        "liars-dice" => GameTree::from_game(name, &LiarsDice::new(), threads),
        "ocp" => GameTree::from_game(name, &OneCardPoker::new(), threads),
        "rps" => GameTree::from_game(name, &MatrixGame::new_rock_paper_scissors(), threads),
        "tictactoe" => GameTree::from_game(name, &TicTacToe::new(), threads),
        _ => return Err(format!("Unknown game: {}", name)),
    })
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
