//! Liar's dice with one die each, of any number of sides
//!
//! `crate::game::LiarsDice` with the six made a parameter: each player rolls a die in
//! secret, then they alternate strictly higher bids "at least <quantity> dice show <face>"
//! (quantity 1 or 2), or call "liar" on the last bid. The highest face is wild. The bidder
//! wins (+1) if the bid holds, the caller if not. With 6 sides it is the same game, and
//! OpenSpiel's `liars_dice`.

use std::fmt::{Display, Formatter};

use crate::game::{Game, Infoset, Player};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Action {
    /// (quantity, face)
    Bid(u8, u8),
    Liar,
}

#[derive(Clone, Debug)]
pub struct LiarsDice {
    sides: u8,
    /// None until the roll
    dice: Option<(u8, u8)>,
    /// Bids so far, by rank: (quantity - 1) * sides + face - 1
    bids: Vec<u8>,
    /// The player who called liar
    caller: Option<Player>,
}

impl LiarsDice {
    pub fn new(sides: u8) -> LiarsDice {
        assert!((2..=20).contains(&sides), "Liar's dice takes 2 to 20 sides");
        LiarsDice { sides, dice: None, bids: vec![], caller: None }
    }

    fn current_player(&self) -> Player {
        if self.bids.len().is_multiple_of(2) { Player::P1 } else { Player::P2 }
    }

    fn unrank(&self, bid: u8) -> (u8, u8) {
        (bid / self.sides + 1, bid % self.sides + 1)
    }
}

impl Game for LiarsDice {
    type Action = Action;

    fn get_turn(&self) -> (Player, Vec<Action>) {
        let start = self.bids.last().map(|b| b + 1).unwrap_or(0);
        let mut actions: Vec<Action> = (start..2 * self.sides).map(|b| self.unrank(b)).map(|(q, f)| Action::Bid(q, f)).collect();
        if !self.bids.is_empty() {
            actions.push(Action::Liar);
        }
        (self.current_player(), actions)
    }

    fn take_turn(&mut self, player: Player, action: &Action) {
        assert!(self.dice.is_some(), "Tried to move before the roll");
        assert!(self.caller.is_none(), "Tried to move in a finished game");
        assert_eq!(player, self.current_player(), "Tried to take turn with wrong player");
        match *action {
            Action::Bid(quantity, face) => {
                let rank = (quantity - 1) * self.sides + face - 1;
                assert!(rank < 2 * self.sides && self.bids.last().is_none_or(|&last| rank > last), "Illegal bid");
                self.bids.push(rank);
            }
            Action::Liar => {
                assert!(!self.bids.is_empty(), "Can't call liar before a bid");
                self.caller = Some(player);
            }
        }
    }

    fn get_reward(&self) -> Option<f32> {
        let caller = self.caller?;
        let (d1, d2) = self.dice.unwrap();
        let (quantity, face) = self.unrank(*self.bids.last().unwrap());
        let matches = [d1, d2].iter().filter(|&&d| d == face || d == self.sides).count() as u8;
        let winner = if matches >= quantity { caller.other() } else { caller };
        Some(if winner == Player::P1 { 1.0 } else { -1.0 })
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let dice = self.dice.expect("No infoset before the roll");
        Infoset::new((*player.lens(&dice), &self.bids))
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        if self.dice.is_some() {
            return None;
        }
        let p = 1.0 / (self.sides as f64 * self.sides as f64);
        let mut outcomes = vec![];
        for d1 in 1..=self.sides {
            for d2 in 1..=self.sides {
                outcomes.push((LiarsDice { dice: Some((d1, d2)), ..self.clone() }, p));
            }
        }
        Some(outcomes)
    }
}

impl Display for LiarsDice {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self.dice {
            Some((d1, d2)) => write!(f, "P1: {}, P2: {}", d1, d2)?,
            None => write!(f, "(not rolled)")?,
        }
        for &bid in &self.bids {
            let (quantity, face) = self.unrank(bid);
            write!(f, " {}", Action::Bid(quantity, face))?;
        }
        if let Some(caller) = self.caller {
            write!(f, " | {} calls liar", caller)?;
        }
        Ok(())
    }
}

impl Display for Action {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match *self {
            Action::Bid(quantity, face) => write!(f, "{}x{}", quantity, face),
            Action::Liar => write!(f, "liar"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::tree::{Evaluator, GameTree};

    #[test]
    fn six_sides_is_the_crates_game() {
        let ours = GameTree::from_game("liars-dice:6", &LiarsDice::new(6), 2);
        let theirs = GameTree::from_game("liars-dice", &crate::game::LiarsDice::new(), 2);
        assert_eq!(ours.nodes.len(), theirs.nodes.len());
        assert_eq!(ours.infosets(), theirs.infosets());
        let nash_conv = |tree: &GameTree| Evaluator::new(tree).exploitability(&tree.uniform()).nash_conv();
        assert!((nash_conv(&ours) - nash_conv(&theirs)).abs() < 1e-12);
    }

    #[test]
    fn four_sides_has_its_known_size() {
        // 4 dice x 2^8 bid histories
        let tree = GameTree::from_game("liars-dice:4", &LiarsDice::new(4), 1);
        assert_eq!(tree.infosets(), 1024);
    }
}
