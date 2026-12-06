//! Liar's dice with one die each, matching OpenSpiel's default `liars_dice`
//!
//! Each player rolls one six-sided die in secret. Players alternate making strictly
//! higher bids of the form "at least <quantity> dice show <face>", P1 first.
//! Instead of bidding, a player can call "liar" on the previous bid.
//! Sixes are wild: they count toward any face. If the bid holds, the bidder wins (+1),
//! otherwise the caller wins.
//!
//! There are 12 bids (quantity 1-2, face 1-6), so 6 dice x 2^12 bid histories = 24,576 infosets.

use std::fmt::{Display, Formatter};

use crate::game::{Game, Infoset, Player};

const SIDES: u8 = 6;
const NUM_DICE: u8 = 2;
const NUM_BIDS: u8 = SIDES * NUM_DICE;

#[derive(Debug, Clone, Copy, PartialEq, Hash)]
pub enum Action {
    /// Bid index: quantity = index / 6 + 1, face = index % 6 + 1
    Bid(u8),
    Liar,
}

#[derive(Clone, Debug)]
pub struct LiarsDice {
    /// None until the roll
    dice: Option<(u8, u8)>,
    bids: Vec<u8>,
    /// The player who called liar
    caller: Option<Player>,
}

impl LiarsDice {
    pub fn new() -> LiarsDice {
        LiarsDice { dice: None, bids: vec![], caller: None }
    }

    pub fn manual_new(dice: (u8, u8)) -> LiarsDice {
        LiarsDice { dice: Some(dice), bids: vec![], caller: None }
    }

    fn current_player(&self) -> Player {
        if self.bids.len().is_multiple_of(2) { Player::P1 } else { Player::P2 }
    }
}

impl Default for LiarsDice {
    fn default() -> Self {
        Self::new()
    }
}

fn unrank(bid: u8) -> (u8, u8) {
    (bid / SIDES + 1, bid % SIDES + 1)
}

impl Game for LiarsDice {
    type Action = Action;

    fn get_turn(&self) -> (Player, Vec<Action>) {
        let start = self.bids.last().map(|b| b + 1).unwrap_or(0);
        let mut actions: Vec<Action> = (start..NUM_BIDS).map(Action::Bid).collect();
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
            Action::Bid(b) => {
                assert!(b < NUM_BIDS && self.bids.last().is_none_or(|&last| b > last), "Illegal bid");
                self.bids.push(b);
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
        let (quantity, face) = unrank(*self.bids.last().unwrap());
        let matches = [d1, d2].iter().filter(|&&d| d == face || d == SIDES).count() as u8;
        let winner = if matches >= quantity { caller.other() } else { caller };
        Some(if winner == Player::P1 { 1.0 } else { -1.0 })
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let dice = self.dice.expect("No infoset before the roll");
        Infoset::new((*player.lens(&dice), &self.bids))
    }

    fn get_summary_string(&self, player: Player) -> String {
        let die = self.dice.map(|d| player.lens(&d).to_string()).unwrap_or_else(|| String::from("?"));
        format!("{} rolled {} | {}", player, die, bids_string(&self.bids))
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        if self.dice.is_some() {
            return None;
        }
        let p = 1.0 / (SIDES as f64 * SIDES as f64);
        let mut outcomes = vec![];
        for d1 in 1..=SIDES {
            for d2 in 1..=SIDES {
                outcomes.push((LiarsDice::manual_new((d1, d2)), p));
            }
        }
        Some(outcomes)
    }
}

fn bids_string(bids: &[u8]) -> String {
    if bids.is_empty() {
        return String::from("-");
    }
    bids.iter().map(|&b| format!("{}", Action::Bid(b))).collect::<Vec<_>>().join(" ")
}

impl Display for LiarsDice {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self.dice {
            Some((d1, d2)) => write!(f, "P1: {}, P2: {}", d1, d2)?,
            None => write!(f, "(not rolled)")?,
        }
        write!(f, " | {}", bids_string(&self.bids))?;
        if let Some(caller) = self.caller {
            write!(f, " | {} calls liar", caller)?;
        }
        Ok(())
    }
}

impl Display for Action {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match *self {
            Action::Bid(b) => {
                let (q, face) = unrank(b);
                write!(f, "{}x{}", q, face)
            }
            Action::Liar => write!(f, "liar"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wild_sixes_count() {
        // Bid "2 x 3" with dice 3 and 6: true, so the bidder (P1) wins
        let mut game = LiarsDice::manual_new((3, 6));
        game.take_turn(Player::P1, &Action::Bid(8));
        game.take_turn(Player::P2, &Action::Liar);
        assert_eq!(game.get_reward(), Some(1.0));
    }

    #[test]
    fn false_bid_loses() {
        // P2 bids "2 x 4" with dice 1 and 4: false, so the caller (P1) wins
        let mut game = LiarsDice::manual_new((1, 4));
        game.take_turn(Player::P1, &Action::Bid(0));
        game.take_turn(Player::P2, &Action::Bid(9));
        game.take_turn(Player::P1, &Action::Liar);
        assert_eq!(game.get_reward(), Some(1.0));
    }

    #[test]
    fn legal_actions() {
        let game = LiarsDice::manual_new((1, 1));
        assert_eq!(game.get_turn().1.len(), 12);
        let mut game = game;
        game.take_turn(Player::P1, &Action::Bid(10));
        assert_eq!(game.get_turn().1, vec![Action::Bid(11), Action::Liar]);
    }
}
