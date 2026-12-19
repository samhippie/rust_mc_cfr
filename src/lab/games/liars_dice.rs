//! Liar's dice with any number of sides and dice
//!
//! `crate::game::LiarsDice` with its numbers made parameters: each player rolls their dice
//! in secret, then they alternate strictly higher bids "at least <quantity> dice show
//! <face>" (quantity up to the dice in play), or call "liar" on the last bid. The
//! highest face is wild unless that is turned off. The bidder wins (+1) if the bid holds,
//! the caller if not. With one six-sided die each and wilds it is the crate's game, and
//! OpenSpiel's `liars_dice`.
//!
//! With `separate` (`deal=separate`) the dice are rolled one at a time, P1's first, each at
//! its own chance node, so a transform can single one out (`refine:P:WHEN:cJ`: P1's dice
//! are chance nodes 1..A, P2's A+1..A+B). Infosets see sorted hands as before, so the game is
//! the same; only the tree has more chance nodes.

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
    /// Dice per player
    dice: (u8, u8),
    wild: bool,
    /// Each player's dice, sorted; None until the roll
    hands: Option<(Vec<u8>, Vec<u8>)>,
    /// Roll the dice one at a time (P1's first), each at its own chance node
    separate: bool,
    /// The dice rolled so far, in order, while `separate` rolls them
    rolled: Vec<u8>,
    /// Bids so far, by rank: (quantity - 1) * sides + face - 1
    bids: Vec<u8>,
    /// The player who called liar
    caller: Option<Player>,
}

impl LiarsDice {
    /// One die each, the highest face wild
    pub fn new(sides: u8) -> LiarsDice {
        LiarsDice::with(sides, (1, 1), true)
    }

    pub fn with(sides: u8, dice: (u8, u8), wild: bool) -> LiarsDice {
        assert!((2..=20).contains(&sides), "Liar's dice takes 2 to 20 sides");
        assert!(dice.0 >= 1 && dice.1 >= 1 && (dice.0 + dice.1) as usize * sides as usize <= 64, "Liar's dice: at least a die each, and at most 64 bids");
        LiarsDice { sides, dice, wild, hands: None, separate: false, rolled: vec![], bids: vec![], caller: None }
    }

    /// Rolls the dice one at a time, each at its own chance node
    pub fn separate(self) -> LiarsDice {
        LiarsDice { separate: true, ..self }
    }

    /// The bids there are
    pub fn num_bids(&self) -> usize {
        (self.dice.0 + self.dice.1) as usize * self.sides as usize
    }

    fn current_player(&self) -> Player {
        if self.bids.len().is_multiple_of(2) { Player::P1 } else { Player::P2 }
    }

    fn unrank(&self, bid: u8) -> (u8, u8) {
        (bid / self.sides + 1, bid % self.sides + 1)
    }
}

/// Every sorted roll of `n` dice with `sides` sides, with its probability
fn rolls(n: u8, sides: u8) -> Vec<(Vec<u8>, f64)> {
    let mut out = vec![];
    let mut roll = vec![1u8; n as usize];
    let total = (sides as f64).powi(n as i32);
    loop {
        // n! / (product of each face's count!) orderings
        let mut ways = (1..=n as u64).product::<u64>() as f64;
        let mut run = 1u64;
        for k in 1..roll.len() {
            if roll[k] == roll[k - 1] {
                run += 1;
                ways /= run as f64;
            } else {
                run = 1;
            }
        }
        out.push((roll.clone(), ways / total));
        // the next non-decreasing sequence
        let Some(k) = (0..roll.len()).rev().find(|&k| roll[k] < sides) else { break };
        roll[k] += 1;
        let v = roll[k];
        roll[k + 1..].fill(v);
    }
    out
}

impl Game for LiarsDice {
    type Action = Action;

    fn get_turn(&self) -> (Player, Vec<Action>) {
        let start = self.bids.last().map(|b| b + 1).unwrap_or(0);
        let mut actions: Vec<Action> = (start..self.num_bids() as u8).map(|b| self.unrank(b)).map(|(q, f)| Action::Bid(q, f)).collect();
        if !self.bids.is_empty() {
            actions.push(Action::Liar);
        }
        (self.current_player(), actions)
    }

    fn take_turn(&mut self, player: Player, action: &Action) {
        assert!(self.hands.is_some(), "Tried to move before the roll");
        assert!(self.caller.is_none(), "Tried to move in a finished game");
        assert_eq!(player, self.current_player(), "Tried to take turn with wrong player");
        match *action {
            Action::Bid(quantity, face) => {
                let rank = (quantity - 1) * self.sides + face - 1;
                assert!((rank as usize) < self.num_bids() && self.bids.last().is_none_or(|&last| rank > last), "Illegal bid");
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
        let (h1, h2) = self.hands.as_ref().unwrap();
        let (quantity, face) = self.unrank(*self.bids.last().unwrap());
        let matches = h1.iter().chain(h2).filter(|&&d| d == face || (self.wild && d == self.sides)).count() as u8;
        let winner = if matches >= quantity { caller.other() } else { caller };
        Some(if winner == Player::P1 { 1.0 } else { -1.0 })
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let hands = self.hands.as_ref().expect("No infoset before the roll");
        let hand = if player == Player::P1 { &hands.0 } else { &hands.1 };
        // a single die hashes as the crate's game does
        if hand.len() == 1 {
            Infoset::new((hand[0], &self.bids))
        } else {
            Infoset::new((hand, &self.bids))
        }
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        if self.hands.is_some() {
            return None;
        }
        let mut outcomes = vec![];
        if self.separate {
            let total = (self.dice.0 + self.dice.1) as usize;
            for face in 1..=self.sides {
                let mut next = self.clone();
                next.rolled.push(face);
                if next.rolled.len() == total {
                    let (a, b) = next.rolled.split_at(self.dice.0 as usize);
                    let (mut h1, mut h2) = (a.to_vec(), b.to_vec());
                    h1.sort_unstable();
                    h2.sort_unstable();
                    next.hands = Some((h1, h2));
                }
                outcomes.push((next, 1.0 / self.sides as f64));
            }
            return Some(outcomes);
        }
        for (r1, p1) in rolls(self.dice.0, self.sides) {
            for (r2, p2) in rolls(self.dice.1, self.sides) {
                outcomes.push((LiarsDice { hands: Some((r1.clone(), r2)), ..self.clone() }, p1 * p2));
            }
        }
        Some(outcomes)
    }
}

impl Display for LiarsDice {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match &self.hands {
            Some((h1, h2)) => write!(f, "P1: {:?}, P2: {:?}", h1, h2)?,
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

    #[test]
    fn more_dice() {
        for (n, sides) in [(1, 4), (2, 3), (3, 2)] {
            let total: f64 = rolls(n, sides).iter().map(|r| r.1).sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
        // 2 dice of 3 sides: 6 sorted rolls; P1 one die, P2 two; 9 bids, 2^9 histories
        let tree = GameTree::from_game("", &LiarsDice::with(3, (1, 2), true), 1);
        assert_eq!(tree.infosets(), 3 * 256 + 6 * 256);
        // without wilds the game changes but not its size
        let plain = GameTree::from_game("", &LiarsDice::with(3, (1, 2), false), 1);
        assert_eq!(plain.nodes.len(), tree.nodes.len());
        let value = |t: &GameTree| Evaluator::new(t).profile_value(&t.uniform());
        assert!((value(&plain) - value(&tree)).abs() > 1e-6);
    }

    #[test]
    fn separate_rolls_are_the_same_game() {
        for (sides, dice, wild) in [(2, (1, 2), false), (3, (2, 1), true), (3, (1, 1), true)] {
            let joint = GameTree::from_game("", &LiarsDice::with(sides, dice, wild), 1);
            let separate = GameTree::from_game("", &LiarsDice::with(sides, dice, wild).separate(), 1);
            assert_eq!(joint.infosets(), separate.infosets());
            assert_eq!(joint.num_actions(), separate.num_actions());
            let nash_conv = |t: &GameTree| Evaluator::new(t).exploitability(&t.uniform()).nash_conv();
            let value = |t: &GameTree| Evaluator::new(t).profile_value(&t.uniform());
            assert!((nash_conv(&joint) - nash_conv(&separate)).abs() < 1e-12);
            assert!((value(&joint) - value(&separate)).abs() < 1e-12);
        }
    }
}
