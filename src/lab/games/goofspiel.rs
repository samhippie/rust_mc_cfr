//! Goofspiel: each round a prize card is shown and both players bid a card from their
//! hands at once; the higher bid wins the prize, and a tie discards it
//!
//! Both hands and the prizes are 1..=N. Prizes come in descending order, or in a random
//! order dealt round by round. The bids are played one after the other, P2 not seeing
//! P1's, then revealed: both cards, or (with `info=winners`) only who won. The payoff is
//! +1, 0 or -1 by who has more points, or (with `payoff=points`) the points difference.
//! Defaults follow OpenSpiel's `goofspiel` except that the order there is random.

use std::fmt::{Display, Formatter};

use crate::game::{Game, Infoset, Player};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Bid(pub u8);

impl Display for Bid {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rules {
    pub cards: u8,
    pub random_order: bool,
    /// Only who won each round is revealed, not the bids
    pub winners_only: bool,
    /// Pay the points difference instead of its sign
    pub points: bool,
}

#[derive(Clone, Debug)]
pub struct Goofspiel {
    rules: Rules,
    /// Prizes shown so far
    prizes: Vec<u8>,
    /// Each player's bids in finished rounds
    bids: (Vec<u8>, Vec<u8>),
    /// P1's bid in this round, before P2's
    pending: Option<u8>,
}

impl Goofspiel {
    pub fn new(rules: Rules) -> Goofspiel {
        assert!((1..=13).contains(&rules.cards), "Goofspiel takes 1 to 13 cards");
        Goofspiel { rules, prizes: vec![], bids: (vec![], vec![]), pending: None }
    }

    fn round(&self) -> usize {
        self.bids.0.len()
    }

    fn needs_prize(&self) -> bool {
        self.prizes.len() == self.round() && self.round() < self.rules.cards as usize
    }

    fn hand(&self, bids: &[u8]) -> Vec<u8> {
        (1..=self.rules.cards).filter(|c| !bids.contains(c)).collect()
    }

    /// For each finished round, +1 if P1 won it, -1 if P2 did, 0 for a tie
    fn winners(&self) -> Vec<i8> {
        self.bids.0.iter().zip(&self.bids.1).map(|(a, b)| (*a as i8 - *b as i8).signum()).collect()
    }
}

impl Game for Goofspiel {
    type Action = Bid;

    fn get_turn(&self) -> (Player, Vec<Bid>) {
        let player = if self.pending.is_none() { Player::P1 } else { Player::P2 };
        let bids = if player == Player::P1 { &self.bids.0 } else { &self.bids.1 };
        (player, self.hand(bids).into_iter().map(Bid).collect())
    }

    fn take_turn(&mut self, player: Player, action: &Bid) {
        assert!(!self.needs_prize() && self.get_reward().is_none(), "Tried to move at a chance node or after the end");
        match (player, self.pending) {
            (Player::P1, None) => self.pending = Some(action.0),
            (Player::P2, Some(first)) => {
                self.bids.0.push(first);
                self.bids.1.push(action.0);
                self.pending = None;
            }
            _ => panic!("Tried to take turn with wrong player"),
        }
    }

    fn get_reward(&self) -> Option<f32> {
        if self.round() < self.rules.cards as usize {
            return None;
        }
        let score: i32 = self.winners().iter().zip(&self.prizes).map(|(&w, &p)| w as i32 * p as i32).sum();
        Some(if self.rules.points { score as f32 } else { score.signum() as f32 })
    }

    fn get_infoset(&self, player: Player) -> Infoset {
        let (own, theirs) = if player == Player::P1 { (&self.bids.0, &self.bids.1) } else { (&self.bids.1, &self.bids.0) };
        if self.rules.winners_only {
            Infoset::new((&self.prizes, own, self.winners()))
        } else {
            Infoset::new((&self.prizes, own, theirs))
        }
    }

    fn chance_outcomes(&self) -> Option<Vec<(Self, f64)>> {
        if !self.needs_prize() {
            return None;
        }
        let with = |prize: u8| {
            let mut game = self.clone();
            game.prizes.push(prize);
            game
        };
        if !self.rules.random_order {
            return Some(vec![(with(self.rules.cards - self.round() as u8), 1.0)]);
        }
        let left = self.hand(&self.prizes);
        let p = 1.0 / left.len() as f64;
        Some(left.into_iter().map(|c| (with(c), p)).collect())
    }
}

impl Display for Goofspiel {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "prizes {:?}, bids {:?} / {:?}", self.prizes, self.bids.0, self.bids.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::solver::{Algo, Estimator, Rule, Solver};
    use crate::lab::tree::{Evaluator, GameTree};

    fn rules(cards: u8, random_order: bool, winners_only: bool, points: bool) -> Rules {
        Rules { cards, random_order, winners_only, points }
    }

    #[test]
    fn sizes() {
        // each player's infosets at round r: the prizes, own bids and seen bids: N!/(N-r)! squared
        let falling = |n: u64, r: u64| (n - r + 1..=n).product::<u64>();
        for n in 1..=4u8 {
            let tree = GameTree::from_game("", &Goofspiel::new(rules(n, false, false, false)), 1);
            let per_player: u64 = (0..n as u64).map(|r| falling(n as u64, r).pow(2)).sum();
            assert_eq!(tree.infosets() as u64, 2 * per_player, "{} cards", n);
            let terminals = tree.nodes.iter().filter(|n| n.num_edges == 0).count() as u64;
            assert_eq!(terminals, falling(n as u64, n as u64).pow(2));
        }
    }

    /// The game is symmetric, so its value is 0: a check that playing the bids one after
    /// the other, P2 blind to P1's, hides what it should
    #[test]
    fn symmetric_games_are_worth_nothing() {
        for r in [rules(3, false, false, false), rules(3, true, false, true), rules(4, false, true, false), rules(4, true, true, true)] {
            let tree = GameTree::from_game("", &Goofspiel::new(r), 1);
            let mut solver = Solver::new(&tree, Algo::new(Rule::parse("dcfr").unwrap(), Estimator::Full, 1), 1);
            for _ in 0..2000 {
                solver.step();
            }
            let mut average = vec![];
            solver.average_strategy(&mut average);
            let mut eval = Evaluator::new(&tree);
            let e = eval.exploitability(&average);
            assert!(e.nash_conv() < 1e-3, "{:?}: {}", r, e.nash_conv());
            assert!(eval.profile_value(&average).abs() < 1e-3, "{:?}", r);
        }
    }
}
